use std::{
    collections::VecDeque,
    env,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::Instant,
};

use syp_core::testsets;

use crate::{
    CliArgs,
    config::{self, AppConfig},
    error::Result,
    prefs,
};

use super::{
    backend::BackendEvent,
    forms::RunForm,
    model::{
        HomeAction, OperationAlert, OperationDetail, OperationOutcome, OperationState,
        OperationTab, Overlay, ProgressEntry, RunFormMode, Screen, StageTiming,
    },
    session_view::SessionView,
    taxonomy_review::TaxonomyReviewView,
    taxonomy_tree::reset_state_for_categories,
    theme::{ThemePalette, UiThemeName},
};

const MAX_LOG_LINES: usize = 400;
const MAX_PINNED_ALERTS: usize = 20;
const LOG_FOLLOW_WINDOW: usize = 18;
const MATERIALIZED_TESTSET_FILES_DIR: &str = "files";

pub(super) struct App {
    pub(super) screen: Screen,
    pub(super) home_index: usize,
    pub(super) run_form: RunForm,
    pub(super) embedding_run_form: RunForm,
    pub(super) embedding_assisted_form_prefs: prefs::EmbeddingTaxonomyFormPrefs,
    pub(super) run_form_mode: RunFormMode,
    pub(super) session_view: SessionView,
    pub(super) overlay: Option<Overlay>,
    pub(super) taxonomy_review: Option<TaxonomyReviewView>,
    pub(super) operation: super::model::OperationView,
    pub(super) logs: VecDeque<String>,
    pub(super) progress: Vec<ProgressEntry>,
    pub(super) last_report: Option<crate::report::RunReport>,
    pub(super) last_category_tree: Option<Vec<crate::papers::taxonomy::CategoryTree>>,
    pub(super) should_quit: bool,
    pub(super) backend_rx: mpsc::Receiver<BackendEvent>,
    pub(super) op_rx: mpsc::Receiver<OperationOutcome>,
    pub(super) op_tx: mpsc::Sender<OperationOutcome>,
    pub(super) debug_tui: bool,
    pub(super) debug_input: Option<String>,
    pub(super) guard_follow_up_enter: bool,
    pub(super) theme_name: UiThemeName,
    pub(super) theme: ThemePalette,
}

impl App {
    pub(super) fn new(
        backend_rx: mpsc::Receiver<BackendEvent>,
        op_rx: mpsc::Receiver<OperationOutcome>,
        op_tx: mpsc::Sender<OperationOutcome>,
        debug_tui: bool,
        debug: bool,
        prefs: prefs::TuiPreferences,
    ) -> Result<Self> {
        let mut session_view = SessionView::default();
        session_view.refresh()?;
        let mut base_config = config::resolve_config(CliArgs::default())?;
        let debug_input = if debug {
            let path = resolve_debug_input_path(&base_config)?;
            base_config.input = path.clone();
            Some(path.display().to_string())
        } else {
            None
        };
        let run_form = RunForm::from_config(&base_config);
        let embedding_run_form =
            RunForm::from_config_for_mode(&base_config, RunFormMode::EmbeddingAssisted);
        let embedding_assisted_form_prefs = prefs.embedding_assisted_form;
        let theme_name = prefs.theme;

        Ok(Self {
            screen: Screen::Home,
            home_index: 0,
            run_form,
            embedding_run_form,
            embedding_assisted_form_prefs,
            run_form_mode: RunFormMode::PureLlm,
            session_view,
            overlay: None,
            taxonomy_review: None,
            operation: super::model::OperationView::default(),
            logs: VecDeque::new(),
            progress: Vec::new(),
            last_report: None,
            last_category_tree: None,
            should_quit: false,
            backend_rx,
            op_rx,
            op_tx,
            debug_tui,
            debug_input,
            guard_follow_up_enter: false,
            theme_name,
            theme: theme_name.palette(),
        })
    }

    pub(super) fn enforce_debug_input(&mut self) {
        if let Some(input) = self.debug_input.as_ref() {
            self.run_form.input = input.clone();
            self.embedding_run_form.input = input.clone();
        }
    }

    pub(super) fn active_run_form(&self) -> &RunForm {
        match self.run_form_mode {
            RunFormMode::PureLlm => &self.run_form,
            RunFormMode::EmbeddingAssisted => &self.embedding_run_form,
        }
    }

    pub(super) fn active_run_form_mut(&mut self) -> &mut RunForm {
        match self.run_form_mode {
            RunFormMode::PureLlm => &mut self.run_form,
            RunFormMode::EmbeddingAssisted => &mut self.embedding_run_form,
        }
    }

    pub(super) fn current_tui_preferences(&self) -> prefs::TuiPreferences {
        prefs::TuiPreferences {
            theme: self.theme_name,
            embedding_assisted_form: self.embedding_assisted_form_prefs.clone(),
        }
    }

    pub(super) fn can_apply_completed_preview(&self) -> bool {
        matches!(self.operation.state, OperationState::Success)
            && self.operation.apply_run_id.is_some()
            && self
                .last_report
                .as_ref()
                .is_some_and(|report| report.dry_run && !report.actions.is_empty())
    }

    pub(super) fn debug_input_notice_message(&self) -> Option<String> {
        self.debug_input
            .as_ref()
            .map(|input| format!("Debug mode locks the input folder to {input}."))
    }

    pub(super) fn cycle_theme(&mut self) {
        self.theme_name = self.theme_name.next();
        self.theme = self.theme_name.palette();

        if let Err(err) = prefs::save_tui_preferences(&self.current_tui_preferences()) {
            self.overlay = Some(Overlay::Notice {
                title: "Theme Persistence".to_string(),
                message: err.to_string(),
            });
        }
    }

    pub(super) fn drain_backend_events(&mut self) {
        while let Ok(event) = self.backend_rx.try_recv() {
            match event {
                BackendEvent::StdoutLine(line) | BackendEvent::StderrLine(line) => {
                    self.push_log(line);
                }
                BackendEvent::ProgressStart { id, total, label } => {
                    self.progress.push(ProgressEntry {
                        id,
                        label,
                        total,
                        current: 0,
                    });
                }
                BackendEvent::ProgressAdvance { id, delta } => {
                    if let Some(progress) = self.progress.iter_mut().find(|entry| entry.id == id) {
                        progress.current =
                            progress.current.saturating_add(delta).min(progress.total);
                    }
                }
                BackendEvent::ProgressFinish { id } => {
                    self.progress.retain(|entry| entry.id != id);
                }
                BackendEvent::StageStatus { stage, message } => {
                    self.record_stage_status(stage, message);
                }
                BackendEvent::Alert {
                    severity,
                    label,
                    message,
                } => {
                    self.operation
                        .alerts
                        .push_back(OperationAlert::new(severity, label, message));
                    while self.operation.alerts.len() > MAX_PINNED_ALERTS {
                        self.operation.alerts.pop_front();
                    }
                }
                BackendEvent::Report(report) => {
                    self.last_report = Some(report);
                }
                BackendEvent::CategoryTree(categories) => {
                    self.last_category_tree = Some(categories.clone());
                    if let Some(review) = self.taxonomy_review.as_mut() {
                        review.register_candidate(categories);
                    }
                }
                BackendEvent::PromptInspectReview { categories, reply } => {
                    self.last_category_tree = Some(categories.clone());
                    self.screen = Screen::TaxonomyReview;
                    if let Some(review) = self.taxonomy_review.as_mut() {
                        review.begin_iteration(categories, reply);
                    } else {
                        self.taxonomy_review = Some(TaxonomyReviewView::new(categories, reply));
                    }
                }
                BackendEvent::PromptContinueImproving { reply } => {
                    self.screen = Screen::TaxonomyReview;
                    if let Some(review) = self.taxonomy_review.as_mut() {
                        review.set_continue_prompt(reply);
                    }
                }
            }
        }
    }

    pub(super) fn drain_operation_events(&mut self) {
        while let Ok(outcome) = self.op_rx.try_recv() {
            self.finish_current_stage_timing();
            let origin = self.operation.origin;
            self.taxonomy_review = None;
            let preferred_tab = outcome.preferred_tab;
            let completion_screen = outcome.completion_screen;
            let apply_run_id = outcome.apply_run_id;
            let report_verbose = outcome.report_verbose;
            self.operation.title = outcome.title;
            self.operation.state = if outcome.success {
                OperationState::Success
            } else {
                OperationState::Failure
            };
            self.operation.summary = outcome.summary;
            self.operation.detail = outcome.detail;
            self.operation.apply_run_id = apply_run_id;
            self.operation.report_verbose = report_verbose;
            self.progress.clear();
            self.operation.stage_label = if outcome.success {
                "completed".to_string()
            } else {
                "failed".to_string()
            };
            self.operation.stage_message = self.operation.summary.clone();
            if let Some(preferred_tab) = preferred_tab {
                self.operation.active_tab = preferred_tab;
            }
            if let OperationDetail::Tree { categories, .. } = &self.operation.detail {
                self.last_category_tree = Some(categories.clone());
                reset_state_for_categories(
                    &mut self.operation.taxonomy_tree_state.borrow_mut(),
                    categories,
                );
            }
            if matches!(origin, Screen::Sessions) {
                let _ = self.session_view.refresh();
            }
            if let Some(screen) = completion_screen {
                self.screen = screen;
                self.overlay = Some(Overlay::Notice {
                    title: self.operation.title.clone(),
                    message: self.operation.summary.clone(),
                });
            } else {
                self.screen = Screen::Operation;
            }
            if matches!(
                self.overlay,
                Some(Overlay::Confirm {
                    action: super::model::ConfirmAction::AbortOperation,
                    ..
                })
            ) {
                self.overlay = None;
            }
        }
    }

    pub(super) fn apply_edit(&mut self, value: String) -> Result<()> {
        match self.screen {
            Screen::RunForm => {
                self.active_run_form_mut().apply_edit(value)?;
                self.enforce_debug_input();
            }
            Screen::Home | Screen::Sessions | Screen::Operation | Screen::TaxonomyReview => {}
        }
        Ok(())
    }

    pub(super) fn switch_operation_tab(&mut self, delta: i8) {
        let current = self.operation.active_tab.index();
        let target = if delta < 0 {
            current.saturating_sub(1)
        } else {
            (current + 1).min(OperationTab::ALL.len() - 1)
        };
        self.operation.active_tab = OperationTab::from_index(target);
    }

    pub(super) fn set_operation_tab(&mut self, tab: OperationTab) {
        self.operation.active_tab = tab;
    }

    pub(super) fn scroll_active_operation_tab(&mut self, delta: isize) {
        let active_tab = self.operation.active_tab;
        if matches!(active_tab, OperationTab::Taxonomy)
            && matches!(
                self.operation.detail,
                OperationDetail::Tree { .. } | OperationDetail::None
            )
        {
            if delta < 0 {
                for _ in 0..delta.unsigned_abs() {
                    let _ = self.operation.taxonomy_tree_state.borrow_mut().key_up();
                }
            } else {
                for _ in 0..delta as usize {
                    let _ = self.operation.taxonomy_tree_state.borrow_mut().key_down();
                }
            }
            self.operation
                .taxonomy_tree_state
                .borrow_mut()
                .scroll_selected_into_view();
            return;
        }

        let next = match active_tab {
            OperationTab::Summary => return,
            OperationTab::Logs => self.operation.log_scroll as isize + delta,
            OperationTab::Taxonomy => self.operation.taxonomy_scroll as isize + delta,
            OperationTab::Report => self.operation.report_scroll as isize + delta,
        };
        let max_scroll = match active_tab {
            OperationTab::Summary => return,
            OperationTab::Logs | OperationTab::Taxonomy => u16::MAX,
            OperationTab::Report => self.operation_report_scroll_max(),
        };
        let next = next.clamp(0, max_scroll as isize) as u16;

        match active_tab {
            OperationTab::Summary => {}
            OperationTab::Logs => self.operation.log_scroll = next,
            OperationTab::Taxonomy => self.operation.taxonomy_scroll = next,
            OperationTab::Report => self.operation.report_scroll = next,
        }
    }

    pub(super) fn jump_active_operation_tab(&mut self, to_end: bool) {
        let active_tab = self.operation.active_tab;
        if matches!(active_tab, OperationTab::Taxonomy)
            && matches!(
                self.operation.detail,
                OperationDetail::Tree { .. } | OperationDetail::None
            )
        {
            if to_end {
                let _ = self
                    .operation
                    .taxonomy_tree_state
                    .borrow_mut()
                    .select_last();
            } else {
                let _ = self
                    .operation
                    .taxonomy_tree_state
                    .borrow_mut()
                    .select_first();
            }
            self.operation
                .taxonomy_tree_state
                .borrow_mut()
                .scroll_selected_into_view();
            return;
        }
        match active_tab {
            OperationTab::Summary => {}
            OperationTab::Logs => {
                self.operation.log_scroll = if to_end { u16::MAX } else { 0 };
            }
            OperationTab::Taxonomy => {
                self.operation.taxonomy_scroll = if to_end { u16::MAX } else { 0 };
            }
            OperationTab::Report => {
                self.operation.report_scroll = if to_end {
                    self.operation_report_scroll_max()
                } else {
                    0
                };
            }
        }
    }

    pub(super) fn toggle_active_operation_taxonomy(&mut self) {
        if !matches!(self.operation.active_tab, OperationTab::Taxonomy) {
            return;
        }
        if !matches!(
            self.operation.detail,
            OperationDetail::Tree { .. } | OperationDetail::None
        ) {
            return;
        }

        if self
            .operation
            .taxonomy_tree_state
            .borrow_mut()
            .toggle_selected()
        {
            self.operation
                .taxonomy_tree_state
                .borrow_mut()
                .scroll_selected_into_view();
        }
    }

    pub(super) fn operation_log_lines(&self) -> Vec<String> {
        self.logs.iter().cloned().collect()
    }

    pub(super) fn operation_report_lines(&self) -> Vec<String> {
        self.last_report
            .as_ref()
            .map(|report| {
                let mut lines = crate::terminal::report::render_report_action_lines(
                    report,
                    crate::terminal::Verbosity::new(false, false, false),
                );
                if !lines.is_empty() {
                    lines.remove(0);
                }
                lines
            })
            .unwrap_or_default()
    }

    pub(super) fn operation_report_summary_lines(&self) -> Vec<String> {
        self.last_report
            .as_ref()
            .map(|report| {
                let mut lines = crate::terminal::report::render_report_summary_lines(
                    report,
                    crate::terminal::Verbosity::new(self.operation.report_verbose, false, false),
                );
                if !lines.is_empty() {
                    lines.remove(0);
                }
                lines
            })
            .unwrap_or_default()
    }

    pub(super) fn operation_report_scroll_max(&self) -> u16 {
        let action_count = self.operation_report_lines().len();
        if action_count == 0 {
            return 0;
        }

        let visible_rows = usize::from(self.operation.report_visible_rows.get());
        let max_scroll = if visible_rows == 0 {
            action_count.saturating_sub(1)
        } else {
            action_count.saturating_sub(visible_rows)
        };
        max_scroll.min(usize::from(u16::MAX)) as u16
    }

    pub(super) fn start_async_operation<Fut, F>(&mut self, title: &str, build: F)
    where
        Fut: std::future::Future<Output = ()> + 'static,
        F: FnOnce(mpsc::Sender<OperationOutcome>) -> Fut + Send + 'static,
    {
        self.prepare_operation(title);
        let tx = self.op_tx.clone();
        thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tui worker runtime should build");
            runtime.block_on(build(tx));
        });
    }

    pub(super) fn start_blocking_operation<F>(&mut self, title: &str, work: F)
    where
        F: FnOnce() -> Result<OperationOutcome> + Send + 'static,
    {
        self.prepare_operation(title);
        let tx = self.op_tx.clone();
        let title = title.to_string();
        thread::spawn(move || {
            let outcome = match work() {
                Ok(outcome) => outcome,
                Err(err) => {
                    OperationOutcome::failure(&title, err.to_string(), OperationDetail::None)
                }
            };
            let _ = tx.send(outcome);
        });
    }

    fn prepare_operation(&mut self, title: &str) {
        crate::terminal::current_backend().clear_cancel();
        let origin = match self.screen {
            Screen::Operation => self.operation.origin,
            screen => screen,
        };
        self.screen = Screen::Operation;
        self.overlay = None;
        self.taxonomy_review = None;
        self.operation = super::model::OperationView {
            title: title.to_string(),
            state: OperationState::Running,
            summary: "running".to_string(),
            detail: OperationDetail::None,
            active_tab: OperationTab::Summary,
            log_scroll: 0,
            taxonomy_scroll: 0,
            taxonomy_tree_state: std::cell::RefCell::new(
                super::taxonomy_tree::TaxonomyTreeState::default(),
            ),
            report_scroll: 0,
            report_visible_rows: std::cell::Cell::new(0),
            alerts: VecDeque::new(),
            stage_label: String::new(),
            stage_message: String::new(),
            stage_started_at: None,
            stage_timings: Vec::new(),
            origin,
            apply_run_id: None,
            report_verbose: false,
        };
        self.logs.clear();
        self.progress.clear();
        self.last_report = None;
        self.last_category_tree = None;
    }

    fn push_log(&mut self, line: String) {
        let previous_bottom = self.logs.len().saturating_sub(LOG_FOLLOW_WINDOW);
        self.logs.push_back(line);
        while self.logs.len() > MAX_LOG_LINES {
            self.logs.pop_front();
        }
        if matches!(self.operation.active_tab, OperationTab::Logs)
            && self.operation.log_scroll as usize >= previous_bottom.saturating_sub(1)
        {
            self.operation.log_scroll = self
                .logs
                .len()
                .saturating_sub(LOG_FOLLOW_WINDOW)
                .min(u16::MAX as usize) as u16;
        }
    }

    pub(super) fn finish_taxonomy_review(&mut self) {
        self.taxonomy_review = None;
        self.screen = Screen::Operation;
    }

    fn record_stage_status(&mut self, stage: String, message: String) {
        if self.operation.stage_label != stage {
            self.finish_current_stage_timing();
            self.operation.stage_started_at = Some(Instant::now());
            self.operation.stage_label = stage;
        } else if self.operation.stage_started_at.is_none() {
            self.operation.stage_started_at = Some(Instant::now());
        }

        self.operation.stage_message = message;
    }

    fn finish_current_stage_timing(&mut self) {
        let Some(started_at) = self.operation.stage_started_at.take() else {
            return;
        };
        if self.operation.stage_label.is_empty() {
            return;
        }

        self.operation.stage_timings.push(StageTiming {
            stage: self.operation.stage_label.clone(),
            elapsed: started_at.elapsed(),
        });
    }

    pub(super) fn home_actions(&self) -> Vec<HomeAction> {
        let mut actions = vec![
            HomeAction::CategorizePureLlm,
            HomeAction::CategorizeEmbeddingAssisted,
            HomeAction::Sessions,
        ];
        actions.push(HomeAction::Quit);
        actions
    }

    pub(super) fn selected_home_action(&self) -> HomeAction {
        let actions = self.home_actions();
        actions
            .get(self.home_index.min(actions.len().saturating_sub(1)))
            .copied()
            .unwrap_or(HomeAction::CategorizePureLlm)
    }

    pub(super) fn clamp_home_index(&mut self) {
        let max_index = self.home_actions().len().saturating_sub(1);
        self.home_index = self.home_index.min(max_index);
    }
}

fn resolve_debug_input_path(config: &AppConfig) -> Result<PathBuf> {
    let cache_root = config::shared_testset_cache_dir()?;
    let cwd = env::current_dir()?;
    resolve_debug_input_path_from(config, &cache_root, &cwd)
}

pub(super) fn resolve_debug_input_path_from(
    config: &AppConfig,
    cache_root: &Path,
    cwd: &Path,
) -> Result<PathBuf> {
    let manifest_path = resolve_reference_manifest_path_from(&config.reference_manifest_path, cwd);
    let manifest = testsets::load_manifest_from_path(&manifest_path)?;
    Ok(cache_root
        .join(manifest.set_id)
        .join(MATERIALIZED_TESTSET_FILES_DIR))
}

fn resolve_reference_manifest_path_from(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() || path.is_file() {
        return path.to_path_buf();
    }

    for ancestor in cwd.ancestors() {
        let candidate = ancestor.join(path);
        if candidate.is_file() {
            return candidate;
        }
    }

    path.to_path_buf()
}
