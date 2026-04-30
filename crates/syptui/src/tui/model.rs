use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    time::{Duration, Instant},
};

use ratatui::prelude::{Color, Style};

use crate::{
    config::AppConfig,
    papers::taxonomy::CategoryTree,
    session::{RunStage, RunSummary},
    terminal::AlertSeverity,
};

use super::taxonomy_tree::TaxonomyTreeState;

#[derive(Clone, Copy)]
pub(super) enum Screen {
    Home,
    RunForm,
    Sessions,
    Operation,
    TaxonomyReview,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HomeAction {
    CategorizePureLlm,
    CategorizeEmbeddingAssisted,
    Sessions,
    Quit,
}

impl HomeAction {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::CategorizePureLlm => "Categorize (pure llm-based)",
            Self::CategorizeEmbeddingAssisted => "Categorize (embedding assisted)",
            Self::Sessions => "Sessions",
            Self::Quit => "Quit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunFormMode {
    PureLlm,
    EmbeddingAssisted,
}

impl RunFormMode {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::PureLlm => "Categorize (pure llm-based)",
            Self::EmbeddingAssisted => "Categorize (embedding assisted)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OperationTab {
    Summary,
    Logs,
    Taxonomy,
    Report,
}

impl OperationTab {
    pub(super) const ALL: [Self; 4] = [Self::Summary, Self::Logs, Self::Taxonomy, Self::Report];

    pub(super) fn label(self, detail: &OperationDetail) -> &str {
        match self {
            Self::Summary => "Summary",
            Self::Logs => "Logs",
            Self::Taxonomy => detail.tab_label(),
            Self::Report => "Planned Actions",
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::Summary => 0,
            Self::Logs => 1,
            Self::Taxonomy => 2,
            Self::Report => 3,
        }
    }

    pub(super) fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }
}

#[derive(Clone, Copy, Default)]
pub(super) enum OperationState {
    #[default]
    Idle,
    Running,
    Success,
    Failure,
}

impl OperationState {
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Success => "success",
            Self::Failure => "failure",
        }
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct OperationAlert {
    pub(super) severity: AlertSeverity,
    pub(super) label: String,
    pub(super) message: String,
}

#[allow(dead_code)]
impl OperationAlert {
    pub(super) fn new(severity: AlertSeverity, label: String, message: String) -> Self {
        Self {
            severity,
            label,
            message,
        }
    }

    pub(super) fn line(&self) -> String {
        format!("{} {}", self.label, self.message)
    }

    pub(super) fn color(&self) -> Color {
        match self.severity {
            AlertSeverity::Warning => Color::Yellow,
            AlertSeverity::Error => Color::Red,
        }
    }
}

pub(super) struct OperationView {
    pub(super) title: String,
    pub(super) state: OperationState,
    pub(super) summary: String,
    pub(super) detail: OperationDetail,
    pub(super) active_tab: OperationTab,
    pub(super) log_scroll: u16,
    pub(super) taxonomy_scroll: u16,
    pub(super) taxonomy_tree_state: RefCell<TaxonomyTreeState>,
    pub(super) report_scroll: u16,
    pub(super) report_visible_rows: Cell<u16>,
    pub(super) alerts: VecDeque<OperationAlert>,
    pub(super) stage_label: String,
    pub(super) stage_message: String,
    pub(super) stage_started_at: Option<Instant>,
    pub(super) stage_timings: Vec<StageTiming>,
    pub(super) origin: Screen,
    pub(super) apply_run_id: Option<String>,
    pub(super) report_verbose: bool,
}

impl Default for OperationView {
    fn default() -> Self {
        Self {
            title: String::new(),
            state: OperationState::Idle,
            summary: String::new(),
            detail: OperationDetail::None,
            active_tab: OperationTab::Summary,
            log_scroll: 0,
            taxonomy_scroll: 0,
            taxonomy_tree_state: RefCell::new(TaxonomyTreeState::default()),
            report_scroll: 0,
            report_visible_rows: Cell::new(0),
            alerts: VecDeque::new(),
            stage_label: String::new(),
            stage_message: String::new(),
            stage_started_at: None,
            stage_timings: Vec::new(),
            origin: Screen::Home,
            apply_run_id: None,
            report_verbose: false,
        }
    }
}

pub(super) struct StageTiming {
    pub(super) stage: String,
    pub(super) elapsed: Duration,
}

#[derive(Default)]
pub(super) enum OperationDetail {
    #[default]
    None,
    Tree {
        title: String,
        categories: Vec<CategoryTree>,
    },
}

impl OperationDetail {
    pub(super) fn taxonomy(categories: Vec<CategoryTree>) -> Self {
        Self::Tree {
            title: "Taxonomy".to_string(),
            categories,
        }
    }

    pub(super) fn tab_label(&self) -> &str {
        match self {
            Self::None => "Taxonomy",
            Self::Tree { title, .. } => title.as_str(),
        }
    }
}

pub(super) struct OperationOutcome {
    pub(super) title: String,
    pub(super) success: bool,
    pub(super) summary: String,
    pub(super) detail: OperationDetail,
    pub(super) preferred_tab: Option<OperationTab>,
    pub(super) completion_screen: Option<Screen>,
    pub(super) apply_run_id: Option<String>,
    pub(super) report_verbose: bool,
}

impl OperationOutcome {
    pub(super) fn success(title: &str, summary: String, detail: OperationDetail) -> Self {
        Self {
            title: title.to_string(),
            success: true,
            summary,
            detail,
            preferred_tab: None,
            completion_screen: None,
            apply_run_id: None,
            report_verbose: false,
        }
    }

    pub(super) fn failure(title: &str, summary: String, detail: OperationDetail) -> Self {
        Self {
            title: title.to_string(),
            success: false,
            summary,
            detail,
            preferred_tab: None,
            completion_screen: None,
            apply_run_id: None,
            report_verbose: false,
        }
    }

    pub(super) fn with_preferred_tab(mut self, preferred_tab: OperationTab) -> Self {
        self.preferred_tab = Some(preferred_tab);
        self
    }

    pub(super) fn with_completion_screen(mut self, screen: Screen) -> Self {
        self.completion_screen = Some(screen);
        self
    }

    pub(super) fn with_apply_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.apply_run_id = Some(run_id.into());
        self
    }

    pub(super) fn with_report_verbose(mut self, report_verbose: bool) -> Self {
        self.report_verbose = report_verbose;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SessionRunAction {
    ResumePreview,
    ResumeApply,
    RerunPreview,
    RerunApply,
}

impl SessionRunAction {
    pub(super) const ALL: [Self; 4] = [
        Self::ResumePreview,
        Self::ResumeApply,
        Self::RerunPreview,
        Self::RerunApply,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::ResumePreview => "Resume (Preview Mode)",
            Self::ResumeApply => "Resume (Apply mode)",
            Self::RerunPreview => "Rerun (Preview Mode)",
            Self::RerunApply => "Rerun (Apply mode)",
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::ResumePreview => 0,
            Self::ResumeApply => 1,
            Self::RerunPreview => 2,
            Self::RerunApply => 3,
        }
    }

    pub(super) fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }

    pub(super) fn from_key(key: char) -> Option<Self> {
        match key {
            '1' => Some(Self::ResumePreview),
            '2' => Some(Self::ResumeApply),
            '3' => Some(Self::RerunPreview),
            '4' => Some(Self::RerunApply),
            _ => None,
        }
    }

    pub(super) fn apply_override(self) -> bool {
        matches!(self, Self::ResumeApply | Self::RerunApply)
    }

    pub(super) fn is_rerun(self) -> bool {
        matches!(self, Self::RerunPreview | Self::RerunApply)
    }

    pub(super) fn detail_lines(self, run_id: &str) -> Vec<String> {
        let mut lines = vec![
            format!("run: {run_id}"),
            String::new(),
            match self {
                Self::ResumePreview | Self::ResumeApply => {
                    "Resume continues from the saved stage already recorded for this session."
                        .to_string()
                }
                Self::RerunPreview | Self::RerunApply => {
                    "Rerun rewinds the saved workspace to an earlier stage before running again."
                        .to_string()
                }
            },
            match self {
                Self::ResumePreview | Self::RerunPreview => {
                    "Preview keeps `dry_run` enabled, so planned file actions are simulated and nothing is moved on disk.".to_string()
                }
                Self::ResumeApply | Self::RerunApply => {
                    "Apply disables `dry_run`, so the execute-plan stage can create folders and move files for real.".to_string()
                }
            },
        ];

        if self.is_rerun() {
            lines.push(
                "After confirming this choice, pick the stage you want to restart from."
                    .to_string(),
            );
        }

        lines.extend([
            String::new(),
            "`1-4` choose an action".to_string(),
            "`Enter` confirm".to_string(),
            "`Esc` cancel".to_string(),
        ]);

        lines
    }
}

#[derive(Clone)]
pub(super) enum ConfirmAction {
    Quit,
    AbortOperation,
    SaveRunConfig(AppConfig),
    SaveEmbeddingAssistedConfig,
    RemoveRun(RunSummary),
    ClearIncomplete,
    ClearAll,
    AcceptTaxonomyBaseline,
    AcceptTaxonomyCandidate,
    ApplyPreviewRun(String),
    ResumeApplyRun(String),
}

pub(super) enum Overlay {
    EditField {
        label: String,
        buffer: String,
    },
    SelectPath {
        label: String,
        buffer: String,
        directories: Vec<String>,
        selected: usize,
    },
    Confirm {
        title: String,
        message: String,
        action: ConfirmAction,
    },
    Notice {
        title: String,
        message: String,
    },
    SelectSessionAction {
        run_id: String,
        selected: usize,
    },
    SelectRerunStage {
        run_id: String,
        apply: bool,
        config: AppConfig,
        stages: Vec<RunStage>,
        selected: usize,
    },
}

pub(super) struct ProgressEntry {
    pub(super) id: u64,
    pub(super) label: String,
    pub(super) total: usize,
    pub(super) current: usize,
}

impl ProgressEntry {
    pub(super) fn ratio(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.current as f64 / self.total as f64
        }
    }

    pub(super) fn percent(&self) -> usize {
        if self.total == 0 {
            0
        } else {
            (self.ratio() * 100.0).round().clamp(0.0, 100.0) as usize
        }
    }

    pub(super) fn label(&self) -> String {
        format!(
            "{} {}/{} ({}%)",
            self.label,
            self.current,
            self.total,
            self.percent()
        )
    }

    pub(super) fn gauge_style(&self) -> Style {
        Style::default().fg(if self.current >= self.total && self.total > 0 {
            Color::Green
        } else {
            Color::Cyan
        })
    }
}
