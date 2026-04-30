use std::{
    collections::VecDeque,
    env,
    sync::{Mutex, OnceLock, mpsc},
    time::Duration,
};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{Terminal, backend::TestBackend, layout::Position, style::Color};
use tempfile::tempdir;

use crate::{
    config::{ApiKeySource, AppConfig},
    papers::placement::{PlacementAssistance, PlacementMode},
    papers::taxonomy::{CategoryTree, TaxonomyMode},
    report::{FileAction, PlanAction, RunReport},
    session::{
        RunStage, RunSummary, SessionConfigSummary, SessionDetails, SessionStatusSummary,
        SessionTaxonomyPreview,
    },
    terminal::{AlertSeverity, InspectReviewPrompt, InspectReviewRequest},
};

pub(super) use super::{app, model, render};

use super::{
    app::App,
    backend::BackendEvent,
    forms::{RunForm, UiVerbosity, ValidationSeverity},
    model::{
        OperationDetail, OperationState, OperationTab, OperationView, Overlay, ProgressEntry,
        RunFormMode, Screen, SessionRunAction, StageTiming,
    },
    render::stage_timing_bars,
    session_view::SessionView,
    taxonomy_review::{
        PendingReviewReply, ReviewIteration, ReviewPane, ReviewPhase, TaxonomyReviewView,
    },
    taxonomy_tree::reset_state_for_categories,
    theme::UiThemeName,
};

fn test_app() -> App {
    let (_backend_tx, backend_rx) = mpsc::channel();
    let (op_tx, op_rx) = mpsc::channel();
    App {
        screen: Screen::Operation,
        home_index: 0,
        run_form: RunForm::default(),
        embedding_run_form: RunForm {
            panel_mode: RunFormMode::EmbeddingAssisted,
            ..RunForm::default()
        },
        embedding_assisted_form_prefs: crate::prefs::EmbeddingTaxonomyFormPrefs::default(),
        run_form_mode: RunFormMode::PureLlm,
        session_view: SessionView::default(),
        overlay: None,
        taxonomy_review: None,
        operation: OperationView {
            title: "Operation".to_string(),
            state: OperationState::Idle,
            summary: "waiting for work".to_string(),
            detail: OperationDetail::None,
            apply_run_id: None,
            report_verbose: false,
            ..OperationView::default()
        },
        logs: VecDeque::new(),
        progress: Vec::new(),
        last_report: None,
        last_category_tree: None,
        should_quit: false,
        backend_rx,
        op_rx,
        op_tx,
        debug_tui: false,
        debug_input: None,
        guard_follow_up_enter: false,
        theme_name: UiThemeName::Dark,
        theme: UiThemeName::Dark.palette(),
    }
}

fn render_lines(app: &App, width: u16, height: u16) -> Vec<String> {
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend).expect("test terminal should build");
    terminal
        .draw(|frame| app.draw(frame))
        .expect("test frame should render");
    let buffer = terminal.backend().buffer();
    let area = buffer.area();

    (0..area.height)
        .map(|y| {
            (0..area.width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        })
        .collect()
}

fn render_app(app: &App, width: u16, height: u16) -> Terminal<TestBackend> {
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend).expect("test terminal should build");
    terminal
        .draw(|frame| app.draw(frame))
        .expect("test frame should render");
    terminal
}

fn any_cell_has_bg(app: &App, width: u16, height: u16, bg: Color) -> bool {
    let terminal = render_app(app, width, height);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();

    (0..area.height).any(|y| (0..area.width).any(|x| buffer[(x, y)].bg == bg))
}

fn with_temp_xdg_config_home<T>(action: impl FnOnce(&std::path::Path) -> T) -> T {
    with_temp_xdg_home("XDG_CONFIG_HOME", action)
}

fn with_temp_xdg_cache_home<T>(action: impl FnOnce(&std::path::Path) -> T) -> T {
    with_temp_xdg_home("XDG_CACHE_HOME", action)
}

fn with_temp_xdg_home<T>(var_name: &str, action: impl FnOnce(&std::path::Path) -> T) -> T {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("xdg lock should not be poisoned");

    let temp = tempdir().expect("tempdir");
    let previous = env::var_os(var_name);
    // SAFETY: tests serialize XDG env access with a process-wide mutex.
    unsafe { env::set_var(var_name, temp.path()) };
    let result = action(temp.path());

    match previous {
        // SAFETY: tests serialize XDG env access with a process-wide mutex.
        Some(value) => unsafe { env::set_var(var_name, value) },
        // SAFETY: tests serialize XDG env access with a process-wide mutex.
        None => unsafe { env::remove_var(var_name) },
    }

    result
}

fn overlay_title_row_bounds(lines: &[String], title: &str) -> (usize, usize, usize) {
    lines
        .iter()
        .enumerate()
        .find_map(|(y, line)| {
            let chars = line.chars().collect::<Vec<_>>();
            line.match_indices(title).find_map(|(title_byte_index, _)| {
                let title_index = line[..title_byte_index].chars().count();
                let start = chars[..=title_index].iter().rposition(|ch| *ch == '┌')?;
                let end = chars[title_index..]
                    .iter()
                    .position(|ch| *ch == '┐')
                    .map(|offset| title_index + offset)?;
                Some((y, start, end))
            })
        })
        .expect("overlay title should be rendered on a bordered title row")
}

fn overlay_width(lines: &[String], title: &str) -> usize {
    let (_, start, end) = overlay_title_row_bounds(lines, title);
    end - start + 1
}

fn header_colored_cell_count(app: &App, width: u16, height: u16) -> usize {
    let terminal = render_app(app, width, height);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();
    let header_end = (0..area.height)
        .find(|y| (0..area.width).any(|x| buffer[(x, *y)].symbol() == "└"))
        .map(|y| y + 1)
        .unwrap_or(area.height.min(6));

    (0..header_end)
        .flat_map(|y| (0..area.width).map(move |x| buffer[(x, y)].bg))
        .filter(|bg| *bg != Color::Reset)
        .count()
}

fn contains_scrollbar_glyph(lines: &[String]) -> bool {
    lines
        .iter()
        .any(|line| line.contains('║') || line.contains('█'))
}

fn find_text_position(lines: &[String], text: &str) -> Option<(usize, usize)> {
    lines.iter().enumerate().find_map(|(y, line)| {
        line.find(text)
            .map(|byte_x| (line[..byte_x].chars().count(), y))
    })
}

fn contains_symbol_with_fg(app: &App, width: u16, height: u16, symbol: &str, fg: Color) -> bool {
    let terminal = render_app(app, width, height);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();

    (0..area.height).any(|y| {
        (0..area.width).any(|x| {
            let cell = &buffer[(x, y)];
            cell.symbol() == symbol && cell.fg == fg
        })
    })
}

fn row_contains_symbol_with_style(
    app: &App,
    width: u16,
    height: u16,
    row_text: &str,
    symbol: &str,
    fg: Color,
    bg: Color,
) -> bool {
    let lines = render_lines(app, width, height);
    let Some((_, y)) = find_text_position(&lines, row_text) else {
        return false;
    };

    let terminal = render_app(app, width, height);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();
    if y >= usize::from(area.height) {
        return false;
    }

    (0..area.width).any(|x| {
        let cell = &buffer[(x, y as u16)];
        cell.symbol() == symbol && cell.fg == fg && cell.bg == bg
    })
}

fn text_starts_with_fg(app: &App, width: u16, height: u16, text: &str, fg: Color) -> bool {
    let lines = render_lines(app, width, height);
    let Some((x, y)) = find_text_position(&lines, text) else {
        return false;
    };

    let terminal = render_app(app, width, height);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();
    if x >= usize::from(area.width) || y >= usize::from(area.height) {
        return false;
    }

    let cell = &buffer[(x as u16, y as u16)];
    cell.symbol()
        == text
            .chars()
            .next()
            .map(|ch| ch.to_string())
            .as_deref()
            .unwrap_or("")
        && cell.fg == fg
}

fn test_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime should build")
}

fn sample_session_status(
    is_completed: bool,
    is_incomplete: bool,
    is_failed_looking: bool,
) -> SessionStatusSummary {
    SessionStatusSummary {
        is_completed,
        is_partially_completed: false,
        is_incomplete,
        is_failed_looking,
    }
}

fn sample_session_run(run_id: &str, stage: Option<RunStage>) -> RunSummary {
    RunSummary {
        run_id: run_id.to_string(),
        created_unix_ms: 120_000,
        cwd: "/tmp/project".into(),
        last_completed_stage: stage,
        is_latest: run_id == "run-complete",
    }
}

fn sample_session_details(run: RunSummary) -> SessionDetails {
    let mut report = RunReport::new(true);
    report.actions = (0..20)
        .map(|index| PlanAction {
            source: format!("/tmp/in/paper-{index:02}.pdf").into(),
            destination: format!("/tmp/out/topic-{index:02}.pdf").into(),
            action: FileAction::Move,
        })
        .collect();

    SessionDetails {
        run,
        config: SessionConfigSummary {
            dry_run: true,
            llm_provider: "gemini".to_string(),
            llm_model: "gemini-3-flash-preview".to_string(),
        },
        status: sample_session_status(true, false, false),
        report: Some(report),
        taxonomy: Some(vec![crate::papers::taxonomy::CategoryTree {
            name: "AI".to_string(),
            children: vec![crate::papers::taxonomy::CategoryTree {
                name: "Vision".to_string(),
                children: vec![],
            }],
        }]),
        taxonomy_preview: Some(SessionTaxonomyPreview {
            categories: vec![crate::papers::taxonomy::CategoryTree {
                name: "AI".to_string(),
                children: vec![crate::papers::taxonomy::CategoryTree {
                    name: "Vision".to_string(),
                    children: vec![],
                }],
            }],
        }),
        available_stage_artifacts: vec![
            RunStage::ExtractText,
            RunStage::SynthesizeCategories,
            RunStage::BuildPlan,
        ],
    }
}

fn sample_taxonomy_categories() -> Vec<CategoryTree> {
    vec![CategoryTree {
        name: "AI".to_string(),
        children: vec![CategoryTree {
            name: "Vision".to_string(),
            children: vec![],
        }],
    }]
}

fn sample_rearrangeable_taxonomy_categories() -> Vec<CategoryTree> {
    vec![
        CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Vision".to_string(),
                children: vec![],
            }],
        },
        CategoryTree {
            name: "Systems".to_string(),
            children: vec![],
        },
    ]
}

mod app_shell;
mod form_interaction;
mod operation;
mod run_form_actions;
mod run_form_layout;
mod sessions;
mod taxonomy_review_flow;
mod taxonomy_review_layout;
