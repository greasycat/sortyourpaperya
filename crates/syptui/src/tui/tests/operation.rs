use super::*;
use crate::llm::LlmUsageSummary;
use std::{sync::Arc, thread};

#[test]
fn progress_events_add_advance_and_remove_entries() {
    let mut app = test_app();

    app.progress.push(ProgressEntry {
        id: 7,
        label: "taxonomy".to_string(),
        total: 3,
        current: 0,
    });
    app.progress.push(ProgressEntry {
        id: 9,
        label: "stale".to_string(),
        total: 1,
        current: 1,
    });

    let (backend_tx, backend_rx) = mpsc::channel();
    app.backend_rx = backend_rx;

    backend_tx
        .send(BackendEvent::ProgressStart {
            id: 12,
            total: 4,
            label: "keyword batches".to_string(),
        })
        .expect("progress start should send");
    backend_tx
        .send(BackendEvent::ProgressAdvance { id: 12, delta: 3 })
        .expect("progress advance should send");
    backend_tx
        .send(BackendEvent::ProgressAdvance { id: 12, delta: 3 })
        .expect("progress advance should send");
    backend_tx
        .send(BackendEvent::ProgressFinish { id: 9 })
        .expect("progress finish should send");

    app.drain_backend_events();

    assert_eq!(app.progress.len(), 2);
    let active = app
        .progress
        .iter()
        .find(|entry| entry.id == 12)
        .expect("new progress entry should exist");
    assert_eq!(active.current, 4);
    assert_eq!(active.total, 4);
    assert!(app.progress.iter().all(|entry| entry.id != 9));
}

#[test]
fn operation_screen_shows_summary_when_no_progress_is_active() {
    let app = test_app();

    let lines = render_lines(&app, 80, 24);

    assert!(lines.iter().any(|line| line.contains("waiting for work")));
}

#[test]
fn preferred_operation_tab_is_applied_when_outcome_arrives() {
    let mut app = test_app();
    app.operation.active_tab = OperationTab::Summary;
    app.op_tx
        .send(
            super::model::OperationOutcome::success(
                "Review Session",
                "loaded taxonomy".to_string(),
                OperationDetail::taxonomy(sample_taxonomy_categories()),
            )
            .with_preferred_tab(OperationTab::Taxonomy),
        )
        .expect("operation outcome should send");

    app.drain_operation_events();

    assert_eq!(app.operation.active_tab, OperationTab::Taxonomy);
}

#[test]
fn operation_screen_renders_progress_gauges_with_labels_and_counts() {
    let mut app = test_app();
    app.progress = vec![
        ProgressEntry {
            id: 1,
            label: "preprocessing".to_string(),
            total: 10,
            current: 3,
        },
        ProgressEntry {
            id: 2,
            label: "keyword batches".to_string(),
            total: 4,
            current: 4,
        },
    ];

    let lines = render_lines(&app, 100, 24);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("preprocessing 3/10 (30%)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("keyword batches 4/4 (100%)"))
    );
}

#[test]
fn progress_entry_label_includes_percentage() {
    let entry = ProgressEntry {
        id: 1,
        label: "embeddings".to_string(),
        total: 8,
        current: 3,
    };

    assert_eq!(entry.percent(), 38);
    assert_eq!(entry.label(), "embeddings 3/8 (38%)");
}
#[test]
fn operation_screen_renders_tabs_and_success_actions() {
    let mut app = test_app();
    app.operation.state = OperationState::Success;
    app.operation.summary = "run completed".to_string();

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("Views")));
    assert!(lines.iter().any(|line| line.contains("1 Summary")));
    assert!(lines.iter().any(|line| line.contains("2 Logs")));
    assert!(lines.iter().any(|line| line.contains("3 Taxonomy")));
    assert!(lines.iter().any(|line| line.contains("4 Planned Actions")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Next actions: 3 Taxonomy, 4 Planned Actions, s Sessions."))
    );
}

#[test]
fn operation_success_preview_shows_apply_tip_with_colored_key() {
    let mut app = test_app();
    app.operation.state = OperationState::Success;
    app.operation.summary = "preview completed".to_string();
    app.operation.apply_run_id = Some("run-preview".to_string());
    let mut report = RunReport::new(true);
    report.actions.push(PlanAction {
        source: "/tmp/source.pdf".into(),
        destination: "/tmp/output/source.pdf".into(),
        action: FileAction::Move,
    });
    app.last_report = Some(report);

    let lines = render_lines(&app, 100, 24);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("press a to apply this completed preview"))
    );
    assert!(row_contains_symbol_with_style(
        &app,
        100,
        24,
        "press a to apply this completed preview",
        "a",
        app.theme.accent,
        app.theme.panel_bg,
    ));
}

#[test]
fn operation_apply_key_requires_confirmation_for_completed_preview() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Success;
    app.operation.apply_run_id = Some("run-preview".to_string());
    let mut report = RunReport::new(true);
    report.actions.push(PlanAction {
        source: "/tmp/source.pdf".into(),
        destination: "/tmp/output/source.pdf".into(),
        action: FileAction::Move,
    });
    app.last_report = Some(report);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("apply key should be handled");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::ApplyPreviewRun(ref run_id),
            ..
        }) if run_id == "run-preview"
    ));
}

#[test]
fn stage_status_and_alert_events_feed_summary_panels() {
    let mut app = test_app();
    let (backend_tx, backend_rx) = mpsc::channel();
    app.backend_rx = backend_rx;

    backend_tx
        .send(BackendEvent::StageStatus {
            stage: "extract-keywords".to_string(),
            message: "running keyword extraction".to_string(),
        })
        .expect("stage status should send");
    backend_tx
        .send(BackendEvent::Alert {
            severity: AlertSeverity::Warning,
            label: "KEYWORDS".to_string(),
            message: "batch 2/4 retry 2/3".to_string(),
        })
        .expect("alert should send");

    app.drain_backend_events();
    assert_eq!(app.operation.alerts.len(), 1);
    assert_eq!(app.operation.alerts[0].label, "KEYWORDS");

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("extract-keywords")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("running keyword extraction"))
    );
}

#[test]
fn operation_summary_removes_pinned_alerts_and_failure_panel() {
    let mut app = test_app();
    app.operation.state = OperationState::Failure;
    app.operation.summary = "run completed with one or more failures".to_string();
    app.operation
        .alerts
        .push_back(super::model::OperationAlert::new(
            AlertSeverity::Error,
            "EXTRACT".to_string(),
            "paper.pdf: extraction failed".to_string(),
        ));

    let lines = render_lines(&app, 100, 24);

    assert!(!lines.iter().any(|line| line.contains("Pinned Alerts")));
    assert!(!lines.iter().any(|line| line.contains("┌Failure")));
    assert!(lines.iter().any(|line| line.contains("Run Summary")));
    assert!(lines.iter().any(|line| line.contains("Elasped Time")));
}

#[test]
fn operation_summary_lists_stage_timings_on_separate_lines() {
    let mut app = test_app();
    app.operation.summary = "run completed".to_string();
    app.operation.stage_timings = vec![
        StageTiming {
            stage: "discover-input".to_string(),
            elapsed: Duration::from_millis(500),
        },
        StageTiming {
            stage: "extract-text".to_string(),
            elapsed: Duration::from_secs(2),
        },
    ];

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("1. discover-input")));
    assert!(lines.iter().any(|line| line.contains("500.0ms")));
    assert!(lines.iter().any(|line| line.contains("2. extract-text")));
    assert!(lines.iter().any(|line| line.contains("2.000s")));
}

#[test]
fn stage_timing_progress_uses_max_elapsed_scaled_by_one_point_five() {
    let bars = stage_timing_bars(vec![
        super::render::StageTimingSnapshot {
            stage: "discover-input".to_string(),
            elapsed: Duration::from_secs(2),
            running: false,
        },
        super::render::StageTimingSnapshot {
            stage: "inspect-output".to_string(),
            elapsed: Duration::from_secs(10),
            running: false,
        },
        super::render::StageTimingSnapshot {
            stage: "extract-text".to_string(),
            elapsed: Duration::from_secs(4),
            running: false,
        },
    ]);

    assert_eq!(bars.len(), 2);
    assert_eq!(bars[0].stage, "1. discover-input");
    assert_eq!(bars[0].elapsed_label, "2.000s");
    assert_eq!(bars[1].stage, "2. extract-text");
    assert_eq!(bars[1].elapsed_label, "4.000s");
    assert!((bars[0].ratio - (2.0 / 6.0)).abs() < 0.000_001);
    assert!((bars[1].ratio - (4.0 / 6.0)).abs() < 0.000_001);
}

#[test]
fn operation_summary_panel_includes_report_summary_information() {
    let mut app = test_app();
    let mut report = RunReport::new(true);
    report.scanned = 12;
    report.processed = 9;
    report.skipped = 2;
    report.failed = 1;
    report.embedding_chunks_processed = 27;
    report.actions = vec![PlanAction {
        source: "/tmp/in/paper.pdf".into(),
        destination: "/tmp/out/topic/paper.pdf".into(),
        action: FileAction::Move,
    }];
    app.last_report = Some(report);
    app.operation.summary = "run completed".to_string();

    let lines = render_lines(&app, 120, 28);
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("SortYourPapers Summary"))
    );
    assert!(lines.iter().any(|line| line.contains("scanned 12")));
    assert!(lines.iter().any(|line| line.contains("processed 9")));
    assert!(
        app.operation_report_summary_lines()
            .iter()
            .any(|line| line.contains("embedding_chunks 27"))
    );
}

#[test]
fn operation_summary_hides_llm_usage_until_verbose() {
    let mut app = test_app();
    let mut report = RunReport::new(true);
    report.llm_usage.keywords = LlmUsageSummary {
        providers: vec!["openai".to_string()],
        models: vec!["gpt-5-mini".to_string()],
        endpoint_kinds: vec!["responses".to_string()],
        call_count: 2,
        request_chars: 100,
        response_chars: 50,
        ..LlmUsageSummary::default()
    };
    app.last_report = Some(report);

    assert!(
        !app.operation_report_summary_lines()
            .iter()
            .any(|line| line.contains("LLM Usage"))
    );

    app.operation.report_verbose = true;
    assert!(
        app.operation_report_summary_lines()
            .iter()
            .any(|line| line.contains("LLM Usage"))
    );
}

#[test]
fn operation_elapsed_time_panel_no_longer_repeats_summary_text() {
    let mut app = test_app();
    app.operation.summary = "run completed".to_string();
    app.operation.stage_timings = vec![StageTiming {
        stage: "discover-input".to_string(),
        elapsed: Duration::from_millis(500),
    }];

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("Elasped Time")));
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("summary: run completed"))
    );
    assert!(row_contains_symbol_with_style(
        &app,
        100,
        24,
        "1. discover-input",
        "█",
        app.theme.info,
        app.theme.panel_bg,
    ));
}

#[test]
fn operation_tab_hotkeys_switch_views_and_scroll_logs() {
    let mut app = test_app();
    app.logs = (0..40)
        .map(|index| format!("log line {index:02}"))
        .collect::<VecDeque<_>>();
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE)))
        .expect("tab hotkey should switch to logs");
    assert_eq!(app.operation.active_tab, OperationTab::Logs);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)))
        .expect("j should scroll logs");
    assert_eq!(app.operation.log_scroll, 1);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT)))
        .expect("G should jump to log end");
    assert_eq!(app.operation.log_scroll, u16::MAX);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::NONE)))
        .expect("g should jump to log start");
    assert_eq!(app.operation.log_scroll, 0);
}

#[test]
fn operation_logs_can_scroll_past_raw_line_count_when_wrapped() {
    let mut app = test_app();
    app.operation.active_tab = OperationTab::Logs;
    app.logs = vec![format!("{} {}", "wrapped".repeat(24), "content".repeat(24))]
        .into_iter()
        .collect();
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)))
        .expect("j should scroll wrapped logs");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)))
        .expect("j should keep scrolling wrapped logs");

    assert!(app.operation.log_scroll >= 2);
}

#[test]
fn operation_header_wraps_shortcuts_on_narrow_width() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Running;

    let lines = render_lines(&app, 70, 24);
    let (_, title_y) =
        find_text_position(&lines, "Operation").expect("operation title should render");
    let (_, hint_y) =
        find_text_position(&lines, "Tab/h/l: switch").expect("wrapped shortcut hint should render");

    assert!(hint_y > title_y);
    assert!(hint_y < 5);
}

#[test]
fn operation_taxonomy_space_toggles_tree_visibility() {
    let mut app = test_app();
    let categories = sample_taxonomy_categories();
    app.screen = Screen::Operation;
    app.operation.active_tab = OperationTab::Taxonomy;
    app.operation.detail = OperationDetail::taxonomy(categories.clone());
    reset_state_for_categories(
        &mut app.operation.taxonomy_tree_state.borrow_mut(),
        &categories,
    );
    let runtime = test_runtime();

    let expanded_lines = render_lines(&app, 100, 24);
    assert!(expanded_lines.iter().any(|line| line.contains("Vision")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)))
        .expect("space should fold the selected taxonomy node");
    let collapsed_lines = render_lines(&app, 100, 24);
    assert!(!collapsed_lines.iter().any(|line| line.contains("Vision")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)))
        .expect("space should unfold the selected taxonomy node");
    let reopened_lines = render_lines(&app, 100, 24);
    assert!(reopened_lines.iter().any(|line| line.contains("Vision")));
}

#[test]
fn operation_custom_tree_detail_uses_custom_tab_and_panel_title() {
    let mut app = test_app();
    app.operation.state = OperationState::Success;
    app.operation.active_tab = OperationTab::Taxonomy;
    app.operation.detail = OperationDetail::taxonomy(sample_taxonomy_categories());

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("3 Taxonomy")));
    assert!(lines.iter().any(|line| line.contains("Taxonomy")));
}

#[test]
fn operation_logs_tab_renders_scrolled_content() {
    let mut app = test_app();
    app.operation.active_tab = OperationTab::Logs;
    app.operation.log_scroll = 12;
    app.logs = (0..30)
        .map(|index| format!("log line {index:02}"))
        .collect::<VecDeque<_>>();

    let lines = render_lines(&app, 100, 24);

    assert!(!lines.iter().any(|line| line.contains("log line 00")));
    assert!(lines.iter().any(|line| line.contains("log line 12")));
}

#[test]
fn operation_logs_tab_renders_scrollbar_for_overflowing_content() {
    let mut app = test_app();
    app.operation.active_tab = OperationTab::Logs;
    app.logs = (0..80)
        .map(|index| format!("log line {index:02}"))
        .collect::<VecDeque<_>>();

    let lines = render_lines(&app, 100, 20);

    assert!(contains_scrollbar_glyph(&lines));
}

#[test]
fn operation_tabs_show_empty_states_for_missing_taxonomy_and_report() {
    let mut app = test_app();

    app.operation.active_tab = OperationTab::Taxonomy;
    let taxonomy_lines = render_lines(&app, 100, 24);
    assert!(
        taxonomy_lines
            .iter()
            .any(|line| line.contains("Taxonomy not available yet."))
    );

    app.operation.active_tab = OperationTab::Report;
    let report_lines = render_lines(&app, 100, 24);
    assert!(
        report_lines
            .iter()
            .any(|line| line.contains("Planned actions are not available yet."))
    );
}

#[test]
fn operation_report_tab_renders_compact_planned_action_rows() {
    let mut app = test_app();
    let mut report = RunReport::new(true);
    report.actions = vec![PlanAction {
        source: "/tmp/in/archive/paper.pdf".into(),
        destination: "/tmp/out/topic-a/paper.pdf".into(),
        action: FileAction::Move,
    }];
    app.last_report = Some(report);
    app.operation.active_tab = OperationTab::Report;

    let lines = render_lines(&app, 100, 24);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("1. paper.pdf -> topic-a"))
    );
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("/tmp/in/archive/paper.pdf"))
    );
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("/tmp/out/topic-a/paper.pdf"))
    );
    assert!(!lines.iter().any(|line| line.contains("MOVE")));
}

#[test]
fn operation_report_tab_clamps_list_scroll_to_last_page() {
    let mut app = test_app();
    let mut report = RunReport::new(true);
    report.actions = (0..80)
        .map(|index| PlanAction {
            source: format!("/tmp/in/archive/paper-{index:02}.pdf").into(),
            destination: format!("/tmp/out/topic-{index:02}/paper-{index:02}.pdf").into(),
            action: FileAction::Move,
        })
        .collect();
    app.last_report = Some(report);
    app.operation.active_tab = OperationTab::Report;
    app.operation.report_scroll = u16::MAX;

    let lines = render_lines(&app, 100, 20);

    assert!(!lines.iter().any(|line| line.contains("1. paper-00.pdf")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("80. paper-79.pdf -> topic-79"))
    );
    assert!(row_contains_symbol_with_style(
        &app,
        100,
        20,
        "80. paper-79.pdf -> topic-79",
        "█",
        app.theme.scrollbar_thumb,
        app.theme.panel_bg,
    ));
}

#[test]
fn operation_report_scroll_input_stops_at_last_page() {
    let mut app = test_app();
    let mut report = RunReport::new(true);
    report.actions = (0..80)
        .map(|index| PlanAction {
            source: format!("/tmp/in/archive/paper-{index:02}.pdf").into(),
            destination: format!("/tmp/out/topic-{index:02}/paper-{index:02}.pdf").into(),
            action: FileAction::Move,
        })
        .collect();
    app.last_report = Some(report);
    app.operation.active_tab = OperationTab::Report;
    let runtime = test_runtime();

    let _ = render_lines(&app, 100, 20);
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT)))
        .expect("G should jump to final planned action page");
    let max_scroll = app.operation.report_scroll;

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)))
        .expect("j at final planned action page should stay clamped");

    assert_eq!(app.operation.report_scroll, max_scroll);
}

#[test]
fn escape_from_operation_returns_to_origin_screen() {
    let mut app = test_app();
    app.operation.state = OperationState::Success;
    app.operation.origin = Screen::RunForm;
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should return to origin");

    assert!(matches!(app.screen, Screen::RunForm));
}

#[test]
fn operation_sessions_shortcut_requires_idle_state() {
    let mut app = test_app();
    let runtime = test_runtime();

    app.operation.state = OperationState::Running;
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("running operation should ignore sessions shortcut");
    assert!(matches!(app.screen, Screen::Operation));

    app.operation.state = OperationState::Success;
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("idle operation should open sessions");
    assert!(matches!(app.screen, Screen::Sessions));
}

#[test]
fn escape_while_running_operation_opens_abort_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Running;
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should open abort confirmation");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::AbortOperation,
            ..
        })
    ));
}

#[test]
fn confirming_abort_requests_backend_cancellation() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Running;
    let (tx, _rx) = mpsc::channel();
    let backend = Arc::new(super::super::backend::TuiBackend::new(tx));
    let _guard = crate::terminal::install_backend(backend);
    crate::terminal::current_backend().clear_cancel();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should open abort confirmation");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm abort");

    assert!(crate::terminal::current_backend().cancel_requested());
    assert!(app.overlay.is_none());
    assert!(matches!(app.operation.state, OperationState::Running));
}

#[test]
fn operation_failure_clears_stale_abort_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Running;
    app.operation.origin = Screen::Sessions;
    app.overlay = Some(Overlay::Confirm {
        title: "Abort Operation".to_string(),
        message: "Abort?".to_string(),
        action: super::model::ConfirmAction::AbortOperation,
    });

    app.op_tx
        .send(super::model::OperationOutcome::failure(
            "Resume Session",
            "library error: source is missing".to_string(),
            OperationDetail::None,
        ))
        .expect("operation outcome should send");
    app.drain_operation_events();

    assert!(app.overlay.is_none());
    assert!(matches!(app.operation.state, OperationState::Failure));

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should leave failed operation");

    assert!(matches!(app.screen, Screen::Sessions));
}

#[test]
fn operation_started_from_completed_preview_keeps_original_origin() {
    let mut app = test_app();
    app.screen = Screen::Operation;
    app.operation.state = OperationState::Success;
    app.operation.origin = Screen::Sessions;
    app.operation.stage_label = "execute-plan".to_string();
    app.operation.stage_message = "executing 89 action(s) mode=apply".to_string();
    app.progress.push(ProgressEntry {
        id: 7,
        label: "apply moves".to_string(),
        total: 89,
        current: 0,
    });

    app.start_blocking_operation("Apply Preview", || {
        Ok(super::model::OperationOutcome::failure(
            "Apply Preview",
            "library error: source is missing".to_string(),
            OperationDetail::None,
        ))
    });

    assert!(matches!(app.operation.origin, Screen::Sessions));

    for _ in 0..20 {
        app.drain_operation_events();
        if matches!(app.operation.state, OperationState::Failure) {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }

    assert!(matches!(app.operation.state, OperationState::Failure));
    assert!(app.progress.is_empty());
    assert_eq!(app.operation.stage_label, "failed");
    assert_eq!(
        app.operation.stage_message,
        "library error: source is missing"
    );

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should leave failed apply preview");

    assert!(matches!(app.screen, Screen::Sessions));
}
