use super::*;
use crate::session::RunWorkspace;

#[test]
fn sessions_screen_renders_filters_and_preview_hint() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));

    let lines = render_lines(&app, 160, 32);

    assert!(lines.iter().any(|line| line.contains("Filters")));
    assert!(lines.iter().any(|line| line.contains("1 All")));
    assert!(lines.iter().any(|line| line.contains("Selected Session")));
    assert!(lines.iter().any(|line| line.contains("Enter: preview")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("provider: gemini / gemini-3-flash-preview"))
    );
}

#[test]
fn sessions_filter_hotkeys_change_visible_runs() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let completed = sample_session_run("run-complete", Some(RunStage::Completed));
    let incomplete = sample_session_run("run-open", Some(RunStage::ExtractText));
    app.session_view
        .replace_runs_for_tests(vec![completed.clone(), incomplete.clone()]);
    app.session_view
        .set_status_for_tests(&completed.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_status_for_tests(&incomplete.run_id, sample_session_status(false, true, true));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(completed.clone()));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE)))
        .expect("completed filter should be handled");
    let completed_lines = render_lines(&app, 120, 32);
    assert!(
        completed_lines
            .iter()
            .any(|line| line.contains("run-complete"))
    );
    assert!(!completed_lines.iter().any(|line| line.contains("run-open")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE)))
        .expect("incomplete filter should be handled");
    let incomplete_lines = render_lines(&app, 120, 32);
    assert!(
        incomplete_lines
            .iter()
            .any(|line| line.contains("run-open"))
    );
    assert!(
        !incomplete_lines
            .iter()
            .any(|line| line.contains("run-complete"))
    );
}

#[test]
fn sessions_filter_tabs_support_horizontal_navigation() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let latest = sample_session_run("run-complete", Some(RunStage::Completed));
    let completed = sample_session_run("run-done", Some(RunStage::Completed));
    let incomplete = sample_session_run("run-open", Some(RunStage::ExtractText));
    app.session_view.replace_runs_for_tests(vec![
        latest.clone(),
        completed.clone(),
        incomplete.clone(),
    ]);
    app.session_view
        .set_status_for_tests(&latest.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_status_for_tests(&completed.run_id, sample_session_status(true, false, false));
    app.session_view.set_status_for_tests(
        &incomplete.run_id,
        sample_session_status(false, true, false),
    );
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE)))
        .expect("l should move to the latest filter");
    assert_eq!(
        app.session_view.visible_run_ids_for_tests(),
        vec!["run-complete"]
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE)))
        .expect("right should move to the completed filter");
    assert_eq!(
        app.session_view.visible_run_ids_for_tests(),
        vec!["run-complete", "run-done"]
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::NONE)))
        .expect("h should move back to the latest filter");
    assert_eq!(
        app.session_view.visible_run_ids_for_tests(),
        vec!["run-complete"]
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE)))
        .expect("left should move back to the all filter");
    assert_eq!(
        app.session_view.visible_run_ids_for_tests(),
        vec!["run-complete", "run-done", "run-open"]
    );
}

#[test]
fn sessions_preview_popup_opens_switches_tabs_and_scrolls() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)))
        .expect("tab should switch to report preview");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE)))
        .expect("page down should scroll report preview");

    assert!(app.session_view.preview_popup_is_open_for_tests());
    assert_eq!(app.session_view.preview_tab_label_for_tests(), "Report");
    assert!(app.session_view.preview_scroll_for_tests() > 0);

    let lines = render_lines(&app, 140, 32);
    assert!(lines.iter().any(|line| line.contains("Session Preview")));
}

#[test]
fn sessions_report_preview_scroll_stops_at_last_page() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    let mut details = sample_session_details(run.clone());
    let mut report = RunReport::new(true);
    report.actions = (0..80)
        .map(|index| PlanAction {
            source: format!("/tmp/in/archive/paper-{index:02}.pdf").into(),
            destination: format!("/tmp/out/topic-{index:02}/paper-{index:02}.pdf").into(),
            action: FileAction::Move,
        })
        .collect();
    details.report = Some(report);
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view.set_selected_details_for_tests(details);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE)))
        .expect("2 should switch to report preview");
    let _ = render_lines(&app, 140, 32);

    for _ in 0..20 {
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE)))
            .expect("page down should scroll report preview");
    }
    let max_scroll = app.session_view.preview_scroll_for_tests();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE)))
        .expect("page down at final report page should stay clamped");

    let lines = render_lines(&app, 140, 32);
    assert_eq!(app.session_view.preview_scroll_for_tests(), max_scroll);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("80. paper-79.pdf -> topic-79"))
    );
    assert!(row_contains_symbol_with_style(
        &app,
        140,
        32,
        "80. paper-79.pdf -> topic-79",
        "█",
        app.theme.scrollbar_thumb,
        app.theme.panel_bg,
    ));
}

#[test]
fn sessions_preview_popup_hides_action_key_help() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");

    let lines = render_lines(&app, 140, 32);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Available stage artifacts:"))
    );
    assert!(!lines.iter().any(|line| line.contains("Actions:")));
    assert!(!lines.iter().any(|line| line.contains("resume preview")));
    assert!(!lines.iter().any(|line| line.contains("clear incomplete")));
}

#[test]
fn sessions_selected_panel_colors_key_hints() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));

    assert!(row_contains_symbol_with_style(
        &app,
        160,
        32,
        "open preview popup",
        "E",
        app.theme.info,
        app.theme.panel_bg,
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        160,
        32,
        "re-run selection panel",
        "r",
        app.theme.accent,
        app.theme.panel_bg,
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        160,
        32,
        "delete session",
        "d",
        app.theme.accent,
        app.theme.panel_bg,
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        160,
        32,
        "clear all",
        "C",
        app.theme.accent,
        app.theme.panel_bg,
    ));
}

#[test]
fn sessions_preview_popup_remaps_number_keys_to_tabs() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let completed = sample_session_run("run-complete", Some(RunStage::Completed));
    let incomplete = sample_session_run("run-open", Some(RunStage::ExtractText));
    app.session_view
        .replace_runs_for_tests(vec![completed.clone(), incomplete.clone()]);
    app.session_view
        .set_status_for_tests(&completed.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_status_for_tests(&incomplete.run_id, sample_session_status(false, true, true));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(completed));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE)))
        .expect("popup should treat 3 as a preview tab switch");

    assert_eq!(app.session_view.preview_tab_label_for_tests(), "Taxonomy");
    assert_eq!(
        app.session_view.visible_run_ids_for_tests(),
        vec!["run-complete", "run-open"]
    );
}

#[test]
fn sessions_preview_popup_shows_saved_reference_taxonomy_for_embedding_runs() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-taxonomy", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(SessionDetails {
            run,
            config: SessionConfigSummary {
                dry_run: true,
                llm_provider: "gemini".to_string(),
                llm_model: "gemini-3-flash-preview".to_string(),
            },
            status: sample_session_status(true, false, false),
            report: Some(RunReport::new(true)),
            taxonomy: None,
            taxonomy_preview: Some(SessionTaxonomyPreview {
                categories: vec![crate::papers::taxonomy::CategoryTree {
                    name: "Root: machine learning [3 papers]".to_string(),
                    children: vec![crate::papers::taxonomy::CategoryTree {
                        name: "Cluster 1: graph learning [1 paper]".to_string(),
                        children: vec![crate::papers::taxonomy::CategoryTree {
                            name: "Paper A".to_string(),
                            children: vec![],
                        }],
                    }],
                }],
            }),
            available_stage_artifacts: vec![RunStage::BuildPlan],
        });
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE)))
        .expect("3 should switch to the tree preview");

    let lines = render_lines(&app, 140, 32);

    assert_eq!(app.session_view.preview_tab_label_for_tests(), "Taxonomy");
    assert!(lines.iter().any(|line| line.contains("Preview: Taxonomy")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Cluster 1: graph learning [1 paper]"))
    );
    assert!(lines.iter().any(|line| line.contains("level")));
    assert!(!lines.iter().any(|line| line.contains("review taxonomy")));
}

#[test]
fn sessions_preview_taxonomy_tree_supports_keyboard_navigation_and_toggle() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-taxonomy", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(SessionDetails {
            run,
            config: SessionConfigSummary {
                dry_run: true,
                llm_provider: "gemini".to_string(),
                llm_model: "gemini-3-flash-preview".to_string(),
            },
            status: sample_session_status(true, false, false),
            report: Some(RunReport::new(true)),
            taxonomy: None,
            taxonomy_preview: Some(SessionTaxonomyPreview {
                categories: vec![CategoryTree {
                    name: "Root: machine learning [3 papers]".to_string(),
                    children: vec![CategoryTree {
                        name: "Cluster 1: graph learning [1 paper]".to_string(),
                        children: vec![CategoryTree {
                            name: "Paper A".to_string(),
                            children: vec![],
                        }],
                    }],
                }],
            }),
            available_stage_artifacts: vec![RunStage::BuildPlan],
        });
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE)))
        .expect("3 should switch to taxonomy preview");
    let expanded_lines = render_lines(&app, 140, 32);
    assert!(expanded_lines.iter().any(|line| line.contains("Paper A")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)))
        .expect("space should collapse the selected taxonomy node");
    let collapsed_root_lines = render_lines(&app, 140, 32);
    assert!(
        collapsed_root_lines
            .iter()
            .any(|line| line.contains("Root: machine learning [3 papers]"))
    );
    assert!(
        !collapsed_root_lines
            .iter()
            .any(|line| line.contains("Cluster 1: graph learning [1 paper]"))
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE)))
        .expect("right should expand the selected taxonomy node");
    let reopened_lines = render_lines(&app, 140, 32);
    assert!(
        reopened_lines
            .iter()
            .any(|line| line.contains("Cluster 1: graph learning [1 paper]"))
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)))
        .expect("j should move to the next taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE)))
        .expect("left should collapse the selected taxonomy node");
    let collapsed_child_lines = render_lines(&app, 140, 32);
    assert!(
        collapsed_child_lines
            .iter()
            .any(|line| line.contains("Cluster 1: graph learning [1 paper]"))
    );
    assert!(
        !collapsed_child_lines
            .iter()
            .any(|line| line.contains("Paper A"))
    );
}

#[test]
fn sessions_screen_shows_view_reference_taxonomy_hint_for_embedding_runs() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-taxonomy", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(SessionDetails {
            run,
            config: SessionConfigSummary {
                dry_run: true,
                llm_provider: "gemini".to_string(),
                llm_model: "gemini-3-flash-preview".to_string(),
            },
            status: sample_session_status(true, false, false),
            report: Some(RunReport::new(true)),
            taxonomy: None,
            taxonomy_preview: Some(SessionTaxonomyPreview { categories: vec![] }),
            available_stage_artifacts: vec![RunStage::BuildPlan],
        });

    let lines = render_lines(&app, 140, 32);

    assert!(lines.iter().any(|line| line.contains("view taxonomy")));
    assert!(!lines.iter().any(|line| line.contains("review taxonomy")));
}

#[test]
fn sessions_view_hotkey_opens_saved_reference_taxonomy_for_embedding_runs() {
    with_temp_xdg_cache_home(|_| {
        struct CurrentDirGuard(std::path::PathBuf);

        impl Drop for CurrentDirGuard {
            fn drop(&mut self) {
                std::env::set_current_dir(&self.0).expect("restore cwd");
            }
        }

        let workspace_dir = tempfile::tempdir().expect("workspace tempdir");
        let _cwd_guard = CurrentDirGuard(std::env::current_dir().expect("current cwd"));
        std::env::set_current_dir(workspace_dir.path()).expect("switch cwd");

        let mut config = AppConfig::default();
        config.input = workspace_dir.path().join("papers");
        config.output = workspace_dir.path().join("sorted");

        let mut workspace = RunWorkspace::create(&config).expect("create workspace");
        workspace
            .save_report(&RunReport::new(true))
            .expect("save report");
        workspace
            .save_artifact(
                "session-taxonomy-preview.json",
                &SessionTaxonomyPreview {
                    categories: vec![crate::papers::taxonomy::CategoryTree {
                        name: "Root: machine learning [3 papers]".to_string(),
                        children: vec![crate::papers::taxonomy::CategoryTree {
                            name: "Cluster 1: graph learning [1 paper]".to_string(),
                            children: vec![],
                        }],
                    }],
                },
            )
            .expect("save session tree preview");
        workspace.mark_completed().expect("mark completed");

        let mut app = test_app();
        app.screen = Screen::Sessions;
        app.session_view.refresh().expect("load session list");

        let runtime = test_runtime();
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::NONE)))
            .expect("v should open the saved tree");

        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            app.drain_operation_events();
            if matches!(app.operation.state, OperationState::Success) {
                break;
            }
        }

        assert!(matches!(app.screen, Screen::Operation));
        assert_eq!(app.operation.title, "Review Session");
        assert!(matches!(app.operation.state, OperationState::Success));
        assert_eq!(app.operation.active_tab, OperationTab::Taxonomy);
        assert!(matches!(
            &app.operation.detail,
            OperationDetail::Tree { title, categories }
                if title == "Taxonomy"
                    && categories
                        .first()
                        .is_some_and(|category| category.name == "Root: machine learning [3 papers]")
        ));
    });
}

#[test]
fn sessions_preview_popup_escape_closes_before_leaving_sessions() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open the preview popup");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should close the popup first");

    assert!(matches!(app.screen, Screen::Sessions));
    assert!(!app.session_view.preview_popup_is_open_for_tests());
}

#[test]
fn sessions_run_action_hotkeys_open_dedicated_popup() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE)))
        .expect("r should open the run-action popup");

    assert!(matches!(
        app.overlay,
        Some(Overlay::SelectSessionAction { selected, .. })
            if selected == SessionRunAction::ResumePreview.index()
    ));

    let lines = render_lines(&app, 120, 32);
    assert!(lines.iter().any(|line| line.contains("Resume Or Rerun")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Resume (Preview Mode)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Resume (Apply mode)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Rerun (Preview Mode)"))
    );
    assert!(lines.iter().any(|line| line.contains("Rerun (Apply mode)")));
    assert!(lines.iter().any(|line| line.contains("Preview keeps")));
}

#[test]
fn sessions_non_r_run_hotkeys_no_longer_open_run_popup() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)))
        .expect("x should be ignored on the sessions screen");

    assert!(app.overlay.is_none());
    assert!(matches!(app.screen, Screen::Sessions));
}

#[test]
fn sessions_run_action_popup_number_keys_retarget_selection() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    app.overlay = Some(Overlay::SelectSessionAction {
        run_id: "run-complete".to_string(),
        selected: SessionRunAction::ResumePreview.index(),
    });
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE)))
        .expect("4 should switch to rerun apply");

    assert!(matches!(
        app.overlay,
        Some(Overlay::SelectSessionAction { selected, .. })
            if selected == SessionRunAction::RerunApply.index()
    ));
}

#[test]
fn sessions_run_action_popup_enter_confirms_resume_apply() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    app.overlay = Some(Overlay::SelectSessionAction {
        run_id: "run-complete".to_string(),
        selected: SessionRunAction::ResumeApply.index(),
    });
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm the selected action");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::ResumeApplyRun(ref run_id),
            ..
        }) if run_id == "run-complete"
    ));
    let lines = render_lines(&app, 120, 32);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Resume in Apply Mode"))
    );
    assert!(lines.iter().any(|line| line.contains("will move files")));
}

#[test]
fn sessions_run_action_popup_enter_starts_resume_preview_operation() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    app.overlay = Some(Overlay::SelectSessionAction {
        run_id: "run-complete".to_string(),
        selected: SessionRunAction::ResumePreview.index(),
    });
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm the selected action");

    assert!(matches!(app.screen, Screen::Operation));
    assert_eq!(app.operation.title, "Resume Session");
    assert!(matches!(app.operation.state, OperationState::Running));
    assert!(app.overlay.is_none());
}

#[test]
fn session_refresh_lists_runs_from_multiple_workspaces() {
    with_temp_xdg_cache_home(|_| {
        struct CurrentDirGuard(std::path::PathBuf);

        impl Drop for CurrentDirGuard {
            fn drop(&mut self) {
                std::env::set_current_dir(&self.0).expect("restore cwd");
            }
        }

        let workspace_a = tempfile::tempdir().expect("workspace a");
        let workspace_b = tempfile::tempdir().expect("workspace b");
        let _cwd_guard = CurrentDirGuard(std::env::current_dir().expect("current cwd"));

        let mut config = AppConfig::default();
        config.input = "/tmp/papers".into();
        config.output = "/tmp/sorted".into();

        std::env::set_current_dir(workspace_a.path()).expect("switch to workspace a");
        let first = RunWorkspace::create(&config).expect("create first run");
        std::thread::sleep(std::time::Duration::from_millis(2));
        std::env::set_current_dir(workspace_b.path()).expect("switch to workspace b");
        let second = RunWorkspace::create(&config).expect("create second run");

        std::env::set_current_dir(workspace_a.path()).expect("switch back to workspace a");

        let mut app = test_app();
        app.screen = Screen::Sessions;
        app.session_view.refresh().expect("load session list");

        assert_eq!(app.session_view.visible_run_ids_for_tests().len(), 2);
        assert_eq!(
            app.session_view.selected_run_id().as_deref(),
            Some(second.run_id())
        );
        assert!(
            app.session_view
                .visible_run_ids_for_tests()
                .contains(&first.run_id())
        );
        assert!(
            app.session_view
                .visible_run_ids_for_tests()
                .contains(&second.run_id())
        );
    });
}

#[test]
fn confirming_remove_session_stays_on_sessions_screen_and_refreshes_list() {
    with_temp_xdg_cache_home(|_| {
        let mut app = test_app();
        app.screen = Screen::Sessions;

        let mut config = AppConfig::default();
        config.input = "/tmp/papers".into();
        config.output = "/tmp/sorted".into();

        let first = RunWorkspace::create(&config).expect("create first run");
        let second = RunWorkspace::create(&config).expect("create second run");
        app.session_view.refresh().expect("load session list");

        assert_eq!(app.session_view.visible_run_ids_for_tests().len(), 2);
        assert_eq!(
            app.session_view.selected_run_id().as_deref(),
            Some(second.run_id())
        );

        let runtime = test_runtime();
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE)))
            .expect("d should open remove confirmation");
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
            .expect("enter should confirm removal");

        assert!(matches!(app.screen, Screen::Sessions));
        assert!(app.overlay.is_none());
        assert_eq!(
            app.session_view.visible_run_ids_for_tests(),
            vec![first.run_id()]
        );
    });
}

#[test]
fn confirming_clear_incomplete_returns_to_sessions_without_operation_summary() {
    with_temp_xdg_cache_home(|_| {
        let mut app = test_app();
        app.screen = Screen::Sessions;

        let mut config = AppConfig::default();
        config.input = "/tmp/papers".into();
        config.output = "/tmp/sorted".into();

        let mut completed = RunWorkspace::create(&config).expect("create completed run");
        completed.mark_completed().expect("mark completed");
        let incomplete = RunWorkspace::create(&config).expect("create incomplete run");
        app.session_view.refresh().expect("load session list");

        let runtime = test_runtime();
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE)))
            .expect("c should open clear-incomplete confirmation");
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
            .expect("enter should confirm clear incomplete");

        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            app.drain_operation_events();
            if matches!(app.screen, Screen::Sessions) && app.overlay.is_some() {
                break;
            }
        }

        assert!(matches!(app.screen, Screen::Sessions));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Notice {
                ref title,
                ref message,
            }) if title == "Clear Incomplete Sessions"
                && message == "cleared 1 incomplete session(s)"
        ));
        assert_eq!(
            app.session_view.visible_run_ids_for_tests(),
            vec![completed.run_id()]
        );
        assert!(
            !app.session_view
                .visible_run_ids_for_tests()
                .contains(&incomplete.run_id())
        );
    });
}

#[test]
fn sessions_screen_capital_c_opens_clear_all_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('C'), KeyModifiers::SHIFT)))
        .expect("capital C should open clear-all confirmation");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::ClearAll,
            ..
        })
    ));
}

#[test]
fn sessions_screen_guarded_enter_is_ignored_once_after_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    app.guard_follow_up_enter = true;
    let run = sample_session_run("run-complete", Some(RunStage::Completed));
    app.session_view.replace_runs_for_tests(vec![run.clone()]);
    app.session_view
        .set_status_for_tests(&run.run_id, sample_session_status(true, false, false));
    app.session_view
        .set_selected_details_for_tests(sample_session_details(run));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("guarded enter should be ignored once");

    assert!(!app.guard_follow_up_enter);
    assert!(!app.session_view.preview_popup_is_open_for_tests());

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("next enter should behave normally");

    assert!(app.session_view.preview_popup_is_open_for_tests());
}
