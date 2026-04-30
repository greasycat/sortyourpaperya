use super::*;

#[test]
fn run_form_analysis_blocks_missing_input_directory() {
    let temp = tempdir().expect("tempdir should build");
    let mut form = RunForm::default();
    form.input = temp.path().join("missing-input").display().to_string();
    form.output = temp.path().join("sorted").display().to_string();

    let analysis = form.analysis();

    assert!(analysis.has_errors());
    let issue = analysis
        .field_issue(0)
        .expect("missing input should create a field issue");
    assert_eq!(issue.severity, ValidationSeverity::Error);
}

#[test]
fn run_form_analysis_allows_missing_output_directory_as_info() {
    let temp = tempdir().expect("tempdir should build");
    let mut form = RunForm::default();
    form.input = temp.path().display().to_string();
    form.output = temp.path().join("sorted").display().to_string();

    let analysis = form.analysis();

    assert!(!analysis.has_errors());
    let issue = analysis
        .field_issue(1)
        .expect("missing output should surface as a note");
    assert_eq!(issue.severity, ValidationSeverity::Info);
    assert!(analysis.config.is_some());
}

#[test]
fn run_form_analysis_warns_when_api_key_env_is_missing() {
    let temp = tempdir().expect("tempdir should build");
    let mut form = RunForm::default();
    form.input = temp.path().display().to_string();
    form.output = temp.path().join("sorted").display().to_string();

    form.selected = 16;
    form.toggle_selected();
    form.toggle_selected();
    form.selected = 17;
    form.apply_edit("SYP_MISSING_API_KEY_FOR_TEST".to_string())
        .expect("api key env name should apply");

    let analysis = form.analysis();

    let issue = analysis
        .field_issue(17)
        .expect("missing env should create a field issue");
    assert_eq!(issue.severity, ValidationSeverity::Warning);
    assert!(issue.message.contains("Environment variable"));
}

#[test]
fn run_form_analysis_accepts_present_api_key_env() {
    let temp = tempdir().expect("tempdir should build");
    let mut form = RunForm::default();
    form.input = temp.path().display().to_string();
    form.output = temp.path().join("sorted").display().to_string();

    form.selected = 16;
    form.toggle_selected();
    form.toggle_selected();
    form.selected = 17;
    form.apply_edit("PATH".to_string())
        .expect("api key env name should apply");

    let analysis = form.analysis();

    assert!(
        analysis
            .field_issue(17)
            .is_none_or(|issue| !issue.message.contains("Environment variable"))
    );
}

#[test]
fn run_form_launch_with_errors_opens_notice_instead_of_starting() {
    let temp = tempdir().expect("tempdir should build");
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.input = temp.path().join("missing-input").display().to_string();
    app.run_form.output = temp.path().join("sorted").display().to_string();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE)))
        .expect("run hotkey should be handled");

    assert!(matches!(app.screen, Screen::RunForm));
    assert!(matches!(app.overlay, Some(Overlay::Notice { .. })));
}

#[test]
fn run_button_enter_with_errors_opens_notice_instead_of_starting() {
    let temp = tempdir().expect("tempdir should build");
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.input = temp.path().join("missing-input").display().to_string();
    app.run_form.output = temp.path().join("sorted").display().to_string();
    app.run_form.selected = RunForm::RUN_BUTTON_INDEX;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("run button should be handled");

    assert!(matches!(app.screen, Screen::RunForm));
    assert!(matches!(app.overlay, Some(Overlay::Notice { .. })));
}

#[test]
fn run_form_save_hotkey_opens_config_confirmation() {
    let temp = tempdir().expect("tempdir should build");
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.input = temp.path().display().to_string();
    app.run_form.output = temp.path().join("sorted").display().to_string();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("save hotkey should be handled");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::SaveRunConfig(_),
            ..
        })
    ));
}

#[test]
fn debug_save_uses_locked_input_even_after_form_input_changes() {
    let temp = tempdir().expect("tempdir should build");
    let locked_input = temp.path().join("debug-cache").join("files");
    std::fs::create_dir_all(&locked_input).expect("locked input should exist");

    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.debug_input = Some(locked_input.display().to_string());
    app.run_form.input = temp.path().join("ignored-input").display().to_string();
    app.run_form.output = temp.path().join("sorted").display().to_string();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("save hotkey should be handled");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::SaveRunConfig(ref config),
            ..
        }) if config.input == locked_input
    ));
}

#[test]
fn embedding_assisted_save_hotkey_opens_config_confirmation() {
    let temp = tempdir().expect("tempdir should build");
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form_mode = super::model::RunFormMode::EmbeddingAssisted;
    app.embedding_run_form.input = temp.path().display().to_string();
    app.embedding_run_form.output = temp.path().join("sorted").display().to_string();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("save hotkey should be handled");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::SaveRunConfig(ref config),
            ..
        }) if config.taxonomy_assistance == crate::papers::taxonomy::TaxonomyAssistance::EmbeddingGuided
            && config.placement_assistance == PlacementAssistance::EmbeddingPrimary
            && config.embedding_assisted_clustering
    ));
}

#[test]
fn embedding_assisted_run_with_missing_input_opens_notice() {
    let temp = tempdir().expect("tempdir should build");

    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form_mode = super::model::RunFormMode::EmbeddingAssisted;
    app.embedding_run_form.input = temp.path().join("missing-input").display().to_string();
    app.embedding_run_form.output = temp.path().join("sorted").display().to_string();

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE)))
        .expect("run hotkey should be handled");

    assert!(matches!(app.screen, Screen::RunForm));
    assert!(matches!(app.overlay, Some(Overlay::Notice { .. })));
}

#[test]
fn embedding_assisted_config_uses_apply_toggle_for_dry_run() {
    let temp = tempdir().expect("tempdir should build");

    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form_mode = super::model::RunFormMode::EmbeddingAssisted;
    app.embedding_run_form.input = temp.path().display().to_string();
    app.embedding_run_form.output = temp.path().join("sorted").display().to_string();
    app.embedding_run_form.apply = false;

    let preview_config = app
        .embedding_run_form
        .analysis()
        .config
        .expect("preview config should build");
    assert!(preview_config.dry_run);
    assert_eq!(
        preview_config.taxonomy_assistance,
        crate::papers::taxonomy::TaxonomyAssistance::EmbeddingGuided
    );
    assert_eq!(
        preview_config.placement_assistance,
        PlacementAssistance::EmbeddingPrimary
    );
    assert!(preview_config.embedding_assisted_clustering);

    app.embedding_run_form.apply = true;
    let apply_config = app
        .embedding_run_form
        .analysis()
        .config
        .expect("apply config should build");
    assert!(!apply_config.dry_run);
}
