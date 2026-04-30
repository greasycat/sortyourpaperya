use super::*;

#[test]
fn run_form_non_editable_fields_match_toggle_and_enum_fields() {
    let form = RunForm::default();

    assert!(!form.editable(2));
    assert!(!form.editable(7));
    assert!(!form.editable(10));
    assert!(!form.editable(11));
    assert!(!form.editable(12));
    assert!(!form.editable(13));
    assert!(!form.editable(16));
    assert!(!form.editable(20));
    assert!(!form.editable(21));
    assert!(!form.editable(22));
    assert!(form.editable(14));
    assert!(form.editable(18));
}

#[test]
fn run_form_can_be_hydrated_from_saved_config() {
    let config = AppConfig {
        input: "/tmp/papers".into(),
        output: "/tmp/sorted".into(),
        recursive: true,
        max_file_size_mb: 32,
        page_cutoff: 4,
        pdf_extract_workers: 6,
        category_depth: 3,
        taxonomy_mode: TaxonomyMode::Global,
        taxonomy_assistance: crate::papers::taxonomy::TaxonomyAssistance::LlmOnly,
        embedding_assisted_clustering: false,
        taxonomy_batch_size: 9,
        reference_manifest_path: "assets/testsets/scijudgebench-diverse.toml".into(),
        reference_top_k: 5,
        use_current_folder_tree: true,
        placement_batch_size: 12,
        placement_assistance: PlacementAssistance::LlmOnly,
        placement_mode: PlacementMode::AllowNew,
        placement_reference_top_k: 5,
        placement_candidate_top_k: 3,
        placement_min_similarity: 0.20,
        placement_min_margin: 0.05,
        placement_min_reference_support: 2,
        rebuild: true,
        dry_run: false,
        llm_provider: crate::llm::LlmProvider::Openai,
        llm_model: "gpt-test".to_string(),
        llm_base_url: Some("http://localhost:1234/v1".to_string()),
        api_key: Some(ApiKeySource::Env("OPENAI_API_KEY".to_string())),
        embedding_provider: crate::llm::LlmProvider::Openai,
        embedding_model: "text-embedding-3-small".to_string(),
        embedding_base_url: Some("http://localhost:1234/embeddings".to_string()),
        embedding_api_key: Some(ApiKeySource::Env("OPENAI_API_KEY".to_string())),
        keyword_batch_size: 21,
        batch_start_delay_ms: 250,
        subcategories_suggestion_number: 7,
        verbose: true,
        debug: false,
        quiet: true,
    };

    let form = RunForm::from_config(&config);

    assert_eq!(form.input, "/tmp/papers");
    assert_eq!(form.output, "/tmp/sorted");
    assert!(form.recursive);
    assert_eq!(form.value(14), "gpt-test");
    assert_eq!(form.value(15), "http://localhost:1234/v1");
    assert_eq!(form.value(16), "env");
    assert_eq!(form.value(17), "OPENAI_API_KEY");
    assert_eq!(form.value(20), "verbose");
    assert_eq!(form.value(21), "yes");
    assert_eq!(form.value(22), "yes");
    assert!(form.apply);
    assert!(form.rebuild);
}

#[test]
fn pure_llm_panel_forces_llm_only_assistance() {
    let form = RunForm::default();
    let config = form.build_config().expect("default form should build");

    assert_eq!(
        config.taxonomy_assistance,
        crate::papers::taxonomy::TaxonomyAssistance::LlmOnly
    );
    assert_eq!(config.placement_assistance, PlacementAssistance::LlmOnly);
    assert!(!config.embedding_assisted_clustering);
}

#[test]
fn embedding_panel_forces_embedding_assistance() {
    let form = RunForm {
        panel_mode: super::model::RunFormMode::EmbeddingAssisted,
        ..RunForm::default()
    };
    let config = form.build_config().expect("default form should build");

    assert_eq!(
        config.taxonomy_assistance,
        crate::papers::taxonomy::TaxonomyAssistance::EmbeddingGuided
    );
    assert_eq!(
        config.placement_assistance,
        PlacementAssistance::EmbeddingPrimary
    );
    assert!(config.embedding_assisted_clustering);
}

#[test]
fn resolve_debug_input_path_uses_manifest_set_id_and_cache_root() {
    let dir = tempdir().expect("tempdir should build");
    let nested = dir.path().join("crates").join("syptui");
    std::fs::create_dir_all(&nested).expect("nested cwd should exist");

    let manifest_path = dir.path().join("assets").join("testsets").join("demo.json");
    std::fs::create_dir_all(manifest_path.parent().expect("manifest parent"))
        .expect("manifest parent should exist");
    std::fs::write(
        &manifest_path,
        r#"{
  "id": "demo",
  "description": "Demo set",
  "source_dataset": "demo",
  "selection_policy": {
    "top_n_per_category": 1,
    "bottom_n_per_category": 1,
    "random_n_per_category": 1,
    "random_seed": 1,
    "per_subcategory_cap": 1
  },
  "generated_at_ms": 1,
  "papers": []
}"#,
    )
    .expect("manifest should write");

    let cache_root = dir
        .path()
        .join(".cache")
        .join("sortyourpapers")
        .join("testsets");
    let mut config = AppConfig::default();
    config.reference_manifest_path = "assets/testsets/demo.json".into();

    let resolved = super::app::resolve_debug_input_path_from(&config, &cache_root, &nested)
        .expect("debug input should resolve");

    assert_eq!(resolved, cache_root.join("demo").join("files"));
}

#[test]
fn run_form_toggle_and_cycle_target_the_expected_fields() {
    let mut form = RunForm::default();

    form.selected = 7;
    form.toggle_selected();
    assert_eq!(form.taxonomy_mode, TaxonomyMode::Global);

    form.selected = 10;
    form.toggle_selected();
    assert_eq!(form.placement_mode, PlacementMode::AllowNew);

    form.selected = 16;
    form.toggle_selected();
    assert_eq!(form.value(16), "command");

    form.selected = 20;
    form.toggle_selected();
    assert!(matches!(form.verbosity, UiVerbosity::Verbose));

    form.selected = 11;
    form.toggle_selected();
    assert!(form.rebuild);

    form.selected = 21;
    form.toggle_selected();
    assert!(form.quiet);

    form.selected = 22;
    form.toggle_selected();
    assert!(form.use_current_folder_tree);
}

#[test]
fn run_form_navigation_skips_hidden_output_fields() {
    let mut form = RunForm::default();

    form.selected = 17;
    form.select_next();
    assert_eq!(form.selected, 11);

    form.select_next();
    assert_eq!(form.selected, 12);

    form.select_previous();
    assert_eq!(form.selected, 11);
}

#[test]
fn run_form_column_navigation_moves_across_matching_rows() {
    let mut form = RunForm::default();

    form.selected = 4;
    form.move_column_right();
    assert_eq!(form.selected, 18);

    form.move_column_right();
    assert_eq!(form.selected, 17);

    form.move_column_left();
    assert_eq!(form.selected, 18);

    form.move_column_left();
    assert_eq!(form.selected, 4);
}

#[test]
fn run_form_column_navigation_clamps_to_shorter_columns() {
    let mut form = RunForm::default();

    form.selected = 21;
    form.move_column_left();
    assert_eq!(form.selected, 10);

    form.move_column_right();
    assert_eq!(form.selected, 20);
}

#[test]
fn run_form_renders_workspace_with_preview_and_selected_field_panels() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 140, 48);

    assert!(lines.iter().any(|line| line.contains("Paths & Scope")));
    assert!(lines.iter().any(|line| line.contains("Extraction")));
    assert!(lines.iter().any(|line| line.contains("Taxonomy")));
    assert!(lines.iter().any(|line| line.contains("Placement")));
    assert!(lines.iter().any(|line| line.contains("LLM & API")));
    assert!(lines.iter().any(|line| line.contains("Run")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (pure llm-based)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (pure llm-based) Preview"))
    );
    assert!(lines.iter().any(|line| line.contains("STATUS")));
    assert!(lines.iter().any(|line| line.contains("Pipeline")));
    assert!(lines.iter().any(|line| line.contains("Launch")));
    assert!(lines.iter().any(|line| line.contains("Selected Field")));
    assert!(lines.iter().any(|line| line.contains("Input Folder")));
    assert!(lines.iter().any(|line| line.contains("API Key Source")));
}

#[test]
fn run_form_selected_run_button_shows_launch_copy() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = RunForm::RUN_BUTTON_INDEX;

    let lines = render_lines(&app, 140, 48);

    assert!(lines.iter().any(|line| line.contains("Run Button")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Press Enter, Space, or r to launch."))
    );
}

#[test]
fn run_form_scrolls_to_keep_selected_field_visible() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 21;

    let lines = render_lines(&app, 140, 24);

    assert!(lines.iter().any(|line| line.contains("Run")));
    assert!(lines.iter().any(|line| line.contains("Quiet Mode")));
}

#[test]
fn run_form_header_includes_save_shortcut() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 140, 24);

    assert!(lines.iter().any(|line| line.contains("save")));
}

#[test]
fn run_form_selected_field_uses_structured_description_layout() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;

    let lines = render_lines(&app, 140, 36);

    assert!(lines.iter().any(|line| line.contains("Description")));
    assert!(lines.iter().any(|line| line.contains("Current")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Source folder scanned for candidate PDFs."))
    );
    assert!(!lines.iter().any(|line| line.contains("Provider Notes")));
    assert!(!lines.iter().any(|line| line.contains("Controls")));
}

#[test]
fn run_form_renders_api_key_source_and_value_fields() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 140, 40);

    assert!(lines.iter().any(|line| line.contains("API Key Source")));
    assert!(lines.iter().any(|line| line.contains("API Key Value")));
}

#[test]
fn run_form_stacks_side_panels_on_narrow_width() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 100, 40);
    let (_, setup_y) = find_text_position(&lines, "Categorize (pure llm-based)")
        .expect("run setup panel should render");
    let (_, preview_y) = find_text_position(&lines, "Categorize (pure llm-based) Preview")
        .expect("launch preview panel should render");
    let (_, selected_y) =
        find_text_position(&lines, "Selected Field").expect("selected field panel should render");

    assert!(preview_y > setup_y + 2);
    assert!(selected_y > preview_y + 2);
}

#[test]
fn embedding_assisted_panel_uses_mode_specific_titles() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form_mode = super::model::RunFormMode::EmbeddingAssisted;

    let lines = render_lines(&app, 140, 48);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (embedding assisted)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (embedding assisted) Preview"))
    );
    assert!(lines.iter().any(|line| line.contains("Input Folder")));
    assert!(lines.iter().any(|line| line.contains("Taxonomy Strategy")));
    assert!(lines.iter().any(|line| line.contains("Placement Targets")));
    assert!(!lines.iter().any(|line| line.contains("Reference Manifest")));
    assert!(!lines.iter().any(|line| line.contains("UMAP")));
    assert!(!lines.iter().any(|line| line.contains("Agglomerative")));
}
