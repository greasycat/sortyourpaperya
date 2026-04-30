use super::*;

#[test]
fn home_screen_lists_remaining_actions() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (pure llm-based)"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Categorize (embedding assisted)"))
    );
    assert!(lines.iter().any(|line| line.contains("Sessions")));
    assert!(lines.iter().any(|line| line.contains("Quit")));
    assert!(!lines.iter().any(|line| line.contains("Extract Text")));
    assert!(!lines.iter().any(|line| line.contains("Config")));
    assert!(!lines.iter().any(|line| line.contains("Debug Tools")));
}

#[test]
fn home_screen_uses_cards_without_actions_list() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 80, 28);

    assert!(!lines.iter().any(|line| line.contains("Overview")));
    assert!(!lines.iter().any(|line| line.contains("Actions")));
    assert!(lines.iter().any(|line| line.contains("Run taxonomy")));
}

#[test]
fn home_overview_no_longer_duplicates_key_help() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);

    assert!(!lines.iter().any(|line| line.contains("Keys:")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Run PDF scan/extract"))
    );
}

#[test]
fn home_overview_uses_separate_description_cards() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);
    let (_, pure_y) = find_text_position(&lines, "Run taxonomy and placement")
        .expect("pure llm card description should render");
    let (_, embedding_y) = find_text_position(&lines, "Run PDF scan/extract")
        .expect("embedding card description should render");
    let (_, sessions_y) = find_text_position(&lines, "Resume, rerun")
        .expect("sessions card description should render");

    assert!(embedding_y > pure_y + 1);
    assert!(sessions_y > embedding_y + 1);
}

#[test]
fn home_overview_shows_categorization_recommendations() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);

    assert!(
        lines
            .iter()
            .any(|line| line.contains("Recommended for a limited number of papers"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Recommended for more than 20 papers"))
    );
}

#[test]
fn home_overview_selected_card_uses_form_selection_colors() {
    let mut app = test_app();
    app.screen = Screen::Home;

    assert!(row_contains_symbol_with_style(
        &app,
        120,
        28,
        "Categorize (pure llm-based)",
        "C",
        app.theme.selection_fg,
        app.theme.selection_bg
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        120,
        28,
        "Run taxonomy and placement",
        "R",
        app.theme.selection_fg,
        app.theme.selection_bg
    ));
}

#[test]
fn home_overview_cards_do_not_show_borders() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);
    let (_, selected_title_y) = find_text_position(&lines, "Categorize (pure llm-based)")
        .expect("selected card title should render");
    let (_, embedding_title_y) = find_text_position(&lines, "Categorize (embedding assisted)")
        .expect("unselected card title should render");
    let (_, embedding_description_y) = find_text_position(&lines, "Run PDF scan/extract")
        .expect("unselected card description should render");

    assert!(!lines[selected_title_y].contains('┌'));
    assert!(!lines[selected_title_y].contains('┐'));
    assert!(!lines[embedding_title_y].contains('┌'));
    assert!(!lines[embedding_title_y].contains('┐'));
    assert!(!lines[embedding_description_y].contains('├'));
    assert!(!lines[embedding_description_y].contains('┤'));
}

#[test]
fn home_overview_cards_are_contained_by_outer_border() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);
    let (_, title_y) = find_text_position(&lines, "Categorize (pure llm-based)")
        .expect("card title should render");

    assert!(
        lines
            .iter()
            .any(|line| line.contains('┌') && line.contains('┐'))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains('└') && line.contains('┘'))
    );
    assert!(lines[title_y].contains('│'));
}

#[test]
fn home_overview_card_title_is_left_aligned_and_description_is_right_aligned() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 120, 28);
    let (title_x, _) = find_text_position(&lines, "Categorize (pure llm-based)")
        .expect("card title should render");
    let (description_x, _) = find_text_position(&lines, "Run taxonomy and placement")
        .expect("card description should render");

    assert_eq!(title_x, 3);
    assert!(description_x > 58);
}

#[test]
fn home_overview_card_title_matches_description_text_color() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.home_index = 1;

    assert!(text_starts_with_fg(
        &app,
        120,
        28,
        "Categorize (pure llm-based)",
        app.theme.panel_fg
    ));
    assert!(text_starts_with_fg(
        &app,
        120,
        28,
        "Run taxonomy and placement",
        app.theme.panel_fg
    ));
}

#[test]
fn home_overview_cards_match_panel_background() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.home_index = 3;

    assert!(row_contains_symbol_with_style(
        &app,
        120,
        28,
        "Categorize (pure llm-based)",
        "C",
        app.theme.panel_fg,
        app.theme.panel_bg
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        120,
        28,
        "Run taxonomy and placement",
        "R",
        app.theme.panel_fg,
        app.theme.panel_bg
    ));
    assert!(row_contains_symbol_with_style(
        &app,
        120,
        28,
        "Categorize (embedding assisted)",
        "C",
        app.theme.panel_fg,
        app.theme.panel_bg
    ));
}

#[test]
fn header_renders_colored_key_hint_chips() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 80, 24);
    let colored_cells = header_colored_cell_count(&app, 80, 24);

    assert!(lines.iter().any(|line| line.contains("↑/↓: move")));
    assert!(lines.iter().any(|line| line.contains("Enter: open")));
    assert!(colored_cells > 0, "expected colored footer chips");
}

#[test]
fn light_theme_renders_panel_backgrounds() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.theme_name = UiThemeName::Light;
    app.theme = UiThemeName::Light.palette();

    assert!(any_cell_has_bg(&app, 80, 24, app.theme.panel_bg));
}

#[test]
fn key_hints_render_in_header_not_bottom_panel() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let lines = render_lines(&app, 80, 24);
    let header_line = lines
        .iter()
        .find(|line| line.contains("Home") && line.contains("↑/↓: move"))
        .expect("header line should exist");

    assert!(header_line.contains("↑/↓: move"));
    assert!(!header_line.contains("[idle]"));
    assert!(!lines.iter().skip(3).any(|line| line.contains("↑/↓: move")));
}

#[test]
fn non_operation_headers_do_not_show_operation_status_badge() {
    let mut app = test_app();
    app.screen = Screen::Sessions;
    app.operation.state = OperationState::Failure;

    let lines = render_lines(&app, 100, 24);
    let header_line = lines
        .iter()
        .find(|line| line.contains("Sessions"))
        .expect("sessions header should exist");

    assert!(!header_line.contains("[failure]"));
}

#[test]
fn run_form_header_describes_enter_as_edit_or_run() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("Enter: edit/run")));
}

#[test]
fn run_form_header_capitalizes_space_key_name() {
    let mut app = test_app();
    app.screen = Screen::RunForm;

    let lines = render_lines(&app, 140, 24);

    assert!(lines.iter().any(|line| line.contains("Space: toggle")));
    assert!(!lines.iter().any(|line| line.contains("space: toggle")));
}

#[test]
fn confirm_overlay_renders_compact_popup() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.overlay = Some(Overlay::Confirm {
        title: "Quit".to_string(),
        message: "Quit SortYourPapers?".to_string(),
        action: super::model::ConfirmAction::Quit,
    });

    let lines = render_lines(&app, 80, 24);
    let width = overlay_width(&lines, "Quit");

    assert!(width < 40, "quit overlay width was {width}");
}

#[test]
fn confirm_overlay_adds_inner_padding() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.overlay = Some(Overlay::Confirm {
        title: "Quit".to_string(),
        message: "Quit SortYourPapers?".to_string(),
        action: super::model::ConfirmAction::Quit,
    });

    let lines = render_lines(&app, 80, 24);
    let (title_y, start, end) = overlay_title_row_bounds(&lines, "Quit");
    let padded_line = &lines[title_y + 1];
    let padded_chars = padded_line.chars().collect::<Vec<_>>();

    assert_eq!(padded_chars[start], '│');
    assert_eq!(padded_chars[end], '│');
    assert!(padded_chars[start + 1..end].iter().all(|ch| *ch == ' '));
}

#[test]
fn notice_overlay_renders_compact_popup() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.overlay = Some(Overlay::Notice {
        title: "Validation".to_string(),
        message: "The run configuration is not ready yet.".to_string(),
    });

    let lines = render_lines(&app, 80, 24);
    let width = overlay_width(&lines, "Validation");

    assert!(width < 50, "notice overlay width was {width}");
}

#[test]
fn escape_on_home_opens_quit_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should open quit confirmation");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::Quit,
            ..
        })
    ));
    assert!(!app.should_quit);
}

#[test]
fn second_escape_on_home_dismisses_quit_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("first escape should open quit confirmation");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("second escape should dismiss quit confirmation");

    assert!(matches!(app.screen, Screen::Home));
    assert!(app.overlay.is_none());
    assert!(!app.should_quit);
}

#[test]
fn selecting_quit_from_home_requires_confirmation() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.home_index = app.home_actions().len().saturating_sub(1);

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open quit confirmation");

    assert!(matches!(app.screen, Screen::Home));
    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::Quit,
            ..
        })
    ));
    assert!(!app.should_quit);
}

#[test]
fn selecting_embedding_assisted_home_action_activates_embedding_panel() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.home_index = 1;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open embedding assisted panel");

    assert!(matches!(app.screen, Screen::RunForm));
    assert_eq!(
        app.run_form_mode,
        super::model::RunFormMode::EmbeddingAssisted
    );
    assert_eq!(
        app.active_run_form().taxonomy_assistance(),
        crate::papers::taxonomy::TaxonomyAssistance::EmbeddingGuided
    );
}

#[test]
fn confirming_quit_sets_should_quit() {
    let mut app = test_app();
    app.screen = Screen::Home;
    app.overlay = Some(Overlay::Confirm {
        title: "Quit".to_string(),
        message: "Quit SortYourPapers?".to_string(),
        action: super::model::ConfirmAction::Quit,
    });

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm quit");

    assert!(app.should_quit);
    assert!(app.overlay.is_none());
}

#[test]
fn confirm_overlay_uses_themed_info_and_error_colors() {
    let mut app = test_app();
    app.overlay = Some(Overlay::Confirm {
        title: "Confirm".to_string(),
        message: "Apply this change?".to_string(),
        action: super::model::ConfirmAction::Quit,
    });

    assert!(text_starts_with_fg(&app, 80, 24, "Enter", app.theme.info));
    assert!(text_starts_with_fg(
        &app,
        80,
        24,
        "y confirm",
        app.theme.info
    ));
    assert!(text_starts_with_fg(
        &app,
        80,
        24,
        "Esc cancel",
        app.theme.error
    ));
}

#[test]
fn pressing_t_cycles_theme_and_persists_preference() {
    with_temp_xdg_config_home(|config_home| {
        let mut app = test_app();
        app.screen = Screen::Home;

        let runtime = test_runtime();
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE)))
            .expect("t should cycle theme");

        assert_eq!(app.theme_name, UiThemeName::Light);
        assert_eq!(app.theme, UiThemeName::Light.palette());

        let prefs_path = config_home.join("sortyourpapers").join("tui.toml");
        let raw = std::fs::read_to_string(prefs_path).expect("prefs file should be written");
        assert!(raw.contains("theme = \"light\""));
    });
}

#[test]
fn q_no_longer_quits_from_home() {
    let mut app = test_app();
    app.screen = Screen::Home;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE)))
        .expect("q should be ignored");

    assert!(!app.should_quit);
    assert!(app.overlay.is_none());
}
