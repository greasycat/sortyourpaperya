use super::*;

#[test]
fn edit_overlay_enter_commits_value_without_reopening_editor() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;
    app.overlay = Some(Overlay::EditField {
        label: "Input".to_string(),
        buffer: "papers".to_string(),
    });

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should commit edit");

    assert_eq!(app.run_form.input, "papers");
    assert!(app.overlay.is_none());
}

#[test]
fn edit_overlay_escape_closes_editor_without_leaving_form() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;
    let original_input = app.run_form.input.clone();
    app.overlay = Some(Overlay::EditField {
        label: "Input".to_string(),
        buffer: "papers".to_string(),
    });

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("escape should close editor");

    assert!(matches!(app.screen, Screen::RunForm));
    assert!(app.overlay.is_none());
    assert_eq!(app.run_form.input, original_input);
}

#[test]
fn edit_overlay_renders_input_box_and_places_cursor_at_buffer_end() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.overlay = Some(Overlay::EditField {
        label: "Input".to_string(),
        buffer: "papers".to_string(),
    });

    let mut terminal = render_app(&app, 80, 24);
    let buffer = terminal.backend().buffer();
    let area = buffer.area();
    let lines = (0..area.height)
        .map(|y| {
            (0..area.width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>();

    assert!(lines.iter().any(|line| line.contains("Edit Field")));
    assert!(lines.iter().any(|line| line.contains("┌Input")));
    assert!(lines.iter().any(|line| line.contains("papers")));
    terminal
        .backend_mut()
        .assert_cursor_position(Position::new(20, 10));
}

#[test]
fn debug_input_edits_are_ignored() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.debug_input = Some("/tmp/debug-cache/files".to_string());
    app.run_form.input = app.debug_input.clone().expect("debug input");
    app.run_form.selected = 0;

    app.apply_edit("/tmp/ignored".to_string())
        .expect("debug input edit should be ignored");

    assert_eq!(app.run_form.input, "/tmp/debug-cache/files");
}

#[test]
fn run_form_enter_opens_path_picker_for_folder_fields() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should open path picker");

    assert!(matches!(
        app.overlay,
        Some(Overlay::SelectPath {
            ref label,
            ref buffer,
            ..
        }) if label == "Input Folder" && buffer == &app.run_form.input
    ));
}

#[test]
fn debug_input_enter_shows_lock_notice_instead_of_path_picker() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.debug_input = Some("/tmp/debug-cache/files".to_string());
    app.run_form.input = app.debug_input.clone().expect("debug input");
    app.run_form.selected = 0;

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should be handled");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Notice { ref title, ref message })
            if title == "Debug Input"
                && message.contains("/tmp/debug-cache/files")
    ));
}

#[test]
fn path_overlay_enter_commits_value_without_reopening_editor() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;
    app.overlay = Some(Overlay::SelectPath {
        label: "Input Folder".to_string(),
        buffer: "papers".to_string(),
        directories: vec!["papers".to_string(), "reports".to_string()],
        selected: 0,
    });

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should commit selected path");

    assert_eq!(app.run_form.input, "papers");
    assert!(app.overlay.is_none());
}

#[test]
fn path_overlay_treats_plain_characters_as_text_input() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.selected = 0;
    app.overlay = Some(Overlay::SelectPath {
        label: "Input Folder".to_string(),
        buffer: "pap".to_string(),
        directories: vec!["papers".to_string(), "reports".to_string()],
        selected: 0,
    });

    let runtime = test_runtime();
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE)))
        .expect("typing should extend the path buffer");

    assert!(matches!(
        app.overlay,
        Some(Overlay::SelectPath {
            ref buffer,
            selected,
            ..
        }) if buffer == "papl" && selected == 0
    ));
}

#[test]
fn path_overlay_renders_relative_folder_list() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.overlay = Some(Overlay::SelectPath {
        label: "Input Folder".to_string(),
        buffer: "papers".to_string(),
        directories: vec!["papers/ml".to_string(), "papers/nlp".to_string()],
        selected: 1,
    });

    let lines = render_lines(&app, 100, 24);

    assert!(lines.iter().any(|line| line.contains("Choose Folder")));
    assert!(lines.iter().any(|line| line.contains("Folders")));
    assert!(lines.iter().any(|line| line.contains("papers/ml")));
    assert!(lines.iter().any(|line| line.contains("papers/nlp")));
}

#[test]
fn categorize_panels_keep_separate_form_state() {
    let mut app = test_app();
    app.screen = Screen::RunForm;
    app.run_form.input = "pure-papers".to_string();
    app.embedding_run_form.output = "embedding-output".to_string();

    app.run_form_mode = super::model::RunFormMode::PureLlm;
    app.run_form.selected = 1;
    app.apply_edit("pure-output".to_string())
        .expect("pure form edit should apply");
    assert_eq!(app.run_form.output, "pure-output");
    assert_eq!(app.embedding_run_form.output, "embedding-output");

    app.run_form_mode = super::model::RunFormMode::EmbeddingAssisted;
    app.embedding_run_form.selected = 1;
    app.apply_edit("embedding-updated".to_string())
        .expect("embedding form edit should apply");
    assert_eq!(app.embedding_run_form.output, "embedding-updated");
    assert_eq!(app.run_form.output, "pure-output");
    assert_eq!(app.run_form.input, "pure-papers");
}
