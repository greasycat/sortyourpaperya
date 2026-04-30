use super::*;

#[test]
fn taxonomy_review_renders_dedicated_workspace_panels() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.history = vec![ReviewIteration {
        number: 1,
        suggestion: "Merge vision".to_string(),
        accepted_categories: sample_taxonomy_categories(),
        suggested_categories: vec![CategoryTree {
            name: "AI (candidate)".to_string(),
            children: vec![],
        }],
    }];
    review.history_selection = 1;
    review.last_submitted_suggestion = Some("Merge vision".to_string());
    review.candidate_categories = Some(vec![CategoryTree {
        name: "AI (candidate)".to_string(),
        children: vec![],
    }]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);

    let lines = render_lines(&app, 120, 32);

    assert!(lines.iter().any(|line| line.contains("Taxonomy Review")));
    assert!(lines.iter().any(|line| line.contains("Iteration Taxonomy")));
    assert!(lines.iter().any(|line| line.contains("Suggested Taxonomy")));
    assert!(!lines.iter().any(|line| line.contains("Accepted Taxonomy")));
    assert!(lines.iter().any(|line| line.contains("Suggestion")));
    assert!(lines.iter().any(|line| line.contains("History")));
    assert!(lines.iter().any(|line| line.contains("cut")));
    assert!(lines.iter().any(|line| line.contains("paste")));
}

#[test]
fn taxonomy_review_places_iteration_taxonomy_panel_to_the_right() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.candidate_categories = Some(vec![CategoryTree {
        name: "AI (candidate)".to_string(),
        children: vec![],
    }]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);

    let lines = render_lines(&app, 120, 32);
    let suggestion_x = lines
        .iter()
        .find_map(|line| line.find("Suggestion"))
        .expect("suggestion title should be present");
    let iteration_x = lines
        .iter()
        .find_map(|line| line.find("Iteration Taxonomy"))
        .expect("iteration taxonomy title should be present");

    assert!(iteration_x > suggestion_x);
}

#[test]
fn taxonomy_review_space_toggles_iteration_tree_visibility() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    let expanded_lines = render_lines(&app, 120, 32);
    assert!(expanded_lines.iter().any(|line| line.contains("Vision")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)))
        .expect("space should fold the selected iteration taxonomy node");
    let collapsed_lines = render_lines(&app, 120, 32);
    assert!(!collapsed_lines.iter().any(|line| line.contains("Vision")));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)))
        .expect("space should unfold the selected iteration taxonomy node");
    let reopened_lines = render_lines(&app, 120, 32);
    assert!(reopened_lines.iter().any(|line| line.contains("Vision")));
}

#[test]
fn taxonomy_review_x_and_p_move_selected_entry_in_accepted_taxonomy() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review =
        TaxonomyReviewView::new(sample_rearrangeable_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    let _ = review
        .iteration_tree_state
        .borrow_mut()
        .select(vec![0, 0, 0]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)))
        .expect("x should cut the selected taxonomy node");
    let _ = app
        .taxonomy_review
        .as_mut()
        .expect("review should remain open")
        .iteration_tree_state
        .borrow_mut()
        .select(vec![0, 1]);
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE)))
        .expect("p should paste the cut taxonomy node");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert!(review.cut_entry.is_none());
    assert_eq!(review.accepted_categories.len(), 2);
    assert!(review.accepted_categories[0].children.is_empty());
    assert_eq!(review.accepted_categories[1].name, "Systems");
    assert_eq!(review.accepted_categories[1].children.len(), 1);
    assert_eq!(review.accepted_categories[1].children[0].name, "Vision");
}

#[test]
fn taxonomy_review_x_and_p_move_selected_entry_in_candidate_taxonomy() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.focused_pane = ReviewPane::IterationTaxonomy;
    review.candidate_categories = Some(sample_rearrangeable_taxonomy_categories());
    let _ = review
        .iteration_tree_state
        .borrow_mut()
        .select(vec![0, 0, 0]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)))
        .expect("x should cut the selected candidate taxonomy node");
    let _ = app
        .taxonomy_review
        .as_mut()
        .expect("review should remain open")
        .iteration_tree_state
        .borrow_mut()
        .select(vec![0, 1]);
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE)))
        .expect("p should paste the cut candidate taxonomy node");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories[0].name, "AI");
    let candidate = review
        .candidate_categories
        .as_ref()
        .expect("candidate taxonomy should remain available");
    assert_eq!(candidate.len(), 2);
    assert!(candidate[0].children.is_empty());
    assert_eq!(candidate[1].children.len(), 1);
    assert_eq!(candidate[1].children[0].name, "Vision");
}

#[test]
fn taxonomy_review_less_than_promotes_selected_entry_in_accepted_taxonomy() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review =
        TaxonomyReviewView::new(sample_rearrangeable_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    let _ = review
        .iteration_tree_state
        .borrow_mut()
        .select(vec![0, 0, 0]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('<'), KeyModifiers::NONE)))
        .expect("< should promote the selected taxonomy node");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories.len(), 3);
    assert_eq!(review.accepted_categories[0].name, "AI");
    assert!(review.accepted_categories[0].children.is_empty());
    assert_eq!(review.accepted_categories[1].name, "Vision");
    assert_eq!(review.accepted_categories[2].name, "Systems");
}

#[test]
fn taxonomy_review_greater_than_demotes_selected_entry_in_accepted_taxonomy() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review =
        TaxonomyReviewView::new(sample_rearrangeable_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    let _ = review.iteration_tree_state.borrow_mut().select(vec![0, 1]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('>'), KeyModifiers::NONE)))
        .expect("> should demote the selected taxonomy node");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories.len(), 1);
    assert_eq!(review.accepted_categories[0].name, "AI");
    assert_eq!(review.accepted_categories[0].children.len(), 2);
    assert_eq!(review.accepted_categories[0].children[0].name, "Vision");
    assert_eq!(review.accepted_categories[0].children[1].name, "Systems");
}

#[test]
fn taxonomy_review_level_shortcuts_no_op_without_valid_sibling_or_parent() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review =
        TaxonomyReviewView::new(sample_rearrangeable_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    let _ = review.iteration_tree_state.borrow_mut().select(vec![0, 0]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('<'), KeyModifiers::NONE)))
        .expect("< should no-op on a top-level taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('>'), KeyModifiers::NONE)))
        .expect("> should no-op on the first sibling");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories.len(), 2);
    assert_eq!(review.accepted_categories[0].name, "AI");
    assert_eq!(review.accepted_categories[0].children[0].name, "Vision");
    assert_eq!(review.accepted_categories[1].name, "Systems");
}

#[test]
fn taxonomy_review_level_shortcuts_mutate_candidate_taxonomy() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.focused_pane = ReviewPane::IterationTaxonomy;
    review.candidate_categories = Some(sample_rearrangeable_taxonomy_categories());
    let _ = review.iteration_tree_state.borrow_mut().select(vec![0, 1]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('>'), KeyModifiers::NONE)))
        .expect("> should demote the selected candidate taxonomy node");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories[0].name, "AI");
    let candidate = review
        .candidate_categories
        .as_ref()
        .expect("candidate taxonomy should remain available");
    assert_eq!(candidate.len(), 1);
    assert_eq!(candidate[0].children.len(), 2);
    assert_eq!(candidate[0].children[1].name, "Systems");
}

#[test]
fn taxonomy_review_level_shortcuts_do_not_mutate_history_snapshots() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review =
        TaxonomyReviewView::new(sample_rearrangeable_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.focused_pane = ReviewPane::IterationTaxonomy;
    review.history = vec![ReviewIteration {
        number: 1,
        suggestion: "Past edit".to_string(),
        accepted_categories: sample_rearrangeable_taxonomy_categories(),
        suggested_categories: Vec::new(),
    }];
    review.history_selection = 1;
    let _ = review.iteration_tree_state.borrow_mut().select(vec![0, 1]);
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('>'), KeyModifiers::NONE)))
        .expect("> should no-op while viewing history");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open");
    assert_eq!(review.accepted_categories.len(), 2);
    assert_eq!(review.history[0].accepted_categories.len(), 2);
    assert_eq!(review.history[0].accepted_categories[1].name, "Systems");
}

#[test]
fn taxonomy_review_shortcuts_include_level_controls_in_editable_phases() {
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);

    assert!(review.shortcut_actions().contains(&("</>", "level")));

    review.phase = ReviewPhase::WaitingForModel;
    assert!(!review.shortcut_actions().contains(&("</>", "level")));

    review.phase = ReviewPhase::PostSuggestionDecision;
    assert!(review.shortcut_actions().contains(&("</>", "level")));
}

#[test]
fn history_panel_selects_iterations_for_iteration_taxonomy_panel() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.focused_pane = ReviewPane::History;
    review.history = vec![
        ReviewIteration {
            number: 1,
            suggestion: "Merge vision".to_string(),
            accepted_categories: sample_taxonomy_categories(),
            suggested_categories: vec![CategoryTree {
                name: "AI (merged)".to_string(),
                children: vec![],
            }],
        },
        ReviewIteration {
            number: 2,
            suggestion: "Split speech".to_string(),
            accepted_categories: vec![CategoryTree {
                name: "AI (merged)".to_string(),
                children: vec![],
            }],
            suggested_categories: vec![CategoryTree {
                name: "Speech".to_string(),
                children: vec![],
            }],
        },
    ];
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)))
        .expect("down should select the first saved iteration");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)))
        .expect("down should select the second saved iteration");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should stay open");
    assert_eq!(review.history_selection, 2);

    let lines = render_lines(&app, 120, 32);
    assert!(lines.iter().any(|line| line.contains("Iteration 2")));
    assert!(
        lines
            .iter()
            .any(|line| line.contains("Suggestion: Split speech"))
    );
    assert!(lines.iter().any(|line| line.contains("Speech")));
}

#[test]
fn taxonomy_review_focus_order_matches_panel_order() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(TaxonomyReviewView::new(
        sample_taxonomy_categories(),
        inspect_tx,
    ));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)))
        .expect("tab should move to history");
    assert_eq!(
        app.taxonomy_review
            .as_ref()
            .expect("review should stay open")
            .focused_pane,
        ReviewPane::History
    );

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)))
        .expect("tab should move to iteration taxonomy");
    assert_eq!(
        app.taxonomy_review
            .as_ref()
            .expect("review should stay open")
            .focused_pane,
        ReviewPane::IterationTaxonomy
    );
}
