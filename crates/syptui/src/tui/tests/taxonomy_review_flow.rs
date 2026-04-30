use super::*;

#[test]
fn inspect_review_event_opens_dedicated_taxonomy_review_screen() {
    let mut app = test_app();
    let (backend_tx, backend_rx) = mpsc::channel();
    let (reply_tx, _reply_rx) = mpsc::channel();
    app.backend_rx = backend_rx;

    backend_tx
        .send(BackendEvent::PromptInspectReview {
            categories: sample_taxonomy_categories(),
            reply: reply_tx,
        })
        .expect("prompt event should send");

    app.drain_backend_events();

    assert!(matches!(app.screen, Screen::TaxonomyReview));
    let review = app
        .taxonomy_review
        .as_ref()
        .expect("taxonomy review should be open");
    assert_eq!(review.accepted_categories[0].name, "AI");
    assert!(review.history.is_empty());
    assert_eq!(review.phase, ReviewPhase::Drafting);
    assert_eq!(review.focused_pane, ReviewPane::Suggestion);
}

#[test]
fn taxonomy_review_submits_suggestion_and_enters_waiting_phase() {
    let mut app = test_app();
    let (reply_tx, reply_rx) = mpsc::channel();
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(TaxonomyReviewView::new(
        sample_taxonomy_categories(),
        reply_tx,
    ));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE)))
        .expect("s should start editing");
    for character in "Merge vision".chars() {
        runtime
            .block_on(app.handle_key(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE)))
            .expect("typing should update the draft");
    }
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should submit the suggestion");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open while waiting");
    assert_eq!(review.phase, ReviewPhase::WaitingForModel);
    assert_eq!(
        review.last_submitted_suggestion.as_deref(),
        Some("Merge vision")
    );
    assert!(!review.editing);
    assert_eq!(
        reply_rx.recv().expect("reply should send"),
        Ok(InspectReviewPrompt::Suggest(
            InspectReviewRequest::from_user_suggestion("Merge vision".to_string()),
        ))
    );
}

#[test]
fn taxonomy_review_candidate_tree_event_populates_candidate_and_history() {
    let mut app = test_app();
    let (backend_tx, backend_rx) = mpsc::channel();
    app.backend_rx = backend_rx;
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::WaitingForModel;
    review.last_submitted_suggestion = Some("Merge vision".to_string());
    app.taxonomy_review = Some(review);

    backend_tx
        .send(BackendEvent::CategoryTree(vec![CategoryTree {
            name: "AI (merged)".to_string(),
            children: vec![],
        }]))
        .expect("candidate event should send");

    app.drain_backend_events();

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should still be open");
    assert_eq!(
        review
            .candidate_categories
            .as_ref()
            .expect("candidate taxonomy")
            .first()
            .expect("candidate root")
            .name,
        "AI (merged)"
    );
    assert_eq!(review.history.len(), 1);
    assert_eq!(review.history[0].suggestion, "Merge vision");
    assert_eq!(review.history[0].accepted_categories[0].name, "AI");
    assert_eq!(
        review.history[0].suggested_categories[0].name,
        "AI (merged)"
    );
    assert_eq!(review.history_selection, 1);
}

#[test]
fn taxonomy_review_waiting_escape_opens_abort_confirmation() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::WaitingForModel;
    review.pending_reply = None;
    app.screen = Screen::TaxonomyReview;
    app.operation.state = OperationState::Running;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("esc should open abort confirmation while model work is running");

    assert!(matches!(app.screen, Screen::TaxonomyReview));
    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::AbortOperation,
            ..
        })
    ));
}

#[test]
fn continue_prompt_switches_taxonomy_review_to_candidate_decision() {
    let mut app = test_app();
    let (backend_tx, backend_rx) = mpsc::channel();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let (continue_tx, _continue_rx) = mpsc::channel();
    app.backend_rx = backend_rx;
    app.taxonomy_review = Some(TaxonomyReviewView::new(
        sample_taxonomy_categories(),
        inspect_tx,
    ));

    backend_tx
        .send(BackendEvent::PromptContinueImproving { reply: continue_tx })
        .expect("continue prompt should send");

    app.drain_backend_events();

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should still exist");
    assert_eq!(review.phase, ReviewPhase::PostSuggestionDecision);
    assert_eq!(review.focused_pane, ReviewPane::IterationTaxonomy);
}

#[test]
fn drafting_taxonomy_review_accept_sends_accept_and_returns_to_operation() {
    let mut app = test_app();
    let (reply_tx, reply_rx) = mpsc::channel();
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(TaxonomyReviewView::new(
        sample_taxonomy_categories(),
        reply_tx,
    ));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should open confirmation for accepting the baseline taxonomy");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::AcceptTaxonomyBaseline,
            ..
        })
    ));
    assert!(matches!(app.screen, Screen::TaxonomyReview));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm accepting the baseline taxonomy");

    assert!(matches!(app.screen, Screen::Operation));
    assert!(app.taxonomy_review.is_none());
    assert_eq!(
        reply_rx.recv().expect("reply should send"),
        Ok(InspectReviewPrompt::Accept)
    );
}

#[test]
fn drafting_taxonomy_review_accept_confirmation_can_be_cancelled() {
    let mut app = test_app();
    let (reply_tx, _reply_rx) = mpsc::channel();
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(TaxonomyReviewView::new(
        sample_taxonomy_categories(),
        reply_tx,
    ));
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should open confirmation for accepting the baseline taxonomy");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("esc should dismiss the baseline accept confirmation");

    assert!(app.overlay.is_none());
    assert!(matches!(app.screen, Screen::TaxonomyReview));
    assert!(app.taxonomy_review.is_some());
}

#[test]
fn taxonomy_review_d_marks_selected_taxonomy_node_red() {
    let mut app = test_app();
    let (reply_tx, _reply_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), reply_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();
    let _ = render_lines(&app, 120, 32);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)))
        .expect("down should select the first taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE)))
        .expect("d should mark the selected taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE)))
        .expect("up should move selection away from the marked node");

    let lines = render_lines(&app, 120, 32);
    assert!(lines.iter().any(|line| line.contains("x AI")));
    assert!(contains_symbol_with_fg(&app, 120, 32, "x", Color::Red));
}

#[test]
fn drafting_taxonomy_review_accept_with_removal_sends_improvement_request() {
    let mut app = test_app();
    let (reply_tx, reply_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), reply_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();
    let _ = render_lines(&app, 120, 32);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)))
        .expect("down should select the first taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE)))
        .expect("d should mark the selected taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should submit the removal request");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should remain open while waiting for the model");
    assert!(matches!(app.screen, Screen::TaxonomyReview));
    assert_eq!(review.phase, ReviewPhase::WaitingForModel);
    assert_eq!(
        review.last_submitted_suggestion.as_deref(),
        Some("remove: AI")
    );
    assert_eq!(
        reply_rx.recv().expect("reply should send"),
        Ok(InspectReviewPrompt::Suggest(InspectReviewRequest::new(
            None,
            vec!["AI".to_string()],
        )))
    );
}

#[test]
fn taxonomy_review_capital_d_marks_selected_subtree_red() {
    let mut app = test_app();
    let (reply_tx, reply_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), reply_tx);
    review.focused_pane = ReviewPane::IterationTaxonomy;
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();
    let _ = render_lines(&app, 120, 32);

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)))
        .expect("down should select the first taxonomy node");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('D'), KeyModifiers::SHIFT)))
        .expect("D should mark the selected taxonomy subtree");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE)))
        .expect("up should move selection away from the marked subtree");

    let lines = render_lines(&app, 120, 32);
    assert!(lines.iter().any(|line| line.contains("x AI")));
    assert!(lines.iter().any(|line| line.contains("x Vision")));
    assert!(contains_symbol_with_fg(&app, 120, 32, "x", Color::Red));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should submit the subtree removal request");
    assert_eq!(
        reply_rx.recv().expect("reply should send"),
        Ok(InspectReviewPrompt::Suggest(InspectReviewRequest::new(
            None,
            vec!["AI".to_string()],
        )))
    );
}

#[test]
fn candidate_accept_sends_finish_and_returns_to_operation() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.candidate_categories = Some(vec![CategoryTree {
        name: "AI (candidate)".to_string(),
        children: vec![],
    }]);
    review.pending_reply = Some(PendingReviewReply::Continue(continue_tx));
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should open confirmation for accepting the candidate taxonomy");

    assert!(matches!(
        app.overlay,
        Some(Overlay::Confirm {
            action: super::model::ConfirmAction::AcceptTaxonomyCandidate,
            ..
        })
    ));
    assert!(matches!(app.screen, Screen::TaxonomyReview));

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)))
        .expect("enter should confirm accepting the candidate taxonomy");

    assert!(matches!(app.screen, Screen::Operation));
    assert!(app.taxonomy_review.is_none());
    assert_eq!(continue_rx.recv().expect("reply should send"), Ok(false));
}

#[test]
fn candidate_accept_confirmation_can_be_cancelled() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let (continue_tx, _continue_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.candidate_categories = Some(vec![CategoryTree {
        name: "AI (candidate)".to_string(),
        children: vec![],
    }]);
    review.pending_reply = Some(PendingReviewReply::Continue(continue_tx));
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE)))
        .expect("a should open confirmation for accepting the candidate taxonomy");
    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)))
        .expect("esc should dismiss the confirmation");

    assert!(app.overlay.is_none());
    assert!(matches!(app.screen, Screen::TaxonomyReview));
    assert!(app.taxonomy_review.is_some());
}

#[test]
fn iterate_again_promotes_candidate_and_keeps_review_open() {
    let mut app = test_app();
    let (inspect_tx, _inspect_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let mut review = TaxonomyReviewView::new(sample_taxonomy_categories(), inspect_tx);
    review.phase = ReviewPhase::PostSuggestionDecision;
    review.candidate_categories = Some(vec![CategoryTree {
        name: "AI (candidate)".to_string(),
        children: vec![],
    }]);
    review.pending_reply = Some(PendingReviewReply::Continue(continue_tx));
    app.screen = Screen::TaxonomyReview;
    app.taxonomy_review = Some(review);
    let runtime = test_runtime();

    runtime
        .block_on(app.handle_key(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE)))
        .expect("i should continue the review loop");

    let review = app
        .taxonomy_review
        .as_ref()
        .expect("review should stay open");
    assert!(matches!(app.screen, Screen::TaxonomyReview));
    assert_eq!(review.accepted_categories[0].name, "AI (candidate)");
    assert!(review.candidate_categories.is_none());
    assert_eq!(review.phase, ReviewPhase::Drafting);
    assert_eq!(continue_rx.recv().expect("reply should send"), Ok(true));
}
