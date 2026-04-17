use super::*;

#[tokio::test]
async fn taxonomy_synthesis_batches_preliminary_categories_before_merge() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "a".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "b".to_string(),
            preliminary_categories_k_depth: "AI/Vision".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "c".to_string(),
            preliminary_categories_k_depth: "Systems/Databases".to_string(),
        },
    ];

    let (categories, usage) = synthesize_categories(
        client.as_ref(),
        &preliminary_pairs,
        2,
        2,
        0,
        5,
        Verbosity::new(false, false, false),
    )
    .await
    .expect("batched taxonomy synthesis should succeed");

    assert_eq!(usage.call_count, 3);
    assert_eq!(categories[0].name, "AI");

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 3);
    assert!(
        captured[0]
            .user_prompt
            .contains("aggregated_preliminary_categories")
    );
    assert!(
        captured[1]
            .user_prompt
            .contains("aggregated_preliminary_categories")
    );
    assert!(captured[2].user_prompt.contains("category_paths"));
}

#[tokio::test]
async fn taxonomy_resume_skips_saved_batches() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "a".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "b".to_string(),
            preliminary_categories_k_depth: "AI/Vision".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "c".to_string(),
            preliminary_categories_k_depth: "Systems/Databases".to_string(),
        },
    ];
    let saved_progress = TaxonomyBatchProgress {
        completed_batches: vec![TaxonomyBatchResult {
            batch_index: 1,
            input_count: 2,
            input_fingerprint: Some(
                serde_json::to_string(&vec![
                    ("AI/Transformers".to_string(), 1usize),
                    ("AI/Vision".to_string(), 1usize),
                ])
                .expect("taxonomy fingerprint"),
            ),
            categories: vec![CategoryTree {
                name: "Saved".to_string(),
                children: vec![],
            }],
            elapsed_ms: 10,
        }],
        usage: LlmUsageSummary {
            call_count: 1,
            ..LlmUsageSummary::default()
        },
    };

    let (categories, usage) = synthesize_categories_with_progress(
        client.as_ref(),
        &preliminary_pairs,
        2,
        2,
        0,
        5,
        saved_progress,
        |_| Ok(()),
        Verbosity::new(false, false, false),
    )
    .await
    .expect("taxonomy resume should succeed");

    assert_eq!(usage.call_count, 3);
    assert_eq!(categories[0].name, "AI");

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 2);
    assert!(captured[0].user_prompt.contains("Systems/Databases"));
    assert!(captured[1].user_prompt.contains("category_paths"));
    assert!(!captured[0].user_prompt.contains("AI/Vision"));
}

#[tokio::test]
async fn taxonomy_resume_rejects_saved_batch_with_stale_inputs() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client;
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "a".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "b".to_string(),
            preliminary_categories_k_depth: "AI/Agents".to_string(),
        },
    ];
    let saved_progress = TaxonomyBatchProgress {
        completed_batches: vec![TaxonomyBatchResult {
            batch_index: 1,
            input_count: 2,
            input_fingerprint: Some(
                serde_json::to_string(&vec![
                    ("AI/Transformers".to_string(), 1usize),
                    ("AI/Vision".to_string(), 1usize),
                ])
                .expect("taxonomy fingerprint"),
            ),
            categories: vec![CategoryTree {
                name: "Saved".to_string(),
                children: vec![],
            }],
            elapsed_ms: 10,
        }],
        usage: LlmUsageSummary::default(),
    };

    let err = synthesize_categories_with_progress(
        client.as_ref(),
        &preliminary_pairs,
        2,
        2,
        0,
        5,
        saved_progress,
        |_| Ok(()),
        Verbosity::new(false, false, false),
    )
    .await
    .expect_err("stale taxonomy resume should be rejected");

    assert!(
        err.to_string()
            .contains("no longer matches the current input")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn keyword_batches_run_concurrently() {
    let client = Arc::new(ConcurrentKeywordProbeClient {
        calls: AtomicUsize::new(0),
        active_calls: AtomicUsize::new(0),
        max_active_calls: AtomicUsize::new(0),
        started_at: Mutex::new(Vec::new()),
        delay: Duration::from_millis(150),
    });
    let papers = vec![make_paper("a"), make_paper("b"), make_paper("c")];

    let (keyword_state, usage) = extract_keywords(
        client.clone(),
        &papers,
        1,
        100,
        Verbosity::new(false, false, true),
    )
    .await
    .expect("concurrent keyword extraction should succeed");

    assert_eq!(usage.call_count, 3);
    assert_eq!(keyword_state.keyword_sets.len(), 3);
    assert_eq!(keyword_state.preliminary_pairs.len(), 3);
    assert_eq!(keyword_state.keyword_sets[0].file_id, "a");
    assert_eq!(keyword_state.keyword_sets[2].file_id, "c");
    assert_eq!(
        keyword_state.preliminary_pairs[1].preliminary_categories_k_depth,
        "AI/Generative Models"
    );
    assert_eq!(client.calls.load(Ordering::SeqCst), 3);
    assert!(client.max_active_calls.load(Ordering::SeqCst) > 1);
    let started_at = client.started_at.lock().expect("started_at");
    assert_eq!(started_at.len(), 3);
    assert!(started_at[1].duration_since(started_at[0]) >= Duration::from_millis(80));
}

#[tokio::test]
async fn keyword_resume_skips_saved_batches() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let papers = vec![make_paper("a"), make_paper("b")];
    let saved_progress = KeywordBatchProgress {
        completed_batches: vec![KeywordBatchResult {
            batch_index: 1,
            keyword_sets: vec![KeywordSet {
                file_id: "a".to_string(),
                keywords: vec!["saved".to_string()],
            }],
            preliminary_pairs: vec![PreliminaryCategoryPair {
                file_id: "a".to_string(),
                preliminary_categories_k_depth: "Saved/Category".to_string(),
            }],
        }],
        usage: LlmUsageSummary {
            call_count: 1,
            ..LlmUsageSummary::default()
        },
    };

    let (keyword_state, usage) = extract_keywords_with_progress(
        client,
        &papers,
        1,
        0,
        saved_progress,
        |_| Ok(()),
        Verbosity::new(false, false, false),
    )
    .await
    .expect("keyword resume should succeed");

    assert_eq!(usage.call_count, 2);
    assert_eq!(keyword_state.keyword_sets.len(), 2);
    assert_eq!(
        keyword_state.keyword_sets[0].keywords,
        vec!["saved".to_string()]
    );
    assert_eq!(
        keyword_state.preliminary_pairs[0].preliminary_categories_k_depth,
        "Saved/Category"
    );

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 1);
    assert!(captured[0].user_prompt.contains("\"file_id\":\"b\""));
}

#[tokio::test]
async fn keyword_resume_rejects_saved_batch_with_stale_file_ids() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client;
    let papers = vec![make_paper("a"), make_paper("b")];
    let saved_progress = KeywordBatchProgress {
        completed_batches: vec![KeywordBatchResult {
            batch_index: 1,
            keyword_sets: vec![KeywordSet {
                file_id: "b".to_string(),
                keywords: vec!["saved".to_string()],
            }],
            preliminary_pairs: vec![PreliminaryCategoryPair {
                file_id: "b".to_string(),
                preliminary_categories_k_depth: "Saved/Category".to_string(),
            }],
        }],
        usage: LlmUsageSummary::default(),
    };

    let err = extract_keywords_with_progress(
        client,
        &papers,
        1,
        0,
        saved_progress,
        |_| Ok(()),
        Verbosity::new(false, false, false),
    )
    .await
    .expect_err("stale keyword resume should be rejected");

    assert!(err.to_string().contains("inconsistent file ids"));
}
