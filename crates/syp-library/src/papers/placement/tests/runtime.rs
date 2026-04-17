use super::*;

#[tokio::test]
async fn generate_placements_batches_requests() {
    let client = Arc::new(StubLlmClient {
        responses: Mutex::new(VecDeque::from(vec![
            serde_json::json!({
                "placements": [
                    {
                        "file_id": "f1",
                        "target_rel_path": "."
                    },
                    {
                        "file_id": "f2",
                        "target_rel_path": "."
                    }
                ]
            })
            .to_string(),
            serde_json::json!({
                "placements": [
                    {
                        "file_id": "f3",
                        "target_rel_path": "."
                    }
                ]
            })
            .to_string(),
        ])),
        calls: Mutex::new(0),
    });
    let papers = vec![
        PaperText {
            file_id: "f1".to_string(),
            path: PathBuf::from("/tmp/p1.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f2".to_string(),
            path: PathBuf::from("/tmp/p2.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f3".to_string(),
            path: PathBuf::from("/tmp/p3.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
    ];
    let keyword_sets = vec![
        KeywordSet {
            file_id: "f1".to_string(),
            keywords: vec!["a".to_string()],
        },
        KeywordSet {
            file_id: "f2".to_string(),
            keywords: vec!["b".to_string()],
        },
        KeywordSet {
            file_id: "f3".to_string(),
            keywords: vec!["c".to_string()],
        },
    ];
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "f1".to_string(),
            preliminary_categories_k_depth: "Root/A".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f2".to_string(),
            preliminary_categories_k_depth: "Root/B".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f3".to_string(),
            preliminary_categories_k_depth: "Root/C".to_string(),
        },
    ];
    let categories = vec![CategoryTree {
        name: "Root".to_string(),
        children: vec![],
    }];
    let snapshot = OutputSnapshot {
        is_empty: true,
        existing_folders: vec![".".to_string()],
        tree_map: "<empty>".to_string(),
    };

    let (placements, usage) = generate_placements(
        client.clone(),
        &papers,
        &keyword_sets,
        &preliminary_pairs,
        &categories,
        &snapshot,
        PlacementOptions {
            batch_size: 2,
            batch_start_delay_ms: 100,
            assistance: PlacementAssistance::LlmOnly,
            placement_mode: PlacementMode::AllowNew,
            category_depth: 2,
            embedding: None,
            verbosity: Verbosity::new(false, false, true),
        },
    )
    .await
    .expect("batched placement generation should succeed");

    assert_eq!(usage.call_count, 2);
    assert_eq!(placements.len(), 3);
    assert_eq!(placements[0].file_id, "f1");
    assert_eq!(placements[2].file_id, "f3");
    assert_eq!(*client.calls.lock().await, 2);
}

#[tokio::test]
async fn generate_placements_uses_stable_batch_order() {
    let client = Arc::new(StubLlmClient {
        responses: Mutex::new(VecDeque::from(vec![
            serde_json::json!({
                "placements": [
                    {
                        "file_id": "f1",
                        "target_rel_path": "."
                    },
                    {
                        "file_id": "f2",
                        "target_rel_path": "."
                    }
                ]
            })
            .to_string(),
            serde_json::json!({
                "placements": [
                    {
                        "file_id": "f3",
                        "target_rel_path": "."
                    }
                ]
            })
            .to_string(),
        ])),
        calls: Mutex::new(0),
    });
    let papers = vec![
        PaperText {
            file_id: "f3".to_string(),
            path: PathBuf::from("/tmp/p3.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f1".to_string(),
            path: PathBuf::from("/tmp/p1.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f2".to_string(),
            path: PathBuf::from("/tmp/p2.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
    ];
    let keyword_sets = vec![
        KeywordSet {
            file_id: "f1".to_string(),
            keywords: vec!["a".to_string()],
        },
        KeywordSet {
            file_id: "f2".to_string(),
            keywords: vec!["b".to_string()],
        },
        KeywordSet {
            file_id: "f3".to_string(),
            keywords: vec!["c".to_string()],
        },
    ];
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "f1".to_string(),
            preliminary_categories_k_depth: "Root/A".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f2".to_string(),
            preliminary_categories_k_depth: "Root/B".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f3".to_string(),
            preliminary_categories_k_depth: "Root/C".to_string(),
        },
    ];
    let categories = vec![CategoryTree {
        name: "Root".to_string(),
        children: vec![],
    }];
    let snapshot = OutputSnapshot {
        is_empty: true,
        existing_folders: vec![".".to_string()],
        tree_map: "<empty>".to_string(),
    };

    let (placements, usage) = generate_placements(
        client.clone(),
        &papers,
        &keyword_sets,
        &preliminary_pairs,
        &categories,
        &snapshot,
        PlacementOptions {
            batch_size: 2,
            batch_start_delay_ms: 100,
            assistance: PlacementAssistance::LlmOnly,
            placement_mode: PlacementMode::AllowNew,
            category_depth: 2,
            embedding: None,
            verbosity: Verbosity::new(false, false, true),
        },
    )
    .await
    .expect("stable placement batching should succeed");

    assert_eq!(usage.call_count, 2);
    assert_eq!(placements.len(), 3);
    assert_eq!(placements[0].file_id, "f1");
    assert_eq!(placements[1].file_id, "f2");
    assert_eq!(placements[2].file_id, "f3");
}

#[tokio::test]
async fn placement_resume_skips_saved_batches() {
    let client = Arc::new(StubLlmClient {
        responses: Mutex::new(VecDeque::from(vec![
            serde_json::json!({
                "placements": [
                    {
                        "file_id": "f3",
                        "target_rel_path": "."
                    }
                ]
            })
            .to_string(),
        ])),
        calls: Mutex::new(0),
    });
    let papers = vec![
        PaperText {
            file_id: "f2".to_string(),
            path: PathBuf::from("/tmp/p2.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f3".to_string(),
            path: PathBuf::from("/tmp/p3.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
        PaperText {
            file_id: "f1".to_string(),
            path: PathBuf::from("/tmp/p1.pdf"),
            extracted_text: "x".to_string(),
            llm_ready_text: "x".to_string(),
            pages_read: 1,
        },
    ];
    let keyword_sets = vec![
        KeywordSet {
            file_id: "f1".to_string(),
            keywords: vec!["a".to_string()],
        },
        KeywordSet {
            file_id: "f2".to_string(),
            keywords: vec!["b".to_string()],
        },
        KeywordSet {
            file_id: "f3".to_string(),
            keywords: vec!["c".to_string()],
        },
    ];
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "f1".to_string(),
            preliminary_categories_k_depth: "Root/A".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f2".to_string(),
            preliminary_categories_k_depth: "Root/B".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "f3".to_string(),
            preliminary_categories_k_depth: "Root/C".to_string(),
        },
    ];
    let categories = vec![CategoryTree {
        name: "Root".to_string(),
        children: vec![],
    }];
    let snapshot = OutputSnapshot {
        is_empty: true,
        existing_folders: vec![".".to_string()],
        tree_map: "<empty>".to_string(),
    };
    let saved_progress = PlacementBatchProgress {
        completed_batches: vec![PlacementBatchResult {
            batch_index: 1,
            file_ids: vec!["f1".to_string(), "f2".to_string()],
            placements: vec![
                PlacementDecision {
                    file_id: "f1".to_string(),
                    target_rel_path: ".".to_string(),
                },
                PlacementDecision {
                    file_id: "f2".to_string(),
                    target_rel_path: ".".to_string(),
                },
            ],
            evidence: Vec::new(),
            elapsed_ms: 10,
        }],
        usage: crate::llm::LlmUsageSummary {
            call_count: 1,
            ..crate::llm::LlmUsageSummary::default()
        },
    };

    let result = generate_placements_with_progress(
        client.clone(),
        &papers,
        &keyword_sets,
        &preliminary_pairs,
        &categories,
        &snapshot,
        PlacementOptions {
            batch_size: 2,
            batch_start_delay_ms: 100,
            assistance: PlacementAssistance::LlmOnly,
            placement_mode: PlacementMode::AllowNew,
            category_depth: 2,
            embedding: None,
            verbosity: Verbosity::new(false, false, true),
        },
        saved_progress,
        |_| Ok(()),
    )
    .await
    .expect("placement resume should succeed");

    assert_eq!(result.usage.call_count, 2);
    assert_eq!(result.placements.len(), 3);
    assert_eq!(result.placements[0].file_id, "f1");
    assert_eq!(result.placements[1].file_id, "f2");
    assert_eq!(result.placements[2].file_id, "f3");
    assert_eq!(*client.calls.lock().await, 1);
}
