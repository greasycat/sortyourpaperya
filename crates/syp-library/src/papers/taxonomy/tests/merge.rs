use super::*;

#[test]
fn merge_prompt_flattens_and_sorts_category_paths() {
    let prompt = build_merge_category_prompt(
        &[
            vec![CategoryTree {
                name: "Systems".to_string(),
                children: vec![CategoryTree {
                    name: "Databases".to_string(),
                    children: vec![],
                }],
            }],
            vec![CategoryTree {
                name: "AI".to_string(),
                children: vec![
                    CategoryTree {
                        name: "Vision".to_string(),
                        children: vec![],
                    },
                    CategoryTree {
                        name: "Transformers".to_string(),
                        children: vec![],
                    },
                ],
            }],
        ],
        2,
        5,
        Some("Merge speech categories under one parent"),
        None,
        None,
    )
    .expect("prompt");

    assert!(prompt.contains("category_paths"));
    assert!(!prompt.contains("batch_categories"));
    assert!(!prompt.contains("\"batch_index\""));
    assert!(prompt.contains(
        "[[\"AI\"],[\"AI\",\"Transformers\"],[\"AI\",\"Vision\"],[\"Systems\"],[\"Systems\",\"Databases\"]]"
    ));
    assert!(!prompt.contains("\"children\""));
    assert!(prompt.contains("user_merge_suggestion"));
    assert!(prompt.contains("Merge speech categories under one parent"));
    assert!(prompt.contains("try your best to keep the number of subcategories less than 5"));
}

#[test]
fn merge_plain_text_prompt_uses_line_format() {
    let prompt = build_merge_category_plain_text_prompt(
        &[vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }]],
        2,
        5,
        None,
        None,
        None,
    )
    .expect("plain-text prompt");

    assert!(prompt.contains("Return plain text only."));
    assert!(prompt.contains("return one full category path per line"));
    assert!(prompt.contains("use ` > ` between path segments"));
    assert!(prompt.contains("try your best to keep the number of subcategories less than 5"));
    assert!(prompt.contains("- no JSON"));
    assert!(!prompt.contains("Return JSON with schema"));
}

#[test]
fn merge_prompt_includes_existing_output_folders_when_provided() {
    let existing_output_folders = vec!["AI".to_string(), "AI/Vision".to_string()];
    let prompt = build_merge_category_prompt(
        &[vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }]],
        2,
        5,
        None,
        Some(existing_output_folders.as_slice()),
        None,
    )
    .expect("prompt");

    assert!(prompt.contains("existing_output_folders"));
    assert!(prompt.contains("\"AI/Vision\""));
    assert!(prompt.contains("align naming and grouping with them"));
}

#[test]
fn merge_prompt_includes_reference_label_evidence_when_provided() {
    let reference_evidence = TaxonomyReferenceEvidence {
        set_id: "scijudgebench-diverse".to_string(),
        query_paper_count: 3,
        top_k_per_paper: 5,
        top_categories: vec![ReferenceLabelScore {
            label: "Computer Science".to_string(),
            weight: 2.7,
        }],
        top_subcategory_tokens: vec![ReferenceLabelScore {
            label: "cs.LG".to_string(),
            weight: 1.9,
        }],
        exemplar_matches: vec![ReferenceExemplar {
            paper_id: "arxiv-1412.6980".to_string(),
            title: "Adam".to_string(),
            category: "Computer Science".to_string(),
            subcategory: "cs.LG".to_string(),
            similarity: 0.91,
        }],
    };

    let prompt = build_merge_category_prompt(
        &[vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![],
        }]],
        2,
        5,
        None,
        None,
        Some(&reference_evidence),
    )
    .expect("prompt");

    assert!(prompt.contains("reference_label_evidence"));
    assert!(prompt.contains("nearest labeled papers stored in DuckDB"));
    assert!(prompt.contains("\"Computer Science\""));
    assert!(prompt.contains("\"cs.LG\""));
    assert!(prompt.contains("\"Adam\""));
}

#[test]
fn parse_plain_text_category_paths_trims_and_skips_blank_lines() {
    let paths = parse_plain_text_category_paths(
        "```text\n AI \n\nAI > Transformers\n Systems > Databases \n```",
    )
    .expect("paths");

    assert_eq!(
        paths,
        vec![
            vec!["AI".to_string()],
            vec!["AI".to_string(), "Transformers".to_string()],
            vec!["Systems".to_string(), "Databases".to_string()],
        ]
    );
}

#[tokio::test]
async fn taxonomy_merge_keeps_structured_schema_before_timeout() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let partial_categories = vec![
        vec![CategoryTree {
            name: "Systems".to_string(),
            children: vec![],
        }],
        vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }],
    ];

    let (categories, usage) = merge_category_batches_with_timeout(
        client.as_ref(),
        &partial_categories,
        2,
        5,
        None,
        Some(&["AI".to_string(), "AI/Vision".to_string()]),
        None,
        Verbosity::new(false, false, false),
        Duration::from_secs(1),
    )
    .await
    .expect("structured merge should succeed");

    assert_eq!(usage.call_count, 1);
    assert_eq!(categories[0].name, "AI");

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "category_response");
    assert!(captured[0].user_prompt.contains("category_paths"));
    assert!(captured[0].user_prompt.contains("existing_output_folders"));
    assert!(captured[0].user_prompt.contains("\"AI/Vision\""));
}

#[tokio::test]
async fn taxonomy_merge_times_out_to_plain_text_paths() {
    let client = MergeTimeoutFallbackClient::new(
        Duration::from_millis(50),
        vec!["AI\nAI > Transformers\nSystems\nSystems > Databases".to_string()],
    );
    let partial_categories = vec![
        vec![CategoryTree {
            name: "Systems".to_string(),
            children: vec![CategoryTree {
                name: "Databases".to_string(),
                children: vec![],
            }],
        }],
        vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }],
    ];

    let (categories, usage) = merge_category_batches_with_timeout(
        &client,
        &partial_categories,
        2,
        5,
        None,
        None,
        None,
        Verbosity::new(false, false, false),
        Duration::from_millis(5),
    )
    .await
    .expect("plain-text fallback should succeed");

    assert_eq!(usage.call_count, 1);
    assert_eq!(client.chat_json_calls.load(Ordering::SeqCst), 1);
    assert_eq!(client.chat_calls.load(Ordering::SeqCst), 1);
    assert_eq!(categories[0].name, "AI");
    assert_eq!(categories[1].name, "Systems");

    let prompts = client.chat_prompts.lock().expect("chat_prompts lock");
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].contains("return one full category path per line"));
    assert!(prompts[0].contains("use ` > ` between path segments"));
}

#[tokio::test]
async fn taxonomy_merge_plain_text_retry_repairs_invalid_response() {
    let client = MergeTimeoutFallbackClient::new(
        Duration::from_millis(50),
        vec!["AI >".to_string(), "AI\nAI > Transformers".to_string()],
    );
    let partial_categories = vec![
        vec![CategoryTree {
            name: "Systems".to_string(),
            children: vec![],
        }],
        vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }],
    ];

    let (categories, usage) = merge_category_batches_with_timeout(
        &client,
        &partial_categories,
        2,
        5,
        None,
        None,
        None,
        Verbosity::new(false, false, false),
        Duration::from_millis(5),
    )
    .await
    .expect("fallback retry should succeed");

    assert_eq!(usage.call_count, 2);
    assert_eq!(usage.semantic_retry_count, 1);
    assert_eq!(client.chat_calls.load(Ordering::SeqCst), 2);
    assert_eq!(categories[0].name, "AI");

    let prompts = client.chat_prompts.lock().expect("chat_prompts lock");
    assert_eq!(prompts.len(), 2);
    assert!(prompts[1].contains("Return corrected plain text"));
    assert!(prompts[1].contains("do not return JSON or markdown"));
}

#[tokio::test]
async fn taxonomy_merge_uses_plain_text_directly_for_plain_text_clients() {
    let client = PlainTextOnlyTaxonomyMergeClient::new();
    let partial_categories = vec![
        vec![CategoryTree {
            name: "Systems".to_string(),
            children: vec![CategoryTree {
                name: "Databases".to_string(),
                children: vec![],
            }],
        }],
        vec![CategoryTree {
            name: "AI".to_string(),
            children: vec![CategoryTree {
                name: "Transformers".to_string(),
                children: vec![],
            }],
        }],
    ];

    let (categories, usage) = merge_category_batches(
        &client,
        &partial_categories,
        2,
        5,
        None,
        None,
        None,
        Verbosity::new(false, false, false),
    )
    .await
    .expect("plain-text-only merge should succeed");

    assert_eq!(usage.call_count, 1);
    assert_eq!(client.chat_json_calls.load(Ordering::SeqCst), 0);
    assert_eq!(client.chat_calls.load(Ordering::SeqCst), 1);
    assert_eq!(categories[0].name, "AI");

    let prompts = client.chat_prompts.lock().expect("chat_prompts lock");
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].contains("return one full category path per line"));
    assert!(prompts[0].contains("use ` > ` between path segments"));
}
