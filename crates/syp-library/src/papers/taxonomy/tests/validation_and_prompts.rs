use super::*;

#[test]
fn rejects_depth_above_limit() {
    let tree = vec![CategoryTree {
        name: "A".to_string(),
        children: vec![CategoryTree {
            name: "B".to_string(),
            children: vec![CategoryTree {
                name: "C".to_string(),
                children: vec![],
            }],
        }],
    }];

    let result = validate_category_depth(&tree, 2);
    assert!(result.is_err());
}

#[test]
fn validates_keyword_pairs_for_batch_and_keeps_preliminary_text() {
    let batch = vec![make_paper("a"), make_paper("b")];

    let response = vec![
        KeywordPair {
            file_id: "a".to_string(),
            keywords: vec!["A".to_string(), "A".to_string(), "B".to_string()],
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        KeywordPair {
            file_id: "b".to_string(),
            keywords: vec!["C".to_string()],
            preliminary_categories_k_depth: "AI/Vision".to_string(),
        },
    ];

    let (keyword_sets, preliminary_pairs) =
        validate_keyword_batch_response(&response, &batch).expect("valid pairs");
    assert_eq!(keyword_sets.len(), 2);
    assert_eq!(keyword_sets[0].file_id, "a");
    assert_eq!(
        keyword_sets[0].keywords,
        vec!["A".to_string(), "B".to_string()]
    );
    assert_eq!(
        preliminary_pairs[0].preliminary_categories_k_depth,
        "AI/Transformers"
    );
}

#[test]
fn prompt_uses_llm_ready_terms_instead_of_raw_text() {
    let batch = vec![PaperText {
        file_id: "a".to_string(),
        path: PathBuf::from("a.pdf"),
        extracted_text: "raw prose sentence".to_string(),
        llm_ready_text: "graph neural network, node classification".to_string(),
        pages_read: 1,
    }];

    let prompt = build_batch_keyword_prompt(&batch).expect("prompt");
    assert!(prompt.contains("\"terms\":\"graph neural network, node classification\""));
    assert!(prompt.contains("\"preliminary_categories_k_depth\""));
    assert!(!prompt.contains("raw prose sentence"));
    assert!(!prompt.contains("\"path\""));
    assert!(!prompt.contains("\"pages_read\""));
}

#[test]
fn category_prompt_uses_aggregated_preliminary_categories() {
    let aggregated = vec![
        ("AI/Transformers".to_string(), 2),
        ("AI/Vision".to_string(), 1),
    ];

    let user = build_category_prompt(&aggregated, 2).expect("prompt");

    assert!(user.contains("aggregated_preliminary_categories"));
    assert!(user.contains("AI/Transformers"));
    assert!(user.contains("AI/Vision"));
    assert!(user.contains("category depth must be <= 2"));
    assert!(!user.contains("keywords"));
}

#[test]
fn debug_message_formats_taxonomy_request() {
    let message =
        format_llm_request_debug_message("taxonomy/global", 2, "system prompt", "user prompt");

    assert!(message.contains("taxonomy/global request attempt 2/3"));
    assert!(message.contains("system:\nsystem prompt"));
    assert!(message.contains("user:\nuser prompt"));
}

#[test]
fn aggregates_duplicate_preliminary_categories() {
    let aggregated = aggregate_preliminary_categories(&[
        PreliminaryCategoryPair {
            file_id: "a".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "b".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "c".to_string(),
            preliminary_categories_k_depth: "AI/Vision".to_string(),
        },
    ]);

    assert_eq!(
        aggregated,
        vec![
            ("AI/Transformers".to_string(), 2),
            ("AI/Vision".to_string(), 1)
        ]
    );
}

#[tokio::test]
async fn keyword_extraction_uses_chat_json_with_strict_keyword_schema() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let papers = vec![make_paper("a")];

    let (keyword_state, usage) =
        extract_keywords(client, &papers, 1, 0, Verbosity::new(false, false, false))
            .await
            .expect("keyword extraction should use chat_json");

    assert_eq!(usage.call_count, 1);
    assert_eq!(keyword_state.keyword_sets.len(), 1);
    assert_eq!(keyword_state.preliminary_pairs.len(), 1);
    assert_eq!(keyword_state.keyword_sets[0].file_id, "a");

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "keyword_batch_response");
    assert_eq!(captured[0].schema["type"], "object");
    assert_eq!(captured[0].schema["required"], serde_json::json!(["pairs"]));
    assert_eq!(
        captured[0].schema["properties"]["pairs"]["items"]["required"],
        serde_json::json!(["file_id", "keywords", "preliminary_categories_k_depth"])
    );
}

#[tokio::test]
async fn taxonomy_synthesis_uses_aggregated_preliminary_categories() {
    let raw_client = Arc::new(JsonOnlySchemaProbeClient::default());
    let client: Arc<dyn LlmClient> = raw_client.clone();
    let preliminary_pairs = vec![
        PreliminaryCategoryPair {
            file_id: "a".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
        PreliminaryCategoryPair {
            file_id: "b".to_string(),
            preliminary_categories_k_depth: "AI/Transformers".to_string(),
        },
    ];

    let (categories, usage) = synthesize_categories(
        client.as_ref(),
        &preliminary_pairs,
        2,
        10,
        0,
        5,
        Verbosity::new(false, false, false),
    )
    .await
    .expect("taxonomy synthesis should use chat_json");

    assert_eq!(usage.call_count, 1);
    assert_eq!(categories.len(), 1);
    assert_eq!(categories[0].name, "AI");

    let captured = raw_client
        .captured_calls
        .lock()
        .expect("captured_calls lock");
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].name, "category_response");
    assert!(
        captured[0]
            .user_prompt
            .contains("aggregated_preliminary_categories")
    );
    assert!(captured[0].user_prompt.contains("AI/Transformers"));
    assert!(!captured[0].user_prompt.contains("\"keywords\""));
}
