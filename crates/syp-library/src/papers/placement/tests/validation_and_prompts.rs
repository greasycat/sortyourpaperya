use super::*;

#[test]
fn depth_for_root_is_zero() {
    assert_eq!(path_depth("."), 0);
    assert_eq!(path_depth("a/b"), 2);
}

#[test]
fn existing_only_rejects_unknown_folder() {
    let papers = vec![PaperText {
        file_id: "f1".to_string(),
        path: PathBuf::from("/tmp/p1.pdf"),
        extracted_text: "x".to_string(),
        llm_ready_text: "x".to_string(),
        pages_read: 1,
    }];
    let placements = vec![PlacementDecision {
        file_id: "f1".to_string(),
        target_rel_path: "new-folder".to_string(),
    }];
    let snapshot = OutputSnapshot {
        is_empty: false,
        existing_folders: vec![".".to_string(), "existing".to_string()],
        tree_map: ".".to_string(),
    };

    let result = validate_placements(
        &placements,
        &papers,
        &snapshot,
        PlacementMode::ExistingOnly,
        2,
    );
    assert!(result.is_err());
}

#[test]
fn debug_message_formats_placement_request() {
    let message = format_placement_request_debug_message("system prompt", "user prompt");

    assert!(message.contains("generate-placements request"));
    assert!(message.contains("system:\nsystem prompt"));
    assert!(message.contains("user:\nuser prompt"));
}

#[test]
fn placement_prompt_uses_allowed_targets_without_extra_context() {
    let papers = vec![PaperText {
        file_id: "f1".to_string(),
        path: PathBuf::from("/tmp/p1.pdf"),
        extracted_text: "x".to_string(),
        llm_ready_text: "x".to_string(),
        pages_read: 1,
    }];
    let keyword_sets = [KeywordSet {
        file_id: "f1".to_string(),
        keywords: vec!["vision".to_string()],
    }];
    let keyword_map = keyword_sets
        .iter()
        .map(|set| (set.file_id.as_str(), set.keywords.as_slice()))
        .collect();
    let preliminary_pairs = [PreliminaryCategoryPair {
        file_id: "f1".to_string(),
        preliminary_categories_k_depth: "Vision/Detection".to_string(),
    }];
    let preliminary_map = preliminary_pairs
        .iter()
        .map(|pair| {
            (
                pair.file_id.as_str(),
                pair.preliminary_categories_k_depth.as_str(),
            )
        })
        .collect();
    let file_context = build_file_context(&papers, &keyword_map, &preliminary_map);
    let allowed_targets = build_allowed_targets(
        &[CategoryTree {
            name: "Vision".to_string(),
            children: vec![],
        }],
        &OutputSnapshot {
            is_empty: false,
            existing_folders: vec![".".to_string(), "Existing".to_string()],
            tree_map: "ignored".to_string(),
        },
        PlacementMode::ExistingOnly,
        2,
    );

    let prompt = build_placement_prompt(&file_context, &allowed_targets).expect("prompt");

    assert!(prompt.contains("allowed_targets"));
    assert!(prompt.contains("\"Existing\""));
    assert!(!prompt.contains("ignored"));
    assert!(!prompt.contains("\"path\""));
    assert!(!prompt.contains("\"confidence\""));
    assert!(!prompt.contains("\"rationale\""));
    assert!(!prompt.contains("\"Vision\""));
}

#[test]
fn placement_prompt_includes_embedding_shortlist_rule_when_present() {
    let prompt = build_placement_prompt(
        &[serde_json::json!({
            "file_id": "f1",
            "file_name": "paper.pdf",
            "keywords": ["vision"],
            "preliminary_categories_k_depth": "Vision/Detection",
            "embedding_ranked_targets": [
                {"target_rel_path": "Vision/Detection", "similarity": 0.91}
            ]
        })],
        &["Vision/Detection".to_string()],
    )
    .expect("prompt");

    assert!(prompt.contains("embedding_ranked_targets"));
    assert!(prompt.contains("primary candidate set"));
}
