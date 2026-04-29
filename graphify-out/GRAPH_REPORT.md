# Graph Report - crates  (2026-04-29)

## Corpus Check
- 149 files · ~89,841 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1922 nodes · 4198 edges · 35 communities detected
- Extraction: 67% EXTRACTED · 33% INFERRED · 0% AMBIGUOUS · INFERRED: 1388 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Embedding Genre Tree|Embedding Genre Tree]]
- [[_COMMUNITY_Embedding Genre Tree|Embedding Genre Tree]]
- [[_COMMUNITY_Embedding Genre Tree|Embedding Genre Tree]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_Embedding Client|Embedding Client]]
- [[_COMMUNITY_Embedding Client|Embedding Client]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_Taxonomy Review|Taxonomy Review]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_Embedding Pipeline|Embedding Pipeline]]
- [[_COMMUNITY_Embedding Genre Tree|Embedding Genre Tree]]
- [[_COMMUNITY_Workflow Engine|Workflow Engine]]
- [[_COMMUNITY_Taxonomy Review|Taxonomy Review]]
- [[_COMMUNITY_Embedding Pipeline|Embedding Pipeline]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_TUI Interface|TUI Interface]]
- [[_COMMUNITY_Debug Workflow|Debug Workflow]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_Embedding Pipeline|Embedding Pipeline]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_Workflow Engine|Workflow Engine]]
- [[_COMMUNITY_Reference Data|Reference Data]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_PDF Processing|PDF Processing]]
- [[_COMMUNITY_Paper Records|Paper Records]]
- [[_COMMUNITY_Embedding Genre Tree|Embedding Genre Tree]]
- [[_COMMUNITY_TUI Interface|TUI Interface]]
- [[_COMMUNITY_LLM Client|LLM Client]]
- [[_COMMUNITY_Workflow Engine|Workflow Engine]]

## God Nodes (most connected - your core abstractions)
1. `test_app()` - 109 edges
2. `test_runtime()` - 55 edges
3. `render_lines()` - 53 edges
4. `TaxonomyReviewView` - 44 edges
5. `PaperDb` - 35 edges
6. `SessionView` - 30 edges
7. `analyze_reference_manifest()` - 28 edges
8. `App` - 28 edges
9. `Verbosity` - 27 edges
10. `RunWorkspace` - 26 edges

## Surprising Connections (you probably didn't know these)
- `category_tree_renderer_uses_ascii_tree_layout()` --calls--> `render_category_tree()`  [INFERRED]
  syp-workflow/src/lib_tests.rs → syptui/src/tui/taxonomy_tree.rs
- `shared_testset_cache_dir_uses_dev_toml_relative_path()` --calls--> `shared_testset_cache_dir_from()`  [INFERRED]
  syp-workflow/src/config/tests.rs → syp-library/src/testsets.rs
- `shared_testset_cache_dir_keeps_absolute_path_from_dev_toml()` --calls--> `shared_testset_cache_dir_from()`  [INFERRED]
  syp-workflow/src/config/tests.rs → syp-library/src/testsets.rs
- `resolve_debug_input_path()` --calls--> `shared_testset_cache_dir()`  [INFERRED]
  syptui/src/tui/app.rs → syp-workflow/src/config/xdg.rs
- `cluster_reference_manifest_report()` --calls--> `cluster_reference_manifest()`  [INFERRED]
  syp-workflow/src/app/reference_cluster.rs → syp-library/src/papers/cluster.rs

## Communities

### Community 0 - "Embedding Genre Tree"
Cohesion: 0.05
Nodes (130): EmbeddingGenreTreeForm, apply_moves_file(), dry_run_keeps_source_file(), execute_plan(), resume_skips_already_moved_file(), confirm_overlay_adds_inner_padding(), confirm_overlay_renders_compact_popup(), confirm_overlay_uses_themed_info_and_error_colors() (+122 more)

### Community 1 - "Embedding Genre Tree"
Cohesion: 0.03
Nodes (73): PersistedConfig<'a>, badge_span(), EmbeddingGenreTreeForm, labeled_value_line(), section_header_line(), App, App, header_height() (+65 more)

### Community 2 - "Embedding Genre Tree"
Cohesion: 0.03
Nodes (45): api_key_source_mode(), api_key_value(), api_key_value_display(), apply_api_key_fields(), build_request_uses_destination_override_for_config_output(), EmbeddingGenreTreeForm, EmbeddingGenreTreeFormAnalysis, EmbeddingGenreTreeFormPrefs (+37 more)

### Community 3 - "Debug Workflow"
Cohesion: 0.03
Nodes (47): apply_debug_taxonomy_suggestion(), build_debug_plan_actions(), DebugRunData, InspectableDebugState, remove_category_path(), run_debug_tui(), seed_debug_stages(), simulate_debug_taxonomy_review() (+39 more)

### Community 4 - "Embedding Client"
Cohesion: 0.03
Nodes (86): build_embedding_client(), EmbeddingClient, EmbeddingConfig, EmbeddingInput, EmbeddingRequest, EmbeddingResponse, EmbeddingVector, adjusted_rand_index() (+78 more)

### Community 5 - "Embedding Client"
Cohesion: 0.04
Nodes (51): chunks_match(), ChunkSyncProgressUpdate, cosine_similarity(), default_path_uses_xdg_data_home(), EmbeddingCallMetrics, EmbeddingChunkRecord, EmbeddingClient, EmbeddingModelId (+43 more)

### Community 6 - "LLM Client"
Cohesion: 0.04
Nodes (79): absolutize_path(), build_reference_genre_tree_categorization(), build_reference_genre_tree_report(), build_client(), ChatConfig, LlmClient, LlmResponse, ParsedLlmResponse (+71 more)

### Community 7 - "LLM Client"
Cohesion: 0.05
Nodes (43): refresh_latest_run(), refresh_latest_run_with_cache_root(), remove_run_summaries(), remove_runs_with_cache_root(), run_key(), RunWorkspace, artifact_round_trip_and_removal_work(), clear_all_runs_removes_completed_and_incomplete_runs() (+35 more)

### Community 8 - "Debug Workflow"
Cohesion: 0.04
Nodes (59): batch_dispatch_spacing(), delayed_concurrent_requests_preserve_order_and_dispatch_spacing(), delayed_concurrent_requests_return_task_errors(), request_batch_options_default_to_500ms_delay(), RequestBatchOptions, run_delayed_concurrent_requests(), update_max(), wait_for_dispatch_slot() (+51 more)

### Community 9 - "Debug Workflow"
Cohesion: 0.04
Nodes (63): absolutize_config(), absolutize_path(), absolutize_path(), cluster_reference_manifest_report(), index_reference_manifest(), run(), run_with_args(), init_config() (+55 more)

### Community 10 - "Taxonomy Review"
Cohesion: 0.05
Nodes (30): category_tree_renderer_uses_ascii_tree_layout(), centered_popup_rect(), fallback_status(), format_relative_age(), format_run_summary(), rerun_stage_name(), run_key(), run_status_color() (+22 more)

### Community 11 - "Debug Workflow"
Cohesion: 0.05
Nodes (65): extract_keyword_batch(), extract_keywords_with_progress(), keyword_batch_response_schema(), KeywordBatchResponse, PreparedKeywordBatch, run_keyword_batches_concurrently(), spawn_keyword_batch(), validate_saved_keyword_progress() (+57 more)

### Community 12 - "Embedding Pipeline"
Cohesion: 0.06
Nodes (39): chat_json_uses_generate_content_with_schema_and_api_key(), embedding_requests_use_batch_embed_contents_endpoint(), embedding_success_body(), gemini_additional_params(), GeminiClient, generate_content_success_body(), normalize_base_url(), chat_json_uses_ollama_chat_endpoint_and_schema_format() (+31 more)

### Community 13 - "Embedding Genre Tree"
Cohesion: 0.06
Nodes (25): run_extract_text(), resume_run(), review_session(), embedding_field_label(), EmbeddingFieldDescriptor, append_debug_extract_log(), extract_one(), extract_text_batch() (+17 more)

### Community 14 - "Workflow Engine"
Cohesion: 0.06
Nodes (50): clear_sessions(), remove_sessions(), available_rerun_stages(), describe_rerun_impact(), prepare_workspace_for_rerun(), report_reset_sections(), RerunArtifact, RerunImpact (+42 more)

### Community 15 - "Taxonomy Review"
Cohesion: 0.06
Nodes (10): collect_category_subtree_paths(), collect_marked_subtree_paths(), CutTaxonomyEntry, insert_category_at_path(), PendingReviewReply, remove_category_at_path(), ReviewIteration, ReviewPane (+2 more)

### Community 16 - "Embedding Pipeline"
Cohesion: 0.06
Nodes (48): AppConfig, default_embedding_model(), normalize_verbosity(), resolve_from_sources(), validate_non_negative_f32(), validate_non_zero(), defaults_to_gemini_when_no_sources_provide_values(), overrides_beat_env_and_file_sources() (+40 more)

### Community 17 - "LLM Client"
Cohesion: 0.12
Nodes (41): dedupe_candidates(), discover_pdf_candidates(), is_pdf(), max_size_includes_exact_limit(), non_recursive_skips_nested_files(), split_by_size(), build_tree_map(), inspect_output() (+33 more)

### Community 18 - "Debug Workflow"
Cohesion: 0.07
Nodes (15): OpenAiOptionalAuthBuilder, render_category_children(), render_category_tree(), render_llm_usage_stage(), render_report_action_lines(), render_report_lines(), render_report_summary_lines(), report_action_lines_render_compact_source_and_destination_names() (+7 more)

### Community 19 - "Debug Workflow"
Cohesion: 0.09
Nodes (12): current_backend(), abort_requested(), check_for_abort(), next_progress_id(), progress_can_opt_into_single_item_work(), progress_requires_terminal_and_non_quiet_mode(), ProgressTracker, prompt_continue_improving() (+4 more)

### Community 20 - "TUI Interface"
Cohesion: 0.07
Nodes (13): ConfirmAction, HomeAction, OperationAlert, OperationDetail, OperationState, OperationTab, OperationView, Overlay (+5 more)

### Community 21 - "Debug Workflow"
Cohesion: 0.07
Nodes (23): Cli, CliArgs, Commands, debug_mode_preserves_explicit_input_and_upgrades_verbosity(), debug_mode_resolves_materialized_testset_files_dir(), default_manifest_lookup_searches_repo_ancestors(), ExtractTextArgs, InitArgs (+15 more)

### Community 22 - "LLM Client"
Cohesion: 0.1
Nodes (23): call_json_with_retry_retries_server_errors(), call_json_with_retry_retries_transport_failures(), LlmCallMetrics, LlmProvider, LlmRunUsage, LlmUsageSummary, push_unique(), spawn_openai_stub() (+15 more)

### Community 23 - "Embedding Pipeline"
Cohesion: 0.13
Nodes (28): alpha_token_re(), alpha_tokens(), build_embedding_payload(), build_embedding_payload_includes_title_and_truncates(), byte_index_for_char_limit(), char_at(), clean_for_embedding_prose(), clean_line() (+20 more)

### Community 24 - "LLM Client"
Cohesion: 0.12
Nodes (21): preprocess_for_llm(), contains_boilerplate(), is_page_number_line(), is_reference_heading(), looks_like_heading(), looks_like_repeated_header_footer(), merge_wrapped_lines(), normalize_line_for_match() (+13 more)

### Community 25 - "LLM Client"
Cohesion: 0.15
Nodes (7): CapturedSchemaCall, ConcurrentKeywordProbeClient, JsonOnlySchemaProbeClient, llm_response(), make_paper(), MergeTimeoutFallbackClient, PlainTextOnlyTaxonomyMergeClient

### Community 26 - "Workflow Engine"
Cohesion: 0.14
Nodes (11): ExtractTextState, FilterSizeState, RunManifest, RunStage, RunSummary, RunWorkspace, SessionConfigSummary, SessionDetails (+3 more)

### Community 27 - "Reference Data"
Cohesion: 0.27
Nodes (11): invalid_preferences_fall_back_to_dark_theme(), load_tui_preferences(), load_tui_preferences_from_path(), missing_preferences_default_to_dark_theme(), preferences_round_trip_light_theme(), save_tui_preferences(), TuiPreferences, write_tui_preferences_at() (+3 more)

### Community 28 - "LLM Client"
Cohesion: 0.22
Nodes (2): AppError, LlmTransportError

### Community 29 - "PDF Processing"
Cohesion: 0.25
Nodes (6): KeywordSet, KeywordStageState, PaperText, PdfCandidate, PreliminaryCategoryPair, SynthesizeCategoriesState

### Community 30 - "Paper Records"
Cohesion: 0.52
Nodes (6): build_move_plan(), build_move_plan_from_relative_targets(), is_available_destination(), resolve_destination_conflict(), split_name(), suffix_is_added_on_conflict()

### Community 31 - "Embedding Genre Tree"
Cohesion: 0.4
Nodes (1): EmbeddingGenreTreeFormAnalysis

### Community 32 - "TUI Interface"
Cohesion: 0.4
Nodes (1): RunFormAnalysis

### Community 33 - "LLM Client"
Cohesion: 0.4
Nodes (1): JsonResponseSchema

### Community 35 - "Workflow Engine"
Cohesion: 0.67
Nodes (2): ExtractTextRequest, RunOverrides

## Knowledge Gaps
- **170 isolated node(s):** `PaperDbError`, `EmbeddingCallMetrics`, `EmbeddingResponse`, `EmbeddingClient`, `PaperInput` (+165 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `LLM Client`** (9 nodes): `AppError`, `LlmTransportError`, `.fmt()`, `.is_retryable()`, `.new()`, `.status_code()`, `error.rs`, `error.rs`, `error.rs`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Embedding Genre Tree`** (6 nodes): `EmbeddingGenreTreeFormAnalysis`, `.blocking_message()`, `.field_issue()`, `.has_errors()`, `.issue_counts()`, `.readiness_text()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `TUI Interface`** (6 nodes): `RunFormAnalysis`, `.blocking_message()`, `.field_issue()`, `.has_errors()`, `.issue_counts()`, `.readiness_text()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `LLM Client`** (5 nodes): `JsonResponseSchema`, `.name()`, `.new()`, `.schema()`, `schema.rs`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Workflow Engine`** (3 nodes): `ExtractTextRequest`, `RunOverrides`, `inputs.rs`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `test_app()` connect `Embedding Genre Tree` to `Embedding Genre Tree`, `Embedding Genre Tree`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._
- **Why does `TaxonomyReviewView` connect `Taxonomy Review` to `LLM Client`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Why does `resolve_reference_manifest_path_from()` connect `Debug Workflow` to `Embedding Genre Tree`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 108 inferred relationships involving `test_app()` (e.g. with `.default()` and `.from_config()`) actually correct?**
  _`test_app()` has 108 INFERRED edges - model-reasoned connections that need verification._
- **Are the 54 inferred relationships involving `test_runtime()` (e.g. with `taxonomy_review_submits_suggestion_and_enters_waiting_phase()` and `drafting_taxonomy_review_accept_sends_accept_and_returns_to_operation()`) actually correct?**
  _`test_runtime()` has 54 INFERRED edges - model-reasoned connections that need verification._
- **Are the 50 inferred relationships involving `render_lines()` (e.g. with `.new()` and `taxonomy_review_d_marks_selected_taxonomy_node_red()`) actually correct?**
  _`render_lines()` has 50 INFERRED edges - model-reasoned connections that need verification._
- **What connects `PaperDbError`, `EmbeddingCallMetrics`, `EmbeddingResponse` to the rest of the system?**
  _170 weakly-connected nodes found - possible documentation gaps or missing edges._