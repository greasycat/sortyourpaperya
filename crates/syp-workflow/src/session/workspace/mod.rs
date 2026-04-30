mod cleanup;
mod paths;
mod queries;
mod store;
mod types;

pub use types::{
    ExtractTextState, FilterSizeState, RunStage, RunSummary, RunWorkspace, SessionConfigSummary,
    SessionDetails, SessionStatusSummary, SessionTaxonomyPreview, StageFailure,
};
pub(crate) use types::{LEGACY_SESSION_TREE_PREVIEW_FILE, SESSION_TAXONOMY_PREVIEW_FILE};

#[cfg(test)]
mod tests {
    use std::{fs, thread::sleep, time::Duration};

    use serde_json::Value;
    use tempfile::tempdir;

    use super::{
        ExtractTextState, FilterSizeState, LEGACY_SESSION_TREE_PREVIEW_FILE, RunStage,
        RunWorkspace, SESSION_TAXONOMY_PREVIEW_FILE, SessionConfigSummary, SessionStatusSummary,
        SessionTaxonomyPreview, StageFailure,
    };
    use crate::config::{ApiKeySource, AppConfig};
    use crate::llm::LlmProvider;
    use crate::papers::placement::{PlacementAssistance, PlacementMode};
    use crate::papers::taxonomy::{
        CategoryTree, KeywordBatchProgress, TaxonomyAssistance, TaxonomyMode,
    };
    use crate::papers::{PdfCandidate, SynthesizeCategoriesState};
    use crate::report::RunReport;

    fn sample_config() -> AppConfig {
        AppConfig {
            input: "/tmp/in".into(),
            output: "/tmp/out".into(),
            recursive: false,
            max_file_size_mb: 8,
            page_cutoff: 5,
            pdf_extract_workers: 4,
            category_depth: 2,
            taxonomy_mode: TaxonomyMode::BatchMerge,
            taxonomy_assistance: TaxonomyAssistance::LlmOnly,
            embedding_assisted_clustering: false,
            taxonomy_batch_size: 3,
            reference_manifest_path: "assets/testsets/scijudgebench-diverse.toml".into(),
            reference_top_k: 5,
            use_current_folder_tree: false,
            placement_batch_size: 25,
            placement_assistance: PlacementAssistance::LlmOnly,
            placement_mode: PlacementMode::ExistingOnly,
            placement_reference_top_k: 5,
            placement_candidate_top_k: 3,
            placement_min_similarity: 0.20,
            placement_min_margin: 0.05,
            placement_min_reference_support: 2,
            rebuild: false,
            dry_run: true,
            llm_provider: LlmProvider::Gemini,
            llm_model: "gemini-3-flash-preview".to_string(),
            llm_base_url: None,
            api_key: Some(ApiKeySource::Text("secret".to_string())),
            embedding_provider: LlmProvider::Gemini,
            embedding_model: "gemini-embedding-2-preview".to_string(),
            embedding_base_url: None,
            embedding_api_key: None,
            keyword_batch_size: 50,
            batch_start_delay_ms: 100,
            subcategories_suggestion_number: 5,
            verbose: false,
            debug: false,
            quiet: false,
        }
    }

    #[test]
    fn persists_and_recovers_latest_run() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        let reopened = RunWorkspace::open_latest_with_cache_root(dir.path(), &cache_root)
            .expect("open latest");

        assert_eq!(workspace.run_id(), reopened.run_id());
        assert_eq!(
            reopened.load_config().expect("load config").llm_model,
            "gemini-3-flash-preview"
        );
    }

    #[test]
    fn created_run_ids_use_readable_animal_names() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");

        let run_id = workspace.run_id();
        assert!(run_id.contains('-'));
        assert!(!run_id.contains('_'));
        assert!(!run_id.starts_with("run-"));
        assert!(
            run_id
                .chars()
                .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
        );
    }

    #[test]
    fn load_config_defaults_missing_fields_for_older_sessions() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        let config_path = workspace.root_dir().join(super::paths::CONFIG_FILE);

        let mut raw: Value = serde_json::from_slice(&fs::read(&config_path).expect("read config"))
            .expect("parse config json");
        raw.as_object_mut()
            .expect("config should be an object")
            .remove("placement_assistance");
        fs::write(
            &config_path,
            serde_json::to_vec_pretty(&raw).expect("serialize config json"),
        )
        .expect("write config");

        let loaded = workspace.load_config().expect("load config");

        assert_eq!(loaded.placement_assistance, PlacementAssistance::LlmOnly);
        assert_eq!(loaded.llm_model, cfg.llm_model);
    }

    #[test]
    fn stage_round_trip_works() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        let state = FilterSizeState {
            accepted: vec![PdfCandidate {
                path: "/tmp/in/a.pdf".into(),
                size_bytes: 123,
            }],
            skipped: vec![PdfCandidate {
                path: "/tmp/in/b.pdf".into(),
                size_bytes: 456,
            }],
        };

        workspace
            .save_stage(RunStage::FilterSize, &state)
            .expect("save stage");

        let loaded = workspace
            .load_stage::<FilterSizeState>(RunStage::FilterSize)
            .expect("load stage")
            .expect("stage should exist");
        assert_eq!(loaded.accepted.len(), 1);
        assert_eq!(loaded.skipped.len(), 1);
        assert_eq!(workspace.last_completed_stage(), Some(RunStage::FilterSize));
    }

    #[test]
    fn missing_stage_returns_none() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");

        let loaded = workspace
            .load_stage::<Vec<StageFailure>>(RunStage::ExtractText)
            .expect("load stage");

        assert!(loaded.is_none());
    }

    #[test]
    fn report_round_trip_works() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        let mut report = RunReport::new(true);
        report.scanned = 3;
        report.llm_usage.keywords.call_count = 2;

        workspace.save_report(&report).expect("save report");

        let loaded = workspace
            .load_report()
            .expect("load report")
            .expect("report should exist");
        assert_eq!(loaded.scanned, 3);
        assert_eq!(loaded.llm_usage.keywords.call_count, 2);
    }

    #[test]
    fn artifact_round_trip_and_removal_work() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        let mut progress = KeywordBatchProgress::default();
        progress.usage.call_count = 2;

        workspace
            .save_artifact("taxonomy-progress.json", &progress)
            .expect("save artifact");

        let loaded = workspace
            .load_artifact::<KeywordBatchProgress>("taxonomy-progress.json")
            .expect("load artifact")
            .expect("artifact should exist");
        assert_eq!(loaded.usage.call_count, 2);

        workspace
            .remove_artifact("taxonomy-progress.json")
            .expect("remove artifact");
        assert!(
            workspace
                .load_artifact::<KeywordBatchProgress>("taxonomy-progress.json")
                .expect("reload artifact")
                .is_none()
        );
    }

    #[test]
    fn lists_runs_newest_first_and_marks_latest() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let mut first = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create first");
        first
            .mark_stage(RunStage::ExtractText)
            .expect("mark first stage");
        let second = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create second");

        let runs =
            RunWorkspace::list_runs_with_cache_root(dir.path(), &cache_root).expect("list runs");

        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].run_id, second.run_id());
        assert!(runs[0].is_latest);
        assert_eq!(runs[1].run_id, first.run_id());
        assert_eq!(runs[1].last_completed_stage, Some(RunStage::ExtractText));
        assert!(!runs[1].is_latest);
    }

    #[test]
    fn lists_runs_across_workspace_roots() {
        let dir = tempdir().expect("tempdir");
        let workspace_a = dir.path().join("workspace-a");
        let workspace_b = dir.path().join("workspace-b");
        fs::create_dir_all(&workspace_a).expect("create workspace a");
        fs::create_dir_all(&workspace_b).expect("create workspace b");

        let resume_root = dir.path().join("resume");
        let cache_root_a = resume_root.join("cache-a");
        let cache_root_b = resume_root.join("cache-b");
        let cfg = sample_config();

        let first = RunWorkspace::create_with_cache_root(&workspace_a, &cache_root_a, &cfg)
            .expect("create first workspace run");
        sleep(Duration::from_millis(2));
        let second = RunWorkspace::create_with_cache_root(&workspace_b, &cache_root_b, &cfg)
            .expect("create second workspace run");

        let runs =
            RunWorkspace::list_runs_with_resume_root_for_tests(&resume_root).expect("list runs");

        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].run_id, second.run_id());
        assert_eq!(runs[0].cwd, workspace_b);
        assert!(runs[0].is_latest);
        assert_eq!(runs[1].run_id, first.run_id());
        assert_eq!(runs[1].cwd, workspace_a);
        assert!(runs[1].is_latest);

        let resolved =
            RunWorkspace::resolve_run_with_resume_root_for_tests(second.run_id(), &resume_root)
                .expect("resolve run");
        assert_eq!(resolved.cwd, workspace_b);
    }

    #[test]
    fn removing_latest_run_repoints_latest_pointer() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let first = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create first");
        let second = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create second");

        let removed = RunWorkspace::remove_runs_with_cache_root(
            dir.path(),
            &cache_root,
            &[second.run_id().to_string()],
        )
        .expect("remove latest");

        assert_eq!(removed, vec![second.run_id().to_string()]);
        let runs =
            RunWorkspace::list_runs_with_cache_root(dir.path(), &cache_root).expect("list runs");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].run_id, first.run_id());
        assert!(runs[0].is_latest);
    }

    #[test]
    fn removing_last_run_clears_latest_pointer() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let run = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create run");

        RunWorkspace::remove_runs_with_cache_root(
            dir.path(),
            &cache_root,
            &[run.run_id().to_string()],
        )
        .expect("remove only run");

        let latest_path = cache_root.join("latest_run");
        assert!(!latest_path.exists());
    }

    #[test]
    fn clear_incomplete_runs_preserves_completed_runs() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let mut incomplete = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create incomplete");
        incomplete
            .mark_stage(RunStage::ExtractText)
            .expect("mark incomplete stage");

        let mut completed = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create completed");
        completed.mark_completed().expect("mark completed");

        let removed = RunWorkspace::clear_incomplete_runs_with_cache_root(dir.path(), &cache_root)
            .expect("clear incomplete");

        assert_eq!(removed, vec![incomplete.run_id().to_string()]);
        let runs =
            RunWorkspace::list_runs_with_cache_root(dir.path(), &cache_root).expect("list runs");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].run_id, completed.run_id());
        assert_eq!(runs[0].last_completed_stage, Some(RunStage::Completed));
        assert!(runs[0].is_latest);
    }

    #[test]
    fn clear_all_runs_removes_completed_and_incomplete_runs() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();

        let mut incomplete = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create incomplete");
        incomplete
            .mark_stage(RunStage::ExtractText)
            .expect("mark incomplete stage");

        let mut completed = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create completed");
        completed.mark_completed().expect("mark completed");

        let removed = RunWorkspace::clear_all_runs_with_cache_root(dir.path(), &cache_root)
            .expect("clear all");

        assert_eq!(removed.len(), 2);
        assert!(removed.contains(&incomplete.run_id().to_string()));
        assert!(removed.contains(&completed.run_id().to_string()));
        let runs =
            RunWorkspace::list_runs_with_cache_root(dir.path(), &cache_root).expect("list runs");
        assert!(runs.is_empty());
        assert!(!cache_root.join("latest_run").exists());
    }

    #[test]
    fn inspect_run_loads_saved_report_taxonomy_and_stage_artifacts() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");

        workspace
            .save_stage(
                RunStage::ExtractText,
                &ExtractTextState {
                    papers: Vec::new(),
                    failures: Vec::new(),
                },
            )
            .expect("save extract state");
        workspace
            .save_stage(
                RunStage::SynthesizeCategories,
                &SynthesizeCategoriesState {
                    categories: vec![CategoryTree {
                        name: "AI".to_string(),
                        children: vec![],
                    }],
                    partial_categories: Vec::new(),
                    reference_evidence: None,
                },
            )
            .expect("save taxonomy");
        let mut report = RunReport::new(true);
        report.scanned = 4;
        workspace.save_report(&report).expect("save report");

        let details = workspace.inspect().expect("inspect run");

        assert_eq!(
            details.config,
            SessionConfigSummary {
                dry_run: true,
                llm_provider: "gemini".to_string(),
                llm_model: "gemini-3-flash-preview".to_string(),
            }
        );
        assert_eq!(details.report.expect("report").scanned, 4);
        assert_eq!(details.taxonomy.expect("taxonomy")[0].name, "AI");
        assert_eq!(
            details.taxonomy_preview.expect("preview tree").categories[0].name,
            "AI"
        );
        assert_eq!(
            details.available_stage_artifacts,
            vec![RunStage::ExtractText, RunStage::SynthesizeCategories]
        );
    }

    #[test]
    fn inspect_run_loads_saved_reference_taxonomy_preview_when_taxonomy_stage_is_missing() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");

        workspace.mark_completed().expect("mark completed");
        workspace
            .save_artifact(
                SESSION_TAXONOMY_PREVIEW_FILE,
                &SessionTaxonomyPreview {
                    categories: vec![CategoryTree {
                        name: "Root: machine learning [2 papers]".to_string(),
                        children: vec![CategoryTree {
                            name: "Cluster 1: graph learning [1 paper]".to_string(),
                            children: vec![],
                        }],
                    }],
                },
            )
            .expect("save preview tree");

        let details = workspace.inspect().expect("inspect run");

        assert!(details.taxonomy.is_none());
        assert_eq!(
            details.taxonomy_preview.expect("preview tree").categories[0].name,
            "Root: machine learning [2 papers]"
        );
    }

    #[test]
    fn inspect_run_loads_legacy_saved_tree_preview_when_taxonomy_stage_is_missing() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");

        workspace.mark_completed().expect("mark completed");
        fs::write(
            workspace.root_dir.join(LEGACY_SESSION_TREE_PREVIEW_FILE),
            serde_json::json!({
                "label": "Genre Tree",
                "categories": [
                    {
                        "name": "Root: machine learning [2 papers]",
                        "children": [
                            {
                                "name": "Cluster 1: graph learning [1 paper]",
                                "children": []
                            }
                        ]
                    }
                ]
            })
            .to_string(),
        )
        .expect("save legacy preview tree");

        let details = workspace.inspect().expect("inspect run");

        assert!(details.taxonomy.is_none());
        assert_eq!(
            details.taxonomy_preview.expect("preview tree").categories[0].name,
            "Root: machine learning [2 papers]"
        );
    }

    #[test]
    fn inspect_run_marks_incomplete_runs_as_failed_looking() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        workspace
            .mark_stage(RunStage::ExtractText)
            .expect("mark stage");

        let details = workspace.inspect().expect("inspect run");

        assert_eq!(
            details.status,
            SessionStatusSummary {
                is_completed: false,
                is_partially_completed: false,
                is_incomplete: true,
                is_failed_looking: true,
            }
        );
    }

    #[test]
    fn inspect_run_marks_completed_runs_with_mixed_report_as_partially_completed() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        workspace.mark_completed().expect("mark completed");
        let mut report = RunReport::new(true);
        report.processed = 3;
        report.failed = 2;
        workspace.save_report(&report).expect("save report");

        let details = workspace.inspect().expect("inspect run");

        assert_eq!(
            details.status,
            SessionStatusSummary {
                is_completed: true,
                is_partially_completed: true,
                is_incomplete: false,
                is_failed_looking: false,
            }
        );
    }

    #[test]
    fn inspect_run_marks_completed_runs_with_only_failures_as_failed_looking() {
        let dir = tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let cfg = sample_config();
        let mut workspace = RunWorkspace::create_with_cache_root(dir.path(), &cache_root, &cfg)
            .expect("create workspace");
        workspace.mark_completed().expect("mark completed");
        let mut report = RunReport::new(true);
        report.failed = 2;
        workspace.save_report(&report).expect("save report");

        let details = workspace.inspect().expect("inspect run");

        assert_eq!(
            details.status,
            SessionStatusSummary {
                is_completed: true,
                is_partially_completed: false,
                is_incomplete: false,
                is_failed_looking: true,
            }
        );
    }
}
