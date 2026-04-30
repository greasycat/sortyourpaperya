use crate::{
    error::Result,
    papers::reference_taxonomy::{
        REFERENCE_TAXONOMY_JSON_FILE, ReferenceTaxonomyReport, ReferenceTaxonomyTreeEditKind,
        build_move_actions_from_edited_reference_taxonomy, edit_reference_taxonomy_tree,
        preview_category_tree, save_reference_taxonomy_artifacts,
    },
    report::RunReport,
};

use super::workspace::{
    ExtractTextState, RunStage, RunSummary, RunWorkspace, SESSION_TAXONOMY_PREVIEW_FILE,
    SessionTaxonomyPreview,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTaxonomyEditKind {
    PromoteOneLevel,
    DemoteOneLevel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTaxonomyEditOutcome {
    pub changed: bool,
    pub selected_path: Vec<usize>,
}

pub fn edit_session_taxonomy(
    run: &RunSummary,
    selected_path: Vec<usize>,
    edit: SessionTaxonomyEditKind,
) -> Result<SessionTaxonomyEditOutcome> {
    let mut workspace = RunWorkspace::open_summary(run)?;
    let Some(mut taxonomy_report) =
        workspace.load_artifact::<ReferenceTaxonomyReport>(REFERENCE_TAXONOMY_JSON_FILE)?
    else {
        return Ok(SessionTaxonomyEditOutcome {
            changed: false,
            selected_path,
        });
    };

    let tree_edit = match edit {
        SessionTaxonomyEditKind::PromoteOneLevel => ReferenceTaxonomyTreeEditKind::PromoteOneLevel,
        SessionTaxonomyEditKind::DemoteOneLevel => ReferenceTaxonomyTreeEditKind::DemoteOneLevel,
    };
    let edit_outcome =
        edit_reference_taxonomy_tree(&mut taxonomy_report.tree, &selected_path, tree_edit);
    if !edit_outcome.changed {
        return Ok(SessionTaxonomyEditOutcome {
            changed: false,
            selected_path,
        });
    }

    let previous_stage = workspace.last_completed_stage();
    let config = workspace.load_config()?;
    let Some(extract_state) = workspace.load_stage::<ExtractTextState>(RunStage::ExtractText)?
    else {
        return Ok(SessionTaxonomyEditOutcome {
            changed: false,
            selected_path,
        });
    };
    let actions = build_move_actions_from_edited_reference_taxonomy(
        &config.output,
        &extract_state.papers,
        &taxonomy_report.tree,
    )?;

    taxonomy_report.tree_level_count = taxonomy_report.tree.tree_level;
    save_reference_taxonomy_artifacts(&taxonomy_report)?;
    workspace.save_artifact(
        SESSION_TAXONOMY_PREVIEW_FILE,
        &SessionTaxonomyPreview {
            categories: vec![preview_category_tree(&taxonomy_report.tree)],
        },
    )?;
    workspace.save_stage(RunStage::BuildPlan, &actions)?;
    workspace.set_last_completed_stage(previous_stage)?;

    let mut report = workspace
        .load_report()?
        .unwrap_or_else(|| RunReport::new(config.dry_run));
    report.dry_run = config.dry_run;
    report.scanned = taxonomy_report.paper_count;
    if report.dry_run {
        report.processed = actions.len();
    }
    report.skipped = taxonomy_report.paper_count.saturating_sub(actions.len());
    report.embedding_chunks_processed = taxonomy_report.embedding_computation.chunk_count;
    report.actions = actions;
    workspace.save_report(&report)?;

    Ok(SessionTaxonomyEditOutcome {
        changed: true,
        selected_path: edit_outcome.selected_path,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        env,
        path::{Path, PathBuf},
        sync::{Mutex, OnceLock},
    };

    use tempfile::tempdir;

    use super::*;
    use crate::{
        config::AppConfig,
        llm::LlmUsageSummary,
        papers::{
            PaperText,
            cluster::EmbeddingComputationSummary,
            reference_taxonomy::{
                KeywordCount, ReferenceTaxonomyNode, save_reference_taxonomy_artifacts,
            },
        },
        report::RunReport,
    };

    #[test]
    fn edit_session_taxonomy_updates_preview_build_plan_report_and_keeps_completion() {
        with_temp_xdg_cache_home(|workspace_dir| {
            struct CurrentDirGuard(PathBuf);

            impl Drop for CurrentDirGuard {
                fn drop(&mut self) {
                    env::set_current_dir(&self.0).expect("restore cwd");
                }
            }

            let _cwd_guard = CurrentDirGuard(env::current_dir().expect("current dir"));
            env::set_current_dir(workspace_dir).expect("switch cwd");

            let mut config = AppConfig::default();
            config.input = workspace_dir.join("papers");
            config.output = workspace_dir.join("sorted");
            let mut workspace = RunWorkspace::create(&config).expect("create workspace");
            let run = RunSummary {
                run_id: workspace.run_id().to_string(),
                created_unix_ms: 0,
                cwd: workspace_dir.to_path_buf(),
                last_completed_stage: Some(RunStage::Completed),
                is_latest: true,
            };

            workspace
                .save_stage(
                    RunStage::ExtractText,
                    &ExtractTextState {
                        papers: vec![
                            paper_text("paper-vision", workspace_dir.join("vision.pdf")),
                            paper_text("paper-systems", workspace_dir.join("systems.pdf")),
                            paper_text("paper-physics", workspace_dir.join("physics.pdf")),
                        ],
                        failures: Vec::new(),
                    },
                )
                .expect("save extracted papers");
            let taxonomy_report = reference_taxonomy_report(workspace.root_dir());
            save_reference_taxonomy_artifacts(&taxonomy_report).expect("save taxonomy artifacts");
            workspace
                .save_artifact(
                    SESSION_TAXONOMY_PREVIEW_FILE,
                    &SessionTaxonomyPreview {
                        categories: vec![preview_category_tree(&taxonomy_report.tree)],
                    },
                )
                .expect("save taxonomy preview");
            workspace
                .save_stage(
                    RunStage::BuildPlan,
                    &Vec::<crate::report::PlanAction>::new(),
                )
                .expect("save initial build plan");
            workspace
                .save_report(&RunReport::new(true))
                .expect("save report");
            workspace.mark_completed().expect("mark completed");

            let outcome =
                edit_session_taxonomy(&run, vec![0, 1], SessionTaxonomyEditKind::DemoteOneLevel)
                    .expect("edit session taxonomy");
            let edited_workspace = RunWorkspace::open_summary(&run).expect("open edited workspace");
            let edited_preview = edited_workspace
                .load_artifact::<SessionTaxonomyPreview>(SESSION_TAXONOMY_PREVIEW_FILE)
                .expect("load preview")
                .expect("preview should be saved");
            let actions = edited_workspace
                .load_stage::<Vec<crate::report::PlanAction>>(RunStage::BuildPlan)
                .expect("load build plan")
                .expect("build plan should be saved");
            let report = edited_workspace
                .load_report()
                .expect("load report")
                .expect("report should be saved");

            assert!(outcome.changed);
            assert_eq!(outcome.selected_path, vec![0, 0, 2]);
            assert_eq!(
                edited_workspace.last_completed_stage(),
                Some(RunStage::Completed)
            );
            assert_eq!(edited_preview.categories[0].children.len(), 1);
            assert_eq!(actions.len(), 3);
            assert_eq!(report.processed, 3);
            assert!(actions.iter().any(|action| {
                action
                    .destination
                    .display()
                    .to_string()
                    .contains("machine-learning/physics/physics.pdf")
            }));
        });
    }

    fn with_temp_xdg_cache_home<T>(action: impl FnOnce(&Path) -> T) -> T {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("xdg cache lock should not be poisoned");

        let cache_home = tempdir().expect("cache tempdir");
        let workspace = tempdir().expect("workspace tempdir");
        let previous = env::var_os("XDG_CACHE_HOME");
        unsafe { env::set_var("XDG_CACHE_HOME", cache_home.path()) };
        let result = action(workspace.path());
        match previous {
            Some(value) => unsafe { env::set_var("XDG_CACHE_HOME", value) },
            None => unsafe { env::remove_var("XDG_CACHE_HOME") },
        }
        result
    }

    fn reference_taxonomy_report(output_dir: &Path) -> ReferenceTaxonomyReport {
        ReferenceTaxonomyReport {
            manifest_path: output_dir.join("manifest.toml"),
            output_dir: output_dir.to_path_buf(),
            paper_keywords_path: output_dir.join("paper_keywords.json"),
            json_path: output_dir.join(REFERENCE_TAXONOMY_JSON_FILE),
            markdown_path: output_dir.join("taxonomy.md"),
            set_id: "test".to_string(),
            embedding_provider: "openai".to_string(),
            embedding_model: "text-embedding-3-large".to_string(),
            taxonomy_provider: "openai".to_string(),
            taxonomy_model: "gpt-4o-mini".to_string(),
            transform: "fast-umap-10".to_string(),
            umap_n_components: 10,
            umap_n_neighbors: 10,
            linkage: "ward".to_string(),
            distance_metric: "euclidean".to_string(),
            embedding_strategy: "cleaned-prose-chunked-mean-pool-v1".to_string(),
            max_chunk_chars: 4000,
            paper_count: 3,
            flat_cluster_count: 3,
            ari: 0.0,
            nmi: 0.0,
            full_tree_level_count: 3,
            tree_level_count: 3,
            merge_depth: None,
            paper_keyword_batch_size: 20,
            max_keywords_per_paper: 12,
            max_child_keywords_per_merge_node: 40,
            embedding_computation: EmbeddingComputationSummary {
                documents_embedded: 3,
                documents_reused: 0,
                chunk_count: 3,
            },
            embedding_usage: LlmUsageSummary::default(),
            taxonomy_paper_keyword_usage: LlmUsageSummary::default(),
            taxonomy_node_keyword_usage: LlmUsageSummary::default(),
            paper_keywords: Vec::new(),
            tree: editable_reference_tree(),
        }
    }

    fn paper_text(file_id: &str, path: PathBuf) -> PaperText {
        PaperText {
            file_id: file_id.to_string(),
            path,
            extracted_text: String::new(),
            llm_ready_text: String::new(),
            pages_read: 1,
        }
    }

    fn editable_reference_tree() -> ReferenceTaxonomyNode {
        ReferenceTaxonomyNode {
            node_id: "root".to_string(),
            node_type: "root".to_string(),
            merge_height: 1.0,
            tree_level: 3,
            paper_count: 3,
            paper_ids: vec![
                "paper-physics".to_string(),
                "paper-systems".to_string(),
                "paper-vision".to_string(),
            ],
            representative_titles: Vec::new(),
            flat_cluster_label: None,
            taxonomy_keywords: vec!["root".to_string()],
            keyword_source_counts: Vec::new(),
            children: vec![
                ReferenceTaxonomyNode {
                    node_id: "merge-ai".to_string(),
                    node_type: "merge".to_string(),
                    merge_height: 0.5,
                    tree_level: 2,
                    paper_count: 2,
                    paper_ids: vec!["paper-systems".to_string(), "paper-vision".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: None,
                    taxonomy_keywords: vec!["machine learning".to_string()],
                    keyword_source_counts: vec![KeywordCount {
                        keyword: "learning".to_string(),
                        count: 2,
                    }],
                    children: vec![
                        cluster_node("cluster-vision", "paper-vision", "vision", 1),
                        cluster_node("cluster-systems", "paper-systems", "systems", 2),
                    ],
                },
                cluster_node("cluster-physics", "paper-physics", "physics", 3),
            ],
        }
    }

    fn cluster_node(
        node_id: &str,
        paper_id: &str,
        keyword: &str,
        flat_cluster_label: usize,
    ) -> ReferenceTaxonomyNode {
        ReferenceTaxonomyNode {
            node_id: node_id.to_string(),
            node_type: "cluster".to_string(),
            merge_height: 0.0,
            tree_level: 1,
            paper_count: 1,
            paper_ids: vec![paper_id.to_string()],
            representative_titles: Vec::new(),
            flat_cluster_label: Some(flat_cluster_label),
            taxonomy_keywords: vec![keyword.to_string()],
            keyword_source_counts: Vec::new(),
            children: Vec::new(),
        }
    }
}
