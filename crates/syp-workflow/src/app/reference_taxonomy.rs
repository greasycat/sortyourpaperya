use std::{env, path::PathBuf};

use crate::{
    config::AppConfig,
    error::Result,
    papers::{
        cluster::ClusterLinkage,
        cluster::{DEFAULT_FAST_UMAP_COMPONENTS, DEFAULT_FAST_UMAP_NEIGHBORS},
        extract::ExtractorMode,
        reference_taxonomy::{
            DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE,
            DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE,
            DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER,
            ReferenceTaxonomyCategorizationReport, ReferenceTaxonomyOptions,
            ReferenceTaxonomyReport, build_reference_taxonomy,
            build_reference_taxonomy_categorization as build_reference_taxonomy_categorization_report,
            preview_category_tree,
        },
    },
    session::workspace::SESSION_TAXONOMY_PREVIEW_FILE,
    session::{RunWorkspace, SessionTaxonomyPreview},
    terminal::Verbosity,
};

use super::path_resolution::absolutize_config;

pub async fn build_reference_taxonomy_report(
    config: AppConfig,
    manifest_path: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    cluster_count: usize,
    linkage: ClusterLinkage,
    paper_keyword_batch_size: Option<usize>,
    umap_n_components: Option<usize>,
    umap_n_neighbors: Option<usize>,
    merge_depth: Option<usize>,
    max_keywords_per_paper: Option<usize>,
    max_child_keywords_per_merge_node: Option<usize>,
) -> Result<ReferenceTaxonomyReport> {
    let config = absolutize_config(config)?;
    let cwd = env::current_dir()?;
    let manifest_path = manifest_path.unwrap_or_else(|| config.reference_manifest_path.clone());
    let manifest_path = absolutize_path(&cwd, manifest_path);
    let output_dir = output_dir.map(|path| absolutize_path(&cwd, path));
    let verbosity = Verbosity::new(config.verbose, config.debug, config.quiet);
    let report = build_reference_taxonomy(
        &manifest_path,
        &ReferenceTaxonomyOptions {
            embedding_provider: config.embedding_provider,
            embedding_model: config.embedding_model.clone(),
            embedding_base_url: config.embedding_base_url.clone(),
            embedding_api_key: config.resolved_embedding_api_key()?,
            taxonomy_provider: config.llm_provider,
            taxonomy_model: config.llm_model.clone(),
            taxonomy_base_url: config.llm_base_url.clone(),
            taxonomy_api_key: config.resolved_api_key()?,
            extractor: ExtractorMode::Auto,
            pdf_extract_workers: config.pdf_extract_workers,
            cluster_count,
            linkage,
            output_dir,
            umap_n_components: umap_n_components.unwrap_or(DEFAULT_FAST_UMAP_COMPONENTS),
            umap_n_neighbors: umap_n_neighbors.unwrap_or(DEFAULT_FAST_UMAP_NEIGHBORS),
            merge_depth,
            paper_keyword_batch_size: paper_keyword_batch_size
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE),
            max_keywords_per_paper: max_keywords_per_paper
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER),
            max_child_keywords_per_merge_node: max_child_keywords_per_merge_node
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE),
        },
        verbosity,
    )
    .await?;

    println!(
        "Built keyword taxonomy for {} paper(s) from {} using {} linkage on {} after {} reduction",
        report.paper_count, report.set_id, report.linkage, report.distance_metric, report.transform
    );
    println!(
        "Flat clusters={} ARI={:.4} NMI={:.4}",
        report.flat_cluster_count, report.ari, report.nmi
    );
    println!("Paper keywords: {}", report.paper_keywords_path.display());
    println!("Taxonomy JSON: {}", report.json_path.display());
    println!("Taxonomy Markdown: {}", report.markdown_path.display());
    Ok(report)
}

pub async fn build_reference_taxonomy_categorization(
    mut config: AppConfig,
    manifest_path: Option<PathBuf>,
    destination_dir: Option<PathBuf>,
    cluster_count: usize,
    linkage: ClusterLinkage,
    paper_keyword_batch_size: Option<usize>,
    umap_n_components: Option<usize>,
    umap_n_neighbors: Option<usize>,
    merge_depth: Option<usize>,
    max_keywords_per_paper: Option<usize>,
    max_child_keywords_per_merge_node: Option<usize>,
) -> Result<ReferenceTaxonomyCategorizationReport> {
    if let Some(path) = destination_dir {
        config.output = path;
    }
    let config = absolutize_config(config)?;
    let cwd = env::current_dir()?;
    let manifest_path = manifest_path.unwrap_or_else(|| config.reference_manifest_path.clone());
    let manifest_path = absolutize_path(&cwd, manifest_path);
    let verbosity = Verbosity::new(config.verbose, config.debug, config.quiet);
    let mut workspace = RunWorkspace::create(&config)?;
    let artifact_output_dir = workspace.root_dir().to_path_buf();
    verbosity.run_line(
        "RUN",
        format!(
            "run_id={} state_dir={}",
            verbosity.accent(workspace.run_id()),
            verbosity.muted(workspace.root_dir().display().to_string())
        ),
    );
    let result = build_reference_taxonomy_categorization_report(
        &manifest_path,
        &ReferenceTaxonomyOptions {
            embedding_provider: config.embedding_provider,
            embedding_model: config.embedding_model.clone(),
            embedding_base_url: config.embedding_base_url.clone(),
            embedding_api_key: config.resolved_embedding_api_key()?,
            taxonomy_provider: config.llm_provider,
            taxonomy_model: config.llm_model.clone(),
            taxonomy_base_url: config.llm_base_url.clone(),
            taxonomy_api_key: config.resolved_api_key()?,
            extractor: ExtractorMode::Auto,
            pdf_extract_workers: config.pdf_extract_workers,
            cluster_count,
            linkage,
            output_dir: Some(artifact_output_dir.clone()),
            umap_n_components: umap_n_components.unwrap_or(DEFAULT_FAST_UMAP_COMPONENTS),
            umap_n_neighbors: umap_n_neighbors.unwrap_or(DEFAULT_FAST_UMAP_NEIGHBORS),
            merge_depth,
            paper_keyword_batch_size: paper_keyword_batch_size
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE),
            max_keywords_per_paper: max_keywords_per_paper
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER),
            max_child_keywords_per_merge_node: max_child_keywords_per_merge_node
                .unwrap_or(DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE),
        },
        &config.output,
        config.dry_run,
        verbosity,
    )
    .await?;
    workspace.save_report(&result.run_report)?;
    workspace.save_artifact(
        SESSION_TAXONOMY_PREVIEW_FILE,
        &SessionTaxonomyPreview {
            categories: vec![preview_category_tree(&result.reference_taxonomy.tree)],
        },
    )?;
    workspace.mark_completed()?;

    println!(
        "Planned {} move action(s) rooted at {} in {} mode",
        result.run_report.actions.len(),
        result.destination_root.display(),
        if config.dry_run { "preview" } else { "apply" }
    );
    println!("Session artifacts: {}", artifact_output_dir.display());
    println!("Moved files: {}", result.moved_files);
    Ok(result)
}

fn absolutize_path(cwd: &std::path::Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    }
}
