use std::{env, path::PathBuf};

use crate::{
    config::AppConfig,
    error::Result,
    papers::cluster::{
        ClusterLinkage, DEFAULT_FAST_UMAP_COMPONENTS, DEFAULT_FAST_UMAP_NEIGHBORS,
        ReferenceClusterOptions, cluster_reference_manifest,
    },
    papers::extract::ExtractorMode,
    terminal::Verbosity,
};

use super::path_resolution::absolutize_config;

pub async fn cluster_reference_manifest_report(
    config: AppConfig,
    manifest_path: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    cluster_count: usize,
    linkage: ClusterLinkage,
) -> Result<()> {
    let config = absolutize_config(config)?;
    let cwd = env::current_dir()?;
    let manifest_path = manifest_path.unwrap_or_else(|| config.reference_manifest_path.clone());
    let manifest_path = absolutize_path(&cwd, manifest_path);
    let output_dir = output_dir.map(|path| absolutize_path(&cwd, path));
    let verbosity = Verbosity::new(config.verbose, config.debug, config.quiet);
    let report = cluster_reference_manifest(
        &manifest_path,
        &ReferenceClusterOptions {
            provider: config.embedding_provider,
            model: config.embedding_model.clone(),
            base_url: config.embedding_base_url.clone(),
            api_key: config.resolved_embedding_api_key()?,
            page_cutoff: config.page_cutoff,
            extractor: ExtractorMode::Auto,
            pdf_extract_workers: config.pdf_extract_workers,
            cluster_count,
            linkage,
            umap_n_components: DEFAULT_FAST_UMAP_COMPONENTS,
            umap_n_neighbors: DEFAULT_FAST_UMAP_NEIGHBORS,
            output_dir,
        },
        verbosity,
    )
    .await?;

    println!(
        "Clustered {} paper(s) from {} into {} cluster(s) using {} linkage on {} distance after {} reduction",
        report.paper_count,
        report.set_id,
        report.cluster_count,
        report.linkage,
        report.distance_metric,
        report.transform
    );
    println!("ARI={:.4} NMI={:.4}", report.ari, report.nmi);
    println!("Markdown report: {}", report.report_path.display());
    println!("JSON report: {}", report.json_path.display());
    Ok(())
}

fn absolutize_path(cwd: &std::path::Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    }
}
