//! Embedding-based clustering analysis for materialized reference test sets.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    panic::AssertUnwindSafe,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use burn::backend::{Autodiff, wgpu::CubeBackend};
use clap::ValueEnum;
use cubecl::wgpu::WgpuRuntime;
use fast_umap::{
    GraphParams, ManifoldParams, Metric as UmapMetric, OptimizationParams, Umap, UmapConfig,
};
use kodama::{Dendrogram, Method, linkage};
use paper_db::{EmbeddingSyncResult, PaperDb};
use serde::{Deserialize, Serialize};

use crate::{
    error::{AppError, Result},
    llm::{LlmProvider, LlmUsageSummary, build_embedding_client},
    papers::{
        PaperText, PdfCandidate,
        embedding_support::{
            PaperDbEmbeddingAdapter, build_embedding_config, embedding_model_id, map_paperdb_error,
            paper_input_from, usage_from_db_metrics,
        },
        extract::{ExtractorMode, extract_text_batch},
    },
    terminal::Verbosity,
    testsets::{CuratedTestSet, load_manifest_from_path, materialized_pdf_path, shared_cache_root},
};

pub const DEFAULT_REFERENCE_CLUSTER_COUNT: usize = 16;
const DEFAULT_OUTPUT_SUBDIR: &str = "rust-clustering";
const REPORT_JSON_FILE: &str = "cluster_tree.json";
const REPORT_MD_FILE: &str = "cluster_tree.md";
const FAST_UMAP_COMPONENTS: usize = 10;
const FAST_UMAP_NEIGHBORS: usize = 10;
const FAST_UMAP_TIMEOUT_SECS: u64 = 120;
const FAST_UMAP_TRANSFORM: &str = "fast-umap-10";

type FastUmapBackend = CubeBackend<WgpuRuntime, f32, i32, u32>;
type FastUmapAutodiffBackend = Autodiff<FastUmapBackend>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum ClusterLinkage {
    Average,
    Complete,
    Single,
    Ward,
}

impl Default for ClusterLinkage {
    fn default() -> Self {
        Self::Average
    }
}

impl ClusterLinkage {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Average => "average",
            Self::Complete => "complete",
            Self::Single => "single",
            Self::Ward => "ward",
        }
    }

    #[must_use]
    fn distance_metric(self) -> &'static str {
        match self {
            Self::Ward => "euclidean",
            Self::Average | Self::Complete | Self::Single => "cosine",
        }
    }

    #[must_use]
    fn to_kodama_method(self) -> Method {
        match self {
            Self::Average => Method::Average,
            Self::Complete => Method::Complete,
            Self::Single => Method::Single,
            Self::Ward => Method::Ward,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReferenceClusterOptions {
    pub provider: LlmProvider,
    pub model: String,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub page_cutoff: u8,
    pub extractor: ExtractorMode,
    pub pdf_extract_workers: usize,
    pub cluster_count: usize,
    pub linkage: ClusterLinkage,
    pub output_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingSyncSummary {
    pub papers_upserted: usize,
    pub embeddings_upserted: usize,
    pub embeddings_skipped: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LabelCount {
    pub label: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClusterPaperRecord {
    pub paper_id: String,
    pub title: String,
    pub category: String,
    pub subcategory: String,
    pub cluster_id: usize,
    pub file_id: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FlatClusterSummary {
    pub cluster_id: usize,
    pub node_id: String,
    pub paper_count: usize,
    pub category_mix: Vec<LabelCount>,
    pub subcategory_mix: Vec<LabelCount>,
    pub representative_titles: Vec<String>,
    pub papers: Vec<ClusterPaperRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClusterTreeNode {
    pub node_id: String,
    pub node_type: String,
    pub height: f64,
    pub paper_count: usize,
    pub category_mix: Vec<LabelCount>,
    pub subcategory_mix: Vec<LabelCount>,
    pub representative_titles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub papers: Vec<ClusterPaperRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<ClusterTreeNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceClusterReport {
    pub manifest_path: PathBuf,
    pub output_dir: PathBuf,
    pub report_path: PathBuf,
    pub json_path: PathBuf,
    pub set_id: String,
    pub provider: String,
    pub model: String,
    pub transform: String,
    pub paper_count: usize,
    pub requested_cluster_count: usize,
    pub cluster_count: usize,
    pub linkage: String,
    pub distance_metric: String,
    pub ari: f64,
    pub nmi: f64,
    pub generated_at_ms: i64,
    pub embedding_sync: EmbeddingSyncSummary,
    pub embedding_usage: LlmUsageSummary,
    pub documents: Vec<ClusterPaperRecord>,
    pub clusters: Vec<FlatClusterSummary>,
    pub cut_tree: ClusterTreeNode,
}

#[derive(Debug, Clone)]
struct PreparedPaper {
    paper_id: String,
    title: String,
    category: String,
    subcategory: String,
    file_id: String,
    path: PathBuf,
}

#[derive(Debug, Clone)]
struct WorkingNode {
    label: usize,
    height: f64,
    leaf_indices: Vec<usize>,
    left: Option<usize>,
    right: Option<usize>,
    min_leaf_index: usize,
}

#[derive(Debug, Clone, Copy)]
struct ClusterMember {
    index: usize,
    cluster_id: usize,
}

/// Runs embedding-based clustering against a materialized curated test set and
/// writes JSON/Markdown report artifacts.
///
/// # Errors
/// Returns an error when the manifest cannot be loaded, materialized PDFs are
/// missing, extraction fails, embeddings cannot be cached or loaded, or the
/// clustering report cannot be written.
pub async fn cluster_reference_manifest(
    manifest_path: &Path,
    options: &ReferenceClusterOptions,
    verbosity: Verbosity,
) -> Result<ReferenceClusterReport> {
    if options.page_cutoff == 0 {
        return Err(AppError::Validation(
            "page_cutoff must be greater than 0".to_string(),
        ));
    }
    if options.pdf_extract_workers == 0 {
        return Err(AppError::Validation(
            "pdf_extract_workers must be greater than 0".to_string(),
        ));
    }
    if options.cluster_count == 0 {
        return Err(AppError::Validation(
            "cluster_count must be greater than 0".to_string(),
        ));
    }

    verbosity.stage_line(
        "reference-cluster",
        format!("loading manifest {}", manifest_path.display()),
    );
    let manifest = load_manifest_from_path(manifest_path)?;
    if manifest.papers.len() < 2 {
        return Err(AppError::Validation(format!(
            "reference clustering requires at least 2 papers, found {}",
            manifest.papers.len()
        )));
    }

    let output_dir = match options.output_dir.as_ref() {
        Some(path) => path.clone(),
        None => default_output_dir(&manifest, options)?,
    };
    fs::create_dir_all(&output_dir)?;
    let report_path = output_dir.join(REPORT_MD_FILE);
    let json_path = output_dir.join(REPORT_JSON_FILE);

    let candidates = materialized_candidates(&manifest, manifest_path)?;
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "extracting {} materialized pdf(s) from {}",
            candidates.len(),
            manifest.set_id
        ),
    );
    let (papers, failures) = extract_text_batch(
        &candidates,
        options.page_cutoff,
        options.extractor,
        verbosity.debug_enabled(),
        options.pdf_extract_workers,
        verbosity,
    )
    .await;
    if !failures.is_empty() {
        let summary = failures
            .into_iter()
            .map(|(path, reason)| format!("{} ({reason})", path.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(AppError::Execution(format!(
            "failed to extract reference clustering inputs: {summary}"
        )));
    }

    let prepared = prepared_papers(&manifest, &papers);
    let db = PaperDb::open_default().map_err(map_paperdb_error)?;
    let model_id = embedding_model_id(options.provider, options.model.clone());
    let client = build_embedding_client(&build_embedding_config(
        options.provider,
        options.model.clone(),
        options.base_url.clone(),
        options.api_key.clone(),
    ))?;
    let adapter = PaperDbEmbeddingAdapter {
        inner: client.as_ref(),
    };
    let paper_inputs = papers.iter().map(paper_input_from).collect::<Vec<_>>();
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "syncing {} embedding row(s) into {}:{}",
            paper_inputs.len(),
            model_id.provider,
            model_id.model
        ),
    );
    let sync_result = db
        .sync_embeddings(&paper_inputs, &adapter, &model_id)
        .await
        .map_err(map_paperdb_error)?;
    let usage = usage_from_db_metrics(sync_result.metrics.as_ref());
    let embeddings = load_embeddings(&db, &prepared, &model_id)?;
    let normalized = normalize_embeddings(&embeddings);
    let reduced = reduce_embeddings_with_fast_umap(normalized).await?;
    let mut condensed = condensed_distances(&reduced, options.linkage);
    let dendrogram = linkage(
        &mut condensed,
        reduced.len(),
        options.linkage.to_kodama_method(),
    );
    let nodes = build_working_tree(&dendrogram, reduced.len());
    let root_label = reduced.len() + dendrogram.len() - 1;
    let frontier = cut_frontier(root_label, options.cluster_count, &nodes);
    let members = cluster_members(&frontier, &nodes);
    let documents = build_document_records(&prepared, &members);
    let clusters = build_cluster_summaries(&frontier, &nodes, &prepared, &reduced);
    let cluster_id_by_label = clusters
        .iter()
        .map(|cluster| (label_from_node_id(&cluster.node_id), cluster.cluster_id))
        .collect::<HashMap<_, _>>();
    let cut_tree = build_cut_tree_report(
        root_label,
        &nodes,
        &cluster_id_by_label,
        &prepared,
        &reduced,
        true,
    );
    let truth = prepared
        .iter()
        .map(|paper| paper.category.as_str())
        .collect::<Vec<_>>();
    let predicted = documents
        .iter()
        .map(|doc| doc.cluster_id)
        .collect::<Vec<_>>();
    let ari = adjusted_rand_index(&truth, &predicted);
    let nmi = normalized_mutual_information(&truth, &predicted);
    let report = ReferenceClusterReport {
        manifest_path: manifest_path.to_path_buf(),
        output_dir: output_dir.clone(),
        report_path: report_path.clone(),
        json_path: json_path.clone(),
        set_id: manifest.set_id,
        provider: model_id.provider,
        model: model_id.model,
        transform: FAST_UMAP_TRANSFORM.to_string(),
        paper_count: prepared.len(),
        requested_cluster_count: options.cluster_count,
        cluster_count: clusters.len(),
        linkage: options.linkage.as_str().to_string(),
        distance_metric: options.linkage.distance_metric().to_string(),
        ari,
        nmi,
        generated_at_ms: unix_ms()?,
        embedding_sync: EmbeddingSyncSummary::from_sync_result(&sync_result),
        embedding_usage: usage,
        documents,
        clusters,
        cut_tree,
    };
    write_report_artifacts(&report, verbosity)?;
    Ok(report)
}

impl EmbeddingSyncSummary {
    fn from_sync_result(result: &EmbeddingSyncResult) -> Self {
        Self {
            papers_upserted: result.papers_upserted,
            embeddings_upserted: result.embeddings_upserted,
            embeddings_skipped: result.embeddings_skipped,
        }
    }
}

fn default_output_dir(
    manifest: &CuratedTestSet,
    options: &ReferenceClusterOptions,
) -> Result<PathBuf> {
    Ok(shared_cache_root()?
        .join(&manifest.set_id)
        .join(DEFAULT_OUTPUT_SUBDIR)
        .join(format!(
            "{}__{}",
            slugify_path_segment(provider_name(options.provider)),
            slugify_path_segment(&options.model)
        )))
}

fn materialized_candidates(
    manifest: &CuratedTestSet,
    manifest_path: &Path,
) -> Result<Vec<PdfCandidate>> {
    let mut candidates = Vec::with_capacity(manifest.papers.len());
    for paper in &manifest.papers {
        let path = materialized_pdf_path(&manifest.set_id, &paper.paper_id)?;
        let metadata = fs::metadata(&path).map_err(|err| {
            AppError::Execution(format!(
                "missing materialized pdf for {} at {}: {}. run `uv run --project python paperfetch materialize {}` first",
                paper.paper_id,
                path.display(),
                err,
                manifest_path.display()
            ))
        })?;
        candidates.push(PdfCandidate {
            path,
            size_bytes: metadata.len(),
        });
    }
    Ok(candidates)
}

fn prepared_papers(manifest: &CuratedTestSet, papers: &[PaperText]) -> Vec<PreparedPaper> {
    manifest
        .papers
        .iter()
        .zip(papers.iter())
        .map(|(meta, paper)| PreparedPaper {
            paper_id: meta.paper_id.clone(),
            title: meta.title.clone(),
            category: meta.category.clone(),
            subcategory: meta.subcategory.clone(),
            file_id: paper.file_id.clone(),
            path: paper.path.clone(),
        })
        .collect()
}

fn load_embeddings(
    db: &PaperDb,
    papers: &[PreparedPaper],
    model_id: &paper_db::EmbeddingModelId,
) -> Result<Vec<Vec<f32>>> {
    let mut embeddings = Vec::with_capacity(papers.len());
    let mut expected_dims = None::<usize>;
    for paper in papers {
        let record = db
            .get_embedding(&paper.file_id, &model_id.provider, &model_id.model)
            .map_err(map_paperdb_error)?
            .ok_or_else(|| {
                AppError::Execution(format!(
                    "missing cached embedding for clustered paper {}",
                    paper.paper_id
                ))
            })?;
        if let Some(dimensions) = expected_dims {
            if record.dimensions != dimensions {
                return Err(AppError::Execution(format!(
                    "embedding dimensions changed within one clustering run: expected {dimensions}, found {} for {}",
                    record.dimensions, paper.paper_id
                )));
            }
        } else {
            expected_dims = Some(record.dimensions);
        }
        embeddings.push(record.embedding);
    }
    Ok(embeddings)
}

fn normalize_embeddings(vectors: &[Vec<f32>]) -> Vec<Vec<f64>> {
    vectors
        .iter()
        .map(|vector| {
            let norm = vector
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>()
                .sqrt();
            if norm == 0.0 {
                return vec![0.0; vector.len()];
            }
            vector
                .iter()
                .map(|value| f64::from(*value) / norm)
                .collect::<Vec<_>>()
        })
        .collect()
}

async fn reduce_embeddings_with_fast_umap(vectors: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    if vectors.len() < 2 {
        return Err(AppError::Validation(
            "fast-umap reduction requires at least 2 embeddings".to_string(),
        ));
    }
    let feature_count = vectors.first().map_or(0, Vec::len);
    if feature_count == 0 {
        return Err(AppError::Validation(
            "fast-umap reduction requires embeddings with at least one dimension".to_string(),
        ));
    }
    if vectors.iter().any(|vector| vector.len() != feature_count) {
        return Err(AppError::Validation(
            "fast-umap reduction requires embeddings with consistent dimensions".to_string(),
        ));
    }

    let n_neighbors = FAST_UMAP_NEIGHBORS.min(vectors.len().saturating_sub(1).max(1));
    let config = UmapConfig {
        n_components: FAST_UMAP_COMPONENTS,
        manifold: ManifoldParams {
            min_dist: 0.0,
            ..Default::default()
        },
        graph: GraphParams {
            n_neighbors,
            metric: UmapMetric::Cosine,
            ..Default::default()
        },
        optimization: OptimizationParams {
            timeout: Some(FAST_UMAP_TIMEOUT_SECS),
            ..Default::default()
        },
        ..Default::default()
    };

    tokio::task::spawn_blocking(move || {
        std::panic::catch_unwind(AssertUnwindSafe(|| {
            let umap = Umap::<FastUmapAutodiffBackend>::new(config);
            umap.fit(vectors, None::<Vec<String>>).into_embedding()
        }))
        .map_err(panic_to_app_error)
    })
    .await
    .map_err(|err| AppError::Execution(format!("fast-umap task failed: {err}")))?
}

fn condensed_distances(vectors: &[Vec<f64>], linkage: ClusterLinkage) -> Vec<f64> {
    let mut condensed = Vec::with_capacity(condensed_len(vectors.len()));
    for row in 0..vectors.len().saturating_sub(1) {
        for col in row + 1..vectors.len() {
            condensed.push(match linkage.distance_metric() {
                "euclidean" => euclidean_distance(&vectors[row], &vectors[col]),
                _ => cosine_distance(&vectors[row], &vectors[col]),
            });
        }
    }
    condensed
}

fn condensed_len(sample_count: usize) -> usize {
    sample_count.saturating_mul(sample_count.saturating_sub(1)) / 2
}

fn euclidean_distance(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| {
            let delta = a - b;
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

fn cosine_distance(left: &[f64], right: &[f64]) -> f64 {
    let similarity = left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .clamp(-1.0, 1.0);
    1.0 - similarity
}

fn build_working_tree(
    dendrogram: &Dendrogram<f64>,
    paper_count: usize,
) -> HashMap<usize, WorkingNode> {
    let mut nodes = HashMap::with_capacity(paper_count.saturating_mul(2));
    for index in 0..paper_count {
        nodes.insert(
            index,
            WorkingNode {
                label: index,
                height: 0.0,
                leaf_indices: vec![index],
                left: None,
                right: None,
                min_leaf_index: index,
            },
        );
    }

    for (step_index, step) in dendrogram.steps().iter().enumerate() {
        let label = paper_count + step_index;
        let left = nodes
            .get(&step.cluster1)
            .expect("left cluster should exist")
            .leaf_indices
            .clone();
        let right = nodes
            .get(&step.cluster2)
            .expect("right cluster should exist")
            .leaf_indices
            .clone();
        let mut leaf_indices = Vec::with_capacity(left.len() + right.len());
        leaf_indices.extend_from_slice(&left);
        leaf_indices.extend_from_slice(&right);
        leaf_indices.sort_unstable();
        let min_leaf_index = *leaf_indices
            .first()
            .expect("merged cluster should have at least one observation");
        nodes.insert(
            label,
            WorkingNode {
                label,
                height: step.dissimilarity,
                leaf_indices,
                left: Some(step.cluster1),
                right: Some(step.cluster2),
                min_leaf_index,
            },
        );
    }
    nodes
}

fn cut_frontier(
    root_label: usize,
    requested: usize,
    nodes: &HashMap<usize, WorkingNode>,
) -> Vec<usize> {
    let mut frontier = vec![root_label];
    let target = requested.max(1);
    while frontier.len() < target {
        let Some((split_index, split_label)) = frontier
            .iter()
            .enumerate()
            .filter_map(|(index, label)| {
                let node = nodes.get(label)?;
                node.left
                    .map(|_| (index, *label, node.height, node.min_leaf_index))
            })
            .max_by(|left, right| {
                left.2
                    .total_cmp(&right.2)
                    .then_with(|| right.3.cmp(&left.3))
            })
            .map(|(index, label, _, _)| (index, label))
        else {
            break;
        };
        let node = nodes
            .get(&split_label)
            .expect("frontier node should exist while cutting");
        let left = node.left.expect("splittable node should have left child");
        let right = node.right.expect("splittable node should have right child");
        frontier.remove(split_index);
        frontier.push(left);
        frontier.push(right);
    }
    frontier.sort_by_key(|label| {
        nodes
            .get(label)
            .expect("frontier label should exist")
            .min_leaf_index
    });
    frontier
}

fn cluster_members(frontier: &[usize], nodes: &HashMap<usize, WorkingNode>) -> Vec<ClusterMember> {
    let mut members = Vec::new();
    for (cluster_offset, label) in frontier.iter().enumerate() {
        let cluster_id = cluster_offset + 1;
        let node = nodes
            .get(label)
            .expect("frontier node should exist while assigning members");
        members.extend(
            node.leaf_indices
                .iter()
                .copied()
                .map(|index| ClusterMember { index, cluster_id }),
        );
    }
    members.sort_by_key(|member| member.index);
    members
}

fn build_document_records(
    papers: &[PreparedPaper],
    members: &[ClusterMember],
) -> Vec<ClusterPaperRecord> {
    papers
        .iter()
        .zip(members.iter())
        .map(|(paper, member)| ClusterPaperRecord {
            paper_id: paper.paper_id.clone(),
            title: paper.title.clone(),
            category: paper.category.clone(),
            subcategory: paper.subcategory.clone(),
            cluster_id: member.cluster_id,
            file_id: paper.file_id.clone(),
            path: paper.path.clone(),
        })
        .collect()
}

fn build_cluster_summaries(
    frontier: &[usize],
    nodes: &HashMap<usize, WorkingNode>,
    papers: &[PreparedPaper],
    embeddings: &[Vec<f64>],
) -> Vec<FlatClusterSummary> {
    frontier
        .iter()
        .enumerate()
        .map(|(cluster_offset, label)| {
            let cluster_id = cluster_offset + 1;
            let node = nodes
                .get(label)
                .expect("frontier node should exist while building summaries");
            FlatClusterSummary {
                cluster_id,
                node_id: format!("node-{}", node.label),
                paper_count: node.leaf_indices.len(),
                category_mix: label_counts(node, papers, |paper| &paper.category),
                subcategory_mix: label_counts(node, papers, |paper| &paper.subcategory),
                representative_titles: representative_titles(node, papers, embeddings),
                papers: node
                    .leaf_indices
                    .iter()
                    .map(|index| ClusterPaperRecord {
                        paper_id: papers[*index].paper_id.clone(),
                        title: papers[*index].title.clone(),
                        category: papers[*index].category.clone(),
                        subcategory: papers[*index].subcategory.clone(),
                        cluster_id,
                        file_id: papers[*index].file_id.clone(),
                        path: papers[*index].path.clone(),
                    })
                    .collect(),
            }
        })
        .collect()
}

fn build_cut_tree_report(
    label: usize,
    nodes: &HashMap<usize, WorkingNode>,
    cluster_id_by_label: &HashMap<usize, usize>,
    papers: &[PreparedPaper],
    embeddings: &[Vec<f64>],
    is_root: bool,
) -> ClusterTreeNode {
    let node = nodes
        .get(&label)
        .expect("cut tree node should exist while rendering");
    if let Some(cluster_id) = cluster_id_by_label.get(&label).copied() {
        return ClusterTreeNode {
            node_id: format!("node-{label}"),
            node_type: "cluster".to_string(),
            height: node.height,
            paper_count: node.leaf_indices.len(),
            category_mix: label_counts(node, papers, |paper| &paper.category),
            subcategory_mix: label_counts(node, papers, |paper| &paper.subcategory),
            representative_titles: representative_titles(node, papers, embeddings),
            cluster_id: Some(cluster_id),
            papers: node
                .leaf_indices
                .iter()
                .map(|index| ClusterPaperRecord {
                    paper_id: papers[*index].paper_id.clone(),
                    title: papers[*index].title.clone(),
                    category: papers[*index].category.clone(),
                    subcategory: papers[*index].subcategory.clone(),
                    cluster_id,
                    file_id: papers[*index].file_id.clone(),
                    path: papers[*index].path.clone(),
                })
                .collect(),
            children: Vec::new(),
        };
    }

    let mut children = Vec::new();
    if let Some(left) = node.left {
        children.push(build_cut_tree_report(
            left,
            nodes,
            cluster_id_by_label,
            papers,
            embeddings,
            false,
        ));
    }
    if let Some(right) = node.right {
        children.push(build_cut_tree_report(
            right,
            nodes,
            cluster_id_by_label,
            papers,
            embeddings,
            false,
        ));
    }
    ClusterTreeNode {
        node_id: format!("node-{label}"),
        node_type: if is_root {
            "root".to_string()
        } else {
            "merge".to_string()
        },
        height: node.height,
        paper_count: node.leaf_indices.len(),
        category_mix: label_counts(node, papers, |paper| &paper.category),
        subcategory_mix: label_counts(node, papers, |paper| &paper.subcategory),
        representative_titles: representative_titles(node, papers, embeddings),
        cluster_id: None,
        papers: Vec::new(),
        children,
    }
}

fn label_counts<F>(node: &WorkingNode, papers: &[PreparedPaper], accessor: F) -> Vec<LabelCount>
where
    F: Fn(&PreparedPaper) -> &str,
{
    let mut counts = BTreeMap::<String, usize>::new();
    for index in &node.leaf_indices {
        *counts
            .entry(accessor(&papers[*index]).to_string())
            .or_default() += 1;
    }
    let mut labels = counts
        .into_iter()
        .map(|(label, count)| LabelCount { label, count })
        .collect::<Vec<_>>();
    labels.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| left.label.cmp(&right.label))
    });
    labels
}

fn representative_titles(
    node: &WorkingNode,
    papers: &[PreparedPaper],
    embeddings: &[Vec<f64>],
) -> Vec<String> {
    let centroid = node
        .leaf_indices
        .iter()
        .fold(vec![0.0; embeddings[0].len()], |mut acc, index| {
            for (slot, value) in acc.iter_mut().zip(embeddings[*index].iter()) {
                *slot += *value;
            }
            acc
        })
        .into_iter()
        .map(|value| value / node.leaf_indices.len() as f64)
        .collect::<Vec<_>>();

    let mut ranked = node
        .leaf_indices
        .iter()
        .map(|index| {
            (
                euclidean_distance(&embeddings[*index], &centroid),
                &papers[*index].title,
                &papers[*index].paper_id,
            )
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(right.1))
            .then_with(|| left.2.cmp(right.2))
    });
    ranked
        .into_iter()
        .take(5)
        .map(|(_, title, _)| title.clone())
        .collect()
}

fn label_from_node_id(node_id: &str) -> usize {
    node_id
        .trim_start_matches("node-")
        .parse::<usize>()
        .expect("node id should contain a numeric suffix")
}

fn adjusted_rand_index(truth: &[&str], predicted: &[usize]) -> f64 {
    if truth.len() != predicted.len() || truth.len() < 2 {
        return 0.0;
    }
    let contingency = contingency_table(truth, predicted);
    let n = truth.len() as f64;
    let sum_pairs = contingency
        .cell_counts
        .values()
        .map(|count| choose2(*count as f64))
        .sum::<f64>();
    let sum_truth = contingency
        .truth_totals
        .values()
        .map(|count| choose2(*count as f64))
        .sum::<f64>();
    let sum_predicted = contingency
        .predicted_totals
        .values()
        .map(|count| choose2(*count as f64))
        .sum::<f64>();
    let total_pairs = choose2(n);
    if total_pairs == 0.0 {
        return 0.0;
    }
    let expected = (sum_truth * sum_predicted) / total_pairs;
    let max_index = 0.5 * (sum_truth + sum_predicted);
    let denominator = max_index - expected;
    if denominator.abs() < f64::EPSILON {
        return 1.0;
    }
    (sum_pairs - expected) / denominator
}

fn normalized_mutual_information(truth: &[&str], predicted: &[usize]) -> f64 {
    if truth.len() != predicted.len() || truth.is_empty() {
        return 0.0;
    }
    let contingency = contingency_table(truth, predicted);
    let n = truth.len() as f64;
    let mutual_information = contingency
        .cell_counts
        .iter()
        .map(|((truth_label, predicted_label), count)| {
            let truth_total = *contingency
                .truth_totals
                .get(truth_label)
                .expect("truth marginal should exist") as f64;
            let predicted_total = *contingency
                .predicted_totals
                .get(predicted_label)
                .expect("predicted marginal should exist") as f64;
            let count = *count as f64;
            if count == 0.0 {
                0.0
            } else {
                let p_ij = count / n;
                p_ij * ((count * n) / (truth_total * predicted_total)).ln()
            }
        })
        .sum::<f64>();
    let truth_entropy = entropy(&contingency.truth_totals, n);
    let predicted_entropy = entropy(&contingency.predicted_totals, n);
    let denominator = 0.5 * (truth_entropy + predicted_entropy);
    if denominator.abs() < f64::EPSILON {
        return 1.0;
    }
    mutual_information / denominator
}

fn entropy<T>(counts: &BTreeMap<T, usize>, total: f64) -> f64
where
    T: Ord,
{
    counts
        .values()
        .map(|count| *count as f64 / total)
        .filter(|probability| *probability > 0.0)
        .map(|probability| -probability * probability.ln())
        .sum::<f64>()
}

fn choose2(value: f64) -> f64 {
    if value < 2.0 {
        0.0
    } else {
        value * (value - 1.0) / 2.0
    }
}

struct ContingencyTable {
    cell_counts: BTreeMap<(String, usize), usize>,
    truth_totals: BTreeMap<String, usize>,
    predicted_totals: BTreeMap<usize, usize>,
}

fn contingency_table(truth: &[&str], predicted: &[usize]) -> ContingencyTable {
    let mut cell_counts = BTreeMap::<(String, usize), usize>::new();
    let mut truth_totals = BTreeMap::<String, usize>::new();
    let mut predicted_totals = BTreeMap::<usize, usize>::new();
    for (truth_label, predicted_label) in truth.iter().zip(predicted.iter()) {
        *cell_counts
            .entry(((*truth_label).to_string(), *predicted_label))
            .or_default() += 1;
        *truth_totals.entry((*truth_label).to_string()).or_default() += 1;
        *predicted_totals.entry(*predicted_label).or_default() += 1;
    }
    ContingencyTable {
        cell_counts,
        truth_totals,
        predicted_totals,
    }
}

fn write_report_artifacts(report: &ReferenceClusterReport, verbosity: Verbosity) -> Result<()> {
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "writing report artifacts to {}",
            report.output_dir.display()
        ),
    );
    fs::write(
        &report.json_path,
        serde_json::to_string_pretty(report).map_err(AppError::from)?,
    )?;
    fs::write(&report.report_path, render_report_markdown(report))?;
    Ok(())
}

fn render_report_markdown(report: &ReferenceClusterReport) -> String {
    let mut lines = vec![
        "# Rust Embedding Cluster Report".to_string(),
        String::new(),
        format!("- Manifest: `{}`", report.manifest_path.display()),
        format!("- Test set: `{}`", report.set_id),
        format!("- Embedding provider: `{}`", report.provider),
        format!("- Embedding model: `{}`", report.model),
        format!("- Transform: `{}`", report.transform),
        format!("- Papers: {}", report.paper_count),
        format!("- Requested clusters: {}", report.requested_cluster_count),
        format!("- Produced clusters: {}", report.cluster_count),
        format!("- Linkage: `{}`", report.linkage),
        format!("- Distance metric: `{}`", report.distance_metric),
        format!("- Adjusted Rand Index: {:.4}", report.ari),
        format!("- Normalized Mutual Information: {:.4}", report.nmi),
        format!(
            "- Embedding cache: {} upserted, {} reused",
            report.embedding_sync.embeddings_upserted, report.embedding_sync.embeddings_skipped
        ),
        String::new(),
        "## Flat Clusters".to_string(),
        String::new(),
    ];

    for cluster in &report.clusters {
        lines.push(format!("### Cluster {}", cluster.cluster_id));
        lines.push(String::new());
        lines.push(format!("- Papers: {}", cluster.paper_count));
        lines.push(format!(
            "- Categories: {}",
            render_label_counts(&cluster.category_mix)
        ));
        lines.push(format!(
            "- Subcategories: {}",
            render_label_counts(&cluster.subcategory_mix)
        ));
        if !cluster.representative_titles.is_empty() {
            lines.push("- Representative titles:".to_string());
            lines.extend(
                cluster
                    .representative_titles
                    .iter()
                    .map(|title| format!("  - {title}")),
            );
        }
        lines.push("- Papers:".to_string());
        lines.extend(cluster.papers.iter().map(|paper| {
            format!(
                "  - {} ({}/{})",
                paper.title, paper.category, paper.subcategory
            )
        }));
        lines.push(String::new());
    }

    lines.push("## Cut Tree".to_string());
    lines.push(String::new());
    append_tree_lines(&mut lines, &report.cut_tree, 0);
    lines.push(String::new());
    lines.join("\n")
}

fn render_label_counts(counts: &[LabelCount]) -> String {
    if counts.is_empty() {
        return "none".to_string();
    }
    counts
        .iter()
        .map(|entry| format!("{} ({})", entry.label, entry.count))
        .collect::<Vec<_>>()
        .join(", ")
}

fn append_tree_lines(lines: &mut Vec<String>, node: &ClusterTreeNode, depth: usize) {
    let indent = "  ".repeat(depth);
    let label = match node.cluster_id {
        Some(cluster_id) => format!("Cluster {cluster_id}"),
        None if node.node_type == "root" => "Root".to_string(),
        None => format!("Merge {}", node.node_id),
    };
    lines.push(format!(
        "{indent}- {label} [{} paper(s), height {:.4}]",
        node.paper_count, node.height
    ));
    lines.push(format!(
        "{indent}  categories: {}",
        render_label_counts(&node.category_mix)
    ));
    if !node.representative_titles.is_empty() {
        lines.push(format!(
            "{indent}  sample titles: {}",
            node.representative_titles.join(" | ")
        ));
    }
    for child in &node.children {
        append_tree_lines(lines, child, depth + 1);
    }
}

fn slugify_path_segment(input: &str) -> String {
    let mut slug = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            slug.push(ch);
        } else {
            slug.push('-');
        }
    }
    slug.trim_matches('-').to_string()
}

fn unix_ms() -> Result<i64> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| AppError::Execution(format!("system clock error: {err}")))?;
    i64::try_from(duration.as_millis())
        .map_err(|_| AppError::Execution("timestamp exceeded i64 range".to_string()))
}

fn provider_name(provider: LlmProvider) -> &'static str {
    match provider {
        LlmProvider::Openai => "openai",
        LlmProvider::Ollama => "ollama",
        LlmProvider::Gemini => "gemini",
    }
}

fn panic_to_app_error(payload: Box<dyn std::any::Any + Send>) -> AppError {
    let reason = if let Some(message) = payload.downcast_ref::<&'static str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    };
    AppError::Execution(format!("fast-umap panicked: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::{
        ClusterTreeNode, LabelCount, ReferenceClusterReport, adjusted_rand_index,
        append_tree_lines, build_working_tree, cut_frontier, normalize_embeddings,
        normalized_mutual_information, render_report_markdown,
    };
    use kodama::{Method, linkage};
    use std::path::PathBuf;

    #[test]
    fn ari_and_nmi_are_one_for_equivalent_clusterings() {
        let truth = ["cs", "cs", "math", "math"];
        let predicted = [2, 2, 1, 1];
        assert!((adjusted_rand_index(&truth, &predicted) - 1.0).abs() < 1e-9);
        assert!((normalized_mutual_information(&truth, &predicted) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn frontier_cut_expands_highest_merges_until_target_count() {
        let vectors = normalize_embeddings(&[
            vec![1.0_f32, 0.0],
            vec![0.9, 0.1],
            vec![0.0, 1.0],
            vec![0.1, 0.9],
        ]);
        let mut condensed = Vec::new();
        for row in 0..vectors.len() - 1 {
            for col in row + 1..vectors.len() {
                condensed.push(super::cosine_distance(&vectors[row], &vectors[col]));
            }
        }
        let dendrogram = linkage(&mut condensed, vectors.len(), Method::Average);
        let nodes = build_working_tree(&dendrogram, vectors.len());
        let root = vectors.len() + dendrogram.len() - 1;
        let frontier = cut_frontier(root, 2, &nodes);
        assert_eq!(frontier.len(), 2);
        let labels = frontier
            .iter()
            .map(|label| nodes.get(label).expect("node").leaf_indices.clone())
            .collect::<Vec<_>>();
        assert!(labels.contains(&vec![0, 1]));
        assert!(labels.contains(&vec![2, 3]));
    }

    #[test]
    fn tree_markdown_includes_cluster_and_root_lines() {
        let tree = ClusterTreeNode {
            node_id: "node-6".to_string(),
            node_type: "root".to_string(),
            height: 0.8,
            paper_count: 4,
            category_mix: vec![LabelCount {
                label: "Computer Science".to_string(),
                count: 4,
            }],
            subcategory_mix: Vec::new(),
            representative_titles: vec!["Root sample".to_string()],
            cluster_id: None,
            papers: Vec::new(),
            children: vec![ClusterTreeNode {
                node_id: "node-4".to_string(),
                node_type: "cluster".to_string(),
                height: 0.2,
                paper_count: 2,
                category_mix: vec![LabelCount {
                    label: "Computer Science".to_string(),
                    count: 2,
                }],
                subcategory_mix: Vec::new(),
                representative_titles: vec!["Paper A".to_string()],
                cluster_id: Some(1),
                papers: Vec::new(),
                children: Vec::new(),
            }],
        };
        let mut lines = Vec::new();
        append_tree_lines(&mut lines, &tree, 0);
        let rendered = lines.join("\n");
        assert!(rendered.contains("Root [4 paper(s), height 0.8000]"));
        assert!(rendered.contains("Cluster 1 [2 paper(s), height 0.2000]"));
        assert!(rendered.contains("sample titles: Root sample"));
    }

    #[test]
    fn report_markdown_includes_transform_metadata() {
        let report = ReferenceClusterReport {
            manifest_path: PathBuf::from("assets/testsets/demo.toml"),
            output_dir: PathBuf::from("/tmp/out"),
            report_path: PathBuf::from("/tmp/out/cluster_tree.md"),
            json_path: PathBuf::from("/tmp/out/cluster_tree.json"),
            set_id: "demo".to_string(),
            provider: "openai".to_string(),
            model: "text-embedding-3-large".to_string(),
            transform: "fast-umap-10".to_string(),
            paper_count: 4,
            requested_cluster_count: 2,
            cluster_count: 2,
            linkage: "ward".to_string(),
            distance_metric: "euclidean".to_string(),
            ari: 0.5,
            nmi: 0.6,
            generated_at_ms: 1,
            embedding_sync: super::EmbeddingSyncSummary {
                papers_upserted: 0,
                embeddings_upserted: 0,
                embeddings_skipped: 4,
            },
            embedding_usage: Default::default(),
            documents: Vec::new(),
            clusters: Vec::new(),
            cut_tree: ClusterTreeNode {
                node_id: "node-6".to_string(),
                node_type: "root".to_string(),
                height: 0.0,
                paper_count: 4,
                category_mix: Vec::new(),
                subcategory_mix: Vec::new(),
                representative_titles: Vec::new(),
                cluster_id: None,
                papers: Vec::new(),
                children: Vec::new(),
            },
        };

        let rendered = render_report_markdown(&report);
        assert!(rendered.contains("- Transform: `fast-umap-10`"));
    }
}
