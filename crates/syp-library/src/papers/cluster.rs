//! Embedding-based clustering analysis for materialized reference test sets.

use std::{
    collections::{BTreeMap, HashMap, hash_map::DefaultHasher},
    fs,
    hash::{Hash, Hasher},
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
use serde::{Deserialize, Serialize};

use crate::{
    error::{AppError, Result},
    llm::{EmbeddingRequest, LlmProvider, LlmUsageSummary, build_embedding_client},
    papers::{
        PaperText, PdfCandidate,
        analysis_text::{
            build_embedding_payload, clean_for_embedding_prose, normalize_text,
            split_prose_into_segments,
        },
        embedding_support::{build_embedding_config, embedding_model_id},
        extract::{ExtractorMode, extract_text_batch},
    },
    terminal::{ProgressTracker, Verbosity, check_for_abort},
    testsets::{CuratedTestSet, load_manifest_from_path, materialized_pdf_path, shared_cache_root},
};

pub const DEFAULT_REFERENCE_CLUSTER_COUNT: usize = 16;
pub const DEFAULT_FAST_UMAP_COMPONENTS: usize = 10;
pub const DEFAULT_FAST_UMAP_NEIGHBORS: usize = 10;
const DEFAULT_OUTPUT_SUBDIR: &str = "rust-clustering";
const REPORT_JSON_FILE: &str = "cluster_tree.json";
const REPORT_MD_FILE: &str = "cluster_tree.md";
const FAST_UMAP_TIMEOUT_SECS: u64 = 120;
const FAST_UMAP_ATTEMPTS: usize = 3;
const FULL_DOCUMENT_PAGE_CUTOFF: u8 = u8::MAX;
const EMBEDDING_STRATEGY: &str = "cleaned-prose-chunked-mean-pool-v1";
const EMBEDDING_BATCH_SIZE: usize = 16;
const MAX_EMBEDDING_CHUNK_CHARS: usize = 4_000;
const EMBEDDING_CACHE_FILE: &str = "reference_embeddings.json";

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
    pub umap_n_components: usize,
    pub umap_n_neighbors: usize,
    pub output_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingComputationSummary {
    pub documents_embedded: usize,
    pub documents_reused: usize,
    pub chunk_count: usize,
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
    pub umap_n_components: usize,
    pub umap_n_neighbors: usize,
    pub paper_count: usize,
    pub requested_cluster_count: usize,
    pub cluster_count: usize,
    pub embedding_strategy: String,
    pub max_chunk_chars: usize,
    pub linkage: String,
    pub distance_metric: String,
    pub ari: f64,
    pub nmi: f64,
    pub generated_at_ms: i64,
    pub embedding_computation: EmbeddingComputationSummary,
    pub embedding_usage: LlmUsageSummary,
    pub documents: Vec<ClusterPaperRecord>,
    pub clusters: Vec<FlatClusterSummary>,
    pub cut_tree: ClusterTreeNode,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedPaper {
    pub paper_id: String,
    pub title: String,
    pub category: String,
    pub subcategory: String,
    pub abstract_excerpt: String,
    pub file_id: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
struct EmbeddingDocument {
    paper_id: String,
    source_text_hash: String,
    chunk_texts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReferenceEmbeddings {
    provider: String,
    model: String,
    #[serde(default)]
    base_url: Option<String>,
    embedding_strategy: String,
    max_chunk_chars: usize,
    documents: Vec<CachedReferenceDocument>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReferenceDocument {
    paper_id: String,
    text_hash: String,
    chunk_count: usize,
    vector: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkingNode {
    pub label: usize,
    pub height: f64,
    pub leaf_indices: Vec<usize>,
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub min_leaf_index: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct ReferenceClusterArtifacts {
    pub report: ReferenceClusterReport,
    pub prepared_papers: Vec<PreparedPaper>,
    pub extracted_papers: Vec<PaperText>,
    pub reduced_embeddings: Vec<Vec<f64>>,
    pub nodes: HashMap<usize, WorkingNode>,
    pub frontier_labels: Vec<usize>,
    pub root_label: usize,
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
    let artifacts = analyze_reference_manifest(manifest_path, options, verbosity).await?;
    write_report_artifacts(&artifacts.report, verbosity)?;
    Ok(artifacts.report)
}

pub(crate) async fn analyze_reference_manifest(
    manifest_path: &Path,
    options: &ReferenceClusterOptions,
    verbosity: Verbosity,
) -> Result<ReferenceClusterArtifacts> {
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
    if options.umap_n_components == 0 {
        return Err(AppError::Validation(
            "umap_n_components must be greater than 0".to_string(),
        ));
    }
    if options.umap_n_neighbors == 0 {
        return Err(AppError::Validation(
            "umap_n_neighbors must be greater than 0".to_string(),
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
        FULL_DOCUMENT_PAGE_CUTOFF,
        options.extractor,
        verbosity.debug_enabled(),
        options.pdf_extract_workers,
        verbosity,
    )
    .await?;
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
    let model_id = embedding_model_id(options.provider, options.model.clone());
    let client = build_embedding_client(&build_embedding_config(
        options.provider,
        options.model.clone(),
        options.base_url.clone(),
        options.api_key.clone(),
    ))?;
    let (normalized, embedding_computation, usage) = embed_reference_documents(
        &prepared,
        &papers,
        client.as_ref(),
        &model_id.provider,
        &model_id.model,
        options.base_url.as_deref(),
        &output_dir,
        verbosity,
    )
    .await?;
    let truth = prepared
        .iter()
        .map(|paper| paper.category.as_str())
        .collect::<Vec<_>>();
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "reducing {} pooled embedding(s) with {} over up to {} attempt(s)",
            prepared.len(),
            fast_umap_transform_name(options.umap_n_components),
            FAST_UMAP_ATTEMPTS
        ),
    );
    let reduced = select_best_fast_umap_reduction(
        normalized,
        &truth,
        options.linkage,
        options.cluster_count,
        options.umap_n_components,
        options.umap_n_neighbors,
        verbosity,
    )
    .await?;
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "building {} agglomerative cluster(s) with {} linkage",
            options.cluster_count,
            options.linkage.as_str()
        ),
    );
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
        transform: fast_umap_transform_name(options.umap_n_components),
        umap_n_components: options.umap_n_components,
        umap_n_neighbors: options.umap_n_neighbors,
        paper_count: prepared.len(),
        requested_cluster_count: options.cluster_count,
        cluster_count: clusters.len(),
        embedding_strategy: EMBEDDING_STRATEGY.to_string(),
        max_chunk_chars: MAX_EMBEDDING_CHUNK_CHARS,
        linkage: options.linkage.as_str().to_string(),
        distance_metric: options.linkage.distance_metric().to_string(),
        ari,
        nmi,
        generated_at_ms: unix_ms()?,
        embedding_computation,
        embedding_usage: usage,
        documents,
        clusters,
        cut_tree,
    };
    Ok(ReferenceClusterArtifacts {
        report,
        prepared_papers: prepared,
        extracted_papers: papers,
        reduced_embeddings: reduced,
        nodes,
        frontier_labels: frontier,
        root_label,
    })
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
            abstract_excerpt: meta.abstract_excerpt.clone(),
            file_id: paper.file_id.clone(),
            path: paper.path.clone(),
        })
        .collect()
}

async fn embed_reference_documents(
    papers: &[PreparedPaper],
    extracted: &[PaperText],
    client: &dyn crate::llm::EmbeddingClient,
    provider: &str,
    model: &str,
    base_url: Option<&str>,
    output_dir: &Path,
    verbosity: Verbosity,
) -> Result<(Vec<Vec<f64>>, EmbeddingComputationSummary, LlmUsageSummary)> {
    let documents = build_embedding_documents(papers, extracted);
    let cache_path = output_dir.join(EMBEDDING_CACHE_FILE);
    if let Some(vectors) =
        load_cached_embeddings(&cache_path, &documents, provider, model, base_url)?
    {
        verbosity.stage_line(
            "reference-cluster",
            format!(
                "reusing {} pooled reference embedding(s) from {}",
                documents.len(),
                cache_path.display()
            ),
        );
        return Ok((
            normalize_embeddings(&vectors),
            EmbeddingComputationSummary {
                documents_embedded: 0,
                documents_reused: documents.len(),
                chunk_count: documents
                    .iter()
                    .map(|document| document.chunk_texts.len())
                    .sum(),
            },
            LlmUsageSummary::default(),
        ));
    }

    let chunk_texts = documents
        .iter()
        .flat_map(|document| document.chunk_texts.iter().cloned())
        .collect::<Vec<_>>();
    verbosity.stage_line(
        "reference-cluster",
        format!(
            "embedding {} cleaned chunk(s) across {} paper(s)",
            chunk_texts.len(),
            documents.len()
        ),
    );

    let mut usage = LlmUsageSummary::default();
    let mut chunk_vectors = Vec::<Vec<f32>>::with_capacity(chunk_texts.len());
    for batch in chunk_texts.chunks(EMBEDDING_BATCH_SIZE) {
        check_for_abort()?;
        let response = client
            .embed(&EmbeddingRequest::from_texts(batch.iter().cloned()))
            .await?;
        if response.embeddings.len() != batch.len() {
            return Err(AppError::Execution(format!(
                "embedding response count {} did not match request count {}",
                response.embeddings.len(),
                batch.len()
            )));
        }
        usage.record_call(&response.metrics);
        chunk_vectors.extend(response.embeddings.into_iter().map(|vector| vector.values));
    }

    let pooled = pool_chunk_vectors(&documents, &chunk_vectors)?;
    write_cached_embeddings(&cache_path, &documents, &pooled, provider, model, base_url)?;
    Ok((
        normalize_embeddings(&pooled),
        EmbeddingComputationSummary {
            documents_embedded: documents.len(),
            documents_reused: 0,
            chunk_count: chunk_texts.len(),
        },
        usage,
    ))
}

fn build_embedding_documents(
    papers: &[PreparedPaper],
    extracted: &[PaperText],
) -> Vec<EmbeddingDocument> {
    papers
        .iter()
        .zip(extracted.iter())
        .map(|(paper, extracted)| {
            let normalized = normalize_text(&extracted.extracted_text);
            let mut embedding_body = clean_for_embedding_prose(&normalized);
            if embedding_body.is_empty() {
                embedding_body =
                    clean_for_embedding_prose(&normalize_text(&paper.abstract_excerpt));
            }

            let source_text = build_embedding_payload(&paper.title, &embedding_body, None);
            let title_prefix = format!("Title: {}\n\nContent:\n", paper.title.trim());
            let body_limit = MAX_EMBEDDING_CHUNK_CHARS
                .saturating_sub(title_prefix.chars().count())
                .max(64);
            let segments = split_prose_into_segments(&embedding_body, body_limit);
            let chunk_texts = if segments.is_empty() {
                vec![build_embedding_payload(
                    &paper.title,
                    if embedding_body.is_empty() {
                        &paper.abstract_excerpt
                    } else {
                        &embedding_body
                    },
                    Some(MAX_EMBEDDING_CHUNK_CHARS),
                )]
            } else {
                segments
                    .into_iter()
                    .map(|segment| {
                        build_embedding_payload(
                            &paper.title,
                            &segment,
                            Some(MAX_EMBEDDING_CHUNK_CHARS),
                        )
                    })
                    .collect()
            };

            EmbeddingDocument {
                paper_id: paper.paper_id.clone(),
                source_text_hash: stable_text_hash(&source_text),
                chunk_texts,
            }
        })
        .collect()
}

fn load_cached_embeddings(
    cache_path: &Path,
    documents: &[EmbeddingDocument],
    provider: &str,
    model: &str,
    base_url: Option<&str>,
) -> Result<Option<Vec<Vec<f32>>>> {
    if !cache_path.is_file() {
        return Ok(None);
    }
    let cached =
        serde_json::from_str::<CachedReferenceEmbeddings>(&fs::read_to_string(cache_path)?)?;
    if cached.provider != provider
        || cached.model != model
        || cached.base_url.as_deref() != base_url
        || cached.embedding_strategy != EMBEDDING_STRATEGY
        || cached.max_chunk_chars != MAX_EMBEDDING_CHUNK_CHARS
        || cached.documents.len() != documents.len()
    {
        return Ok(None);
    }

    let mut vectors = Vec::with_capacity(documents.len());
    for (cached_document, document) in cached.documents.iter().zip(documents.iter()) {
        if cached_document.paper_id != document.paper_id
            || cached_document.text_hash != document.source_text_hash
            || cached_document.chunk_count != document.chunk_texts.len()
        {
            return Ok(None);
        }
        vectors.push(cached_document.vector.clone());
    }
    Ok(Some(vectors))
}

fn write_cached_embeddings(
    cache_path: &Path,
    documents: &[EmbeddingDocument],
    pooled: &[Vec<f32>],
    provider: &str,
    model: &str,
    base_url: Option<&str>,
) -> Result<()> {
    let cached = CachedReferenceEmbeddings {
        provider: provider.to_string(),
        model: model.to_string(),
        base_url: base_url.map(ToOwned::to_owned),
        embedding_strategy: EMBEDDING_STRATEGY.to_string(),
        max_chunk_chars: MAX_EMBEDDING_CHUNK_CHARS,
        documents: documents
            .iter()
            .zip(pooled.iter())
            .map(|(document, vector)| CachedReferenceDocument {
                paper_id: document.paper_id.clone(),
                text_hash: document.source_text_hash.clone(),
                chunk_count: document.chunk_texts.len(),
                vector: vector.clone(),
            })
            .collect(),
    };
    fs::write(
        cache_path,
        serde_json::to_string_pretty(&cached).map_err(AppError::from)?,
    )?;
    Ok(())
}

fn pool_chunk_vectors(
    documents: &[EmbeddingDocument],
    chunk_vectors: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let mut pooled = Vec::with_capacity(documents.len());
    let mut offset = 0usize;
    let mut expected_dims = None::<usize>;

    for document in documents {
        let chunk_count = document.chunk_texts.len();
        let document_vectors = &chunk_vectors[offset..offset + chunk_count];
        if document_vectors.is_empty() {
            return Err(AppError::Execution(format!(
                "document {} produced no chunk vectors",
                document.paper_id
            )));
        }

        let dims = document_vectors[0].len();
        if let Some(expected) = expected_dims {
            if dims != expected {
                return Err(AppError::Execution(format!(
                    "embedding dimensions changed within one clustering run: expected {expected}, found {dims} for {}",
                    document.paper_id
                )));
            }
        } else {
            expected_dims = Some(dims);
        }

        let mut pooled_vector = vec![0.0_f32; dims];
        for vector in document_vectors {
            for (slot, value) in pooled_vector.iter_mut().zip(vector.iter()) {
                *slot += *value;
            }
        }
        let divisor = chunk_count as f32;
        for slot in &mut pooled_vector {
            *slot /= divisor;
        }
        pooled.push(pooled_vector);
        offset += chunk_count;
    }

    if offset != chunk_vectors.len() {
        return Err(AppError::Execution(
            "unused chunk vectors remained after pooling".to_string(),
        ));
    }
    Ok(pooled)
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

fn stable_text_hash(value: &str) -> String {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn fast_umap_transform_name(n_components: usize) -> String {
    format!("fast-umap-{n_components}")
}

async fn reduce_embeddings_with_fast_umap(
    vectors: Vec<Vec<f64>>,
    n_components: usize,
    n_neighbors: usize,
) -> Result<Vec<Vec<f64>>> {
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

    let n_neighbors = n_neighbors.min(vectors.len().saturating_sub(1).max(1));
    let config = UmapConfig {
        n_components,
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

async fn select_best_fast_umap_reduction(
    vectors: Vec<Vec<f64>>,
    truth: &[&str],
    linkage: ClusterLinkage,
    cluster_count: usize,
    umap_n_components: usize,
    umap_n_neighbors: usize,
    verbosity: Verbosity,
) -> Result<Vec<Vec<f64>>> {
    let mut best = None::<(Vec<Vec<f64>>, f64, f64)>;
    let mut progress =
        ProgressTracker::new(verbosity, FAST_UMAP_ATTEMPTS, "fast-umap attempts", true);
    for attempt in 1..=FAST_UMAP_ATTEMPTS {
        verbosity.stage_line(
            "reference-cluster",
            format!(
                "running fast-umap attempt {attempt}/{FAST_UMAP_ATTEMPTS} with {} dimension(s) and {} neighbor(s)",
                umap_n_components,
                umap_n_neighbors
            ),
        );
        let reduced =
            reduce_embeddings_with_fast_umap(vectors.clone(), umap_n_components, umap_n_neighbors)
                .await?;
        let (ari, nmi) = evaluate_reduction_candidate(&reduced, truth, linkage, cluster_count);
        verbosity.stage_line(
            "reference-cluster",
            format!("fast-umap attempt {attempt}/{FAST_UMAP_ATTEMPTS}: ARI={ari:.4} NMI={nmi:.4}"),
        );
        progress.inc(1);
        match &best {
            Some((_, best_ari, best_nmi)) if (ari, nmi) <= (*best_ari, *best_nmi) => {}
            _ => best = Some((reduced, ari, nmi)),
        }
    }
    progress.finish();

    best.map(|(reduced, _, _)| reduced).ok_or_else(|| {
        AppError::Execution("fast-umap did not produce a usable reduction".to_string())
    })
}

fn evaluate_reduction_candidate(
    reduced: &[Vec<f64>],
    truth: &[&str],
    linkage_method: ClusterLinkage,
    cluster_count: usize,
) -> (f64, f64) {
    let mut condensed = condensed_distances(reduced, linkage_method);
    let dendrogram = linkage(
        &mut condensed,
        reduced.len(),
        linkage_method.to_kodama_method(),
    );
    let nodes = build_working_tree(&dendrogram, reduced.len());
    let root_label = reduced.len() + dendrogram.len() - 1;
    let frontier = cut_frontier(root_label, cluster_count, &nodes);
    let members = cluster_members(&frontier, &nodes);
    let mut predicted = vec![0usize; truth.len()];
    for member in members {
        predicted[member.index] = member.cluster_id;
    }
    (
        adjusted_rand_index(truth, &predicted),
        normalized_mutual_information(truth, &predicted),
    )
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
        format!(
            "- UMAP: {} component(s), {} neighbor(s)",
            report.umap_n_components, report.umap_n_neighbors
        ),
        format!("- Embedding strategy: `{}`", report.embedding_strategy),
        format!("- Max chunk chars: {}", report.max_chunk_chars),
        format!("- Papers: {}", report.paper_count),
        format!("- Requested clusters: {}", report.requested_cluster_count),
        format!("- Produced clusters: {}", report.cluster_count),
        format!("- Linkage: `{}`", report.linkage),
        format!("- Distance metric: `{}`", report.distance_metric),
        format!("- Adjusted Rand Index: {:.4}", report.ari),
        format!("- Normalized Mutual Information: {:.4}", report.nmi),
        format!(
            "- Embedding preparation: {} document(s) embedded, {} reused from cache, {} chunk(s) total",
            report.embedding_computation.documents_embedded,
            report.embedding_computation.documents_reused,
            report.embedding_computation.chunk_count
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
        ClusterTreeNode, EmbeddingComputationSummary, LabelCount, ReferenceClusterReport,
        adjusted_rand_index, append_tree_lines, build_working_tree, cut_frontier,
        normalize_embeddings, normalized_mutual_information, render_report_markdown,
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
            umap_n_components: 10,
            umap_n_neighbors: 10,
            paper_count: 4,
            requested_cluster_count: 2,
            cluster_count: 2,
            embedding_strategy: "cleaned-prose-chunked-mean-pool-v1".to_string(),
            max_chunk_chars: 4_000,
            linkage: "ward".to_string(),
            distance_metric: "euclidean".to_string(),
            ari: 0.5,
            nmi: 0.6,
            generated_at_ms: 1,
            embedding_computation: EmbeddingComputationSummary {
                documents_embedded: 0,
                documents_reused: 4,
                chunk_count: 7,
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
        assert!(rendered.contains("- Embedding strategy: `cleaned-prose-chunked-mean-pool-v1`"));
    }
}
