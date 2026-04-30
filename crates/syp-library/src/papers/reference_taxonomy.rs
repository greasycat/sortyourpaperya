//! Keyword-based taxonomy generation over the reference clustering pipeline.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    error::{AppError, Result},
    llm::{
        ChatConfig, JsonResponseSchema, LlmClient, LlmProvider, LlmUsageSummary, build_client,
        call_json_with_retry,
    },
    papers::{
        PaperText,
        analysis_text::normalize_text,
        cluster::{
            ClusterLinkage, EmbeddingComputationSummary, PreparedPaper, ReferenceClusterOptions,
            analyze_extracted_papers, analyze_reference_manifest,
        },
        extract::ExtractorMode,
        fs_ops::{execute::execute_plan, planner::build_move_plan_from_relative_targets},
        taxonomy::CategoryTree,
    },
    report::RunReport,
    terminal::{ProgressTracker, Verbosity, await_or_abort, check_for_abort},
    testsets::{load_manifest_from_path, shared_cache_root},
};

pub const DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE: usize = 20;
pub const DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER: usize = 12;
pub const DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE: usize = 40;
const DEFAULT_OUTPUT_SUBDIR: &str = "rust-taxonomy";
const PAPER_KEYWORDS_FILE: &str = "paper_keywords.json";
pub const REFERENCE_TAXONOMY_JSON_FILE: &str = "taxonomy.json";
const REFERENCE_TAXONOMY_MD_FILE: &str = "taxonomy.md";
const MAX_JSON_ATTEMPTS: usize = 3;
const MAX_SEMANTIC_ATTEMPTS: usize = 3;
const MAX_SAMPLE_TITLES: usize = 5;
const MAX_MARKDOWN_KEYWORD_COUNTS: usize = 10;

#[derive(Debug, Clone)]
pub struct ReferenceTaxonomyOptions {
    pub embedding_provider: LlmProvider,
    pub embedding_model: String,
    pub embedding_base_url: Option<String>,
    pub embedding_api_key: Option<String>,
    pub taxonomy_provider: LlmProvider,
    pub taxonomy_model: String,
    pub taxonomy_base_url: Option<String>,
    pub taxonomy_api_key: Option<String>,
    pub extractor: ExtractorMode,
    pub pdf_extract_workers: usize,
    pub cluster_count: usize,
    pub linkage: ClusterLinkage,
    pub output_dir: Option<PathBuf>,
    pub umap_n_components: usize,
    pub umap_n_neighbors: usize,
    pub merge_depth: Option<usize>,
    pub paper_keyword_batch_size: usize,
    pub max_keywords_per_paper: usize,
    pub max_child_keywords_per_merge_node: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaperKeywordRecord {
    pub paper_id: String,
    pub title: String,
    pub source_kind: String,
    pub keywords: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeywordCount {
    pub keyword: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReferenceTaxonomyNode {
    pub node_id: String,
    pub node_type: String,
    pub merge_height: f64,
    pub tree_level: usize,
    pub paper_count: usize,
    pub paper_ids: Vec<String>,
    pub representative_titles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flat_cluster_label: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub taxonomy_keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyword_source_counts: Vec<KeywordCount>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<ReferenceTaxonomyNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceTaxonomyReport {
    pub manifest_path: PathBuf,
    pub output_dir: PathBuf,
    pub paper_keywords_path: PathBuf,
    pub json_path: PathBuf,
    pub markdown_path: PathBuf,
    pub set_id: String,
    pub embedding_provider: String,
    pub embedding_model: String,
    pub taxonomy_provider: String,
    pub taxonomy_model: String,
    pub transform: String,
    pub umap_n_components: usize,
    pub umap_n_neighbors: usize,
    pub linkage: String,
    pub distance_metric: String,
    pub embedding_strategy: String,
    pub max_chunk_chars: usize,
    pub paper_count: usize,
    pub flat_cluster_count: usize,
    pub ari: f64,
    pub nmi: f64,
    pub full_tree_level_count: usize,
    pub tree_level_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_depth: Option<usize>,
    pub paper_keyword_batch_size: usize,
    pub max_keywords_per_paper: usize,
    pub max_child_keywords_per_merge_node: usize,
    #[serde(default)]
    pub embedding_computation: EmbeddingComputationSummary,
    pub embedding_usage: LlmUsageSummary,
    pub taxonomy_paper_keyword_usage: LlmUsageSummary,
    pub taxonomy_node_keyword_usage: LlmUsageSummary,
    pub paper_keywords: Vec<PaperKeywordRecord>,
    pub tree: ReferenceTaxonomyNode,
}

#[derive(Debug, Clone)]
struct ReferenceTaxonomyBuildArtifacts {
    report: ReferenceTaxonomyReport,
    prepared_papers: Vec<PreparedPaper>,
    extracted_papers: Vec<PaperText>,
}

#[derive(Debug, Clone)]
pub struct ReferenceTaxonomyCategorizationReport {
    pub reference_taxonomy: ReferenceTaxonomyReport,
    pub destination_root: PathBuf,
    pub run_report: RunReport,
    pub moved_files: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceTaxonomyTreeEditKind {
    PromoteOneLevel,
    DemoteOneLevel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceTaxonomyTreeEditOutcome {
    pub changed: bool,
    pub selected_path: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct PaperKeywordResponse {
    papers: Vec<PaperKeywordResponseEntry>,
}

#[derive(Debug, Deserialize)]
struct PaperKeywordResponseEntry {
    paper_id: String,
    keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct NodeKeywordResponse {
    nodes: Vec<NodeKeywordResponseEntry>,
}

#[derive(Debug, Deserialize)]
struct NodeKeywordResponseEntry {
    node_id: String,
    taxonomy_keywords: Vec<String>,
}

#[derive(Debug, Clone)]
struct PaperKeywordRequest {
    paper_id: String,
    title: String,
    source_kind: String,
    text: String,
}

#[derive(Debug, Clone)]
struct NodeKeywordRequest {
    node_id: String,
    node_type: String,
    tree_level: usize,
    paper_count: usize,
    child_node_ids: Vec<String>,
    ranked_keywords: Vec<KeywordCount>,
}

/// Builds the Rust keyword-based taxonomy over the reference clustering
/// pipeline and writes JSON/Markdown inspection artifacts.
///
/// # Errors
/// Returns an error when reference clustering analysis fails, an LLM keyword
/// request fails or validates incorrectly, or output artifacts cannot be
/// written.
pub async fn build_reference_taxonomy(
    manifest_path: &Path,
    options: &ReferenceTaxonomyOptions,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyReport> {
    Ok(
        build_reference_taxonomy_artifacts(manifest_path, options, verbosity)
            .await?
            .report,
    )
}

/// Builds the Rust keyword-based taxonomy and converts the visible hierarchy
/// into move actions rooted at `destination_root`.
///
/// # Errors
/// Returns an error when taxonomy construction fails, the visible tree cannot
/// be converted into deterministic destinations, or apply mode fails while
/// executing the generated plan.
pub async fn build_reference_taxonomy_categorization(
    manifest_path: &Path,
    options: &ReferenceTaxonomyOptions,
    destination_root: &Path,
    dry_run: bool,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyCategorizationReport> {
    let artifacts = build_reference_taxonomy_artifacts(manifest_path, options, verbosity).await?;
    let actions = build_move_actions_from_reference_taxonomy(
        destination_root,
        &artifacts.prepared_papers,
        &artifacts.extracted_papers,
        &artifacts.report.tree,
    )?;
    let moved_files = execute_plan(&actions, dry_run, verbosity)?;
    let run_report = build_taxonomy_move_report(
        artifacts.report.paper_count,
        actions,
        dry_run,
        moved_files,
        artifacts.report.embedding_computation.chunk_count,
    );

    Ok(ReferenceTaxonomyCategorizationReport {
        reference_taxonomy: artifacts.report,
        destination_root: destination_root.to_path_buf(),
        run_report,
        moved_files,
    })
}

/// Builds the Rust keyword taxonomy from already extracted input-folder papers
/// and returns the resulting move plan without applying it.
///
/// # Errors
/// Returns an error when clustering, keyword summarization, or move planning
/// fails.
pub async fn plan_reference_taxonomy_categorization_from_papers(
    source_path: &Path,
    set_id: &str,
    papers: Vec<PaperText>,
    options: &ReferenceTaxonomyOptions,
    destination_root: &Path,
    dry_run: bool,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyCategorizationReport> {
    let artifacts = build_reference_taxonomy_artifacts_from_papers(
        source_path,
        set_id,
        papers,
        options,
        verbosity,
    )
    .await?;
    let actions = build_move_actions_from_reference_taxonomy(
        destination_root,
        &artifacts.prepared_papers,
        &artifacts.extracted_papers,
        &artifacts.report.tree,
    )?;
    let run_report = build_taxonomy_move_report(
        artifacts.report.paper_count,
        actions,
        dry_run,
        0,
        artifacts.report.embedding_computation.chunk_count,
    );

    Ok(ReferenceTaxonomyCategorizationReport {
        reference_taxonomy: artifacts.report,
        destination_root: destination_root.to_path_buf(),
        run_report,
        moved_files: 0,
    })
}

/// Builds the Rust keyword taxonomy from already extracted input-folder papers
/// and applies the generated move plan when `dry_run` is false.
///
/// # Errors
/// Returns an error when taxonomy construction, move planning, or apply-mode
/// execution fails.
pub async fn build_reference_taxonomy_categorization_from_papers(
    source_path: &Path,
    set_id: &str,
    papers: Vec<PaperText>,
    options: &ReferenceTaxonomyOptions,
    destination_root: &Path,
    dry_run: bool,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyCategorizationReport> {
    let mut result = plan_reference_taxonomy_categorization_from_papers(
        source_path,
        set_id,
        papers,
        options,
        destination_root,
        dry_run,
        verbosity,
    )
    .await?;
    let moved_files = execute_plan(&result.run_report.actions, dry_run, verbosity)?;
    if !dry_run {
        result.run_report.processed = moved_files;
    }
    result.moved_files = moved_files;
    Ok(result)
}

/// Rebuilds move actions from an already edited reference taxonomy tree.
///
/// # Errors
/// Returns an error when the edited taxonomy no longer assigns exactly one
/// visible destination to every saved paper.
pub fn build_move_actions_from_edited_reference_taxonomy(
    destination_root: &Path,
    papers: &[PaperText],
    tree: &ReferenceTaxonomyNode,
) -> Result<Vec<crate::report::PlanAction>> {
    let prepared_papers = prepared_papers_from_extracted(papers);
    build_move_actions_from_reference_taxonomy(destination_root, &prepared_papers, papers, tree)
}

/// Applies one hierarchy-level edit to a rendered reference taxonomy tree path.
///
/// The path must be the same index path used by `preview_category_tree`, where
/// the first index selects the rendered root category. Paths that point at
/// synthetic representative-title leaves are ignored because those leaves are
/// not real taxonomy nodes.
pub fn edit_reference_taxonomy_tree(
    root: &mut ReferenceTaxonomyNode,
    selected_path: &[usize],
    edit: ReferenceTaxonomyTreeEditKind,
) -> ReferenceTaxonomyTreeEditOutcome {
    let changed_path = match edit {
        ReferenceTaxonomyTreeEditKind::PromoteOneLevel => {
            promote_reference_taxonomy_node(root, selected_path)
        }
        ReferenceTaxonomyTreeEditKind::DemoteOneLevel => {
            demote_reference_taxonomy_node(root, selected_path)
        }
    };

    match changed_path {
        Some(selected_path) => {
            refresh_reference_taxonomy_tree(root);
            ReferenceTaxonomyTreeEditOutcome {
                changed: true,
                selected_path,
            }
        }
        None => ReferenceTaxonomyTreeEditOutcome {
            changed: false,
            selected_path: selected_path.to_vec(),
        },
    }
}

/// Writes the JSON, Markdown, and paper-keyword artifacts for an edited
/// reference taxonomy report.
///
/// # Errors
/// Returns an error when any artifact cannot be serialized or written.
pub fn save_reference_taxonomy_artifacts(report: &ReferenceTaxonomyReport) -> Result<()> {
    let paper_keywords_payload = json!({
        "provider": report.taxonomy_provider,
        "model": report.taxonomy_model,
        "papers": report.paper_keywords,
    });
    fs::write(
        &report.paper_keywords_path,
        serde_json::to_string_pretty(&paper_keywords_payload).map_err(AppError::from)?,
    )?;
    fs::write(
        &report.json_path,
        serde_json::to_string_pretty(report).map_err(AppError::from)?,
    )?;
    fs::write(&report.markdown_path, render_report_markdown(report))?;
    Ok(())
}

async fn build_reference_taxonomy_artifacts(
    manifest_path: &Path,
    options: &ReferenceTaxonomyOptions,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyBuildArtifacts> {
    validate_reference_taxonomy_options(options)?;

    let manifest = load_manifest_from_path(manifest_path)?;
    let output_dir = match &options.output_dir {
        Some(path) => path.clone(),
        None => default_output_dir(&manifest.set_id, options)?,
    };
    fs::create_dir_all(&output_dir)?;

    let cluster_artifacts = analyze_reference_manifest(
        manifest_path,
        &ReferenceClusterOptions {
            provider: options.embedding_provider,
            model: options.embedding_model.clone(),
            base_url: options.embedding_base_url.clone(),
            api_key: options.embedding_api_key.clone(),
            page_cutoff: u8::MAX,
            extractor: options.extractor,
            pdf_extract_workers: options.pdf_extract_workers,
            cluster_count: options.cluster_count,
            linkage: options.linkage,
            umap_n_components: options.umap_n_components,
            umap_n_neighbors: options.umap_n_neighbors,
            output_dir: Some(output_dir.clone()),
        },
        verbosity,
    )
    .await?;

    build_reference_taxonomy_artifacts_from_cluster(
        cluster_artifacts,
        options,
        output_dir,
        verbosity,
    )
    .await
}

async fn build_reference_taxonomy_artifacts_from_papers(
    source_path: &Path,
    set_id: &str,
    papers: Vec<PaperText>,
    options: &ReferenceTaxonomyOptions,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyBuildArtifacts> {
    validate_reference_taxonomy_options(options)?;
    let output_dir = match &options.output_dir {
        Some(path) => path.clone(),
        None => default_output_dir(set_id, options)?,
    };
    fs::create_dir_all(&output_dir)?;

    let cluster_artifacts = analyze_extracted_papers(
        source_path,
        set_id.to_string(),
        papers,
        &ReferenceClusterOptions {
            provider: options.embedding_provider,
            model: options.embedding_model.clone(),
            base_url: options.embedding_base_url.clone(),
            api_key: options.embedding_api_key.clone(),
            page_cutoff: u8::MAX,
            extractor: options.extractor,
            pdf_extract_workers: options.pdf_extract_workers,
            cluster_count: options.cluster_count,
            linkage: options.linkage,
            umap_n_components: options.umap_n_components,
            umap_n_neighbors: options.umap_n_neighbors,
            output_dir: Some(output_dir.clone()),
        },
        verbosity,
    )
    .await?;

    build_reference_taxonomy_artifacts_from_cluster(
        cluster_artifacts,
        options,
        output_dir,
        verbosity,
    )
    .await
}

async fn build_reference_taxonomy_artifacts_from_cluster(
    cluster_artifacts: crate::papers::cluster::ReferenceClusterArtifacts,
    options: &ReferenceTaxonomyOptions,
    output_dir: PathBuf,
    verbosity: Verbosity,
) -> Result<ReferenceTaxonomyBuildArtifacts> {
    let client = build_client(&ChatConfig {
        provider: options.taxonomy_provider,
        model: options.taxonomy_model.clone(),
        base_url: options.taxonomy_base_url.clone(),
        api_key: options.taxonomy_api_key.clone(),
    })?;

    verbosity.stage_line(
        "reference-taxonomy",
        format!(
            "extracting paper keywords for {} paper(s) in batch(es) of {}",
            cluster_artifacts.prepared_papers.len(),
            options.paper_keyword_batch_size
        ),
    );
    let (paper_keywords, taxonomy_paper_keyword_usage) = extract_paper_keywords(
        client.as_ref(),
        &cluster_artifacts.prepared_papers,
        &cluster_artifacts.extracted_papers,
        options.paper_keyword_batch_size,
        options.max_keywords_per_paper,
        verbosity,
    )
    .await?;
    let paper_keywords_by_id = paper_keywords
        .iter()
        .map(|record| (record.paper_id.clone(), record.keywords.clone()))
        .collect::<HashMap<_, _>>();

    verbosity.stage_line(
        "reference-taxonomy",
        format!(
            "building keyword hierarchy from {} flat cluster(s)",
            cluster_artifacts.report.cluster_count
        ),
    );
    let mut tree = build_keyword_reference_taxonomy(
        &cluster_artifacts.prepared_papers,
        &cluster_artifacts.reduced_embeddings,
        &cluster_artifacts.nodes,
        &cluster_artifacts.frontier_labels,
        cluster_artifacts.root_label,
    )?;
    verbosity.stage_line(
        "reference-taxonomy",
        format!(
            "summarizing keyword hierarchy across {} tree level(s)",
            tree.tree_level
        ),
    );
    let taxonomy_node_keyword_usage = annotate_keyword_reference_taxonomy(
        client.as_ref(),
        &mut tree,
        &paper_keywords_by_id,
        options.max_child_keywords_per_merge_node,
        verbosity,
    )
    .await?;
    let full_tree_level_count = tree.tree_level;
    let mut rendered_tree = truncate_tree_for_depth(&tree, options.merge_depth);
    assign_tree_levels(&mut rendered_tree);

    let report = ReferenceTaxonomyReport {
        manifest_path: cluster_artifacts.report.manifest_path.clone(),
        output_dir: output_dir.clone(),
        paper_keywords_path: output_dir.join(PAPER_KEYWORDS_FILE),
        json_path: output_dir.join(REFERENCE_TAXONOMY_JSON_FILE),
        markdown_path: output_dir.join(REFERENCE_TAXONOMY_MD_FILE),
        set_id: cluster_artifacts.report.set_id.clone(),
        embedding_provider: cluster_artifacts.report.provider.clone(),
        embedding_model: cluster_artifacts.report.model.clone(),
        taxonomy_provider: provider_name(options.taxonomy_provider).to_string(),
        taxonomy_model: options.taxonomy_model.clone(),
        transform: cluster_artifacts.report.transform.clone(),
        umap_n_components: options.umap_n_components,
        umap_n_neighbors: options.umap_n_neighbors,
        linkage: cluster_artifacts.report.linkage.clone(),
        distance_metric: cluster_artifacts.report.distance_metric.clone(),
        embedding_strategy: cluster_artifacts.report.embedding_strategy.clone(),
        max_chunk_chars: cluster_artifacts.report.max_chunk_chars,
        paper_count: cluster_artifacts.report.paper_count,
        flat_cluster_count: cluster_artifacts.report.cluster_count,
        ari: cluster_artifacts.report.ari,
        nmi: cluster_artifacts.report.nmi,
        full_tree_level_count,
        tree_level_count: rendered_tree.tree_level,
        merge_depth: options.merge_depth,
        paper_keyword_batch_size: options.paper_keyword_batch_size,
        max_keywords_per_paper: options.max_keywords_per_paper,
        max_child_keywords_per_merge_node: options.max_child_keywords_per_merge_node,
        embedding_computation: cluster_artifacts.report.embedding_computation.clone(),
        embedding_usage: cluster_artifacts.report.embedding_usage.clone(),
        taxonomy_paper_keyword_usage,
        taxonomy_node_keyword_usage,
        paper_keywords,
        tree: rendered_tree,
    };

    verbosity.stage_line(
        "reference-taxonomy",
        format!(
            "writing keyword taxonomy artifacts to {}",
            report.output_dir.display()
        ),
    );
    write_report_artifacts(&report, verbosity)?;
    Ok(ReferenceTaxonomyBuildArtifacts {
        report,
        prepared_papers: cluster_artifacts.prepared_papers,
        extracted_papers: cluster_artifacts.extracted_papers,
    })
}

fn validate_reference_taxonomy_options(options: &ReferenceTaxonomyOptions) -> Result<()> {
    if options.pdf_extract_workers == 0 {
        return Err(AppError::Validation(
            "pdf_extract_workers must be greater than 0".to_string(),
        ));
    }
    if options.paper_keyword_batch_size == 0 {
        return Err(AppError::Validation(
            "paper_keyword_batch_size must be greater than 0".to_string(),
        ));
    }
    if options.max_keywords_per_paper == 0 {
        return Err(AppError::Validation(
            "max_keywords_per_paper must be greater than 0".to_string(),
        ));
    }
    if options.max_child_keywords_per_merge_node == 0 {
        return Err(AppError::Validation(
            "max_child_keywords_per_merge_node must be greater than 0".to_string(),
        ));
    }
    Ok(())
}

async fn extract_paper_keywords(
    client: &dyn LlmClient,
    papers: &[PreparedPaper],
    extracted: &[PaperText],
    batch_size: usize,
    max_keywords_per_paper: usize,
    verbosity: Verbosity,
) -> Result<(Vec<PaperKeywordRecord>, LlmUsageSummary)> {
    let requests = build_paper_keyword_requests(papers, extracted);
    let mut usage = LlmUsageSummary::default();
    let mut by_paper_id = HashMap::<String, PaperKeywordRecord>::with_capacity(requests.len());
    let total_batches = requests.len().div_ceil(batch_size);
    let mut progress =
        ProgressTracker::new(verbosity, total_batches, "paper keyword batches", true);

    for (batch_index, batch) in requests.chunks(batch_size).enumerate() {
        check_for_abort()?;
        verbosity.stage_line(
            "reference-taxonomy",
            format!(
                "paper keyword batch {}/{} ({} paper(s))",
                batch_index + 1,
                total_batches,
                batch.len()
            ),
        );
        let (records, batch_usage) = await_or_abort(request_paper_keywords(
            client,
            batch,
            max_keywords_per_paper,
            verbosity,
        ))
        .await??;
        usage.merge(&batch_usage);
        for record in records {
            by_paper_id.insert(record.paper_id.clone(), record);
        }
        progress.inc(1);
    }
    progress.finish();

    let ordered = papers
        .iter()
        .map(|paper| {
            by_paper_id.remove(&paper.paper_id).ok_or_else(|| {
                AppError::Validation(format!(
                    "missing keyword record for paper '{}'",
                    paper.paper_id
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((ordered, usage))
}

fn build_paper_keyword_requests(
    papers: &[PreparedPaper],
    extracted: &[PaperText],
) -> Vec<PaperKeywordRequest> {
    papers
        .iter()
        .zip(extracted.iter())
        .map(|(paper, extracted)| {
            let abstract_text = extract_abstract_text(&normalize_text(&extracted.extracted_text));
            match abstract_text {
                Some(text) => PaperKeywordRequest {
                    paper_id: paper.paper_id.clone(),
                    title: paper.title.clone(),
                    source_kind: "pdf_abstract".to_string(),
                    text,
                },
                None => PaperKeywordRequest {
                    paper_id: paper.paper_id.clone(),
                    title: paper.title.clone(),
                    source_kind: "title_fallback".to_string(),
                    text: paper.title.clone(),
                },
            }
        })
        .collect()
}

async fn request_paper_keywords(
    client: &dyn LlmClient,
    batch: &[PaperKeywordRequest],
    max_keywords_per_paper: usize,
    verbosity: Verbosity,
) -> Result<(Vec<PaperKeywordRecord>, LlmUsageSummary)> {
    let system = "You extract concise topical keywords from academic paper abstracts. Return strict JSON only.";
    let base_user = build_paper_keyword_prompt(batch, max_keywords_per_paper)?;
    let schema = paper_keyword_response_schema();
    let mut usage = LlmUsageSummary::default();
    let mut user = base_user.clone();

    for attempt in 1..=MAX_SEMANTIC_ATTEMPTS {
        let mut response: crate::llm::ParsedLlmResponse<PaperKeywordResponse> =
            call_json_with_retry(client, system, &user, &schema, MAX_JSON_ATTEMPTS).await?;
        match validate_paper_keyword_response(&response.value.papers, batch, max_keywords_per_paper)
        {
            Ok(records) => {
                usage.record_call(&response.metrics);
                return Ok((records, usage));
            }
            Err(err) => {
                if attempt < MAX_SEMANTIC_ATTEMPTS {
                    response.metrics.semantic_retry_count += 1;
                }
                usage.record_call(&response.metrics);
                verbosity.warn_line(
                    "reference-taxonomy",
                    format!(
                        "paper keyword retry {}/{}: {}",
                        attempt + 1,
                        MAX_SEMANTIC_ATTEMPTS,
                        err
                    ),
                );
                if attempt == MAX_SEMANTIC_ATTEMPTS {
                    return Err(err);
                }
                user = format!(
                    "{base_user}\n\nYour previous response had this issue: {err}.\nReturn JSON again. Include every paper_id exactly once."
                );
            }
        }
    }

    Err(AppError::Execution(
        "paper keyword extraction exhausted retries".to_string(),
    ))
}

fn build_paper_keyword_prompt(
    batch: &[PaperKeywordRequest],
    max_keywords_per_paper: usize,
) -> Result<String> {
    let papers = batch
        .iter()
        .map(|paper| {
            json!({
                "paper_id": paper.paper_id,
                "title": paper.title,
                "source_kind": paper.source_kind,
                "text": paper.text,
            })
        })
        .collect::<Vec<_>>();
    Ok(format!(
        "Return JSON with this exact schema:\n{{\"papers\":[{{\"paper_id\":\"...\",\"keywords\":[\"...\"]}}]}}\nRules:\n- Return exactly {} paper entries\n- Include every paper_id exactly once\n- Keywords must be short noun phrases\n- Return between 1 and {} keywords per paper\n- Prefer fewer keywords over many, but never return an empty list\n- Use only evidence present in each paper's provided text\n- No markdown\n\npapers:\n{}",
        batch.len(),
        max_keywords_per_paper,
        serde_json::to_string_pretty(&papers).map_err(AppError::from)?
    ))
}

fn validate_paper_keyword_response(
    response_papers: &[PaperKeywordResponseEntry],
    batch: &[PaperKeywordRequest],
    max_keywords_per_paper: usize,
) -> Result<Vec<PaperKeywordRecord>> {
    if response_papers.len() != batch.len() {
        return Err(AppError::Validation(format!(
            "paper keyword response count mismatch: expected {}, got {}",
            batch.len(),
            response_papers.len()
        )));
    }

    let mut by_id = HashMap::<&str, &PaperKeywordRequest>::with_capacity(batch.len());
    for paper in batch {
        by_id.insert(&paper.paper_id, paper);
    }

    let mut seen = HashSet::<&str>::with_capacity(batch.len());
    let mut records = HashMap::<String, PaperKeywordRecord>::with_capacity(batch.len());
    for paper in response_papers {
        let Some(request) = by_id.get(paper.paper_id.as_str()) else {
            return Err(AppError::Validation(format!(
                "paper keyword response contained unknown paper_id '{}'",
                paper.paper_id
            )));
        };
        if !seen.insert(paper.paper_id.as_str()) {
            return Err(AppError::Validation(format!(
                "paper keyword response duplicated paper_id '{}'",
                paper.paper_id
            )));
        }
        let keywords = normalize_keywords_limited(&paper.keywords, Some(max_keywords_per_paper))?;
        if keywords.is_empty() {
            return Err(AppError::Validation(format!(
                "paper keyword response for '{}' was empty after normalization",
                paper.paper_id
            )));
        }
        records.insert(
            request.paper_id.clone(),
            PaperKeywordRecord {
                paper_id: request.paper_id.clone(),
                title: request.title.clone(),
                source_kind: request.source_kind.clone(),
                keywords,
            },
        );
    }

    batch
        .iter()
        .map(|paper| {
            records.remove(&paper.paper_id).ok_or_else(|| {
                AppError::Validation(format!(
                    "paper keyword response missed paper_id '{}'",
                    paper.paper_id
                ))
            })
        })
        .collect()
}

fn build_keyword_reference_taxonomy(
    papers: &[PreparedPaper],
    reduced_embeddings: &[Vec<f64>],
    nodes: &HashMap<usize, crate::papers::cluster::WorkingNode>,
    frontier_labels: &[usize],
    root_label: usize,
) -> Result<ReferenceTaxonomyNode> {
    let cluster_label_map = frontier_labels
        .iter()
        .enumerate()
        .map(|(index, label)| (*label, index + 1))
        .collect::<HashMap<_, _>>();
    let mut root = build_keyword_tree_node(
        root_label,
        nodes,
        &cluster_label_map,
        papers,
        reduced_embeddings,
        true,
    )?;
    assign_tree_levels(&mut root);
    Ok(root)
}

fn build_keyword_tree_node(
    label: usize,
    nodes: &HashMap<usize, crate::papers::cluster::WorkingNode>,
    cluster_label_map: &HashMap<usize, usize>,
    papers: &[PreparedPaper],
    reduced_embeddings: &[Vec<f64>],
    is_root: bool,
) -> Result<ReferenceTaxonomyNode> {
    let node = nodes.get(&label).ok_or_else(|| {
        AppError::Execution(format!(
            "missing dendrogram node {label} while building taxonomy"
        ))
    })?;
    if let Some(cluster_id) = cluster_label_map.get(&label).copied() {
        return Ok(ReferenceTaxonomyNode {
            node_id: format!("cluster-{cluster_id}"),
            node_type: "cluster".to_string(),
            merge_height: node.height,
            tree_level: 0,
            paper_count: node.leaf_indices.len(),
            paper_ids: paper_ids_for_indices(&node.leaf_indices, papers),
            representative_titles: representative_titles(node, papers, reduced_embeddings),
            flat_cluster_label: Some(cluster_id),
            taxonomy_keywords: Vec::new(),
            keyword_source_counts: Vec::new(),
            children: Vec::new(),
        });
    }

    let mut children = Vec::new();
    if let Some(left) = node.left {
        children.push(build_keyword_tree_node(
            left,
            nodes,
            cluster_label_map,
            papers,
            reduced_embeddings,
            false,
        )?);
    }
    if let Some(right) = node.right {
        children.push(build_keyword_tree_node(
            right,
            nodes,
            cluster_label_map,
            papers,
            reduced_embeddings,
            false,
        )?);
    }
    children.sort_by(|left, right| {
        right
            .paper_count
            .cmp(&left.paper_count)
            .then_with(|| left.node_id.cmp(&right.node_id))
    });

    Ok(ReferenceTaxonomyNode {
        node_id: if is_root {
            "root".to_string()
        } else {
            format!("merge-{label}")
        },
        node_type: if is_root {
            "root".to_string()
        } else {
            "merge".to_string()
        },
        merge_height: node.height,
        tree_level: 0,
        paper_count: node.leaf_indices.len(),
        paper_ids: paper_ids_for_indices(&node.leaf_indices, papers),
        representative_titles: representative_titles(node, papers, reduced_embeddings),
        flat_cluster_label: None,
        taxonomy_keywords: Vec::new(),
        keyword_source_counts: Vec::new(),
        children,
    })
}

fn assign_tree_levels(node: &mut ReferenceTaxonomyNode) -> usize {
    if node.children.is_empty() {
        node.tree_level = 1;
        return 1;
    }

    let max_child_level = node
        .children
        .iter_mut()
        .map(assign_tree_levels)
        .max()
        .unwrap_or(1);
    node.tree_level = max_child_level + 1;
    node.tree_level
}

async fn annotate_keyword_reference_taxonomy(
    client: &dyn LlmClient,
    root: &mut ReferenceTaxonomyNode,
    paper_keywords_by_id: &HashMap<String, Vec<String>>,
    max_child_keywords_per_merge_node: usize,
    verbosity: Verbosity,
) -> Result<LlmUsageSummary> {
    let max_level = root.tree_level;
    let mut usage = LlmUsageSummary::default();
    let mut progress = ProgressTracker::new(verbosity, max_level, "merge keyword levels", true);

    for tree_level in 1..=max_level {
        check_for_abort()?;
        let mut batch = Vec::<NodeKeywordRequest>::new();
        collect_node_requests_for_level(
            root,
            tree_level,
            paper_keywords_by_id,
            max_child_keywords_per_merge_node,
            &mut batch,
        )?;
        if batch.is_empty() {
            progress.inc(1);
            continue;
        }
        verbosity.stage_line(
            "reference-taxonomy",
            format!(
                "merge keyword level {}/{} ({} node(s))",
                tree_level,
                max_level,
                batch.len()
            ),
        );
        let source_counts_by_node_id = batch
            .iter()
            .map(|node| (node.node_id.clone(), node.ranked_keywords.clone()))
            .collect::<HashMap<_, _>>();

        let (keywords_by_node_id, batch_usage) =
            await_or_abort(request_node_keywords(client, tree_level, &batch, verbosity)).await??;
        usage.merge(&batch_usage);
        apply_node_keywords(root, &keywords_by_node_id, &source_counts_by_node_id);
        progress.inc(1);
    }
    progress.finish();

    Ok(usage)
}

fn collect_node_requests_for_level(
    node: &ReferenceTaxonomyNode,
    target_level: usize,
    paper_keywords_by_id: &HashMap<String, Vec<String>>,
    max_child_keywords_per_merge_node: usize,
    requests: &mut Vec<NodeKeywordRequest>,
) -> Result<()> {
    if node.tree_level == target_level {
        let counts = node_input_keyword_counts(node, paper_keywords_by_id)?;
        requests.push(NodeKeywordRequest {
            node_id: node.node_id.clone(),
            node_type: node.node_type.clone(),
            tree_level: target_level,
            paper_count: node.paper_count,
            child_node_ids: node
                .children
                .iter()
                .map(|child| child.node_id.clone())
                .collect(),
            ranked_keywords: counts
                .into_iter()
                .take(max_child_keywords_per_merge_node)
                .collect(),
        });
        return Ok(());
    }

    for child in &node.children {
        collect_node_requests_for_level(
            child,
            target_level,
            paper_keywords_by_id,
            max_child_keywords_per_merge_node,
            requests,
        )?;
    }
    Ok(())
}

fn node_input_keyword_counts(
    node: &ReferenceTaxonomyNode,
    paper_keywords_by_id: &HashMap<String, Vec<String>>,
) -> Result<Vec<KeywordCount>> {
    let mut counts = BTreeMap::<String, usize>::new();
    if node.node_type == "cluster" {
        for paper_id in &node.paper_ids {
            let keywords = paper_keywords_by_id.get(paper_id).ok_or_else(|| {
                AppError::Validation(format!(
                    "missing paper keywords for cluster paper_id '{}'",
                    paper_id
                ))
            })?;
            for keyword in keywords {
                *counts.entry(keyword.clone()).or_default() += 1;
            }
        }
    } else {
        for child in &node.children {
            for keyword in &child.taxonomy_keywords {
                *counts.entry(keyword.clone()).or_default() += 1;
            }
        }
    }

    let mut ranked = counts
        .into_iter()
        .map(|(keyword, count)| KeywordCount { keyword, count })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| left.keyword.cmp(&right.keyword))
    });
    if ranked.is_empty() {
        return Err(AppError::Validation(format!(
            "node '{}' had no source keywords",
            node.node_id
        )));
    }
    Ok(ranked)
}

async fn request_node_keywords(
    client: &dyn LlmClient,
    tree_level: usize,
    batch: &[NodeKeywordRequest],
    verbosity: Verbosity,
) -> Result<(HashMap<String, Vec<String>>, LlmUsageSummary)> {
    let system = "You generalize ranked keyword sets for academic paper hierarchy nodes. Return strict JSON only.";
    let base_user = build_node_keyword_prompt(tree_level, batch)?;
    let schema = node_keyword_response_schema();
    let mut usage = LlmUsageSummary::default();
    let mut user = base_user.clone();

    for attempt in 1..=MAX_SEMANTIC_ATTEMPTS {
        let mut response: crate::llm::ParsedLlmResponse<NodeKeywordResponse> =
            call_json_with_retry(client, system, &user, &schema, MAX_JSON_ATTEMPTS).await?;
        match validate_node_keyword_response(&response.value.nodes, batch) {
            Ok(mapping) => {
                usage.record_call(&response.metrics);
                return Ok((mapping, usage));
            }
            Err(err) => {
                if attempt < MAX_SEMANTIC_ATTEMPTS {
                    response.metrics.semantic_retry_count += 1;
                }
                usage.record_call(&response.metrics);
                verbosity.warn_line(
                    "reference-taxonomy",
                    format!(
                        "node keyword retry {}/{} on tree level {}: {}",
                        attempt + 1,
                        MAX_SEMANTIC_ATTEMPTS,
                        tree_level,
                        err
                    ),
                );
                if attempt == MAX_SEMANTIC_ATTEMPTS {
                    return Err(err);
                }
                user = format!(
                    "{base_user}\n\nYour previous response had this issue: {err}.\nReturn JSON again. Include every node_id exactly once."
                );
            }
        }
    }

    Err(AppError::Execution(format!(
        "node keyword summarization exhausted retries on tree level {}",
        tree_level
    )))
}

fn build_node_keyword_prompt(tree_level: usize, batch: &[NodeKeywordRequest]) -> Result<String> {
    let nodes = batch
        .iter()
        .map(|node| {
            json!({
                "node_id": node.node_id,
                "node_type": node.node_type,
                "tree_level": node.tree_level,
                "paper_count": node.paper_count,
                "child_node_ids": node.child_node_ids,
                "ranked_keywords": node.ranked_keywords,
            })
        })
        .collect::<Vec<_>>();
    Ok(format!(
        "Return JSON with this exact schema:\n{{\"nodes\":[{{\"node_id\":\"...\",\"taxonomy_keywords\":[\"...\"]}}]}}\nRules:\n- Return exactly {} node entries\n- Include every node_id exactly once\n- Produce the shortest keyword list that still captures the node\n- Keywords must be concise technical noun phrases, not sentences\n- Never return an empty keyword list\n- Use only the ranked keyword evidence provided for each node\n- No markdown\n\nSummarize tree level {}.\n\nnodes:\n{}",
        batch.len(),
        tree_level,
        serde_json::to_string_pretty(&nodes).map_err(AppError::from)?
    ))
}

fn validate_node_keyword_response(
    response_nodes: &[NodeKeywordResponseEntry],
    batch: &[NodeKeywordRequest],
) -> Result<HashMap<String, Vec<String>>> {
    if response_nodes.len() != batch.len() {
        return Err(AppError::Validation(format!(
            "node keyword response count mismatch: expected {}, got {}",
            batch.len(),
            response_nodes.len()
        )));
    }

    let expected = batch
        .iter()
        .map(|node| node.node_id.as_str())
        .collect::<HashSet<_>>();
    let mut seen = HashSet::<&str>::with_capacity(batch.len());
    let mut mapping = HashMap::<String, Vec<String>>::with_capacity(batch.len());

    for node in response_nodes {
        if !expected.contains(node.node_id.as_str()) {
            return Err(AppError::Validation(format!(
                "node keyword response contained unknown node_id '{}'",
                node.node_id
            )));
        }
        if !seen.insert(node.node_id.as_str()) {
            return Err(AppError::Validation(format!(
                "node keyword response duplicated node_id '{}'",
                node.node_id
            )));
        }
        let keywords = normalize_keywords(&node.taxonomy_keywords)?;
        if keywords.is_empty() {
            return Err(AppError::Validation(format!(
                "node keyword response for '{}' was empty after normalization",
                node.node_id
            )));
        }
        mapping.insert(node.node_id.clone(), keywords);
    }

    for node in batch {
        if !mapping.contains_key(&node.node_id) {
            return Err(AppError::Validation(format!(
                "node keyword response missed node_id '{}'",
                node.node_id
            )));
        }
    }
    Ok(mapping)
}

fn apply_node_keywords(
    node: &mut ReferenceTaxonomyNode,
    keywords_by_node_id: &HashMap<String, Vec<String>>,
    source_counts_by_node_id: &HashMap<String, Vec<KeywordCount>>,
) {
    if let Some(keywords) = keywords_by_node_id.get(&node.node_id) {
        node.taxonomy_keywords.clone_from(keywords);
    }
    if let Some(source_counts) = source_counts_by_node_id.get(&node.node_id) {
        node.keyword_source_counts = source_counts.clone();
    }
    for child in &mut node.children {
        apply_node_keywords(child, keywords_by_node_id, source_counts_by_node_id);
    }
}

fn write_report_artifacts(report: &ReferenceTaxonomyReport, verbosity: Verbosity) -> Result<()> {
    verbosity.stage_line(
        "reference-taxonomy",
        format!(
            "writing taxonomy artifacts to {}",
            report.output_dir.display()
        ),
    );
    save_reference_taxonomy_artifacts(report)
}

fn render_report_markdown(report: &ReferenceTaxonomyReport) -> String {
    let mut lines = vec![
        "# Rust Keyword Taxonomy".to_string(),
        String::new(),
        format!("- Manifest: `{}`", report.manifest_path.display()),
        format!("- Test set: `{}`", report.set_id),
        format!("- Embedding provider: `{}`", report.embedding_provider),
        format!("- Embedding model: `{}`", report.embedding_model),
        format!("- Taxonomy provider: `{}`", report.taxonomy_provider),
        format!("- Taxonomy model: `{}`", report.taxonomy_model),
        format!("- Transform: `{}`", report.transform),
        format!(
            "- UMAP: {} component(s), {} neighbor(s)",
            report.umap_n_components, report.umap_n_neighbors
        ),
        format!("- Linkage: `{}`", report.linkage),
        format!("- Distance metric: `{}`", report.distance_metric),
        format!("- Embedding strategy: `{}`", report.embedding_strategy),
        format!("- Max chunk chars: {}", report.max_chunk_chars),
        format!("- Papers: {}", report.paper_count),
        format!("- Flat clusters: {}", report.flat_cluster_count),
        format!("- Adjusted Rand Index: {:.4}", report.ari),
        format!("- Normalized Mutual Information: {:.4}", report.nmi),
        format!(
            "- Paper keyword batch size: {}",
            report.paper_keyword_batch_size
        ),
        format!(
            "- Max keywords per paper: {}",
            report.max_keywords_per_paper
        ),
        format!(
            "- Max child keywords per merge node: {}",
            report.max_child_keywords_per_merge_node
        ),
        format!(
            "- Merge depth: {}",
            report
                .merge_depth
                .map_or_else(|| "full tree".to_string(), |depth| depth.to_string())
        ),
        format!("- Full tree levels: {}", report.full_tree_level_count),
        format!("- Tree levels: {}", report.tree_level_count),
        String::new(),
        "## Taxonomy".to_string(),
        String::new(),
    ];
    append_tree_lines(&mut lines, &report.tree, 0);
    lines.push(String::new());
    lines.join("\n")
}

fn append_tree_lines(lines: &mut Vec<String>, node: &ReferenceTaxonomyNode, depth: usize) {
    let indent = "  ".repeat(depth);
    let label = match node.node_type.as_str() {
        "root" => format!("Root: {}", render_taxonomy_keywords(node)),
        "cluster" => format!(
            "Cluster {}: {}",
            node.flat_cluster_label.unwrap_or_default(),
            render_taxonomy_keywords(node)
        ),
        _ => format!("Merge {}: {}", node.node_id, render_taxonomy_keywords(node)),
    };
    lines.push(format!(
        "{indent}- {label} [{} paper(s), level {}, height {:.4}]",
        node.paper_count, node.tree_level, node.merge_height
    ));
    if !node.representative_titles.is_empty() {
        lines.push(format!(
            "{indent}  representative titles: {}",
            node.representative_titles.join(" | ")
        ));
    }
    if !node.keyword_source_counts.is_empty() {
        let preview = node
            .keyword_source_counts
            .iter()
            .take(MAX_MARKDOWN_KEYWORD_COUNTS)
            .map(|entry| format!("{} ({})", entry.keyword, entry.count))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("{indent}  source keywords: {preview}"));
    }
    for child in &node.children {
        append_tree_lines(lines, child, depth + 1);
    }
}

fn truncate_tree_for_depth(
    node: &ReferenceTaxonomyNode,
    merge_depth: Option<usize>,
) -> ReferenceTaxonomyNode {
    truncate_tree_for_depth_from(node, 0, merge_depth)
}

fn truncate_tree_for_depth_from(
    node: &ReferenceTaxonomyNode,
    current_depth: usize,
    merge_depth: Option<usize>,
) -> ReferenceTaxonomyNode {
    let mut truncated = node.clone();
    if merge_depth.is_some_and(|limit| current_depth >= limit) {
        truncated.children.clear();
        return truncated;
    }

    truncated.children = node
        .children
        .iter()
        .map(|child| truncate_tree_for_depth_from(child, current_depth + 1, merge_depth))
        .collect();
    truncated
}

fn build_taxonomy_move_report(
    paper_count: usize,
    actions: Vec<crate::report::PlanAction>,
    dry_run: bool,
    moved_files: usize,
    embedding_chunks_processed: usize,
) -> RunReport {
    let planned_actions = actions.len();
    let mut report = RunReport::new(dry_run);
    report.scanned = paper_count;
    report.processed = if dry_run {
        planned_actions
    } else {
        moved_files
    };
    report.skipped = paper_count.saturating_sub(planned_actions);
    report.failed = 0;
    report.embedding_chunks_processed = embedding_chunks_processed;
    report.actions = actions;
    report
}

fn prepared_papers_from_extracted(papers: &[PaperText]) -> Vec<PreparedPaper> {
    papers
        .iter()
        .map(|paper| PreparedPaper {
            paper_id: paper.file_id.clone(),
            title: title_from_paper_path(&paper.path),
            category: "unlabeled".to_string(),
            subcategory: "input".to_string(),
            abstract_excerpt: paper.llm_ready_text.chars().take(1200).collect(),
            file_id: paper.file_id.clone(),
            path: paper.path.clone(),
        })
        .collect()
}

fn title_from_paper_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .unwrap_or("paper")
        .to_string()
}

fn build_move_actions_from_reference_taxonomy(
    output_root: &Path,
    prepared_papers: &[PreparedPaper],
    papers: &[PaperText],
    tree: &ReferenceTaxonomyNode,
) -> Result<Vec<crate::report::PlanAction>> {
    let mut relative_targets_by_paper_id = HashMap::<String, String>::new();
    collect_visible_targets(tree, &[], &mut relative_targets_by_paper_id)?;

    let mut relative_targets = Vec::with_capacity(relative_targets_by_paper_id.len());
    for paper in prepared_papers {
        let rel_path = relative_targets_by_paper_id
            .remove(&paper.paper_id)
            .ok_or_else(|| {
                AppError::Validation(format!(
                    "taxonomy is missing a visible destination for paper '{}'",
                    paper.paper_id
                ))
            })?;
        relative_targets.push((paper.file_id.as_str(), rel_path));
    }

    if let Some((paper_id, _)) = relative_targets_by_paper_id.into_iter().next() {
        return Err(AppError::Validation(format!(
            "taxonomy produced a destination for unknown paper '{}'",
            paper_id
        )));
    }

    let planner_targets = relative_targets
        .iter()
        .map(|(file_id, rel_path)| (*file_id, rel_path.as_str()))
        .collect::<Vec<_>>();
    build_move_plan_from_relative_targets(output_root, papers, &planner_targets)
}

fn promote_reference_taxonomy_node(
    root: &mut ReferenceTaxonomyNode,
    selected_path: &[usize],
) -> Option<Vec<usize>> {
    let tree_path = rendered_path_to_tree_path(selected_path)?;
    if tree_path.len() < 2 {
        return None;
    }

    let moved_ids = node_at_tree_path(root, &tree_path)?.paper_ids.clone();
    let parent_path = tree_path[..tree_path.len() - 1].to_vec();
    let parent_index = *parent_path.last()?;
    let grandparent_path = parent_path[..parent_path.len() - 1].to_vec();
    let moved = remove_node_at_tree_path(root, &tree_path)?;

    remove_paper_ids_from_ancestor_path(root, &parent_path, &moved_ids);
    let insertion_index = {
        let siblings = children_mut_at_tree_path(root, &grandparent_path)
            .expect("grandparent path should remain valid after child removal");
        siblings.insert(parent_index + 1, moved);
        parent_index + 1
    };
    add_paper_ids_to_ancestor_path(root, &grandparent_path, &moved_ids);

    let mut moved_path = grandparent_path;
    moved_path.push(insertion_index);
    Some(tree_path_to_rendered_path(&moved_path))
}

fn demote_reference_taxonomy_node(
    root: &mut ReferenceTaxonomyNode,
    selected_path: &[usize],
) -> Option<Vec<usize>> {
    let tree_path = rendered_path_to_tree_path(selected_path)?;
    let (&selected_index, parent_path) = tree_path.split_last()?;
    if selected_index == 0 {
        return None;
    }

    let parent_path = parent_path.to_vec();
    let mut destination_parent_path = parent_path.clone();
    destination_parent_path.push(selected_index - 1);
    let moved_ids = node_at_tree_path(root, &tree_path)?.paper_ids.clone();
    let moved = remove_node_at_tree_path(root, &tree_path)?;

    remove_paper_ids_from_ancestor_path(root, &parent_path, &moved_ids);
    let child_index = {
        let destination = node_mut_at_tree_path(root, &destination_parent_path)
            .expect("previous sibling path should remain valid after selected removal");
        destination.children.push(moved);
        destination.children.len() - 1
    };
    add_paper_ids_to_ancestor_path(root, &destination_parent_path, &moved_ids);

    let mut moved_path = destination_parent_path;
    moved_path.push(child_index);
    Some(tree_path_to_rendered_path(&moved_path))
}

fn rendered_path_to_tree_path(selected_path: &[usize]) -> Option<Vec<usize>> {
    if selected_path.first().copied()? != 0 {
        return None;
    }
    Some(selected_path[1..].to_vec())
}

fn tree_path_to_rendered_path(tree_path: &[usize]) -> Vec<usize> {
    let mut rendered_path = Vec::with_capacity(tree_path.len() + 1);
    rendered_path.push(0);
    rendered_path.extend(tree_path.iter().copied());
    rendered_path
}

fn node_at_tree_path<'a>(
    root: &'a ReferenceTaxonomyNode,
    path: &[usize],
) -> Option<&'a ReferenceTaxonomyNode> {
    let mut node = root;
    for index in path {
        node = node.children.get(*index)?;
    }
    Some(node)
}

fn node_mut_at_tree_path<'a>(
    root: &'a mut ReferenceTaxonomyNode,
    path: &[usize],
) -> Option<&'a mut ReferenceTaxonomyNode> {
    let mut node = root;
    for index in path {
        node = node.children.get_mut(*index)?;
    }
    Some(node)
}

fn children_mut_at_tree_path<'a>(
    root: &'a mut ReferenceTaxonomyNode,
    parent_path: &[usize],
) -> Option<&'a mut Vec<ReferenceTaxonomyNode>> {
    node_mut_at_tree_path(root, parent_path).map(|node| &mut node.children)
}

fn remove_node_at_tree_path(
    root: &mut ReferenceTaxonomyNode,
    path: &[usize],
) -> Option<ReferenceTaxonomyNode> {
    let (&index, parent_path) = path.split_last()?;
    let children = children_mut_at_tree_path(root, parent_path)?;
    if index >= children.len() {
        return None;
    }
    Some(children.remove(index))
}

fn remove_paper_ids_from_ancestor_path(
    root: &mut ReferenceTaxonomyNode,
    parent_path: &[usize],
    paper_ids: &[String],
) {
    mutate_paper_ids_along_path(root, parent_path, paper_ids, false);
}

fn add_paper_ids_to_ancestor_path(
    root: &mut ReferenceTaxonomyNode,
    parent_path: &[usize],
    paper_ids: &[String],
) {
    mutate_paper_ids_along_path(root, parent_path, paper_ids, true);
}

fn mutate_paper_ids_along_path(
    root: &mut ReferenceTaxonomyNode,
    parent_path: &[usize],
    paper_ids: &[String],
    add: bool,
) {
    mutate_node_paper_ids(root, paper_ids, add);
    let mut node = root;
    for index in parent_path {
        let Some(child) = node.children.get_mut(*index) else {
            return;
        };
        mutate_node_paper_ids(child, paper_ids, add);
        node = child;
    }
}

fn mutate_node_paper_ids(node: &mut ReferenceTaxonomyNode, paper_ids: &[String], add: bool) {
    let mut merged = node.paper_ids.iter().cloned().collect::<BTreeSet<_>>();
    if add {
        merged.extend(paper_ids.iter().cloned());
    } else {
        for paper_id in paper_ids {
            merged.remove(paper_id);
        }
    }
    node.paper_ids = merged.into_iter().collect();
}

fn refresh_reference_taxonomy_tree(root: &mut ReferenceTaxonomyNode) {
    refresh_reference_taxonomy_counts(root);
    assign_tree_levels(root);
}

fn refresh_reference_taxonomy_counts(node: &mut ReferenceTaxonomyNode) {
    node.paper_ids = node
        .paper_ids
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    node.paper_count = node.paper_ids.len();
    if node.paper_ids.is_empty() {
        node.representative_titles.clear();
    }

    for child in &mut node.children {
        refresh_reference_taxonomy_counts(child);
    }
}

fn collect_visible_targets(
    node: &ReferenceTaxonomyNode,
    parent_segments: &[String],
    assignments: &mut HashMap<String, String>,
) -> Result<HashSet<String>> {
    let mut current_segments = parent_segments.to_vec();
    if node.node_type != "root" {
        let segment = node_folder_segment(node);
        if current_segments.last() != Some(&segment) {
            current_segments.push(segment);
        }
    }

    if node.children.is_empty() {
        let relative_path = joined_relative_path(&current_segments);
        for paper_id in &node.paper_ids {
            assign_visible_target(assignments, paper_id, &relative_path)?;
        }
        return Ok(node.paper_ids.iter().cloned().collect());
    }

    let child_paths = disambiguated_child_paths(&current_segments, &node.children);
    let mut assigned = HashSet::new();
    for (child, child_segments) in node.children.iter().zip(child_paths.iter()) {
        let child_assigned = collect_visible_targets(child, child_segments, assignments)?;
        assigned.extend(child_assigned);
    }

    let relative_path = joined_relative_path(&current_segments);
    for paper_id in &node.paper_ids {
        if assigned.insert(paper_id.clone()) {
            assign_visible_target(assignments, paper_id, &relative_path)?;
        }
    }
    Ok(assigned)
}

fn assign_visible_target(
    assignments: &mut HashMap<String, String>,
    paper_id: &str,
    relative_path: &str,
) -> Result<()> {
    if let Some(existing) = assignments.get(paper_id) {
        if existing != relative_path {
            return Err(AppError::Validation(format!(
                "paper '{}' was assigned to multiple visible taxonomy paths ('{}' and '{}')",
                paper_id, existing, relative_path
            )));
        }
        return Ok(());
    }

    assignments.insert(paper_id.to_string(), relative_path.to_string());
    Ok(())
}

fn disambiguated_child_paths(
    parent_segments: &[String],
    children: &[ReferenceTaxonomyNode],
) -> Vec<Vec<String>> {
    let mut paths = children
        .iter()
        .map(|child| {
            let mut path = parent_segments.to_vec();
            let segment = node_folder_segment(child);
            if path.last() != Some(&segment) {
                path.push(segment);
            }
            path
        })
        .collect::<Vec<_>>();

    let mut counts = HashMap::<String, usize>::new();
    for path in &paths {
        *counts.entry(joined_relative_path(path)).or_insert(0) += 1;
    }

    for (path, child) in paths.iter_mut().zip(children.iter()) {
        let key = joined_relative_path(path);
        if counts.get(&key).copied().unwrap_or_default() > 1 {
            let disambiguator = slugify_path_segment(&child.node_id);
            if disambiguator.is_empty() {
                continue;
            }
            if let Some(last) = path.last_mut() {
                *last = format!("{last}__{disambiguator}");
            } else {
                path.push(disambiguator);
            }
        }
    }

    paths
}

fn joined_relative_path(segments: &[String]) -> String {
    if segments.is_empty() {
        ".".to_string()
    } else {
        segments.join("/")
    }
}

fn node_folder_segment(node: &ReferenceTaxonomyNode) -> String {
    let mut parts = node
        .taxonomy_keywords
        .iter()
        .map(|keyword| slugify_path_segment(keyword))
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    parts.dedup();
    let segment = parts.into_iter().take(2).collect::<Vec<_>>().join("__");
    if segment.is_empty() {
        let fallback = slugify_path_segment(&node.node_id);
        if fallback.is_empty() {
            "node".to_string()
        } else {
            fallback
        }
    } else {
        segment
    }
}

fn render_taxonomy_keywords(node: &ReferenceTaxonomyNode) -> String {
    if node.taxonomy_keywords.is_empty() {
        "(unlabeled)".to_string()
    } else {
        node.taxonomy_keywords.join(", ")
    }
}

#[must_use]
pub fn preview_category_tree(node: &ReferenceTaxonomyNode) -> CategoryTree {
    let mut children = node
        .children
        .iter()
        .map(preview_category_tree)
        .collect::<Vec<_>>();
    if children.is_empty() {
        children.extend(
            node.representative_titles
                .iter()
                .cloned()
                .map(|title| CategoryTree {
                    name: title,
                    children: Vec::new(),
                }),
        );
    }

    CategoryTree {
        name: taxonomy_preview_label(node),
        children,
    }
}

fn taxonomy_preview_label(node: &ReferenceTaxonomyNode) -> String {
    let paper_label = if node.paper_count == 1 {
        "1 paper".to_string()
    } else {
        format!("{} papers", node.paper_count)
    };
    let keyword_label = if node.taxonomy_keywords.is_empty() {
        match node.node_type.as_str() {
            "root" => "Root".to_string(),
            "flat-cluster" => format!("Cluster {}", node.flat_cluster_label.unwrap_or_default()),
            _ => format!("Merge {}", node.node_id),
        }
    } else if node.node_type == "flat-cluster" {
        format!(
            "Cluster {}: {}",
            node.flat_cluster_label.unwrap_or_default(),
            node.taxonomy_keywords.join(", ")
        )
    } else if node.node_type == "root" {
        format!("Root: {}", node.taxonomy_keywords.join(", "))
    } else {
        node.taxonomy_keywords.join(", ")
    };
    format!("{keyword_label} [{paper_label}]")
}

fn paper_ids_for_indices(indices: &[usize], papers: &[PreparedPaper]) -> Vec<String> {
    let mut items = indices
        .iter()
        .map(|index| {
            (
                papers[*index].title.to_ascii_lowercase(),
                papers[*index].paper_id.clone(),
            )
        })
        .collect::<Vec<_>>();
    items.sort();
    items.into_iter().map(|(_, paper_id)| paper_id).collect()
}

fn representative_titles(
    node: &crate::papers::cluster::WorkingNode,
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
                papers[*index].title.to_ascii_lowercase(),
                papers[*index].paper_id.clone(),
                papers[*index].title.clone(),
            )
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    ranked
        .into_iter()
        .take(MAX_SAMPLE_TITLES)
        .map(|(_, _, _, title)| title)
        .collect()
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

fn normalize_keywords(raw_keywords: &[String]) -> Result<Vec<String>> {
    normalize_keywords_limited(raw_keywords, None)
}

fn normalize_keywords_limited(
    raw_keywords: &[String],
    limit: Option<usize>,
) -> Result<Vec<String>> {
    if raw_keywords.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen = HashSet::<String>::new();
    let mut keywords = Vec::new();
    for raw in raw_keywords {
        let keyword = raw
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if !keyword.is_empty() && seen.insert(keyword.clone()) {
            keywords.push(keyword);
            if limit.is_some_and(|max| keywords.len() >= max) {
                break;
            }
        }
    }
    Ok(keywords)
}

fn paper_keyword_response_schema() -> JsonResponseSchema {
    JsonResponseSchema::new(
        "reference_paper_keywords",
        json!({
            "type": "object",
            "properties": {
                "papers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "paper_id": {"type": "string"},
                            "keywords": {
                                "type": "array",
                                "items": {"type": "string"}
                            }
                        },
                        "required": ["paper_id", "keywords"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["papers"],
            "additionalProperties": false
        }),
    )
}

fn node_keyword_response_schema() -> JsonResponseSchema {
    JsonResponseSchema::new(
        "reference_node_keywords",
        json!({
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "string"},
                            "taxonomy_keywords": {
                                "type": "array",
                                "items": {"type": "string"}
                            }
                        },
                        "required": ["node_id", "taxonomy_keywords"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["nodes"],
            "additionalProperties": false
        }),
    )
}

fn extract_abstract_text(value: &str) -> Option<String> {
    if value.trim().is_empty() {
        return None;
    }

    let lines = value.lines().map(str::trim).collect::<Vec<_>>();
    for (index, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }

        if let Some(body) = abstract_inline_regex()
            .captures(line)
            .and_then(|captures| captures.name("body"))
            .map(|body| body.as_str().trim().to_string())
        {
            return consume_abstract_lines(
                std::iter::once(body).chain(lines[index + 1..].iter().map(|line| line.to_string())),
            );
        }

        if abstract_heading_regex().is_match(line) {
            return consume_abstract_lines(lines[index + 1..].iter().map(|line| line.to_string()));
        }
    }
    None
}

fn consume_abstract_lines<I>(lines: I) -> Option<String>
where
    I: IntoIterator<Item = String>,
{
    let mut collected = Vec::new();
    for line in lines {
        let stripped = line.trim();
        if stripped.is_empty() {
            if !collected.is_empty() {
                break;
            }
            continue;
        }
        if section_heading_regex().is_match(stripped) {
            break;
        }
        collected.push(stripped.to_string());
    }

    let abstract_text = collected.join(" ");
    let abstract_text = abstract_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (!abstract_text.is_empty()).then_some(abstract_text)
}

fn abstract_heading_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"(?i)^\s*abstract\s*[:.]?\s*$").expect("valid abstract regex"))
}

fn abstract_inline_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"(?i)^\s*abstract\s*[:.\-]?\s+(?P<body>.+)$")
            .expect("valid abstract inline regex")
    })
}

fn section_heading_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*(?:\d+(?:\.\d+)*)?\s*(?:introduction|keywords|index terms|related work|background|method(?:s)?|materials?|results?|discussion|experiments?|evaluation|conclusion|references)\s*[:.]?\s*$",
        )
        .expect("valid section heading regex")
    })
}

fn default_output_dir(set_id: &str, options: &ReferenceTaxonomyOptions) -> Result<PathBuf> {
    Ok(shared_cache_root()?
        .join(set_id)
        .join(DEFAULT_OUTPUT_SUBDIR)
        .join(format!(
            "{}__{}",
            slugify_path_segment(provider_name(options.embedding_provider)),
            slugify_path_segment(&options.embedding_model)
        )))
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

fn provider_name(provider: LlmProvider) -> &'static str {
    match provider {
        LlmProvider::Openai => "openai",
        LlmProvider::Ollama => "ollama",
        LlmProvider::Gemini => "gemini",
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::{
        EmbeddingComputationSummary, KeywordCount, NodeKeywordRequest, NodeKeywordResponseEntry,
        PaperKeywordRequest, PaperKeywordResponseEntry, PreparedPaper, ReferenceTaxonomyNode,
        ReferenceTaxonomyTreeEditKind, assign_tree_levels,
        build_move_actions_from_edited_reference_taxonomy,
        build_move_actions_from_reference_taxonomy, edit_reference_taxonomy_tree,
        extract_abstract_text, normalize_keywords, render_report_markdown,
        validate_node_keyword_response, validate_paper_keyword_response,
    };
    use crate::{llm::LlmUsageSummary, papers::PaperText};
    use std::path::PathBuf;

    #[test]
    fn extracts_abstract_after_heading() {
        let text = "Title\n\nAbstract\nThis is the abstract.\nIt continues.\n\nIntroduction\nBody";
        assert_eq!(
            extract_abstract_text(text).as_deref(),
            Some("This is the abstract. It continues.")
        );
    }

    #[test]
    fn extracts_inline_abstract() {
        let text = "Abstract: This is the abstract.\nSecond sentence.\n1 Introduction\nBody";
        assert_eq!(
            extract_abstract_text(text).as_deref(),
            Some("This is the abstract. Second sentence.")
        );
    }

    #[test]
    fn assigns_tree_levels_bottom_up() {
        let mut node = ReferenceTaxonomyNode {
            node_id: "root".to_string(),
            node_type: "root".to_string(),
            merge_height: 1.0,
            tree_level: 0,
            paper_count: 4,
            paper_ids: Vec::new(),
            representative_titles: Vec::new(),
            flat_cluster_label: None,
            taxonomy_keywords: Vec::new(),
            keyword_source_counts: Vec::new(),
            children: vec![
                ReferenceTaxonomyNode {
                    node_id: "cluster-1".to_string(),
                    node_type: "cluster".to_string(),
                    merge_height: 0.0,
                    tree_level: 0,
                    paper_count: 2,
                    paper_ids: Vec::new(),
                    representative_titles: Vec::new(),
                    flat_cluster_label: Some(1),
                    taxonomy_keywords: Vec::new(),
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
                ReferenceTaxonomyNode {
                    node_id: "merge-9".to_string(),
                    node_type: "merge".to_string(),
                    merge_height: 0.5,
                    tree_level: 0,
                    paper_count: 2,
                    paper_ids: Vec::new(),
                    representative_titles: Vec::new(),
                    flat_cluster_label: None,
                    taxonomy_keywords: Vec::new(),
                    keyword_source_counts: Vec::new(),
                    children: vec![ReferenceTaxonomyNode {
                        node_id: "cluster-2".to_string(),
                        node_type: "cluster".to_string(),
                        merge_height: 0.0,
                        tree_level: 0,
                        paper_count: 2,
                        paper_ids: Vec::new(),
                        representative_titles: Vec::new(),
                        flat_cluster_label: Some(2),
                        taxonomy_keywords: Vec::new(),
                        keyword_source_counts: Vec::new(),
                        children: Vec::new(),
                    }],
                },
            ],
        };

        assert_eq!(assign_tree_levels(&mut node), 3);
        assert_eq!(node.tree_level, 3);
        assert_eq!(node.children[0].tree_level, 1);
        assert_eq!(node.children[1].tree_level, 2);
    }

    #[test]
    fn validates_paper_keyword_response_against_batch() {
        let batch = vec![
            PaperKeywordRequest {
                paper_id: "p1".to_string(),
                title: "Paper 1".to_string(),
                source_kind: "pdf_abstract".to_string(),
                text: "abstract".to_string(),
            },
            PaperKeywordRequest {
                paper_id: "p2".to_string(),
                title: "Paper 2".to_string(),
                source_kind: "title_fallback".to_string(),
                text: "title".to_string(),
            },
        ];
        let response = vec![
            PaperKeywordResponseEntry {
                paper_id: "p1".to_string(),
                keywords: vec!["Graph Learning".to_string(), "graph learning".to_string()],
            },
            PaperKeywordResponseEntry {
                paper_id: "p2".to_string(),
                keywords: vec!["Optimization".to_string()],
            },
        ];

        let records = validate_paper_keyword_response(&response, &batch, 12)
            .expect("response should validate");
        assert_eq!(records[0].keywords, vec!["graph learning"]);
        assert_eq!(records[1].source_kind, "title_fallback");
    }

    #[test]
    fn rejects_unknown_node_keyword_response_ids() {
        let batch = vec![NodeKeywordRequest {
            node_id: "cluster-1".to_string(),
            node_type: "cluster".to_string(),
            tree_level: 1,
            paper_count: 2,
            child_node_ids: Vec::new(),
            ranked_keywords: vec![KeywordCount {
                keyword: "graph learning".to_string(),
                count: 2,
            }],
        }];
        let response = vec![NodeKeywordResponseEntry {
            node_id: "cluster-99".to_string(),
            taxonomy_keywords: vec!["graph learning".to_string()],
        }];
        let err = validate_node_keyword_response(&response, &batch).expect_err("unknown ids fail");
        assert!(err.to_string().contains("unknown node_id"));
    }

    #[test]
    fn normalize_keywords_dedupes_case_insensitively() {
        let normalized = normalize_keywords(&[
            "Graph Learning".to_string(),
            " graph   learning ".to_string(),
            "Optimization".to_string(),
        ])
        .expect("keywords normalize");
        assert_eq!(normalized, vec!["graph learning", "optimization"]);
    }

    #[test]
    fn markdown_render_includes_taxonomy_keywords() {
        let report = super::ReferenceTaxonomyReport {
            manifest_path: PathBuf::from("assets/testsets/demo.toml"),
            output_dir: PathBuf::from("/tmp/out"),
            paper_keywords_path: PathBuf::from("/tmp/out/paper_keywords.json"),
            json_path: PathBuf::from("/tmp/out/taxonomy.json"),
            markdown_path: PathBuf::from("/tmp/out/taxonomy.md"),
            set_id: "demo".to_string(),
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
            paper_count: 4,
            flat_cluster_count: 2,
            ari: 0.2,
            nmi: 0.3,
            full_tree_level_count: 3,
            tree_level_count: 2,
            merge_depth: Some(2),
            paper_keyword_batch_size: 20,
            max_keywords_per_paper: 12,
            max_child_keywords_per_merge_node: 40,
            embedding_computation: EmbeddingComputationSummary {
                documents_embedded: 1,
                documents_reused: 3,
                chunk_count: 7,
            },
            embedding_usage: LlmUsageSummary::default(),
            taxonomy_paper_keyword_usage: LlmUsageSummary::default(),
            taxonomy_node_keyword_usage: LlmUsageSummary::default(),
            paper_keywords: Vec::new(),
            tree: ReferenceTaxonomyNode {
                node_id: "root".to_string(),
                node_type: "root".to_string(),
                merge_height: 1.0,
                tree_level: 2,
                paper_count: 4,
                paper_ids: Vec::new(),
                representative_titles: vec!["Paper A".to_string()],
                flat_cluster_label: None,
                taxonomy_keywords: vec!["machine learning".to_string()],
                keyword_source_counts: vec![KeywordCount {
                    keyword: "graph learning".to_string(),
                    count: 2,
                }],
                children: Vec::new(),
            },
        };

        let rendered = render_report_markdown(&report);
        assert!(rendered.contains("Root: machine learning"));
        assert!(rendered.contains("source keywords: graph learning (2)"));
    }

    #[test]
    fn move_actions_follow_deepest_visible_taxonomy_path() {
        let dir = tempdir().expect("tempdir");
        let output_root = dir.path().join("sorted");
        let prepared = vec![
            prepared_paper("paper-1", "file-1", dir.path().join("p1.pdf")),
            prepared_paper("paper-2", "file-2", dir.path().join("p2.pdf")),
            prepared_paper("paper-3", "file-3", dir.path().join("p3.pdf")),
        ];
        let papers = vec![
            paper_text("file-1", dir.path().join("p1.pdf")),
            paper_text("file-2", dir.path().join("p2.pdf")),
            paper_text("file-3", dir.path().join("p3.pdf")),
        ];
        let tree = ReferenceTaxonomyNode {
            node_id: "root".to_string(),
            node_type: "root".to_string(),
            merge_height: 1.0,
            tree_level: 3,
            paper_count: 3,
            paper_ids: vec![
                "paper-1".to_string(),
                "paper-2".to_string(),
                "paper-3".to_string(),
            ],
            representative_titles: Vec::new(),
            flat_cluster_label: None,
            taxonomy_keywords: vec!["all papers".to_string()],
            keyword_source_counts: Vec::new(),
            children: vec![
                ReferenceTaxonomyNode {
                    node_id: "merge-10".to_string(),
                    node_type: "merge".to_string(),
                    merge_height: 0.7,
                    tree_level: 2,
                    paper_count: 2,
                    paper_ids: vec!["paper-1".to_string(), "paper-2".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: None,
                    taxonomy_keywords: vec!["machine learning".to_string()],
                    keyword_source_counts: Vec::new(),
                    children: vec![
                        ReferenceTaxonomyNode {
                            node_id: "cluster-1".to_string(),
                            node_type: "cluster".to_string(),
                            merge_height: 0.0,
                            tree_level: 1,
                            paper_count: 1,
                            paper_ids: vec!["paper-1".to_string()],
                            representative_titles: Vec::new(),
                            flat_cluster_label: Some(1),
                            taxonomy_keywords: vec!["graph learning".to_string()],
                            keyword_source_counts: Vec::new(),
                            children: Vec::new(),
                        },
                        ReferenceTaxonomyNode {
                            node_id: "cluster-2".to_string(),
                            node_type: "cluster".to_string(),
                            merge_height: 0.0,
                            tree_level: 1,
                            paper_count: 1,
                            paper_ids: vec!["paper-2".to_string()],
                            representative_titles: Vec::new(),
                            flat_cluster_label: Some(2),
                            taxonomy_keywords: vec!["computer vision".to_string()],
                            keyword_source_counts: Vec::new(),
                            children: Vec::new(),
                        },
                    ],
                },
                ReferenceTaxonomyNode {
                    node_id: "cluster-3".to_string(),
                    node_type: "cluster".to_string(),
                    merge_height: 0.0,
                    tree_level: 1,
                    paper_count: 1,
                    paper_ids: vec!["paper-3".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: Some(3),
                    taxonomy_keywords: vec!["physics".to_string()],
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
            ],
        };

        let actions =
            build_move_actions_from_reference_taxonomy(&output_root, &prepared, &papers, &tree)
                .expect("taxonomy move plan");

        let destinations = actions
            .iter()
            .map(|action| action.destination.display().to_string())
            .collect::<Vec<_>>();
        assert!(
            destinations
                .iter()
                .any(|path| path.contains("machine-learning/graph-learning/p1.pdf"))
        );
        assert!(
            destinations
                .iter()
                .any(|path| path.contains("machine-learning/computer-vision/p2.pdf"))
        );
        assert!(
            destinations
                .iter()
                .any(|path| path.contains("physics/p3.pdf"))
        );
        assert!(destinations.iter().all(|path| !path.contains("root")));
    }

    #[test]
    fn duplicate_sibling_keywords_are_disambiguated() {
        let dir = tempdir().expect("tempdir");
        let output_root = dir.path().join("sorted");
        let prepared = vec![
            prepared_paper("paper-1", "file-1", dir.path().join("a.pdf")),
            prepared_paper("paper-2", "file-2", dir.path().join("b.pdf")),
        ];
        let papers = vec![
            paper_text("file-1", dir.path().join("a.pdf")),
            paper_text("file-2", dir.path().join("b.pdf")),
        ];
        let tree = ReferenceTaxonomyNode {
            node_id: "root".to_string(),
            node_type: "root".to_string(),
            merge_height: 1.0,
            tree_level: 2,
            paper_count: 2,
            paper_ids: vec!["paper-1".to_string(), "paper-2".to_string()],
            representative_titles: Vec::new(),
            flat_cluster_label: None,
            taxonomy_keywords: Vec::new(),
            keyword_source_counts: Vec::new(),
            children: vec![
                ReferenceTaxonomyNode {
                    node_id: "cluster-1".to_string(),
                    node_type: "cluster".to_string(),
                    merge_height: 0.0,
                    tree_level: 1,
                    paper_count: 1,
                    paper_ids: vec!["paper-1".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: Some(1),
                    taxonomy_keywords: vec!["physics".to_string()],
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
                ReferenceTaxonomyNode {
                    node_id: "cluster-2".to_string(),
                    node_type: "cluster".to_string(),
                    merge_height: 0.0,
                    tree_level: 1,
                    paper_count: 1,
                    paper_ids: vec!["paper-2".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: Some(2),
                    taxonomy_keywords: vec!["physics".to_string()],
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
            ],
        };

        let actions =
            build_move_actions_from_reference_taxonomy(&output_root, &prepared, &papers, &tree)
                .expect("taxonomy move plan");
        let parents = actions
            .iter()
            .map(|action| {
                action
                    .destination
                    .parent()
                    .expect("destination parent")
                    .strip_prefix(&output_root)
                    .expect("under output root")
                    .display()
                    .to_string()
            })
            .collect::<Vec<_>>();
        assert_eq!(parents.len(), 2);
        assert_ne!(parents[0], parents[1]);
        assert!(
            parents
                .iter()
                .all(|path| path.starts_with("physics__cluster-"))
        );
    }

    #[test]
    fn tree_edit_promotes_node_and_updates_aggregate_paper_ids() {
        let mut tree = editable_reference_tree();

        let outcome = edit_reference_taxonomy_tree(
            &mut tree,
            &[0, 0, 0],
            ReferenceTaxonomyTreeEditKind::PromoteOneLevel,
        );

        assert!(outcome.changed);
        assert_eq!(outcome.selected_path, vec![0, 1]);
        assert_eq!(
            tree.children
                .iter()
                .map(|node| node.node_id.as_str())
                .collect::<Vec<_>>(),
            vec!["merge-ai", "cluster-vision", "cluster-physics"]
        );
        assert_eq!(tree.children[0].paper_ids, vec!["paper-systems"]);
        assert_eq!(tree.children[1].paper_ids, vec!["paper-vision"]);
        assert_eq!(tree.paper_count, 3);
        assert_eq!(tree.tree_level, 3);
    }

    #[test]
    fn tree_edit_demotes_node_under_previous_sibling_and_rebuilds_actions() {
        let dir = tempdir().expect("tempdir");
        let mut tree = editable_reference_tree();
        let papers = vec![
            paper_text("paper-vision", dir.path().join("vision.pdf")),
            paper_text("paper-systems", dir.path().join("systems.pdf")),
            paper_text("paper-physics", dir.path().join("physics.pdf")),
        ];

        let outcome = edit_reference_taxonomy_tree(
            &mut tree,
            &[0, 1],
            ReferenceTaxonomyTreeEditKind::DemoteOneLevel,
        );
        let actions = build_move_actions_from_edited_reference_taxonomy(
            &dir.path().join("sorted"),
            &papers,
            &tree,
        )
        .expect("move actions should rebuild from edited taxonomy");

        assert!(outcome.changed);
        assert_eq!(outcome.selected_path, vec![0, 0, 2]);
        assert_eq!(tree.children.len(), 1);
        assert_eq!(tree.children[0].paper_ids.len(), 3);
        assert_eq!(tree.children[0].children[2].node_id, "cluster-physics");
        assert!(actions.iter().any(|action| {
            action
                .destination
                .display()
                .to_string()
                .contains("machine-learning/physics/physics.pdf")
        }));
    }

    #[test]
    fn tree_edit_ignores_root_first_sibling_and_synthetic_title_paths() {
        let mut tree = editable_reference_tree();
        tree.children[0].children[0].representative_titles = vec!["Vision Paper".to_string()];

        let root = edit_reference_taxonomy_tree(
            &mut tree,
            &[0],
            ReferenceTaxonomyTreeEditKind::DemoteOneLevel,
        );
        let first = edit_reference_taxonomy_tree(
            &mut tree,
            &[0, 0],
            ReferenceTaxonomyTreeEditKind::DemoteOneLevel,
        );
        let synthetic = edit_reference_taxonomy_tree(
            &mut tree,
            &[0, 0, 0, 0],
            ReferenceTaxonomyTreeEditKind::DemoteOneLevel,
        );

        assert!(!root.changed);
        assert!(!first.changed);
        assert!(!synthetic.changed);
        assert_eq!(tree.children.len(), 2);
        assert_eq!(tree.children[0].children.len(), 2);
    }

    fn prepared_paper(paper_id: &str, file_id: &str, path: PathBuf) -> PreparedPaper {
        PreparedPaper {
            paper_id: paper_id.to_string(),
            title: paper_id.to_string(),
            category: "cat".to_string(),
            subcategory: "sub".to_string(),
            abstract_excerpt: String::new(),
            file_id: file_id.to_string(),
            path,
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
                    keyword_source_counts: Vec::new(),
                    children: vec![
                        ReferenceTaxonomyNode {
                            node_id: "cluster-vision".to_string(),
                            node_type: "cluster".to_string(),
                            merge_height: 0.0,
                            tree_level: 1,
                            paper_count: 1,
                            paper_ids: vec!["paper-vision".to_string()],
                            representative_titles: Vec::new(),
                            flat_cluster_label: Some(1),
                            taxonomy_keywords: vec!["vision".to_string()],
                            keyword_source_counts: Vec::new(),
                            children: Vec::new(),
                        },
                        ReferenceTaxonomyNode {
                            node_id: "cluster-systems".to_string(),
                            node_type: "cluster".to_string(),
                            merge_height: 0.0,
                            tree_level: 1,
                            paper_count: 1,
                            paper_ids: vec!["paper-systems".to_string()],
                            representative_titles: Vec::new(),
                            flat_cluster_label: Some(2),
                            taxonomy_keywords: vec!["systems".to_string()],
                            keyword_source_counts: Vec::new(),
                            children: Vec::new(),
                        },
                    ],
                },
                ReferenceTaxonomyNode {
                    node_id: "cluster-physics".to_string(),
                    node_type: "cluster".to_string(),
                    merge_height: 0.0,
                    tree_level: 1,
                    paper_count: 1,
                    paper_ids: vec!["paper-physics".to_string()],
                    representative_titles: Vec::new(),
                    flat_cluster_label: Some(3),
                    taxonomy_keywords: vec!["physics".to_string()],
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
            ],
        }
    }
}
