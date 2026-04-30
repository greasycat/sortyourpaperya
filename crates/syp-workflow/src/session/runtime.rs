use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use syp_library::error::AppError as LibraryError;

use crate::{
    config::AppConfig,
    error::{AppError, Result},
    llm::{self, ChatConfig, build_client},
    papers::cluster::{
        ClusterLinkage, DEFAULT_FAST_UMAP_COMPONENTS, DEFAULT_FAST_UMAP_NEIGHBORS,
        DEFAULT_REFERENCE_CLUSTER_COUNT,
    },
    papers::extract::{ExtractorMode, extract_text_batch, reset_debug_extract_log},
    papers::placement::PlacementDecision,
    papers::reference_taxonomy::{
        DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE,
        DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE,
        DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER, ReferenceTaxonomyOptions,
        plan_reference_taxonomy_categorization_from_papers, preview_category_tree,
    },
    papers::taxonomy::{
        KeywordBatchProgress, ReferenceEmbeddingOptions, ReferenceEvidenceOptions,
        TaxonomyBatchProgress, collect_reference_evidence, extract_keywords_with_progress,
        merge_category_batches, synthesize_category_batches_with_progress,
    },
    papers::{
        KeywordStageState, PdfCandidate, SynthesizeCategoriesState, discovery::dedupe_candidates,
        discovery::discover_pdf_candidates, discovery::split_by_size,
    },
    report::{PlanAction, RunReport},
    session::{ExtractTextState, FilterSizeState, RunStage, RunWorkspace, StageFailure},
    terminal::{self, Verbosity},
};

use super::output_flow::{
    build_plan_stage, execute_plan_stage, existing_output_folders_for_taxonomy_merge,
    finalize_empty_run, generate_placements_stage, inspect_output_stage,
};

const KEYWORD_BATCH_PROGRESS_FILE: &str = "06-extract-keywords-partial-batches.json";
const TAXONOMY_BATCH_PROGRESS_FILE: &str = "07-synthesize-categories-partial-batches.json";

pub(crate) struct StagePlan {
    stages: Vec<RunStage>,
}

impl StagePlan {
    pub(crate) fn new(config: &AppConfig, include_llm_client: bool) -> Self {
        Self {
            stages: stage_sequence(config.rebuild && config.output.exists(), include_llm_client),
        }
    }

    pub(crate) fn embedding_assisted(config: &AppConfig) -> Self {
        Self {
            stages: embedding_assisted_stage_sequence(config.rebuild && config.output.exists()),
        }
    }

    pub(crate) fn announce(&self, verbosity: Verbosity, stage: RunStage) {
        if verbosity.quiet() || verbosity.verbose_enabled() {
            return;
        }
        let Some(index) = self.stages.iter().position(|candidate| *candidate == stage) else {
            return;
        };
        verbosity.info(format!(
            "[{}/{}] {}",
            index + 1,
            self.stages.len(),
            format_stage_description(verbosity, stage.description())
        ));
    }
}

pub(crate) fn format_stage_description(verbosity: Verbosity, description: &str) -> String {
    let Some((verb, remainder)) = description.split_once(' ') else {
        return verbosity.accent(description);
    };
    format!("{} {}", verbosity.accent(verb), remainder)
}

pub fn stage_sequence(include_discover_output: bool, include_llm_client: bool) -> Vec<RunStage> {
    let mut stages = vec![
        RunStage::DiscoverInput,
        RunStage::Dedupe,
        RunStage::FilterSize,
        RunStage::ExtractText,
    ];
    if include_discover_output {
        stages.insert(1, RunStage::DiscoverOutput);
    }
    if include_llm_client {
        stages.push(RunStage::BuildLlmClient);
    }
    stages.extend([
        RunStage::ExtractKeywords,
        RunStage::SynthesizeCategories,
        RunStage::InspectOutput,
        RunStage::GeneratePlacements,
        RunStage::BuildPlan,
        RunStage::ExecutePlan,
    ]);
    stages
}

pub fn embedding_assisted_stage_sequence(include_discover_output: bool) -> Vec<RunStage> {
    let mut stages = vec![
        RunStage::DiscoverInput,
        RunStage::Dedupe,
        RunStage::FilterSize,
        RunStage::ExtractText,
        RunStage::SynthesizeCategories,
        RunStage::BuildPlan,
        RunStage::ExecutePlan,
    ];
    if include_discover_output {
        stages.insert(1, RunStage::DiscoverOutput);
    }
    stages
}

pub(crate) fn log_stage(verbosity: Verbosity, stage: &str, message: String) {
    verbosity.stage_line(stage, message);
}

pub(crate) fn log_resume(verbosity: Verbosity, stage: &str, workspace: &RunWorkspace) {
    verbosity.debug_line(
        "RESUME",
        format!(
            "stage={} state_dir={}",
            verbosity.accent(stage),
            workspace.root_dir().display()
        ),
    );
}

pub(crate) fn log_timing(verbosity: Verbosity, stage: &str, elapsed: Duration) {
    if verbosity.verbose_enabled() {
        verbosity.debug_line(
            "TIMING",
            format!(
                "stage={} elapsed={}",
                verbosity.accent(stage),
                terminal::format_duration(elapsed)
            ),
        );
    }
}

pub(crate) async fn run_with_workspace(
    config: AppConfig,
    workspace: &mut RunWorkspace,
) -> Result<RunReport> {
    if config.embedding_assisted_clustering {
        return run_embedding_assisted_clustering_with_workspace(config, workspace).await;
    }

    let verbosity = Verbosity::new(config.verbose, config.debug, config.quiet);
    let run_started = Instant::now();
    let mut report = workspace
        .load_report()?
        .unwrap_or_else(|| RunReport::new(config.dry_run));
    report.dry_run = config.dry_run;
    let saved_keyword_state =
        workspace.load_stage::<KeywordStageState>(RunStage::ExtractKeywords)?;
    let saved_categories =
        workspace.load_stage::<SynthesizeCategoriesState>(RunStage::SynthesizeCategories)?;
    let saved_placements =
        workspace.load_stage::<Vec<PlacementDecision>>(RunStage::GeneratePlacements)?;
    let needs_llm =
        saved_keyword_state.is_none() || saved_categories.is_none() || saved_placements.is_none();
    let stage_plan = StagePlan::new(&config, needs_llm);

    let mut all_candidates = discover_input_stage(&config, workspace, verbosity, &stage_plan)?;
    if let Some(existing) = discover_output_stage(&config, workspace, verbosity, &stage_plan)? {
        all_candidates.extend(existing);
    }

    let all_candidates = dedupe_stage(all_candidates, workspace, verbosity, &stage_plan)?;
    report.scanned = all_candidates.len();
    workspace.save_report(&report)?;

    let filter_state =
        filter_size_stage(all_candidates, &config, workspace, verbosity, &stage_plan)?;
    report.skipped = filter_state.skipped.len();
    workspace.save_report(&report)?;

    let extract_state =
        extract_text_stage(&filter_state, &config, workspace, verbosity, &stage_plan).await?;
    for failure in &extract_state.failures {
        verbosity.warn_line(
            "EXTRACT",
            format!("{}: {}", failure.path.display(), failure.reason),
        );
    }
    report.failed += extract_state.failures.len();
    report.processed = extract_state.papers.len();
    workspace.save_report(&report)?;

    if extract_state.papers.is_empty() {
        return finalize_empty_run(report, workspace, verbosity, run_started.elapsed());
    }

    let llm_client = build_llm_client_stage(&config, needs_llm, workspace, verbosity, &stage_plan)?;
    let keyword_sets = extract_keywords_stage(
        saved_keyword_state,
        llm_client.as_ref(),
        &extract_state,
        &config,
        &mut report,
        workspace,
        verbosity,
        &stage_plan,
    )
    .await?;
    let categories_state = if let Some(saved) = saved_categories {
        workspace.remove_artifact(TAXONOMY_BATCH_PROGRESS_FILE)?;
        saved
    } else {
        synthesize_categories_stage(
            llm_client.as_ref(),
            &extract_state.papers,
            &keyword_sets,
            &config,
            &mut report,
            workspace,
            verbosity,
            &stage_plan,
        )
        .await?
    };
    let categories = inspect_output_stage(
        &categories_state,
        llm_client.as_ref(),
        &config,
        &mut report,
        workspace,
        verbosity,
        &stage_plan,
    )
    .await?;
    let placements = generate_placements_stage(
        saved_placements,
        llm_client.as_ref(),
        &extract_state,
        &keyword_sets.keyword_sets,
        &keyword_sets.preliminary_pairs,
        &categories,
        &config,
        &mut report,
        workspace,
        verbosity,
        &stage_plan,
    )
    .await?;
    let actions = build_plan_stage(
        &extract_state,
        &placements,
        &config,
        workspace,
        verbosity,
        &stage_plan,
    )?;
    report.actions = actions;
    workspace.save_report(&report)?;

    execute_plan_stage(&report, &config, workspace, verbosity, &stage_plan)?;

    if !verbosity.quiet() {
        terminal::report::print_report(&report, verbosity);
        terminal::report::print_category_tree(&categories, verbosity);
    }
    log_timing(verbosity, "total", run_started.elapsed());
    workspace.save_report(&report)?;
    workspace.mark_completed()?;

    Ok(report)
}

async fn run_embedding_assisted_clustering_with_workspace(
    config: AppConfig,
    workspace: &mut RunWorkspace,
) -> Result<RunReport> {
    let verbosity = Verbosity::new(config.verbose, config.debug, config.quiet);
    let run_started = Instant::now();
    let stage_plan = StagePlan::embedding_assisted(&config);
    let mut report = workspace
        .load_report()?
        .unwrap_or_else(|| RunReport::new(config.dry_run));
    report.dry_run = config.dry_run;

    if !config.dry_run
        && workspace.last_completed_stage() == Some(RunStage::Completed)
        && let Some(actions) = workspace.load_stage::<Vec<PlanAction>>(RunStage::BuildPlan)?
    {
        report.actions = actions;
        workspace.save_report(&report)?;
        execute_plan_stage(&report, &config, workspace, verbosity, &stage_plan)?;
        workspace.save_report(&report)?;
        workspace.mark_completed()?;
        if !verbosity.quiet() {
            terminal::report::print_report(&report, verbosity);
        }
        log_timing(verbosity, "total", run_started.elapsed());
        return Ok(report);
    }

    let mut all_candidates = discover_input_stage(&config, workspace, verbosity, &stage_plan)?;
    if let Some(existing) = discover_output_stage(&config, workspace, verbosity, &stage_plan)? {
        all_candidates.extend(existing);
    }

    let all_candidates = dedupe_stage(all_candidates, workspace, verbosity, &stage_plan)?;
    report.scanned = all_candidates.len();
    workspace.save_report(&report)?;

    let filter_state =
        filter_size_stage(all_candidates, &config, workspace, verbosity, &stage_plan)?;
    report.skipped = filter_state.skipped.len();
    workspace.save_report(&report)?;

    let extract_state =
        extract_text_stage(&filter_state, &config, workspace, verbosity, &stage_plan).await?;
    for failure in &extract_state.failures {
        verbosity.warn_line(
            "EXTRACT",
            format!("{}: {}", failure.path.display(), failure.reason),
        );
    }
    report.failed = extract_state.failures.len();
    report.processed = extract_state.papers.len();
    workspace.save_report(&report)?;

    if extract_state.papers.is_empty() {
        return finalize_empty_run(report, workspace, verbosity, run_started.elapsed());
    }

    stage_plan.announce(verbosity, RunStage::SynthesizeCategories);
    let taxonomy_options = ReferenceTaxonomyOptions {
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
        cluster_count: DEFAULT_REFERENCE_CLUSTER_COUNT,
        linkage: ClusterLinkage::Ward,
        output_dir: Some(workspace.root_dir().to_path_buf()),
        umap_n_components: DEFAULT_FAST_UMAP_COMPONENTS,
        umap_n_neighbors: DEFAULT_FAST_UMAP_NEIGHBORS,
        merge_depth: None,
        paper_keyword_batch_size: DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE,
        max_keywords_per_paper: DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER,
        max_child_keywords_per_merge_node:
            DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE,
    };
    let set_id = workspace.run_id().to_string();
    let result = plan_reference_taxonomy_categorization_from_papers(
        &config.input,
        &set_id,
        extract_state.papers.clone(),
        &taxonomy_options,
        &config.output,
        config.dry_run,
        verbosity,
    )
    .await?;

    report = result.run_report.clone();
    report.scanned = filter_state.accepted.len() + filter_state.skipped.len();
    report.processed = extract_state.papers.len();
    report.skipped = filter_state.skipped.len();
    report.failed = extract_state.failures.len();
    report.dry_run = config.dry_run;
    report.llm_usage.keywords = result
        .reference_taxonomy
        .taxonomy_paper_keyword_usage
        .clone();
    report.llm_usage.taxonomy = result
        .reference_taxonomy
        .taxonomy_node_keyword_usage
        .clone();
    report
        .llm_usage
        .taxonomy
        .merge(&result.reference_taxonomy.embedding_usage);
    workspace.save_stage(RunStage::BuildPlan, &report.actions)?;
    workspace.save_report(&report)?;
    workspace.save_artifact(
        super::workspace::SESSION_TAXONOMY_PREVIEW_FILE,
        &crate::session::SessionTaxonomyPreview {
            categories: vec![preview_category_tree(&result.reference_taxonomy.tree)],
        },
    )?;

    execute_plan_stage(&report, &config, workspace, verbosity, &stage_plan)?;

    if !verbosity.quiet() {
        terminal::report::print_report(&report, verbosity);
        terminal::report::print_category_tree(
            &[preview_category_tree(&result.reference_taxonomy.tree)],
            verbosity,
        );
    }
    log_timing(verbosity, "total", run_started.elapsed());
    workspace.save_report(&report)?;
    workspace.mark_completed()?;

    Ok(report)
}

fn discover_input_stage(
    config: &AppConfig,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<Vec<PdfCandidate>> {
    stage_plan.announce(verbosity, RunStage::DiscoverInput);
    if let Some(saved) = workspace.load_stage::<Vec<PdfCandidate>>(RunStage::DiscoverInput)? {
        log_resume(verbosity, "discover-input", workspace);
        return Ok(saved);
    }

    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "discover-input",
        format!(
            "scanning {} (recursive={})",
            config.input.display(),
            config.recursive
        ),
    );
    let discovered = discover_pdf_candidates(Path::new(&config.input), config.recursive)?;
    workspace.save_stage(RunStage::DiscoverInput, &discovered)?;
    log_stage(
        verbosity,
        "discover-input",
        format!("found {} candidate PDF(s)", discovered.len()),
    );
    log_timing(verbosity, "discover-input", stage_started.elapsed());
    Ok(discovered)
}

fn discover_output_stage(
    config: &AppConfig,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<Option<Vec<PdfCandidate>>> {
    if !(config.rebuild && config.output.exists()) {
        return Ok(None);
    }

    stage_plan.announce(verbosity, RunStage::DiscoverOutput);
    if let Some(saved) = workspace.load_stage::<Vec<PdfCandidate>>(RunStage::DiscoverOutput)? {
        log_resume(verbosity, "discover-output", workspace);
        return Ok(Some(saved));
    }

    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "discover-output",
        format!(
            "overwrite-output mode: scanning existing output {}",
            config.output.display()
        ),
    );
    let discovered = discover_pdf_candidates(Path::new(&config.output), true)?;
    workspace.save_stage(RunStage::DiscoverOutput, &discovered)?;
    log_stage(
        verbosity,
        "discover-output",
        format!("found {} existing output PDF(s)", discovered.len()),
    );
    log_timing(verbosity, "discover-output", stage_started.elapsed());
    Ok(Some(discovered))
}

fn dedupe_stage(
    all_candidates: Vec<PdfCandidate>,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<Vec<PdfCandidate>> {
    stage_plan.announce(verbosity, RunStage::Dedupe);
    if let Some(saved) = workspace.load_stage::<Vec<PdfCandidate>>(RunStage::Dedupe)? {
        log_resume(verbosity, "dedupe", workspace);
        return Ok(saved);
    }

    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "dedupe",
        format!("deduplicating {} path(s)", all_candidates.len()),
    );
    let deduped = dedupe_candidates(all_candidates)?;
    workspace.save_stage(RunStage::Dedupe, &deduped)?;
    log_stage(
        verbosity,
        "dedupe",
        format!("{} unique candidate PDF(s) remain", deduped.len()),
    );
    log_timing(verbosity, "dedupe", stage_started.elapsed());
    Ok(deduped)
}

fn filter_size_stage(
    all_candidates: Vec<PdfCandidate>,
    config: &AppConfig,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<FilterSizeState> {
    stage_plan.announce(verbosity, RunStage::FilterSize);
    if let Some(saved) = workspace.load_stage::<FilterSizeState>(RunStage::FilterSize)? {
        log_resume(verbosity, "filter-size", workspace);
        return Ok(saved);
    }

    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "filter-size",
        format!(
            "filtering {} candidate(s) at {}MB max",
            all_candidates.len(),
            config.max_file_size_mb
        ),
    );
    let (accepted, skipped) = split_by_size(all_candidates, config.max_file_size_mb);
    let state = FilterSizeState { accepted, skipped };
    workspace.save_stage(RunStage::FilterSize, &state)?;
    log_stage(
        verbosity,
        "filter-size",
        format!(
            "accepted {} PDF(s), skipped {} oversized PDF(s)",
            state.accepted.len(),
            state.skipped.len()
        ),
    );
    log_timing(verbosity, "filter-size", stage_started.elapsed());
    Ok(state)
}

async fn extract_text_stage(
    filter_state: &FilterSizeState,
    config: &AppConfig,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<ExtractTextState> {
    stage_plan.announce(verbosity, RunStage::ExtractText);
    if let Some(saved) = workspace.load_stage::<ExtractTextState>(RunStage::ExtractText)? {
        log_resume(verbosity, "extract-text", workspace);
        return Ok(saved);
    }

    reset_debug_extract_log(verbosity.verbose_enabled())?;
    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "preprocessing",
        format!(
            "extracting text and building llm-ready terms for {} PDF(s) with {} worker(s)",
            filter_state.accepted.len(),
            config.pdf_extract_workers
        ),
    );
    let (papers, failures) = extract_text_batch(
        &filter_state.accepted,
        config.page_cutoff,
        ExtractorMode::Auto,
        verbosity.verbose_enabled(),
        config.pdf_extract_workers,
        verbosity,
    )
    .await?;
    let state = ExtractTextState {
        papers,
        failures: failures
            .into_iter()
            .map(|(path, reason)| StageFailure { path, reason })
            .collect(),
    };
    workspace.save_stage(RunStage::ExtractText, &state)?;
    log_stage(
        verbosity,
        "preprocessing",
        format!(
            "produced {} paper text record(s); {} extraction failure(s)",
            state.papers.len(),
            state.failures.len()
        ),
    );
    log_timing(verbosity, "extract-text", stage_started.elapsed());
    Ok(state)
}

fn build_llm_client_stage(
    config: &AppConfig,
    needs_llm: bool,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<Option<Arc<dyn llm::LlmClient>>> {
    if !needs_llm {
        return Ok(None);
    }

    stage_plan.announce(verbosity, RunStage::BuildLlmClient);
    let stage_started = Instant::now();
    log_stage(
        verbosity,
        "build-llm-client",
        format!(
            "provider={:?} model={}",
            config.llm_provider, config.llm_model
        ),
    );
    let client = Arc::<dyn llm::LlmClient>::from(build_client(&ChatConfig {
        provider: config.llm_provider,
        model: config.llm_model.clone(),
        base_url: config.llm_base_url.clone(),
        api_key: config.resolved_api_key()?,
    })?);
    workspace.mark_stage(RunStage::BuildLlmClient)?;
    log_stage(verbosity, "build-llm-client", "client ready".to_string());
    log_timing(verbosity, "build-llm-client", stage_started.elapsed());
    Ok(Some(client))
}

async fn extract_keywords_stage(
    saved_keyword_state: Option<KeywordStageState>,
    llm_client: Option<&Arc<dyn llm::LlmClient>>,
    extract_state: &ExtractTextState,
    config: &AppConfig,
    report: &mut RunReport,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<KeywordStageState> {
    stage_plan.announce(verbosity, RunStage::ExtractKeywords);
    if let Some(saved) = saved_keyword_state {
        if saved.is_complete() {
            workspace.remove_artifact(KEYWORD_BATCH_PROGRESS_FILE)?;
            log_resume(verbosity, "extract-keywords", workspace);
            return Ok(saved);
        }

        log_stage(
            verbosity,
            "extract-keywords",
            "saved keyword state is missing preliminary categories; rerunning keyword extraction"
                .to_string(),
        );
    }

    let stage_started = Instant::now();
    let saved_progress = workspace
        .load_artifact::<KeywordBatchProgress>(KEYWORD_BATCH_PROGRESS_FILE)?
        .unwrap_or_default();
    if !saved_progress.completed_batches.is_empty() {
        report.llm_usage.keywords = saved_progress.usage.clone();
        workspace.save_report(report)?;
    }
    let (keyword_state, usage) = extract_keywords_with_progress(
        Arc::clone(require_llm_client(llm_client)?),
        &extract_state.papers,
        config.keyword_batch_size,
        config.batch_start_delay_ms,
        saved_progress,
        |progress| {
            report.llm_usage.keywords = progress.usage.clone();
            workspace
                .save_artifact(KEYWORD_BATCH_PROGRESS_FILE, progress)
                .map_err(|err| LibraryError::Execution(err.to_string()))?;
            workspace
                .save_report(report)
                .map_err(|err| LibraryError::Execution(err.to_string()))
        },
        verbosity,
    )
    .await?;
    report.llm_usage.keywords = usage;
    workspace.save_stage(RunStage::ExtractKeywords, &keyword_state)?;
    workspace.remove_artifact(KEYWORD_BATCH_PROGRESS_FILE)?;
    workspace.save_report(report)?;
    log_timing(verbosity, "extract-keywords", stage_started.elapsed());
    Ok(keyword_state)
}

#[allow(clippy::too_many_arguments)]
async fn synthesize_categories_stage(
    llm_client: Option<&Arc<dyn llm::LlmClient>>,
    papers: &[crate::papers::PaperText],
    keyword_state: &KeywordStageState,
    config: &AppConfig,
    report: &mut RunReport,
    workspace: &mut RunWorkspace,
    verbosity: Verbosity,
    stage_plan: &StagePlan,
) -> Result<SynthesizeCategoriesState> {
    stage_plan.announce(verbosity, RunStage::SynthesizeCategories);
    let stage_started = Instant::now();
    let saved_progress = workspace
        .load_artifact::<TaxonomyBatchProgress>(TAXONOMY_BATCH_PROGRESS_FILE)?
        .unwrap_or_default();
    if !saved_progress.completed_batches.is_empty() {
        report.llm_usage.taxonomy = saved_progress.usage.clone();
        workspace.save_report(report)?;
    }
    let batch_progress = synthesize_category_batches_with_progress(
        require_llm_client(llm_client)?.as_ref(),
        &keyword_state.preliminary_pairs,
        config.category_depth,
        config.taxonomy_batch_size,
        config.batch_start_delay_ms,
        saved_progress,
        |progress| {
            report.llm_usage.taxonomy = progress.usage.clone();
            workspace
                .save_artifact(TAXONOMY_BATCH_PROGRESS_FILE, progress)
                .map_err(|err| LibraryError::Execution(err.to_string()))?;
            workspace
                .save_report(report)
                .map_err(|err| LibraryError::Execution(err.to_string()))
        },
        verbosity,
    )
    .await?;
    let partial_categories = batch_progress
        .completed_batches
        .iter()
        .map(|batch| batch.categories.clone())
        .collect::<Vec<_>>();
    let (reference_evidence, reference_usage) = collect_reference_evidence(
        papers,
        &ReferenceEvidenceOptions {
            assistance: config.taxonomy_assistance,
            reference_manifest_path: config.reference_manifest_path.clone(),
            reference_top_k: config.reference_top_k,
            embedding: ReferenceEmbeddingOptions {
                provider: config.embedding_provider,
                model: config.embedding_model.clone(),
                base_url: config.embedding_base_url.clone(),
                api_key: config.resolved_embedding_api_key()?,
            },
        },
        verbosity,
    )
    .await?;
    let existing_output_folders = existing_output_folders_for_taxonomy_merge(config)?;
    let (categories, merge_usage) = merge_category_batches(
        require_llm_client(llm_client)?.as_ref(),
        &partial_categories,
        config.category_depth,
        config.subcategories_suggestion_number,
        None,
        existing_output_folders.as_deref(),
        reference_evidence.as_ref(),
        verbosity,
    )
    .await?;
    let mut usage = batch_progress.usage;
    usage.merge(&reference_usage);
    usage.merge(&merge_usage);
    report.llm_usage.taxonomy = usage;
    let state = SynthesizeCategoriesState {
        categories,
        partial_categories,
        reference_evidence,
    };
    workspace.save_stage(RunStage::SynthesizeCategories, &state)?;
    workspace.remove_artifact(TAXONOMY_BATCH_PROGRESS_FILE)?;
    workspace.save_report(report)?;
    log_timing(verbosity, "synthesize-categories", stage_started.elapsed());
    Ok(state)
}

fn require_llm_client(
    client: Option<&Arc<dyn llm::LlmClient>>,
) -> Result<&Arc<dyn llm::LlmClient>> {
    client.ok_or_else(|| AppError::Execution("missing llm client".to_string()))
}
