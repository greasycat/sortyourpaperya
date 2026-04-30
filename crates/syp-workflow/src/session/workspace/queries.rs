use std::{fs, path::Path};

use crate::{
    error::{AppError, Result},
    llm::LlmProvider,
    papers::SynthesizeCategoriesState,
    report::RunReport,
};

use super::{
    LEGACY_SESSION_TREE_PREVIEW_FILE, SESSION_TAXONOMY_PREVIEW_FILE,
    paths::{LATEST_RUN_FILE, MANIFEST_FILE, resume_workspaces_root},
    store::read_json,
    types::{
        RunManifest, RunStage, RunSummary, RunWorkspace, SessionConfigSummary, SessionDetails,
        SessionStatusSummary, SessionTaxonomyPreview,
    },
};

impl RunWorkspace {
    pub fn list_runs() -> Result<Vec<RunSummary>> {
        list_runs_from_resume_root(&resume_workspaces_root()?)
    }

    pub fn runs_root() -> Result<std::path::PathBuf> {
        resume_workspaces_root()
    }

    pub fn resolve_run(run_id: &str) -> Result<RunSummary> {
        resolve_run_in_resume_root(run_id, &resume_workspaces_root()?)
    }

    pub fn inspect_run(run: &RunSummary) -> Result<SessionDetails> {
        let workspace = Self::open_in(&run.cwd, &run.run_id)?;
        workspace.inspect_with_summary(run.clone())
    }

    pub fn inspect_run_status(run: &RunSummary) -> Result<SessionStatusSummary> {
        let workspace = Self::open_in(&run.cwd, &run.run_id)?;
        Ok(workspace.inspect_status(run))
    }

    pub fn inspect(&self) -> Result<SessionDetails> {
        self.inspect_with_summary(self.summary(false))
    }

    fn inspect_with_summary(&self, run: RunSummary) -> Result<SessionDetails> {
        let config = self.load_config()?;
        let report = self.load_report()?;
        let taxonomy = self
            .load_stage::<SynthesizeCategoriesState>(RunStage::SynthesizeCategories)?
            .map(|state| state.categories);
        let taxonomy_preview = if let Some(categories) = taxonomy.clone() {
            Some(SessionTaxonomyPreview { categories })
        } else {
            self.load_taxonomy_preview()?
        };
        let status = status_from_report(&run, report.as_ref());

        Ok(SessionDetails {
            run,
            config: SessionConfigSummary {
                dry_run: config.dry_run,
                llm_provider: llm_provider_label(config.llm_provider).to_string(),
                llm_model: config.llm_model,
            },
            status,
            report,
            taxonomy,
            taxonomy_preview,
            available_stage_artifacts: available_stage_artifacts(&self.root_dir),
        })
    }

    fn inspect_status(&self, run: &RunSummary) -> SessionStatusSummary {
        let report = self.load_report().ok().flatten();
        status_from_report(run, report.as_ref())
    }

    fn load_taxonomy_preview(&self) -> Result<Option<SessionTaxonomyPreview>> {
        self.load_artifact::<SessionTaxonomyPreview>(SESSION_TAXONOMY_PREVIEW_FILE)?
            .map_or_else(
                || self.load_artifact::<SessionTaxonomyPreview>(LEGACY_SESSION_TREE_PREVIEW_FILE),
                |preview| Ok(Some(preview)),
            )
    }

    fn summary(&self, is_latest: bool) -> RunSummary {
        RunSummary {
            run_id: self.manifest.run_id.clone(),
            created_unix_ms: self.manifest.created_unix_ms,
            cwd: self.manifest.cwd.clone(),
            last_completed_stage: self.manifest.last_completed_stage,
            is_latest,
        }
    }

    #[cfg(test)]
    pub(crate) fn list_runs_with_cache_root(
        base_dir: &Path,
        cache_root: &Path,
    ) -> Result<Vec<RunSummary>> {
        list_runs_from_cache_root(base_dir, cache_root)
    }

    #[cfg(test)]
    pub(crate) fn list_runs_with_resume_root_for_tests(
        resume_root: &Path,
    ) -> Result<Vec<RunSummary>> {
        list_runs_from_resume_root(resume_root)
    }

    #[cfg(test)]
    pub(crate) fn resolve_run_with_resume_root_for_tests(
        run_id: &str,
        resume_root: &Path,
    ) -> Result<RunSummary> {
        resolve_run_in_resume_root(run_id, resume_root)
    }
}

pub(super) fn list_runs_from_cache_root(
    base_dir: &Path,
    cache_root: &Path,
) -> Result<Vec<RunSummary>> {
    list_runs_from_cache_root_filtered(cache_root, Some(base_dir))
}

fn list_runs_from_resume_root(resume_root: &Path) -> Result<Vec<RunSummary>> {
    if !resume_root.exists() {
        return Ok(Vec::new());
    }

    let mut runs = Vec::new();
    for entry in fs::read_dir(resume_root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        runs.extend(list_runs_from_cache_root_filtered(&entry.path(), None)?);
    }

    runs.sort_by(|left, right| right.created_unix_ms.cmp(&left.created_unix_ms));
    Ok(runs)
}

fn list_runs_from_cache_root_filtered(
    cache_root: &Path,
    cwd_filter: Option<&Path>,
) -> Result<Vec<RunSummary>> {
    let runs_root = cache_root.join(super::paths::RUNS_DIR);
    if !runs_root.exists() {
        return Ok(Vec::new());
    }

    let latest_run_id = fs::read_to_string(cache_root.join(LATEST_RUN_FILE))
        .ok()
        .map(|run_id| run_id.trim().to_string());
    let mut runs = Vec::new();
    for entry in fs::read_dir(&runs_root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }

        let root_dir = entry.path();
        let manifest_path = root_dir.join(MANIFEST_FILE);
        if !manifest_path.exists() {
            continue;
        }

        let manifest: RunManifest = read_json(&manifest_path)?;
        if cwd_filter.is_some_and(|base_dir| manifest.cwd != base_dir) {
            continue;
        }

        let is_latest = latest_run_id
            .as_deref()
            .is_some_and(|latest| latest == manifest.run_id);
        runs.push(RunSummary {
            run_id: manifest.run_id,
            created_unix_ms: manifest.created_unix_ms,
            cwd: manifest.cwd,
            last_completed_stage: manifest.last_completed_stage,
            is_latest,
        });
    }

    runs.sort_by(|left, right| right.created_unix_ms.cmp(&left.created_unix_ms));
    Ok(runs)
}

fn resolve_run_in_resume_root(run_id: &str, resume_root: &Path) -> Result<RunSummary> {
    let matches = list_runs_from_resume_root(resume_root)?
        .into_iter()
        .filter(|run| run.run_id == run_id)
        .collect::<Vec<_>>();

    match matches.as_slice() {
        [] => Err(AppError::Execution(format!("run '{run_id}' was not found"))),
        [run] => Ok(run.clone()),
        _ => Err(AppError::Execution(format!(
            "run '{run_id}' matched multiple saved sessions; pick it from the interactive list by number"
        ))),
    }
}

fn available_stage_artifacts(root_dir: &Path) -> Vec<RunStage> {
    persisted_run_stages()
        .iter()
        .copied()
        .filter(|stage| {
            stage
                .file_name()
                .is_some_and(|file_name| root_dir.join(file_name).exists())
        })
        .collect()
}

fn persisted_run_stages() -> &'static [RunStage] {
    const PERSISTED_STAGES: [RunStage; 10] = [
        RunStage::DiscoverInput,
        RunStage::DiscoverOutput,
        RunStage::Dedupe,
        RunStage::FilterSize,
        RunStage::ExtractText,
        RunStage::ExtractKeywords,
        RunStage::SynthesizeCategories,
        RunStage::InspectOutput,
        RunStage::GeneratePlacements,
        RunStage::BuildPlan,
    ];

    &PERSISTED_STAGES
}

fn llm_provider_label(provider: LlmProvider) -> &'static str {
    match provider {
        LlmProvider::Openai => "openai",
        LlmProvider::Ollama => "ollama",
        LlmProvider::Gemini => "gemini",
    }
}

pub(super) fn status_from_report(
    run: &RunSummary,
    report: Option<&RunReport>,
) -> SessionStatusSummary {
    let is_completed = run.last_completed_stage == Some(RunStage::Completed);
    let has_failures = report.is_some_and(|saved| saved.failed > 0);
    let has_processed_papers = report.is_some_and(|saved| saved.processed > 0);
    let is_partially_completed = is_completed && has_failures && has_processed_papers;

    SessionStatusSummary {
        is_completed,
        is_partially_completed,
        is_incomplete: !is_completed,
        is_failed_looking: !is_completed || (has_failures && !is_partially_completed),
    }
}
