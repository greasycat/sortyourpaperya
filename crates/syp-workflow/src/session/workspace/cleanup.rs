use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use crate::error::{AppError, Result};

use super::{
    paths::{LATEST_RUN_FILE, MANIFEST_FILE, resume_workspace_root, runs_root_in},
    queries::list_runs_from_cache_root,
    store::read_json,
    types::{RunManifest, RunStage, RunWorkspace},
};

impl RunWorkspace {
    pub fn remove_runs(run_ids: &[String]) -> Result<Vec<String>> {
        if run_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut runs = Vec::with_capacity(run_ids.len());
        let mut seen = HashSet::new();
        for run_id in run_ids {
            let run = Self::resolve_run(run_id)?;
            let key = run_key(&run);
            if seen.insert(key) {
                runs.push(run);
            }
        }

        remove_run_summaries(&runs)
    }

    pub fn clear_incomplete_runs() -> Result<Vec<String>> {
        let runs = Self::list_runs()?
            .into_iter()
            .filter(|run| run.last_completed_stage != Some(RunStage::Completed))
            .collect::<Vec<_>>();
        remove_run_summaries(&runs)
    }

    pub fn clear_all_runs() -> Result<Vec<String>> {
        remove_run_summaries(&Self::list_runs()?)
    }

    pub fn remove_run(run: &super::types::RunSummary) -> Result<()> {
        remove_run_summaries(std::slice::from_ref(run)).map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn remove_runs_with_cache_root(
        base_dir: &Path,
        cache_root: &Path,
        run_ids: &[String],
    ) -> Result<Vec<String>> {
        remove_runs_with_cache_root(base_dir, cache_root, run_ids)
    }

    #[cfg(test)]
    pub(crate) fn clear_incomplete_runs_with_cache_root(
        base_dir: &Path,
        cache_root: &Path,
    ) -> Result<Vec<String>> {
        let run_ids = list_runs_from_cache_root(base_dir, cache_root)?
            .into_iter()
            .filter(|run| run.last_completed_stage != Some(RunStage::Completed))
            .map(|run| run.run_id)
            .collect::<Vec<_>>();
        remove_runs_with_cache_root(base_dir, cache_root, &run_ids)
    }

    #[cfg(test)]
    pub(crate) fn clear_all_runs_with_cache_root(
        base_dir: &Path,
        cache_root: &Path,
    ) -> Result<Vec<String>> {
        let run_ids = list_runs_from_cache_root(base_dir, cache_root)?
            .into_iter()
            .map(|run| run.run_id)
            .collect::<Vec<_>>();
        remove_runs_with_cache_root(base_dir, cache_root, &run_ids)
    }
}

fn refresh_latest_run(base_dir: &Path) -> Result<()> {
    let cache_root = resume_workspace_root(base_dir)?;
    let latest_path = cache_root.join(LATEST_RUN_FILE);
    let next_latest = list_runs_from_cache_root(base_dir, &cache_root)?
        .into_iter()
        .next()
        .map(|run| run.run_id);

    match next_latest {
        Some(run_id) => fs::write(latest_path, run_id)?,
        None => match fs::remove_file(&latest_path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(AppError::Io(err)),
        },
    }

    Ok(())
}

fn remove_run_summaries(runs: &[super::types::RunSummary]) -> Result<Vec<String>> {
    if runs.is_empty() {
        return Ok(Vec::new());
    }

    let mut removed = Vec::with_capacity(runs.len());
    let mut touched_workspaces = HashSet::<PathBuf>::new();
    for run in runs {
        let root_dir = runs_root_in(&run.cwd)?.join(&run.run_id);
        if !root_dir.exists() {
            return Err(AppError::Execution(format!(
                "run state '{}' not found under {}",
                run.run_id,
                root_dir.display()
            )));
        }

        let manifest: RunManifest = read_json(&root_dir.join(MANIFEST_FILE))?;
        if manifest.cwd != run.cwd || manifest.run_id != run.run_id {
            return Err(AppError::Execution(format!(
                "run '{}' no longer matches its saved workspace",
                run.run_id
            )));
        }

        fs::remove_dir_all(&root_dir)?;
        removed.push(run.run_id.clone());
        touched_workspaces.insert(run.cwd.clone());
    }

    for workspace in touched_workspaces {
        refresh_latest_run(&workspace)?;
    }

    Ok(removed)
}

fn run_key(run: &super::types::RunSummary) -> (PathBuf, String) {
    (run.cwd.clone(), run.run_id.clone())
}

#[cfg(test)]
fn remove_runs_with_cache_root(
    base_dir: &Path,
    cache_root: &Path,
    run_ids: &[String],
) -> Result<Vec<String>> {
    if run_ids.is_empty() {
        return Ok(Vec::new());
    }

    let runs_root = cache_root.join(super::paths::RUNS_DIR);
    let mut removed = Vec::with_capacity(run_ids.len());
    for run_id in run_ids {
        let root_dir = runs_root.join(run_id);
        if !root_dir.exists() {
            return Err(AppError::Execution(format!(
                "run state '{}' not found under {}",
                run_id,
                root_dir.display()
            )));
        }

        let manifest: RunManifest = read_json(&root_dir.join(MANIFEST_FILE))?;
        if manifest.cwd != base_dir {
            return Err(AppError::Execution(format!(
                "run '{}' does not belong to working directory {}",
                run_id,
                base_dir.display()
            )));
        }

        fs::remove_dir_all(&root_dir)?;
        removed.push(run_id.clone());
    }

    refresh_latest_run_with_cache_root(base_dir, cache_root)?;
    Ok(removed)
}

#[cfg(test)]
fn refresh_latest_run_with_cache_root(base_dir: &Path, cache_root: &Path) -> Result<()> {
    let latest_path = cache_root.join(LATEST_RUN_FILE);
    let next_latest = list_runs_from_cache_root(base_dir, cache_root)?
        .into_iter()
        .next()
        .map(|run| run.run_id);

    match next_latest {
        Some(run_id) => fs::write(latest_path, run_id)?,
        None => match fs::remove_file(&latest_path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(AppError::Io(err)),
        },
    }

    Ok(())
}
