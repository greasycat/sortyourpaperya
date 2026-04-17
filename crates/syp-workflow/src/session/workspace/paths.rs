use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
};

use friendly_zoo::Zoo;

use crate::{
    config,
    error::{AppError, Result},
};

pub(super) const RESUME_ROOT_DIR: &str = "resume";
pub(super) const RUNS_DIR: &str = "runs";
pub(super) const LATEST_RUN_FILE: &str = "latest_run";
pub(super) const MANIFEST_FILE: &str = "manifest.json";
pub(super) const CONFIG_FILE: &str = "config.json";
pub(super) const REPORT_FILE: &str = "report.json";

pub(super) fn resume_cache_root() -> Result<PathBuf> {
    config::xdg_cache_dir()
        .ok_or_else(|| AppError::Config("could not resolve XDG cache directory".to_string()))
}

pub(super) fn resume_workspaces_root() -> Result<PathBuf> {
    Ok(resume_cache_root()?.join(RESUME_ROOT_DIR))
}

pub(super) fn resume_workspace_root(base_dir: &Path) -> Result<PathBuf> {
    Ok(resume_workspaces_root()?.join(workspace_cache_key(base_dir)))
}

pub(super) fn runs_root_in(base_dir: &Path) -> Result<PathBuf> {
    Ok(resume_workspace_root(base_dir)?.join(RUNS_DIR))
}

pub(super) fn latest_run_path_in(base_dir: &Path) -> Result<PathBuf> {
    Ok(resume_workspace_root(base_dir)?.join(LATEST_RUN_FILE))
}

const MAX_RANDOM_RUN_ID_ATTEMPTS: usize = 64;

fn workspace_cache_key(base_dir: &Path) -> String {
    let mut hasher = DefaultHasher::new();
    base_dir.to_string_lossy().hash(&mut hasher);
    format!("cwd-{:016x}", hasher.finish())
}

pub(super) fn unique_run_dir(runs_root: &Path) -> (String, PathBuf) {
    for _ in 0..MAX_RANDOM_RUN_ID_ATTEMPTS {
        let run_id = generate_run_id();
        let root_dir = runs_root.join(&run_id);
        if !run_id_exists_anywhere(runs_root, &run_id) {
            return (run_id, root_dir);
        }
    }

    let base_id = generate_run_id();
    for suffix in 2usize.. {
        let run_id = format!("{base_id}-{suffix}");
        let root_dir = runs_root.join(&run_id);
        if !run_id_exists_anywhere(runs_root, &run_id) {
            return (run_id, root_dir);
        }
    }

    unreachable!("suffix loop should always find an available run directory")
}

fn generate_run_id() -> String {
    Zoo::default()
        .generate()
        .replace('_', "-")
        .to_ascii_lowercase()
}

fn run_id_exists_anywhere(runs_root: &Path, run_id: &str) -> bool {
    if runs_root.join(run_id).exists() {
        return true;
    }

    let Some(resume_root) = runs_root.parent().and_then(Path::parent) else {
        return false;
    };

    let Ok(entries) = std::fs::read_dir(resume_root) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        if entry.path().join(RUNS_DIR).join(run_id).exists() {
            return true;
        }
    }

    false
}
