use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

use crate::{
    error::{AppError, Result},
    report::{FileAction, PlanAction},
    terminal::{ProgressTracker, Verbosity, check_for_abort},
};

pub fn execute_plan(actions: &[PlanAction], dry_run: bool, verbosity: Verbosity) -> Result<usize> {
    if dry_run {
        return Ok(0);
    }

    let mut moved = 0usize;
    let mut progress = ProgressTracker::new(verbosity, actions.len(), "applying moves", false);

    for action in actions {
        check_for_abort()?;
        if !action.source.exists() {
            if action.destination.exists() {
                progress.inc(1);
                continue;
            }
            return Err(AppError::Execution(format!(
                "source '{}' is missing and destination '{}' does not exist",
                action.source.display(),
                action.destination.display()
            )));
        }

        match action.action {
            FileAction::Move => {
                if let Some(parent) = action.destination.parent() {
                    fs::create_dir_all(parent)?;
                }

                match fs::rename(&action.source, &action.destination) {
                    Ok(_) => {
                        moved += 1;
                    }
                    Err(rename_err) => {
                        if action.source.exists() {
                            copy_file_cancellable(&action.source, &action.destination)?;
                            fs::remove_file(&action.source)?;
                            moved += 1;
                        } else {
                            return Err(AppError::Execution(format!(
                                "failed moving '{}' -> '{}': {rename_err}",
                                action.source.display(),
                                action.destination.display()
                            )));
                        }
                    }
                }
                progress.inc(1);
            }
        }
    }

    progress.finish();
    Ok(moved)
}

fn copy_file_cancellable(source: &Path, destination: &Path) -> Result<u64> {
    check_for_abort()?;
    let temp_destination = unique_copy_temp_path(destination);
    let result = copy_file_to_temp_cancellable(source, destination, &temp_destination);
    if result.is_err() {
        let _ = fs::remove_file(&temp_destination);
    }
    result
}

fn copy_file_to_temp_cancellable(
    source: &Path,
    destination: &Path,
    temp_destination: &Path,
) -> Result<u64> {
    let mut source_file = fs::File::open(source)?;
    let mut temp_file = fs::File::create(temp_destination)?;
    let mut buffer = vec![0; 1024 * 1024];
    let mut copied = 0u64;

    loop {
        check_for_abort()?;
        let read = source_file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        check_for_abort()?;
        temp_file.write_all(&buffer[..read])?;
        copied += read as u64;
    }

    temp_file.flush()?;
    drop(temp_file);

    if destination.exists() {
        fs::remove_file(destination)?;
    }
    fs::rename(temp_destination, destination)?;
    Ok(copied)
}

fn unique_copy_temp_path(destination: &Path) -> PathBuf {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    let file_name = destination
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_else(|| "file".into());
    for attempt in 0..1000 {
        let candidate = parent.join(format!(
            ".{file_name}.syp-copy-{}-{attempt}.tmp",
            std::process::id()
        ));
        if !candidate.exists() {
            return candidate;
        }
    }
    parent.join(format!(
        ".{file_name}.syp-copy-{}-fallback.tmp",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::{
            Arc, Mutex, OnceLock,
            atomic::{AtomicUsize, Ordering},
        },
        thread::{self, ThreadId},
    };

    use tempfile::tempdir;

    use super::{copy_file_cancellable, execute_plan};
    use crate::report::{FileAction, PlanAction};
    use crate::{
        papers::taxonomy::CategoryTree,
        terminal::{InspectReviewPrompt, TerminalBackend, Verbosity, install_backend},
    };

    #[test]
    fn dry_run_keeps_source_file() {
        let _lock = backend_test_lock();
        let dir = tempdir().expect("tempdir");
        let source = dir.path().join("a.pdf");
        let dest = dir.path().join("out").join("a.pdf");
        fs::write(&source, b"content").expect("write source");

        let actions = vec![PlanAction {
            source: source.clone(),
            destination: dest.clone(),
            action: FileAction::Move,
        }];

        execute_plan(&actions, true, Verbosity::new(false, false, false))
            .expect("dry-run execution should succeed");

        assert!(source.exists());
        assert!(!dest.exists());
    }

    #[test]
    fn apply_moves_file() {
        let _lock = backend_test_lock();
        let dir = tempdir().expect("tempdir");
        let source = dir.path().join("a.pdf");
        let dest = dir.path().join("out").join("a.pdf");
        fs::write(&source, b"content").expect("write source");

        let actions = vec![PlanAction {
            source: source.clone(),
            destination: dest.clone(),
            action: FileAction::Move,
        }];

        let moved = execute_plan(&actions, false, Verbosity::new(false, false, false))
            .expect("apply execution should succeed");

        assert_eq!(moved, 1);
        assert!(!source.exists());
        assert!(dest.exists());
    }

    #[test]
    fn resume_skips_already_moved_file() {
        let _lock = backend_test_lock();
        let dir = tempdir().expect("tempdir");
        let source = dir.path().join("a.pdf");
        let dest = dir.path().join("out").join("a.pdf");
        fs::create_dir_all(dest.parent().expect("parent")).expect("mkdir");
        fs::write(&dest, b"content").expect("write destination");

        let actions = vec![PlanAction {
            source,
            destination: dest.clone(),
            action: FileAction::Move,
        }];

        let moved = execute_plan(&actions, false, Verbosity::new(false, false, false))
            .expect("resume execution should succeed");

        assert_eq!(moved, 0);
        assert!(dest.exists());
    }

    #[test]
    fn apply_stops_before_next_move_when_cancel_requested() {
        let _lock = backend_test_lock();
        let dir = tempdir().expect("tempdir");
        let source = dir.path().join("a.pdf");
        let dest = dir.path().join("out").join("a.pdf");
        fs::write(&source, b"content").expect("write source");
        let backend = Arc::new(CancelAfterChecksBackend::new(0));
        let _guard = install_backend(backend);

        let actions = vec![PlanAction {
            source: source.clone(),
            destination: dest.clone(),
            action: FileAction::Move,
        }];

        let err = execute_plan(&actions, false, Verbosity::new(false, false, false))
            .expect_err("cancelled apply should stop");

        assert!(err.to_string().contains("operation aborted by user"));
        assert!(source.exists());
        assert!(!dest.exists());
    }

    #[test]
    fn cancellable_copy_removes_temporary_file_on_abort() {
        let _lock = backend_test_lock();
        let dir = tempdir().expect("tempdir");
        let source = dir.path().join("large.pdf");
        let dest = dir.path().join("out.pdf");
        fs::write(&source, vec![42u8; 2 * 1024 * 1024]).expect("write source");
        let backend = Arc::new(CancelAfterChecksBackend::new(1));
        let _guard = install_backend(backend);

        let err = copy_file_cancellable(&source, &dest).expect_err("copy should abort");

        assert!(err.to_string().contains("operation aborted by user"));
        assert!(source.exists());
        assert!(!dest.exists());
        let temp_files = fs::read_dir(dir.path())
            .expect("read tempdir")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains(".syp-copy-"))
            .collect::<Vec<_>>();
        assert!(temp_files.is_empty());
    }

    fn backend_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .expect("backend test lock should not be poisoned")
    }

    struct CancelAfterChecksBackend {
        owner: ThreadId,
        checks: AtomicUsize,
        cancel_after: usize,
    }

    impl CancelAfterChecksBackend {
        fn new(cancel_after: usize) -> Self {
            Self {
                owner: thread::current().id(),
                checks: AtomicUsize::new(0),
                cancel_after,
            }
        }
    }

    impl TerminalBackend for CancelAfterChecksBackend {
        fn stdout_is_terminal(&self) -> bool {
            false
        }

        fn stderr_is_terminal(&self) -> bool {
            false
        }

        fn supports_progress(&self) -> bool {
            false
        }

        fn is_interactive(&self) -> bool {
            false
        }

        fn write_stdout_line(&self, _line: &str) {}

        fn write_stderr_line(&self, _line: &str) {}

        fn start_progress(&self, _id: u64, _total: usize, _label: &str) {}

        fn advance_progress(&self, _id: u64, _delta: usize) {}

        fn finish_progress(&self, _id: u64) {}

        fn show_report(&self, _report: &crate::report::RunReport, _verbosity: Verbosity) {}

        fn show_category_tree(&self, _categories: &[CategoryTree], _verbosity: Verbosity) {}

        fn cancel_requested(&self) -> bool {
            if thread::current().id() != self.owner {
                return false;
            }
            self.checks.fetch_add(1, Ordering::Relaxed) >= self.cancel_after
        }

        fn prompt_inspect_review_action(
            &self,
            _categories: &[CategoryTree],
            _verbosity: Verbosity,
        ) -> crate::terminal::Result<InspectReviewPrompt> {
            Ok(InspectReviewPrompt::Cancel)
        }

        fn prompt_continue_improving(&self) -> crate::terminal::Result<bool> {
            Ok(false)
        }
    }
}
