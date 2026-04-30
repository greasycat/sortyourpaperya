mod backend;
pub mod report;

use std::{
    future::Future,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

pub use crate::error::{AppError, Result};
pub use backend::{
    AlertSeverity, BackendGuard, InspectReviewPrompt, InspectReviewRequest, TerminalBackend,
    current_backend, install_backend,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verbosity {
    verbose: bool,
    debug: bool,
    quiet: bool,
}

impl Verbosity {
    pub fn new(verbose: bool, debug: bool, quiet: bool) -> Self {
        Self {
            verbose,
            debug,
            quiet,
        }
    }

    pub fn quiet(self) -> bool {
        self.quiet
    }

    pub fn silenced(self) -> Self {
        Self {
            verbose: self.verbose,
            debug: self.debug,
            quiet: true,
        }
    }

    pub fn stage_silenced(self) -> Self {
        Self {
            verbose: false,
            debug: self.debug,
            quiet: self.quiet,
        }
    }

    pub fn verbose_enabled(self) -> bool {
        self.verbose && !self.quiet
    }

    pub fn debug_enabled(self) -> bool {
        self.debug && !self.quiet
    }

    pub fn use_color_stderr(self) -> bool {
        !self.quiet && current_backend().stderr_is_terminal()
    }

    pub fn use_color_stdout(self) -> bool {
        !self.quiet && current_backend().stdout_is_terminal()
    }

    pub fn show_stage_output(self) -> bool {
        self.verbose_enabled()
    }

    pub fn show_progress(self, total: usize, allow_single: bool) -> bool {
        self.show_progress_with_terminal(total, allow_single, current_backend().supports_progress())
    }

    fn show_progress_with_terminal(
        self,
        total: usize,
        allow_single: bool,
        is_terminal: bool,
    ) -> bool {
        !self.quiet && !self.debug && is_terminal && total > 0 && (allow_single || total > 1)
    }

    pub fn info(self, message: impl AsRef<str>) {
        if !self.quiet {
            current_backend().write_stderr_line(message.as_ref());
        }
    }

    pub fn debug(self, message: impl AsRef<str>) {
        if self.debug_enabled() {
            current_backend().write_stderr_line(message.as_ref());
        }
    }

    pub fn stage_line(self, stage: &str, message: impl AsRef<str>) {
        current_backend().update_stage_status(stage, message.as_ref());
        if !self.show_stage_output() {
            return;
        }
        let stage = self.paint(stage, "1;34");
        let bar = self.paint("----------", "1;36");
        self.info(format!("{bar} {stage} {}", message.as_ref()));
    }

    pub fn run_line(self, label: &str, message: impl AsRef<str>) {
        if !self.show_stage_output() {
            return;
        }
        let tag = self.paint(label, "1;35");
        self.info(format!("{tag} {}", message.as_ref()));
    }

    pub fn success_line(self, label: &str, message: impl AsRef<str>) {
        if !self.show_stage_output() {
            return;
        }
        let tag = self.paint(label, "1;32");
        self.info(format!("{tag} {}", message.as_ref()));
    }

    pub fn warn_line(self, label: &str, message: impl AsRef<str>) {
        current_backend().record_alert(AlertSeverity::Warning, label, message.as_ref());
        let tag = self.paint(label, "1;33");
        current_backend().write_stderr_line(&format!("{tag} {}", message.as_ref()));
    }

    pub fn error_line(self, label: &str, message: impl AsRef<str>) {
        current_backend().record_alert(AlertSeverity::Error, label, message.as_ref());
        let tag = self.paint(label, "1;31");
        current_backend().write_stderr_line(&format!("{tag} {}", message.as_ref()));
    }

    pub fn debug_line(self, label: &str, message: impl AsRef<str>) {
        let tag = self.paint(label, "1;90");
        self.debug(format!("{tag} {}", message.as_ref()));
    }

    pub fn header_stdout(self, title: &str) -> String {
        if self.use_color_stdout() {
            format!("\x1b[1;37;46m {title} \x1b[0m")
        } else {
            format!("== {title} ==")
        }
    }

    pub fn good(self, text: impl AsRef<str>) -> String {
        self.paint(text.as_ref(), "1;32")
    }

    pub fn warn(self, text: impl AsRef<str>) -> String {
        self.paint(text.as_ref(), "1;33")
    }

    pub fn bad(self, text: impl AsRef<str>) -> String {
        self.paint(text.as_ref(), "1;31")
    }

    pub fn accent(self, text: impl AsRef<str>) -> String {
        self.paint(text.as_ref(), "1;36")
    }

    pub fn muted(self, text: impl AsRef<str>) -> String {
        self.paint(text.as_ref(), "90")
    }

    fn paint(self, text: &str, code: &str) -> String {
        if self.use_color_stderr() || self.use_color_stdout() {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
}

pub struct ProgressTracker {
    id: Option<u64>,
}

impl ProgressTracker {
    pub fn new(verbosity: Verbosity, total: usize, label: &str, allow_single: bool) -> Self {
        let id = verbosity.show_progress(total, allow_single).then(|| {
            let id = next_progress_id();
            current_backend().start_progress(id, total, label);
            id
        });
        Self { id }
    }

    pub fn inc(&mut self, delta: usize) {
        if let Some(id) = self.id {
            current_backend().advance_progress(id, delta);
        }
    }

    pub fn finish(&mut self) {
        if let Some(id) = self.id.take() {
            current_backend().finish_progress(id);
        }
    }
}

impl Drop for ProgressTracker {
    fn drop(&mut self) {
        self.finish();
    }
}

pub fn format_duration(duration: Duration) -> String {
    if duration.as_secs_f64() >= 1.0 {
        format!("{:.3}s", duration.as_secs_f64())
    } else {
        format!("{:.1}ms", duration.as_secs_f64() * 1000.0)
    }
}

pub fn terminal_is_interactive() -> bool {
    current_backend().is_interactive()
}

pub fn prompt_inspect_review_action(
    categories: &[crate::papers::taxonomy::CategoryTree],
    verbosity: Verbosity,
) -> Result<InspectReviewPrompt> {
    current_backend().prompt_inspect_review_action(categories, verbosity)
}

pub fn prompt_continue_improving() -> Result<bool> {
    current_backend().prompt_continue_improving()
}

pub fn abort_requested() -> bool {
    current_backend().cancel_requested()
}

pub fn check_for_abort() -> Result<()> {
    if abort_requested() {
        Err(AppError::Execution("operation aborted by user".to_string()))
    } else {
        Ok(())
    }
}

pub async fn await_or_abort<F, T>(future: F) -> Result<T>
where
    F: Future<Output = T>,
{
    check_for_abort()?;
    tokio::pin!(future);
    loop {
        tokio::select! {
            output = &mut future => return Ok(output),
            () = tokio::time::sleep(Duration::from_millis(100)) => check_for_abort()?,
        }
    }
}

fn next_progress_id() -> u64 {
    static NEXT_PROGRESS_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_PROGRESS_ID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread::{self, ThreadId},
        time::Duration,
    };

    use crate::{papers::taxonomy::CategoryTree, report::RunReport};

    use super::{
        InspectReviewPrompt, ProgressTracker, TerminalBackend, Verbosity, await_or_abort,
        install_backend,
    };

    #[test]
    fn stage_output_requires_verbose_mode() {
        assert!(!Verbosity::new(false, false, false).show_stage_output());
        assert!(Verbosity::new(true, false, false).show_stage_output());
        assert!(!Verbosity::new(true, false, true).show_stage_output());
    }

    #[test]
    fn progress_requires_terminal_and_non_quiet_mode() {
        let verbosity = Verbosity::new(false, false, false);
        assert!(verbosity.show_progress_with_terminal(2, false, true));
        assert!(!verbosity.show_progress_with_terminal(2, false, false));
        assert!(!Verbosity::new(false, false, true).show_progress_with_terminal(2, false, true));
        assert!(!Verbosity::new(true, true, false).show_progress_with_terminal(2, false, true));
    }

    #[test]
    fn progress_can_opt_into_single_item_work() {
        let verbosity = Verbosity::new(false, false, false);
        assert!(!verbosity.show_progress_with_terminal(1, false, true));
        assert!(verbosity.show_progress_with_terminal(1, true, true));
        assert!(!verbosity.show_progress_with_terminal(0, true, true));
    }

    #[test]
    fn stage_silenced_preserves_debug_output() {
        let verbosity = Verbosity::new(true, true, false).stage_silenced();
        assert!(!verbosity.show_stage_output());
        assert!(verbosity.debug_enabled());
    }

    #[tokio::test]
    async fn await_or_abort_returns_when_cancel_requested() {
        let backend = Arc::new(TestBackend::new(true));
        let _guard = install_backend(backend);

        let err = await_or_abort(tokio::time::sleep(Duration::from_secs(60)))
            .await
            .expect_err("cancelled wait should stop before future completes");

        assert!(err.to_string().contains("operation aborted by user"));
    }

    #[test]
    fn progress_tracker_finishes_on_drop() {
        let backend = Arc::new(TestBackend::new(false));
        let finish_count = Arc::clone(&backend.finish_count);
        let _guard = install_backend(backend);

        {
            let _progress = ProgressTracker::new(
                Verbosity::new(false, false, false),
                2,
                "test progress",
                true,
            );
        }

        assert_eq!(finish_count.load(Ordering::Relaxed), 1);
    }

    struct TestBackend {
        owner: ThreadId,
        cancel_requested: AtomicBool,
        finish_count: Arc<AtomicUsize>,
    }

    impl TestBackend {
        fn new(cancel_requested: bool) -> Self {
            Self {
                owner: thread::current().id(),
                cancel_requested: AtomicBool::new(cancel_requested),
                finish_count: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn is_owner(&self) -> bool {
            thread::current().id() == self.owner
        }
    }

    impl TerminalBackend for TestBackend {
        fn stdout_is_terminal(&self) -> bool {
            false
        }

        fn stderr_is_terminal(&self) -> bool {
            false
        }

        fn supports_progress(&self) -> bool {
            self.is_owner()
        }

        fn is_interactive(&self) -> bool {
            false
        }

        fn write_stdout_line(&self, _line: &str) {}

        fn write_stderr_line(&self, _line: &str) {}

        fn start_progress(&self, _id: u64, _total: usize, _label: &str) {}

        fn advance_progress(&self, _id: u64, _delta: usize) {}

        fn finish_progress(&self, _id: u64) {
            if self.is_owner() {
                self.finish_count.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn show_report(&self, _report: &RunReport, _verbosity: Verbosity) {}

        fn show_category_tree(&self, _categories: &[CategoryTree], _verbosity: Verbosity) {}

        fn cancel_requested(&self) -> bool {
            self.is_owner() && self.cancel_requested.load(Ordering::Relaxed)
        }

        fn prompt_inspect_review_action(
            &self,
            _categories: &[CategoryTree],
            _verbosity: Verbosity,
        ) -> super::Result<InspectReviewPrompt> {
            Ok(InspectReviewPrompt::Cancel)
        }

        fn prompt_continue_improving(&self) -> super::Result<bool> {
            Ok(false)
        }
    }
}
