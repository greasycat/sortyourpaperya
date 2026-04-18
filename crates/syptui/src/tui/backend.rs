use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Sender},
};

use crate::{
    papers::taxonomy::CategoryTree,
    report::RunReport,
    terminal::{AlertSeverity, AppError, InspectReviewPrompt, Result, TerminalBackend, Verbosity},
};

#[derive(Debug)]
pub(super) enum BackendEvent {
    StdoutLine(String),
    StderrLine(String),
    ProgressStart {
        id: u64,
        total: usize,
        label: String,
    },
    ProgressAdvance {
        id: u64,
        delta: usize,
    },
    ProgressFinish {
        id: u64,
    },
    StageStatus {
        stage: String,
        message: String,
    },
    Alert {
        severity: AlertSeverity,
        label: String,
        message: String,
    },
    Report(RunReport),
    CategoryTree(Vec<CategoryTree>),
    PromptInspectReview {
        categories: Vec<CategoryTree>,
        reply: mpsc::Sender<std::result::Result<InspectReviewPrompt, String>>,
    },
    PromptContinueImproving {
        reply: mpsc::Sender<std::result::Result<bool, String>>,
    },
}

#[derive(Clone)]
pub(super) struct TuiBackend {
    tx: Sender<BackendEvent>,
    cancel_requested: Arc<AtomicBool>,
}

impl TuiBackend {
    pub(super) fn new(tx: Sender<BackendEvent>) -> Self {
        Self {
            tx,
            cancel_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    fn send(&self, event: BackendEvent) {
        let _ = self.tx.send(event);
    }
}

impl TerminalBackend for TuiBackend {
    fn stdout_is_terminal(&self) -> bool {
        false
    }

    fn stderr_is_terminal(&self) -> bool {
        false
    }

    fn supports_progress(&self) -> bool {
        true
    }

    fn is_interactive(&self) -> bool {
        true
    }

    fn write_stdout_line(&self, line: &str) {
        self.send(BackendEvent::StdoutLine(line.to_string()));
    }

    fn write_stderr_line(&self, line: &str) {
        self.send(BackendEvent::StderrLine(line.to_string()));
    }

    fn start_progress(&self, id: u64, total: usize, label: &str) {
        self.send(BackendEvent::ProgressStart {
            id,
            total,
            label: label.to_string(),
        });
    }

    fn advance_progress(&self, id: u64, delta: usize) {
        self.send(BackendEvent::ProgressAdvance { id, delta });
    }

    fn finish_progress(&self, id: u64) {
        self.send(BackendEvent::ProgressFinish { id });
    }

    fn update_stage_status(&self, stage: &str, message: &str) {
        self.send(BackendEvent::StageStatus {
            stage: stage.to_string(),
            message: message.to_string(),
        });
    }

    fn record_alert(&self, severity: AlertSeverity, label: &str, message: &str) {
        self.send(BackendEvent::Alert {
            severity,
            label: label.to_string(),
            message: message.to_string(),
        });
    }

    fn show_report(&self, report: &RunReport, _verbosity: Verbosity) {
        self.send(BackendEvent::Report(report.clone()));
    }

    fn show_category_tree(&self, categories: &[CategoryTree], _verbosity: Verbosity) {
        self.send(BackendEvent::CategoryTree(categories.to_vec()));
    }

    fn cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::Relaxed)
    }

    fn request_cancel(&self) {
        self.cancel_requested.store(true, Ordering::Relaxed);
    }

    fn clear_cancel(&self) {
        self.cancel_requested.store(false, Ordering::Relaxed);
    }

    fn prompt_inspect_review_action(
        &self,
        categories: &[CategoryTree],
        _verbosity: Verbosity,
    ) -> Result<InspectReviewPrompt> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send(BackendEvent::PromptInspectReview {
            categories: categories.to_vec(),
            reply: reply_tx,
        });
        match reply_rx.recv() {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(message)) => Err(AppError::Execution(message)),
            Err(_) => Err(AppError::Execution(
                "tui prompt closed before a taxonomy review choice was made".to_string(),
            )),
        }
    }

    fn prompt_continue_improving(&self) -> Result<bool> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send(BackendEvent::PromptContinueImproving { reply: reply_tx });
        match reply_rx.recv() {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(message)) => Err(AppError::Execution(message)),
            Err(_) => Err(AppError::Execution(
                "tui prompt closed before an inspect-output continuation choice was made"
                    .to_string(),
            )),
        }
    }
}
