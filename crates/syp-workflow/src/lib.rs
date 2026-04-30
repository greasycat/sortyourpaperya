pub mod app;
pub mod config;
pub mod defaults;
pub mod error;
pub mod inputs;
pub mod session;

#[cfg(test)]
mod lib_tests;

pub use app::{run, run_debug_tui, run_extract_text, run_with_args};
pub use config::{ApiKeySource, AppConfig};
pub use inputs::{ExtractTextRequest, RunOverrides};
pub use session::{
    SessionTaxonomyEditKind, SessionTaxonomyEditOutcome, clear_sessions, edit_session_taxonomy,
    init_config, list_sessions, remove_sessions, rerun_run, resume_run, review_session,
};
pub use syp_ai::llm;
pub use syp_library::{papers, report, terminal, testsets};
