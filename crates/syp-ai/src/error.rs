use std::io;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, AppError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmTransportError {
    message: String,
    status_code: Option<u16>,
    retryable: bool,
}

impl LlmTransportError {
    #[must_use]
    pub fn new(message: impl Into<String>, status_code: Option<u16>, retryable: bool) -> Self {
        Self {
            message: message.into(),
            status_code,
            retryable,
        }
    }

    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        self.status_code
    }

    #[must_use]
    pub fn is_retryable(&self) -> bool {
        self.retryable
    }
}

impl std::fmt::Display for LlmTransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LlmTransportError {}

#[derive(Debug, Error)]
pub enum AppError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("missing required configuration: {0}")]
    MissingConfig(&'static str),

    #[error("filesystem error: {0}")]
    Io(#[from] io::Error),

    #[error("transport error: {0}")]
    Transport(#[from] LlmTransportError),

    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("llm error: {0}")]
    Llm(String),

    #[error("execution error: {0}")]
    Execution(String),
}
