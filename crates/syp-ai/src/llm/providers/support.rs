use std::time::Duration;

use rig::{
    OneOrMany,
    completion::{CompletionError, Usage},
    embeddings::EmbeddingError,
    http_client::Error as HttpClientError,
    message::AssistantContent,
};

use crate::{
    error::{AppError, LlmTransportError, Result},
    llm::{EmbeddingRequest, JsonResponseSchema},
};

pub(crate) const HTTP_CONNECT_TIMEOUT_SECS: u64 = 10;
pub(crate) const HTTP_REQUEST_TIMEOUT_SECS: u64 = 180;

pub(crate) fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(HTTP_CONNECT_TIMEOUT_SECS))
        .timeout(Duration::from_secs(HTTP_REQUEST_TIMEOUT_SECS))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub(crate) fn completion_error_to_app(err: CompletionError) -> AppError {
    match err {
        CompletionError::HttpError(err) => http_client_error_to_app(err),
        CompletionError::JsonError(err) => AppError::Json(err),
        CompletionError::UrlError(err) => AppError::Config(format!("invalid provider URL: {err}")),
        CompletionError::RequestError(err) => {
            AppError::Config(format!("invalid completion request: {err}"))
        }
        CompletionError::ResponseError(message) | CompletionError::ProviderError(message) => {
            AppError::Llm(message)
        }
    }
}

pub(crate) fn embedding_error_to_app(err: EmbeddingError) -> AppError {
    match err {
        EmbeddingError::HttpError(err) => http_client_error_to_app(err),
        EmbeddingError::JsonError(err) => AppError::Json(err),
        EmbeddingError::UrlError(err) => AppError::Config(format!("invalid provider URL: {err}")),
        EmbeddingError::DocumentError(err) => {
            AppError::Execution(format!("embedding document error: {err}"))
        }
        EmbeddingError::ResponseError(message) | EmbeddingError::ProviderError(message) => {
            AppError::Llm(message)
        }
    }
}

pub(crate) fn http_client_error_to_app(err: HttpClientError) -> AppError {
    match err {
        HttpClientError::InvalidStatusCode(status) => AppError::Transport(LlmTransportError::new(
            format!("provider returned HTTP {}", status.as_u16()),
            Some(status.as_u16()),
            is_retryable_status(status.as_u16()),
        )),
        HttpClientError::InvalidStatusCodeWithMessage(status, message) => {
            AppError::Transport(LlmTransportError::new(
                format!("provider returned HTTP {}: {message}", status.as_u16()),
                Some(status.as_u16()),
                is_retryable_status(status.as_u16()),
            ))
        }
        HttpClientError::Instance(source) => {
            let message = source.to_string();
            let retryable = source
                .downcast_ref::<reqwest::Error>()
                .is_some_and(is_retryable_reqwest_error);
            AppError::Transport(LlmTransportError::new(message, None, retryable))
        }
        other => AppError::Execution(format!("http client error: {other}")),
    }
}

pub(crate) fn response_schema_to_schemars(schema: &JsonResponseSchema) -> Result<schemars::Schema> {
    Ok(serde_json::from_value(schema.schema().clone())?)
}

#[must_use]
pub(crate) fn extract_text(choice: &OneOrMany<AssistantContent>) -> String {
    choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

pub(crate) fn usage_tokens(usage: Usage) -> (Option<u64>, Option<u64>, Option<u64>) {
    (
        non_zero_tokens(usage.input_tokens),
        non_zero_tokens(usage.output_tokens),
        non_zero_tokens(usage.total_tokens),
    )
}

#[must_use]
pub(crate) fn prompt_chars(system_prompt: &str, user_prompt: &str) -> u64 {
    (system_prompt.chars().count() + user_prompt.chars().count()) as u64
}

#[must_use]
pub(crate) fn embedding_request_chars(request: &EmbeddingRequest) -> u64 {
    request
        .inputs
        .iter()
        .map(|input| input.text.chars().count() as u64)
        .sum()
}

fn non_zero_tokens(value: u64) -> Option<u64> {
    (value > 0).then_some(value)
}

fn is_retryable_status(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    err.status()
        .is_some_and(|status| is_retryable_status(status.as_u16()))
        || err.is_timeout()
        || err.is_connect()
        || err.is_request()
}
