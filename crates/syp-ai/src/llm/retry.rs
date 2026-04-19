use serde::de::DeserializeOwned;
use std::time::Duration;
use tokio::time::sleep;

use crate::{
    error::{AppError, Result},
    llm::LlmCallMetrics,
};

use super::{
    client::{LlmClient, LlmResponse, ParsedLlmResponse},
    schema::JsonResponseSchema,
};

const MAX_HTTP_ATTEMPTS: usize = 3;
const HTTP_RETRY_BASE_DELAY_MS: u64 = 500;

pub async fn call_json_with_retry<T: DeserializeOwned>(
    client: &dyn LlmClient,
    system_prompt: &str,
    user_prompt: &str,
    schema: &JsonResponseSchema,
    max_attempts: usize,
) -> Result<ParsedLlmResponse<T>> {
    let mut prompt = user_prompt.to_string();
    let attempts = max_attempts.max(1);
    let mut last_error = String::new();
    let mut aggregated_metrics: Option<LlmCallMetrics> = None;

    for attempt in 1..=attempts {
        let response = chat_json_with_retry(client, system_prompt, &prompt, schema).await?;
        let mut metrics = response.metrics;
        let normalized = strip_code_fence(&response.content);

        match serde_json::from_str::<T>(&normalized) {
            Ok(v) => {
                let mut total_metrics: LlmCallMetrics = aggregated_metrics.unwrap_or_default();
                total_metrics.merge_from(&metrics);
                return Ok(ParsedLlmResponse {
                    value: v,
                    metrics: total_metrics,
                });
            }
            Err(err) => {
                last_error = err.to_string();
                if attempt < attempts {
                    metrics.json_retry_count += 1;
                }
                let mut total_metrics: LlmCallMetrics = aggregated_metrics.unwrap_or_default();
                total_metrics.merge_from(&metrics);
                aggregated_metrics = Some(total_metrics);
                if attempt < attempts {
                    prompt = format!(
                        "{user_prompt}\n\nYour previous response was invalid JSON ({last_error}). Return ONLY valid JSON matching the requested schema, with no markdown fences."
                    );
                }
            }
        }
    }

    Err(AppError::Llm(format!(
        "failed to parse model JSON output after {attempts} attempts: {last_error}"
    )))
}

pub async fn call_text_with_retry(
    client: &dyn LlmClient,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<LlmResponse> {
    chat_with_retry(client, system_prompt, user_prompt).await
}

async fn chat_json_with_retry(
    client: &dyn LlmClient,
    system_prompt: &str,
    user_prompt: &str,
    schema: &JsonResponseSchema,
) -> Result<LlmResponse> {
    let mut last_error = None;

    for attempt in 1..=MAX_HTTP_ATTEMPTS {
        match client.chat_json(system_prompt, user_prompt, schema).await {
            Ok(mut response) => {
                response.metrics.http_attempt_count = attempt as u64;
                return Ok(response);
            }
            Err(err) if should_retry_llm_http_error(&err) && attempt < MAX_HTTP_ATTEMPTS => {
                last_error = Some(err);
                sleep(http_retry_delay(attempt)).await;
            }
            Err(err) => return Err(err),
        }
    }

    Err(last_error.unwrap_or_else(|| {
        AppError::Execution("chat_json retry loop exited without a result".to_string())
    }))
}

async fn chat_with_retry(
    client: &dyn LlmClient,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<LlmResponse> {
    let mut last_error = None;

    for attempt in 1..=MAX_HTTP_ATTEMPTS {
        match client.chat(system_prompt, user_prompt).await {
            Ok(mut response) => {
                response.metrics.http_attempt_count = attempt as u64;
                return Ok(response);
            }
            Err(err) if should_retry_llm_http_error(&err) && attempt < MAX_HTTP_ATTEMPTS => {
                last_error = Some(err);
                sleep(http_retry_delay(attempt)).await;
            }
            Err(err) => return Err(err),
        }
    }

    Err(last_error.unwrap_or_else(|| {
        AppError::Execution("chat retry loop exited without a result".to_string())
    }))
}

fn should_retry_llm_http_error(err: &AppError) -> bool {
    match err {
        AppError::Transport(transport_err) => transport_err.is_retryable(),
        _ => false,
    }
}

fn http_retry_delay(attempt: usize) -> Duration {
    let exponent = u32::try_from(attempt.saturating_sub(1)).unwrap_or(u32::MAX);
    let multiplier = 2_u64.saturating_pow(exponent).max(1);
    Duration::from_millis(HTTP_RETRY_BASE_DELAY_MS.saturating_mul(multiplier))
}

pub fn strip_code_fence(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }

    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() < 3 {
        return trimmed.to_string();
    }

    let start = 1;
    let end = lines
        .iter()
        .rposition(|line| line.trim_start().starts_with("```"))
        .unwrap_or(lines.len());

    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use async_trait::async_trait;
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        error::{AppError, LlmTransportError, Result},
        llm::{JsonResponseSchema, LlmCallMetrics},
    };

    struct StubLlmClient {
        chat_json_calls: AtomicUsize,
        prompts: Mutex<Vec<String>>,
        responses: Mutex<VecDeque<Result<LlmResponse>>>,
    }

    impl StubLlmClient {
        fn new(responses: Vec<Result<LlmResponse>>) -> Self {
            Self {
                chat_json_calls: AtomicUsize::new(0),
                prompts: Mutex::new(Vec::new()),
                responses: Mutex::new(VecDeque::from(responses)),
            }
        }
    }

    #[async_trait]
    impl LlmClient for StubLlmClient {
        async fn chat(&self, _system_prompt: &str, _user_prompt: &str) -> Result<LlmResponse> {
            Err(AppError::Execution(
                "chat should not be called in retry tests".to_string(),
            ))
        }

        async fn chat_json(
            &self,
            _system_prompt: &str,
            user_prompt: &str,
            _schema: &JsonResponseSchema,
        ) -> Result<LlmResponse> {
            self.chat_json_calls.fetch_add(1, Ordering::SeqCst);
            self.prompts
                .lock()
                .expect("prompts lock")
                .push(user_prompt.to_string());
            self.responses
                .lock()
                .expect("responses lock")
                .pop_front()
                .expect("stub response should be configured")
        }
    }

    #[tokio::test]
    async fn call_json_with_retry_counts_json_repair_attempts() {
        let client = StubLlmClient::new(vec![
            Ok(stub_response("not-json")),
            Ok(stub_response(r#"{"ok":true}"#)),
        ]);

        let response: ParsedLlmResponse<Value> =
            call_json_with_retry(&client, "system", "user", &test_response_schema(), 2)
                .await
                .expect("json repair should succeed");

        assert_eq!(response.value["ok"], true);
        assert_eq!(response.metrics.http_attempt_count, 2);
        assert_eq!(response.metrics.json_retry_count, 1);
        assert_eq!(client.chat_json_calls.load(Ordering::SeqCst), 2);

        let prompts = client.prompts.lock().expect("prompts lock");
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[0], "user");
        assert!(
            prompts[1].contains("Your previous response was invalid JSON"),
            "expected retry prompt to explain the JSON failure, got: {prompts:?}"
        );
    }

    #[test]
    fn strip_code_fence_removes_wrapping_fences() {
        assert_eq!(
            strip_code_fence("```json\n{\"ok\":true}\n```"),
            "{\"ok\":true}"
        );
    }

    #[test]
    fn retryable_transport_errors_are_recognized() {
        let err = AppError::Transport(LlmTransportError::new("temporary", Some(503), true));
        assert!(should_retry_llm_http_error(&err));

        let err = AppError::Transport(LlmTransportError::new("fatal", Some(400), false));
        assert!(!should_retry_llm_http_error(&err));
    }

    fn stub_response(content: &str) -> LlmResponse {
        LlmResponse {
            content: content.to_string(),
            metrics: LlmCallMetrics {
                provider: "stub".to_string(),
                model: "test-model".to_string(),
                endpoint_kind: "structured".to_string(),
                ..LlmCallMetrics::default()
            },
        }
    }

    fn test_response_schema() -> JsonResponseSchema {
        JsonResponseSchema::new(
            "test_response",
            json!({
                "type": "object",
                "properties": {
                    "ok": {
                        "type": "boolean"
                    }
                },
                "required": ["ok"],
                "additionalProperties": false
            }),
        )
    }
}
