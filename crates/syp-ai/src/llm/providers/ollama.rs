use async_trait::async_trait;
use rig::{
    client::{CompletionClient, EmbeddingsClient, Nothing},
    completion::CompletionModel,
    embeddings::EmbeddingModel as RigEmbeddingModel,
    providers::ollama,
};

use crate::{
    error::{AppError, Result},
    llm::{
        EmbeddingClient, EmbeddingRequest, EmbeddingResponse, EmbeddingVector, JsonResponseSchema,
        LlmCallMetrics, LlmClient, LlmResponse,
    },
};

use super::support;

const DEFAULT_BASE_URL: &str = "http://localhost:11434";

pub struct OllamaClient {
    model: String,
    base_url: String,
    http: reqwest::Client,
}

impl OllamaClient {
    pub fn new(model: String, base_url: Option<String>) -> Self {
        Self {
            model,
            base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
            http: support::build_http_client(),
        }
    }

    fn client(&self) -> Result<ollama::Client<reqwest::Client>> {
        ollama::Client::builder()
            .api_key(Nothing)
            .base_url(&self.base_url)
            .http_client(self.http.clone())
            .build()
            .map_err(support::http_client_error_to_app)
    }

    async fn send_chat(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        response_schema: Option<&JsonResponseSchema>,
    ) -> Result<LlmResponse> {
        let schema = response_schema
            .map(support::response_schema_to_schemars)
            .transpose()?;
        let model = self.client()?.completion_model(self.model.clone());
        let mut request = model
            .completion_request(user_prompt)
            .preamble(system_prompt.to_string());
        if let Some(schema) = schema {
            request = request.output_schema(schema);
        }
        let response = request
            .send()
            .await
            .map_err(support::completion_error_to_app)?;

        let content = support::extract_text(&response.choice);
        if content.is_empty() {
            return Err(AppError::Llm(
                "Ollama response has no message content".to_string(),
            ));
        }
        let (input_tokens, output_tokens, total_tokens) = support::usage_tokens(response.usage);

        Ok(LlmResponse {
            metrics: LlmCallMetrics {
                provider: "ollama".to_string(),
                model: self.model.clone(),
                endpoint_kind: "chat".to_string(),
                request_chars: support::prompt_chars(system_prompt, user_prompt),
                response_chars: content.chars().count() as u64,
                input_tokens,
                output_tokens,
                total_tokens,
                ..LlmCallMetrics::default()
            },
            content,
        })
    }

    async fn send_embeddings(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
        if request.inputs.is_empty() {
            return Err(AppError::Validation(
                "embedding request requires at least one input".to_string(),
            ));
        }

        let texts = request
            .inputs
            .iter()
            .map(|input| input.text.clone())
            .collect::<Vec<_>>();
        let embeddings = self
            .client()?
            .embedding_model(self.model.clone())
            .embed_texts(texts)
            .await
            .map_err(support::embedding_error_to_app)?;

        if embeddings.len() != request.inputs.len() {
            return Err(AppError::Llm(format!(
                "Ollama embedding response count {} did not match request count {}",
                embeddings.len(),
                request.inputs.len()
            )));
        }

        Ok(EmbeddingResponse {
            embeddings: embeddings
                .into_iter()
                .map(|embedding| EmbeddingVector {
                    values: embedding
                        .vec
                        .into_iter()
                        .map(|value| value as f32)
                        .collect(),
                })
                .collect(),
            metrics: LlmCallMetrics {
                provider: "ollama".to_string(),
                model: self.model.clone(),
                endpoint_kind: "embedding".to_string(),
                request_chars: support::embedding_request_chars(request),
                response_chars: 0,
                ..LlmCallMetrics::default()
            },
        })
    }
}

#[async_trait]
impl LlmClient for OllamaClient {
    async fn chat(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmResponse> {
        self.send_chat(system_prompt, user_prompt, None).await
    }

    async fn chat_json(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        schema: &JsonResponseSchema,
    ) -> Result<LlmResponse> {
        self.send_chat(system_prompt, user_prompt, Some(schema))
            .await
    }
}

#[async_trait]
impl EmbeddingClient for OllamaClient {
    async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
        self.send_embeddings(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::OllamaClient;
    use crate::llm::{EmbeddingClient, EmbeddingRequest, LlmClient};
    use serde_json::json;

    use super::support::test_support::{
        request_body_json, request_path, spawn_single_request_server, test_response_schema,
    };

    #[tokio::test]
    async fn chat_json_uses_ollama_chat_endpoint_and_schema_format() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &chat_success_body(r#"{"ok":true}"#, Some((10, 5))),
        );
        let client = OllamaClient::new("llama3.1".to_string(), Some(base_url));

        let response = client
            .chat_json("system prompt", "user prompt", &test_response_schema())
            .await
            .expect("ollama request should succeed");

        assert_eq!(response.content, r#"{"ok":true}"#);
        assert_eq!(response.metrics.input_tokens, Some(10));
        assert_eq!(response.metrics.output_tokens, Some(5));
        assert_eq!(response.metrics.total_tokens, Some(15));

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(request_path(&request), "/api/chat");
        assert_eq!(payload["model"], "llama3.1");
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(payload["messages"][0]["content"], "system prompt");
        assert_eq!(payload["messages"][1]["role"], "user");
        assert_eq!(payload["messages"][1]["content"], "user prompt");
        assert_eq!(payload["format"]["type"], "object");
        assert_eq!(payload["format"]["properties"]["ok"]["type"], "boolean");

        handle.join().expect("server thread");
    }

    #[tokio::test]
    async fn embeddings_use_ollama_embed_endpoint() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &embedding_success_body(vec![vec![0.1, 0.2], vec![0.3, 0.4]]),
        );
        let client = OllamaClient::new("nomic-embed-text".to_string(), Some(base_url));
        let request = EmbeddingRequest::from_texts(["first paper", "second paper"]);

        let response = client
            .embed(&request)
            .await
            .expect("embedding request should succeed");

        assert_eq!(response.embeddings.len(), 2);
        assert_eq!(response.embeddings[0].values, vec![0.1_f32, 0.2_f32]);
        assert_eq!(response.embeddings[1].values, vec![0.3_f32, 0.4_f32]);
        assert_eq!(response.metrics.endpoint_kind, "embedding");
        assert_eq!(response.metrics.request_chars, 23);

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(request_path(&request), "/api/embed");
        assert_eq!(payload["model"], "nomic-embed-text");
        assert_eq!(payload["input"][0], "first paper");
        assert_eq!(payload["input"][1], "second paper");

        handle.join().expect("server thread");
    }

    fn chat_success_body(content: &str, usage: Option<(u64, u64)>) -> String {
        let mut body = json!({
            "model": "llama3.1",
            "created_at": "2025-01-01T00:00:00Z",
            "message": {
                "role": "assistant",
                "content": content,
                "tool_calls": []
            },
            "done": true
        });
        if let Some((prompt_eval_count, eval_count)) = usage {
            body["prompt_eval_count"] = json!(prompt_eval_count);
            body["eval_count"] = json!(eval_count);
        }
        body.to_string()
    }

    fn embedding_success_body(embeddings: Vec<Vec<f64>>) -> String {
        json!({
            "model": "nomic-embed-text",
            "embeddings": embeddings,
            "prompt_eval_count": 8
        })
        .to_string()
    }
}
