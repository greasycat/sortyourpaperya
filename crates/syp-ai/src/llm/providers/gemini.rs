use async_trait::async_trait;
use rig::{
    client::{CompletionClient, EmbeddingsClient},
    completion::CompletionModel,
    embeddings::EmbeddingModel as RigEmbeddingModel,
    providers::gemini,
};
use serde_json::json;

use crate::{
    error::{AppError, Result},
    llm::{
        EmbeddingClient, EmbeddingRequest, EmbeddingResponse, EmbeddingVector, JsonResponseSchema,
        LlmCallMetrics, LlmClient, LlmResponse,
    },
};

use super::support;

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

pub struct GeminiClient {
    model: String,
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
}

impl GeminiClient {
    pub fn new(model: String, base_url: Option<String>, api_key: Option<String>) -> Self {
        Self {
            model,
            base_url: normalize_base_url(base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string())),
            api_key,
            http: support::build_http_client(),
        }
    }

    fn client(&self) -> Result<gemini::Client<reqwest::Client>> {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or(AppError::MissingConfig("api_key (required for gemini)"))?;
        gemini::Client::builder()
            .api_key(api_key)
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
        let mut request = self
            .client()?
            .completion_model(self.model.clone())
            .completion_request(user_prompt)
            .preamble(system_prompt.to_string())
            .additional_params(gemini_additional_params());
        if let Some(schema) = schema {
            request = request.output_schema(schema);
        }
        let response = request
            .send()
            .await
            .map_err(support::completion_error_to_app)?;

        let content = support::extract_text(&response.choice);
        if content.is_empty() {
            return Err(AppError::Llm("Gemini response has no content".to_string()));
        }
        let (input_tokens, output_tokens, total_tokens) = support::usage_tokens(response.usage);

        Ok(LlmResponse {
            metrics: LlmCallMetrics {
                provider: "gemini".to_string(),
                model: self.model.clone(),
                endpoint_kind: "generate_content".to_string(),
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
                "Gemini embedding response count {} did not match request count {}",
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
                provider: "gemini".to_string(),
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
impl LlmClient for GeminiClient {
    async fn chat(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmResponse> {
        self.send_chat(system_prompt, user_prompt, None).await
    }

    fn prefers_plain_text_taxonomy_merge(&self) -> bool {
        true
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
impl EmbeddingClient for GeminiClient {
    async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
        self.send_embeddings(request).await
    }
}

fn gemini_additional_params() -> serde_json::Value {
    json!({
        "generationConfig": {
            "thinkingConfig": {
                "thinkingLevel": "medium"
            }
        }
    })
}

fn normalize_base_url(base_url: String) -> String {
    let trimmed = base_url.trim_end_matches('/');
    trimmed
        .strip_suffix("/v1beta")
        .unwrap_or(trimmed)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::{GeminiClient, normalize_base_url};
    use crate::llm::{EmbeddingClient, EmbeddingRequest, LlmClient};
    use serde_json::json;

    use super::support::test_support::{
        request_body_json, request_path, request_query_param, spawn_single_request_server,
        test_response_schema,
    };

    #[test]
    fn strips_v1beta_suffix_for_rig_client() {
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com/v1beta".to_string()),
            "https://generativelanguage.googleapis.com"
        );
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com".to_string()),
            "https://generativelanguage.googleapis.com"
        );
    }

    #[tokio::test]
    async fn chat_json_uses_generate_content_with_schema_and_api_key() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &generate_content_success_body(r#"{"ok":true}"#, Some((7, 3, 10))),
        );
        let client = GeminiClient::new(
            "gemini-2.5-flash".to_string(),
            Some(format!("{base_url}/v1beta/")),
            Some("test-key".to_string()),
        );

        let response = client
            .chat_json("system prompt", "user prompt", &test_response_schema())
            .await
            .expect("gemini request should succeed");

        assert_eq!(response.content, r#"{"ok":true}"#);
        assert_eq!(response.metrics.input_tokens, Some(7));
        assert_eq!(response.metrics.output_tokens, Some(3));
        assert_eq!(response.metrics.total_tokens, Some(10));

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(
            request_path(&request),
            "/v1beta/models/gemini-2.5-flash:generateContent?key=test-key"
        );
        assert_eq!(
            request_query_param(&request, "key").as_deref(),
            Some("test-key")
        );
        assert_eq!(payload["systemInstruction"]["role"], "model");
        assert_eq!(
            payload["systemInstruction"]["parts"][0]["text"],
            "system prompt"
        );
        assert_eq!(payload["contents"][0]["role"], "user");
        assert_eq!(payload["contents"][0]["parts"][0]["text"], "user prompt");
        assert_eq!(
            payload["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(
            payload["generationConfig"]["responseJsonSchema"]["type"],
            "object"
        );
        assert_eq!(
            payload["generationConfig"]["responseJsonSchema"]["properties"]["ok"]["type"],
            "boolean"
        );
        assert_eq!(
            payload["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "medium"
        );

        handle.join().expect("server thread");
    }

    #[tokio::test]
    async fn embedding_requests_use_batch_embed_contents_endpoint() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &embedding_success_body(vec![vec![0.1, 0.2], vec![0.3, 0.4]]),
        );
        let client = GeminiClient::new(
            "text-embedding-004".to_string(),
            Some(base_url),
            Some("test-key".to_string()),
        );
        let request = EmbeddingRequest::from_texts(["paper text", "other text"]);

        let response = client
            .embed(&request)
            .await
            .expect("embedding request should succeed");

        assert_eq!(response.embeddings.len(), 2);
        assert_eq!(response.embeddings[0].values, vec![0.1_f32, 0.2_f32]);
        assert_eq!(response.embeddings[1].values, vec![0.3_f32, 0.4_f32]);
        assert_eq!(response.metrics.endpoint_kind, "embedding");
        assert_eq!(response.metrics.request_chars, 20);

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(
            request_path(&request),
            "/v1beta/models/text-embedding-004:batchEmbedContents?key=test-key"
        );
        assert_eq!(payload["requests"][0]["model"], "models/text-embedding-004");
        assert_eq!(
            payload["requests"][0]["content"]["parts"][0]["text"],
            "paper text"
        );
        assert_eq!(
            payload["requests"][1]["content"]["parts"][0]["text"],
            "other text"
        );

        handle.join().expect("server thread");
    }

    fn generate_content_success_body(content: &str, usage: Option<(u64, u64, u64)>) -> String {
        let mut body = json!({
            "responseId": "resp_test",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "text": content
                    }]
                }
            }],
            "modelVersion": "gemini-2.5-flash"
        });
        if let Some((prompt, completion, total)) = usage {
            body["usageMetadata"] = json!({
                "promptTokenCount": prompt,
                "candidatesTokenCount": completion,
                "totalTokenCount": total
            });
        }
        body.to_string()
    }

    fn embedding_success_body(embeddings: Vec<Vec<f64>>) -> String {
        json!({
            "embeddings": embeddings
                .into_iter()
                .map(|values| json!({ "values": values }))
                .collect::<Vec<_>>()
        })
        .to_string()
    }
}
