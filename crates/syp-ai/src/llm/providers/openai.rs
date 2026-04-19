use async_trait::async_trait;
use reqwest::header::{HeaderName, HeaderValue};
use rig::{
    client::{
        ApiKey, Client as RigClient, ClientBuilder as RigClientBuilder, CompletionClient,
        EmbeddingsClient, NeedsApiKey, ProviderBuilder,
    },
    completion::CompletionModel,
    embeddings::EmbeddingModel as RigEmbeddingModel,
    http_client::{self, HttpClientExt},
    providers::openai::{self, client::OpenAIResponsesExt},
};

use crate::{
    error::{AppError, Result},
    llm::{
        EmbeddingClient, EmbeddingRequest, EmbeddingResponse, EmbeddingVector, JsonResponseSchema,
        LlmCallMetrics, LlmClient, LlmResponse,
    },
};

use super::support;

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

type ResponsesClient = RigClient<OpenAIResponsesExt, reqwest::Client>;

#[derive(Debug, Clone)]
struct OptionalBearerAuth(Option<String>);

impl ApiKey for OptionalBearerAuth {
    fn into_header(self) -> Option<http_client::Result<(HeaderName, HeaderValue)>> {
        self.0.map(http_client::make_auth_header)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct OpenAiOptionalAuthBuilder;

impl ProviderBuilder for OpenAiOptionalAuthBuilder {
    type Extension<H>
        = OpenAIResponsesExt
    where
        H: HttpClientExt;
    type ApiKey = OptionalBearerAuth;

    const BASE_URL: &'static str = DEFAULT_BASE_URL;

    fn build<H>(
        _builder: &RigClientBuilder<Self, Self::ApiKey, H>,
    ) -> http_client::Result<Self::Extension<H>>
    where
        H: HttpClientExt,
    {
        Ok(OpenAIResponsesExt)
    }
}

pub struct OpenAiClient {
    model: String,
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
}

impl OpenAiClient {
    pub fn new(model: String, base_url: Option<String>, api_key: Option<String>) -> Self {
        Self {
            model,
            base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
            api_key,
            http: support::build_http_client(),
        }
    }

    fn use_responses_api(&self) -> bool {
        self.model.starts_with("gpt-5")
    }

    fn responses_client(&self) -> Result<ResponsesClient> {
        match self.api_key.as_deref() {
            Some(api_key) => openai::Client::builder()
                .api_key(api_key)
                .base_url(&self.base_url)
                .http_client(self.http.clone())
                .build()
                .map_err(support::http_client_error_to_app),
            None => RigClientBuilder::<OpenAiOptionalAuthBuilder, NeedsApiKey, reqwest::Client>::default()
                .api_key(OptionalBearerAuth(None))
                .base_url(&self.base_url)
                .http_client(self.http.clone())
                .build()
                .map_err(support::http_client_error_to_app),
        }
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
        let endpoint_kind = if self.use_responses_api() {
            "responses"
        } else {
            "chat_completions"
        };

        if self.use_responses_api() {
            let model = self
                .responses_client()?
                .completion_model(self.model.clone());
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
            self.completion_response(endpoint_kind, system_prompt, user_prompt, response)
        } else {
            let model = self
                .responses_client()?
                .completions_api()
                .completion_model(self.model.clone());
            let mut request = model
                .completion_request(user_prompt)
                .preamble(system_prompt.to_string())
                .temperature(0.0);
            if let Some(schema) = schema {
                request = request.output_schema(schema);
            }
            let response = request
                .send()
                .await
                .map_err(support::completion_error_to_app)?;
            self.completion_response(endpoint_kind, system_prompt, user_prompt, response)
        }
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
            .responses_client()?
            .embedding_model(self.model.clone())
            .embed_texts(texts)
            .await
            .map_err(support::embedding_error_to_app)?;

        if embeddings.len() != request.inputs.len() {
            return Err(AppError::Llm(format!(
                "OpenAI embedding response count {} did not match request count {}",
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
                provider: "openai".to_string(),
                model: self.model.clone(),
                endpoint_kind: "embedding".to_string(),
                request_chars: support::embedding_request_chars(request),
                response_chars: 0,
                ..LlmCallMetrics::default()
            },
        })
    }

    fn completion_response<T>(
        &self,
        endpoint_kind: &str,
        system_prompt: &str,
        user_prompt: &str,
        response: rig::completion::CompletionResponse<T>,
    ) -> Result<LlmResponse> {
        let content = support::extract_text(&response.choice);
        if content.is_empty() {
            return Err(AppError::Llm("OpenAI response has no content".to_string()));
        }
        let (input_tokens, output_tokens, total_tokens) = support::usage_tokens(response.usage);

        Ok(LlmResponse {
            metrics: LlmCallMetrics {
                provider: "openai".to_string(),
                model: self.model.clone(),
                endpoint_kind: endpoint_kind.to_string(),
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
}

#[async_trait]
impl LlmClient for OpenAiClient {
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
impl EmbeddingClient for OpenAiClient {
    async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
        self.send_embeddings(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::OpenAiClient;
    use crate::llm::{EmbeddingClient, EmbeddingRequest, LlmClient};
    use serde_json::json;

    use super::support::test_support::{
        request_body_json, request_header, request_path, spawn_single_request_server,
        test_response_schema,
    };

    #[test]
    fn routes_gpt5_models_to_responses_api() {
        let client = OpenAiClient::new("gpt-5-mini".to_string(), None, None);
        assert!(client.use_responses_api());

        let client = OpenAiClient::new("gpt-4o-mini".to_string(), None, None);
        assert!(!client.use_responses_api());
    }

    #[tokio::test]
    async fn gpt5_chat_json_uses_responses_api_with_auth_header() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &responses_api_success_body(r#"{"ok":true}"#, (11, 7, 18)),
        );
        let client = OpenAiClient::new(
            "gpt-5-mini".to_string(),
            Some(base_url),
            Some("test-key".to_string()),
        );

        let response = client
            .chat_json("system prompt", "user prompt", &test_response_schema())
            .await
            .expect("responses api request should succeed");

        assert_eq!(response.content, r#"{"ok":true}"#);
        assert_eq!(response.metrics.input_tokens, Some(11));
        assert_eq!(response.metrics.output_tokens, Some(7));
        assert_eq!(response.metrics.total_tokens, Some(18));

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(request_path(&request), "/responses");
        assert_eq!(
            request_header(&request, "authorization").as_deref(),
            Some("Bearer test-key")
        );
        assert_eq!(payload["model"], "gpt-5-mini");
        assert_eq!(payload["input"][0]["role"], "system");
        assert_eq!(payload["input"][0]["content"][0]["text"], "system prompt");
        assert_eq!(payload["input"][1]["role"], "user");
        assert_eq!(payload["input"][1]["content"][0]["text"], "user prompt");
        assert_eq!(payload["text"]["format"]["type"], "json_schema");
        assert_eq!(payload["text"]["format"]["name"], "response_schema");
        assert_eq!(payload["text"]["format"]["strict"], true);
        assert_eq!(payload["text"]["format"]["schema"]["type"], "object");
        assert!(
            payload.get("instructions").is_none(),
            "responses request should keep the system prompt inside input items"
        );

        handle.join().expect("server thread");
    }

    #[tokio::test]
    async fn legacy_models_keep_chat_completions_shape() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &chat_completion_success_body("ok", Some((5, 3, 8))),
        );
        let client = OpenAiClient::new("gpt-4o-mini".to_string(), Some(base_url), None);

        let response = client
            .chat_json("system prompt", "user prompt", &test_response_schema())
            .await
            .expect("chat completions request should succeed");

        assert_eq!(response.content, "ok");
        assert_eq!(response.metrics.input_tokens, Some(5));
        assert_eq!(response.metrics.output_tokens, Some(3));
        assert_eq!(response.metrics.total_tokens, Some(8));

        let request = String::from_utf8(request_rx.recv().expect("captured request"))
            .expect("request should be utf8");
        let payload = request_body_json(&request);

        assert_eq!(request_path(&request), "/chat/completions");
        assert_eq!(payload["model"], "gpt-4o-mini");
        assert_eq!(payload["temperature"], 0.0);
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(
            message_text(&payload["messages"][0]["content"]),
            "system prompt"
        );
        assert_eq!(payload["messages"][1]["role"], "user");
        assert_eq!(
            message_text(&payload["messages"][1]["content"]),
            "user prompt"
        );
        assert_eq!(payload["response_format"]["type"], "json_schema");
        assert_eq!(
            payload["response_format"]["json_schema"]["name"],
            "response_schema"
        );

        handle.join().expect("server thread");
    }

    #[tokio::test]
    async fn embeddings_use_openai_embeddings_endpoint() {
        let (base_url, request_rx, handle) = spawn_single_request_server(
            "HTTP/1.1 200 OK",
            &embedding_success_body(vec![vec![0.1, 0.2], vec![0.3, 0.4]]),
        );
        let client = OpenAiClient::new(
            "text-embedding-3-small".to_string(),
            Some(base_url),
            Some("test-key".to_string()),
        );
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

        assert_eq!(request_path(&request), "/embeddings");
        assert_eq!(
            request_header(&request, "authorization").as_deref(),
            Some("Bearer test-key")
        );
        assert_eq!(payload["model"], "text-embedding-3-small");
        assert_eq!(payload["input"][0], "first paper");
        assert_eq!(payload["input"][1], "second paper");
        assert_eq!(payload["dimensions"], 1536);

        handle.join().expect("server thread");
    }

    fn responses_api_success_body(content: &str, usage: (u64, u64, u64)) -> String {
        json!({
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5-mini",
            "usage": {
                "input_tokens": usage.0,
                "input_tokens_details": {
                    "cached_tokens": 0
                },
                "output_tokens": usage.1,
                "output_tokens_details": {
                    "reasoning_tokens": 0
                },
                "total_tokens": usage.2
            },
            "output": [{
                "type": "message",
                "id": "msg_test",
                "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text",
                    "text": content
                }]
            }]
        })
        .to_string()
    }

    fn chat_completion_success_body(content: &str, usage: Option<(u64, u64, u64)>) -> String {
        let mut body = json!({
            "id": "chatcmpl_test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content
                },
                "finish_reason": "stop"
            }]
        });
        if let Some((prompt, completion, total)) = usage {
            body["usage"] = json!({
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total
            });
        }
        body.to_string()
    }

    fn embedding_success_body(embeddings: Vec<Vec<f64>>) -> String {
        let data = embeddings
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| {
                json!({
                    "object": "embedding",
                    "embedding": embedding,
                    "index": index
                })
            })
            .collect::<Vec<_>>();

        json!({
            "object": "list",
            "data": data,
            "model": "text-embedding-3-small",
            "usage": {
                "prompt_tokens": 5,
                "total_tokens": 5
            }
        })
        .to_string()
    }

    fn message_text(content: &serde_json::Value) -> &str {
        content
            .as_str()
            .or_else(|| {
                content
                    .get(0)
                    .and_then(|part| part.get("text"))
                    .and_then(|text| text.as_str())
            })
            .expect("message content should be a string or a single text part")
    }
}
