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
