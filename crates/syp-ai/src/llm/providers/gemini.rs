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
    use super::normalize_base_url;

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
}
