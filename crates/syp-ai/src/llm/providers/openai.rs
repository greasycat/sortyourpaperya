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

    #[test]
    fn routes_gpt5_models_to_responses_api() {
        let client = OpenAiClient::new("gpt-5-mini".to_string(), None, None);
        assert!(client.use_responses_api());

        let client = OpenAiClient::new("gpt-4o-mini".to_string(), None, None);
        assert!(!client.use_responses_api());
    }
}
