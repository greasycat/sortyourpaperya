use std::{env, fs, path::Path};

use crate::{
    llm::LlmProvider,
    tui::forms::{
        ApiKeySourceMode, UiVerbosity, ValidationIssue, ValidationSeverity, embedding_field_label,
        provider_label,
    },
};

use super::state::{EmbeddingTaxonomyForm, EmbeddingTaxonomyFormAnalysis};

impl EmbeddingTaxonomyFormAnalysis {
    pub(crate) fn has_errors(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.severity == ValidationSeverity::Error)
    }

    pub(crate) fn field_issue(&self, field: usize) -> Option<&ValidationIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.field == Some(field))
            .max_by_key(|issue| issue.severity.rank())
    }

    pub(crate) fn blocking_message(&self) -> String {
        let errors = self
            .issues
            .iter()
            .filter(|issue| issue.severity == ValidationSeverity::Error)
            .collect::<Vec<_>>();

        if errors.is_empty() {
            return "No blocking validation issues.".to_string();
        }

        let mut lines =
            vec!["Fix these issues before running embedding-assisted categorization:".to_string()];
        for issue in errors.into_iter().take(4) {
            if let Some(field) = issue.field {
                lines.push(format!(
                    "- {}: {}",
                    embedding_field_label(field),
                    issue.message
                ));
            } else {
                lines.push(format!("- {}", issue.message));
            }
        }
        lines.join("\n")
    }

    pub(crate) fn readiness_text(&self) -> String {
        let warnings = self
            .issues
            .iter()
            .filter(|issue| issue.severity == ValidationSeverity::Warning)
            .count();
        let infos = self
            .issues
            .iter()
            .filter(|issue| issue.severity == ValidationSeverity::Info)
            .count();

        if self.has_errors() {
            format!(
                "Fix {} blocking issue(s) before launch",
                self.issues
                    .iter()
                    .filter(|issue| issue.severity == ValidationSeverity::Error)
                    .count()
            )
        } else if warnings > 0 {
            format!("Ready to run with {warnings} warning(s) and {infos} note(s)")
        } else if infos > 0 {
            format!("Ready to run with {infos} note(s)")
        } else {
            "Ready to run".to_string()
        }
    }

    pub(crate) fn issue_counts(&self) -> (usize, usize, usize) {
        let mut infos = 0;
        let mut warnings = 0;
        let mut errors = 0;
        for issue in &self.issues {
            match issue.severity {
                ValidationSeverity::Info => infos += 1,
                ValidationSeverity::Warning => warnings += 1,
                ValidationSeverity::Error => errors += 1,
            }
        }
        (infos, warnings, errors)
    }
}

impl EmbeddingTaxonomyForm {
    pub(crate) fn analysis(&self) -> EmbeddingTaxonomyFormAnalysis {
        let mut issues = Vec::new();

        self.validate_required_file(0, &self.reference_manifest_path, &mut issues);
        self.validate_optional_directory(1, &self.output_dir, &mut issues);
        self.validate_numeric_field(2, &self.pdf_extract_workers, &mut issues);
        self.validate_numeric_field(13, &self.umap_n_components, &mut issues);
        self.validate_numeric_field(14, &self.umap_n_neighbors, &mut issues);
        self.validate_numeric_field(15, &self.cluster_count, &mut issues);
        self.validate_optional_numeric_field(17, &self.merge_depth, &mut issues);
        self.validate_numeric_field(18, &self.paper_keyword_batch_size, &mut issues);
        self.validate_numeric_field(19, &self.max_keywords_per_paper, &mut issues);
        self.validate_numeric_field(20, &self.max_child_keywords_per_merge_node, &mut issues);

        self.validate_model_and_auth(
            4,
            7,
            self.embedding_provider,
            self.embedding_model.trim(),
            self.embedding_api_key_source,
            self.embedding_api_key_value.trim(),
            "Embedding",
            &mut issues,
        );
        self.validate_model_and_auth(
            9,
            12,
            self.taxonomy_provider,
            self.taxonomy_model.trim(),
            self.taxonomy_api_key_source,
            self.taxonomy_api_key_value.trim(),
            "Taxonomy",
            &mut issues,
        );

        if self.quiet && !matches!(self.verbosity, UiVerbosity::Normal) {
            issues.push(ValidationIssue {
                field: Some(23),
                severity: ValidationSeverity::Warning,
                message: "Quiet mode will suppress most of the extra output from verbose/debug."
                    .to_string(),
            });
        }

        if self.output_dir.trim().is_empty() {
            issues.push(ValidationIssue {
                field: Some(1),
                severity: ValidationSeverity::Info,
                message:
                    "Destination Directory is blank, so the configured output directory will be used."
                        .to_string(),
            });
        }

        if self.merge_depth.trim().is_empty() {
            issues.push(ValidationIssue {
                field: Some(17),
                severity: ValidationSeverity::Info,
                message: "Merge Depth is blank, so the full hierarchy will be exported."
                    .to_string(),
            });
        }

        let request = if issues
            .iter()
            .any(|issue| issue.severity == ValidationSeverity::Error)
        {
            None
        } else {
            match self.build_request() {
                Ok(request) => Some(request),
                Err(err) => {
                    issues.push(ValidationIssue {
                        field: None,
                        severity: ValidationSeverity::Error,
                        message: err.to_string(),
                    });
                    None
                }
            }
        };

        EmbeddingTaxonomyFormAnalysis { request, issues }
    }

    fn validate_required_file(&self, field: usize, value: &str, issues: &mut Vec<ValidationIssue>) {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Error,
                message: "Path is required.".to_string(),
            });
            return;
        }

        let path = Path::new(trimmed);
        match fs::metadata(path) {
            Ok(metadata) => {
                if !metadata.is_file() {
                    issues.push(ValidationIssue {
                        field: Some(field),
                        severity: ValidationSeverity::Error,
                        message: "Path must point to a manifest file.".to_string(),
                    });
                }
            }
            Err(_) => issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Error,
                message: "Manifest path does not exist.".to_string(),
            }),
        }
    }

    fn validate_optional_directory(
        &self,
        field: usize,
        value: &str,
        issues: &mut Vec<ValidationIssue>,
    ) {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return;
        }
        let path = Path::new(trimmed);
        match fs::metadata(path) {
            Ok(metadata) => {
                if !metadata.is_dir() {
                    issues.push(ValidationIssue {
                        field: Some(field),
                        severity: ValidationSeverity::Error,
                        message: "Path exists but is not a directory.".to_string(),
                    });
                }
            }
            Err(_) => issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Info,
                message:
                    "Directory does not exist yet and will be created when artifacts are written."
                        .to_string(),
            }),
        }
    }

    fn validate_numeric_field(&self, field: usize, raw: &str, issues: &mut Vec<ValidationIssue>) {
        match raw.trim().parse::<usize>() {
            Ok(0) => issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Error,
                message: "Value must be greater than 0.".to_string(),
            }),
            Ok(_) => {}
            Err(_) => issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Error,
                message: "Enter a whole number greater than 0.".to_string(),
            }),
        }
    }

    fn validate_optional_numeric_field(
        &self,
        field: usize,
        raw: &str,
        issues: &mut Vec<ValidationIssue>,
    ) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        match trimmed.parse::<usize>() {
            Ok(_) => {}
            Err(_) => issues.push(ValidationIssue {
                field: Some(field),
                severity: ValidationSeverity::Error,
                message: "Enter a whole number or leave the field blank.".to_string(),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_model_and_auth(
        &self,
        model_field: usize,
        auth_field: usize,
        provider: LlmProvider,
        model: &str,
        api_key_source: ApiKeySourceMode,
        api_key_value: &str,
        label: &str,
        issues: &mut Vec<ValidationIssue>,
    ) {
        if model.is_empty() {
            issues.push(ValidationIssue {
                field: Some(model_field),
                severity: ValidationSeverity::Error,
                message: format!("{label} model is required."),
            });
        }

        if matches!(provider, LlmProvider::Openai | LlmProvider::Gemini) && api_key_value.is_empty()
        {
            issues.push(ValidationIssue {
                field: Some(auth_field),
                severity: ValidationSeverity::Warning,
                message: format!(
                    "{} usually requires an API key unless credentials are supplied elsewhere.",
                    provider_label(provider)
                ),
            });
        }

        if matches!(provider, LlmProvider::Ollama) && !api_key_value.is_empty() {
            issues.push(ValidationIssue {
                field: Some(auth_field),
                severity: ValidationSeverity::Info,
                message: format!("{label} provider ollama does not use the API key fields."),
            });
        }

        if api_key_value.is_empty()
            && matches!(
                api_key_source,
                ApiKeySourceMode::Command | ApiKeySourceMode::Env
            )
        {
            issues.push(ValidationIssue {
                field: Some(auth_field),
                severity: ValidationSeverity::Warning,
                message: match api_key_source {
                    ApiKeySourceMode::Command => {
                        format!("Enter a shell command that prints the {label} API key.")
                    }
                    ApiKeySourceMode::Env => {
                        format!(
                            "Enter the environment variable name that holds the {label} API key."
                        )
                    }
                    ApiKeySourceMode::Text => String::new(),
                },
            });
        }

        if api_key_source == ApiKeySourceMode::Env && !api_key_value.is_empty() {
            match env::var(api_key_value) {
                Ok(value) if !value.trim().is_empty() => {}
                Ok(_) => issues.push(ValidationIssue {
                    field: Some(auth_field),
                    severity: ValidationSeverity::Warning,
                    message: format!("Environment variable {api_key_value} is set but empty."),
                }),
                Err(_) => issues.push(ValidationIssue {
                    field: Some(auth_field),
                    severity: ValidationSeverity::Warning,
                    message: format!("Environment variable {api_key_value} is not set."),
                }),
            }
        }
    }
}

pub(crate) fn summarize_issue(
    issue: &ValidationIssue,
    _analysis: &EmbeddingTaxonomyFormAnalysis,
) -> String {
    if let Some(field) = issue.field {
        format!(
            "{} {}: {}",
            issue.severity.marker(),
            embedding_field_label(field),
            issue.message
        )
    } else {
        format!("{} {}", issue.severity.marker(), issue.message)
    }
}

pub(crate) fn api_key_summary(source: ApiKeySourceMode, value: &str) -> String {
    match source {
        ApiKeySourceMode::Text => {
            if value.trim().is_empty() {
                "not set".to_string()
            } else {
                "provided".to_string()
            }
        }
        ApiKeySourceMode::Command | ApiKeySourceMode::Env => {
            if value.trim().is_empty() {
                "not set".to_string()
            } else {
                value.trim().to_string()
            }
        }
    }
}

pub(crate) fn display_path_line(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        "<default>".to_string()
    } else {
        trimmed.to_string()
    }
}
