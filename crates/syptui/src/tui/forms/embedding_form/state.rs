use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{
    CliArgs,
    config::{self, ApiKeySource, AppConfig},
    error::Result,
    llm::LlmProvider,
    papers::{
        cluster::{
            ClusterLinkage, DEFAULT_FAST_UMAP_COMPONENTS, DEFAULT_FAST_UMAP_NEIGHBORS,
            DEFAULT_REFERENCE_CLUSTER_COUNT,
        },
        genre_tree::{
            DEFAULT_REFERENCE_GENRE_KEYWORD_BATCH_SIZE,
            DEFAULT_REFERENCE_GENRE_MAX_CHILD_KEYWORDS_PER_MERGE_NODE,
            DEFAULT_REFERENCE_GENRE_MAX_KEYWORDS_PER_PAPER,
        },
    },
    tui::forms::{
        ApiKeySourceMode, UiVerbosity, bool_label, cycle_linkage, cycle_provider, linkage_label,
        provider_label,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValidationSeverity {
    Info,
    Warning,
    Error,
}

impl ValidationSeverity {
    pub(crate) fn rank(self) -> u8 {
        match self {
            Self::Info => 0,
            Self::Warning => 1,
            Self::Error => 2,
        }
    }

    pub(crate) fn marker(self) -> char {
        match self {
            Self::Info => 'i',
            Self::Warning => '~',
            Self::Error => '!',
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::Info => "Info",
            Self::Warning => "Warning",
            Self::Error => "Error",
        }
    }

    pub(crate) fn color(self) -> ratatui::prelude::Color {
        match self {
            Self::Info => ratatui::prelude::Color::Cyan,
            Self::Warning => ratatui::prelude::Color::Yellow,
            Self::Error => ratatui::prelude::Color::Red,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ValidationIssue {
    pub(crate) field: Option<usize>,
    pub(crate) severity: ValidationSeverity,
    pub(crate) message: String,
}

#[derive(Debug, Clone)]
pub(crate) struct EmbeddingGenreTreeLaunch {
    pub(crate) config: AppConfig,
    pub(crate) apply_moves: bool,
    pub(crate) cluster_count: usize,
    pub(crate) linkage: ClusterLinkage,
    pub(crate) paper_keyword_batch_size: usize,
    pub(crate) umap_n_components: usize,
    pub(crate) umap_n_neighbors: usize,
    pub(crate) merge_depth: Option<usize>,
    pub(crate) max_keywords_per_paper: usize,
    pub(crate) max_child_keywords_per_merge_node: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct EmbeddingGenreTreeFormAnalysis {
    pub(crate) request: Option<EmbeddingGenreTreeLaunch>,
    pub(crate) issues: Vec<ValidationIssue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(default)]
pub(crate) struct EmbeddingGenreTreeFormPrefs {
    pub(crate) reference_manifest_path: Option<String>,
    pub(crate) output_dir: Option<String>,
    pub(crate) pdf_extract_workers: Option<String>,
    pub(crate) embedding_provider: Option<LlmProvider>,
    pub(crate) embedding_model: Option<String>,
    pub(crate) embedding_base_url: Option<String>,
    pub(crate) embedding_api_key_source: Option<ApiKeySourceMode>,
    pub(crate) embedding_api_key_value: Option<String>,
    pub(crate) genre_provider: Option<LlmProvider>,
    pub(crate) genre_model: Option<String>,
    pub(crate) genre_base_url: Option<String>,
    pub(crate) genre_api_key_source: Option<ApiKeySourceMode>,
    pub(crate) genre_api_key_value: Option<String>,
    pub(crate) umap_n_components: Option<String>,
    pub(crate) umap_n_neighbors: Option<String>,
    pub(crate) cluster_count: Option<String>,
    pub(crate) linkage: Option<ClusterLinkage>,
    pub(crate) merge_depth: Option<String>,
    pub(crate) paper_keyword_batch_size: Option<String>,
    pub(crate) max_keywords_per_paper: Option<String>,
    pub(crate) max_child_keywords_per_merge_node: Option<String>,
    pub(crate) apply_moves: Option<bool>,
    pub(crate) verbosity: Option<UiVerbosity>,
    pub(crate) quiet: Option<bool>,
}

#[derive(Debug, Clone)]
pub(crate) struct EmbeddingGenreTreeForm {
    pub(crate) selected: usize,
    pub(crate) reference_manifest_path: String,
    pub(crate) configured_output_dir: String,
    pub(crate) output_dir: String,
    pub(crate) pdf_extract_workers: String,
    pub(crate) embedding_provider: LlmProvider,
    pub(crate) embedding_model: String,
    pub(crate) embedding_base_url: String,
    pub(crate) embedding_api_key_source: ApiKeySourceMode,
    pub(crate) embedding_api_key_value: String,
    pub(crate) genre_provider: LlmProvider,
    pub(crate) genre_model: String,
    pub(crate) genre_base_url: String,
    pub(crate) genre_api_key_source: ApiKeySourceMode,
    pub(crate) genre_api_key_value: String,
    pub(crate) umap_n_components: String,
    pub(crate) umap_n_neighbors: String,
    pub(crate) cluster_count: String,
    pub(crate) linkage: ClusterLinkage,
    pub(crate) merge_depth: String,
    pub(crate) paper_keyword_batch_size: String,
    pub(crate) max_keywords_per_paper: String,
    pub(crate) max_child_keywords_per_merge_node: String,
    pub(crate) apply_moves: bool,
    pub(crate) verbosity: UiVerbosity,
    pub(crate) quiet: bool,
}

impl EmbeddingGenreTreeForm {
    pub(crate) const RUN_BUTTON_INDEX: usize = 24;

    pub(crate) const COLUMN_FIELDS: [&'static [usize]; 3] = [
        &[0, 1, 2, 13, 14],
        &[3, 4, 5, 6, 7],
        &[
            8,
            9,
            10,
            11,
            12,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            Self::RUN_BUTTON_INDEX,
        ],
    ];

    pub(crate) const VISIBLE_FIELDS: [usize; 25] = [
        0,
        1,
        2,
        13,
        14,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        Self::RUN_BUTTON_INDEX,
    ];

    pub(crate) fn from_config(config: &AppConfig) -> Self {
        Self {
            selected: 0,
            reference_manifest_path: config.reference_manifest_path.display().to_string(),
            configured_output_dir: config.output.display().to_string(),
            output_dir: String::new(),
            pdf_extract_workers: config.pdf_extract_workers.to_string(),
            embedding_provider: config.embedding_provider,
            embedding_model: config.embedding_model.clone(),
            embedding_base_url: config.embedding_base_url.clone().unwrap_or_default(),
            embedding_api_key_source: api_key_source_mode(config.embedding_api_key.as_ref()),
            embedding_api_key_value: api_key_value(config.embedding_api_key.as_ref()),
            genre_provider: config.llm_provider,
            genre_model: config.llm_model.clone(),
            genre_base_url: config.llm_base_url.clone().unwrap_or_default(),
            genre_api_key_source: api_key_source_mode(config.api_key.as_ref()),
            genre_api_key_value: api_key_value(config.api_key.as_ref()),
            umap_n_components: DEFAULT_FAST_UMAP_COMPONENTS.to_string(),
            umap_n_neighbors: DEFAULT_FAST_UMAP_NEIGHBORS.to_string(),
            cluster_count: DEFAULT_REFERENCE_CLUSTER_COUNT.to_string(),
            linkage: ClusterLinkage::Ward,
            merge_depth: String::new(),
            paper_keyword_batch_size: DEFAULT_REFERENCE_GENRE_KEYWORD_BATCH_SIZE.to_string(),
            max_keywords_per_paper: DEFAULT_REFERENCE_GENRE_MAX_KEYWORDS_PER_PAPER.to_string(),
            max_child_keywords_per_merge_node:
                DEFAULT_REFERENCE_GENRE_MAX_CHILD_KEYWORDS_PER_MERGE_NODE.to_string(),
            apply_moves: !config.dry_run,
            verbosity: if config.debug {
                UiVerbosity::Debug
            } else if config.verbose {
                UiVerbosity::Verbose
            } else {
                UiVerbosity::Normal
            },
            quiet: config.quiet,
        }
    }

    pub(crate) fn apply_prefs(&mut self, prefs: &EmbeddingGenreTreeFormPrefs) {
        if let Some(value) = &prefs.reference_manifest_path {
            self.reference_manifest_path = value.clone();
        }
        if let Some(value) = &prefs.output_dir {
            self.output_dir = value.clone();
        }
        if let Some(value) = &prefs.pdf_extract_workers {
            self.pdf_extract_workers = value.clone();
        }
        if let Some(value) = prefs.embedding_provider {
            self.embedding_provider = value;
        }
        if let Some(value) = &prefs.embedding_model {
            self.embedding_model = value.clone();
        }
        if let Some(value) = &prefs.embedding_base_url {
            self.embedding_base_url = value.clone();
        }
        if let Some(value) = prefs.embedding_api_key_source {
            self.embedding_api_key_source = value;
        }
        if let Some(value) = &prefs.embedding_api_key_value {
            self.embedding_api_key_value = value.clone();
        }
        if let Some(value) = prefs.genre_provider {
            self.genre_provider = value;
        }
        if let Some(value) = &prefs.genre_model {
            self.genre_model = value.clone();
        }
        if let Some(value) = &prefs.genre_base_url {
            self.genre_base_url = value.clone();
        }
        if let Some(value) = prefs.genre_api_key_source {
            self.genre_api_key_source = value;
        }
        if let Some(value) = &prefs.genre_api_key_value {
            self.genre_api_key_value = value.clone();
        }
        if let Some(value) = &prefs.umap_n_components {
            self.umap_n_components = value.clone();
        }
        if let Some(value) = &prefs.umap_n_neighbors {
            self.umap_n_neighbors = value.clone();
        }
        if let Some(value) = &prefs.cluster_count {
            self.cluster_count = value.clone();
        }
        if let Some(value) = prefs.linkage {
            self.linkage = value;
        }
        if let Some(value) = &prefs.merge_depth {
            self.merge_depth = value.clone();
        }
        if let Some(value) = &prefs.paper_keyword_batch_size {
            self.paper_keyword_batch_size = value.clone();
        }
        if let Some(value) = &prefs.max_keywords_per_paper {
            self.max_keywords_per_paper = value.clone();
        }
        if let Some(value) = &prefs.max_child_keywords_per_merge_node {
            self.max_child_keywords_per_merge_node = value.clone();
        }
        if let Some(value) = prefs.apply_moves {
            self.apply_moves = value;
        }
        if let Some(value) = prefs.verbosity {
            self.verbosity = value;
        }
        if let Some(value) = prefs.quiet {
            self.quiet = value;
        }
    }

    pub(crate) fn to_prefs(&self) -> EmbeddingGenreTreeFormPrefs {
        EmbeddingGenreTreeFormPrefs {
            reference_manifest_path: Some(self.reference_manifest_path.clone()),
            output_dir: Some(self.output_dir.clone()),
            pdf_extract_workers: Some(self.pdf_extract_workers.clone()),
            embedding_provider: Some(self.embedding_provider),
            embedding_model: Some(self.embedding_model.clone()),
            embedding_base_url: Some(self.embedding_base_url.clone()),
            embedding_api_key_source: Some(self.embedding_api_key_source),
            embedding_api_key_value: Some(self.embedding_api_key_value.clone()),
            genre_provider: Some(self.genre_provider),
            genre_model: Some(self.genre_model.clone()),
            genre_base_url: Some(self.genre_base_url.clone()),
            genre_api_key_source: Some(self.genre_api_key_source),
            genre_api_key_value: Some(self.genre_api_key_value.clone()),
            umap_n_components: Some(self.umap_n_components.clone()),
            umap_n_neighbors: Some(self.umap_n_neighbors.clone()),
            cluster_count: Some(self.cluster_count.clone()),
            linkage: Some(self.linkage),
            merge_depth: Some(self.merge_depth.clone()),
            paper_keyword_batch_size: Some(self.paper_keyword_batch_size.clone()),
            max_keywords_per_paper: Some(self.max_keywords_per_paper.clone()),
            max_child_keywords_per_merge_node: Some(self.max_child_keywords_per_merge_node.clone()),
            apply_moves: Some(self.apply_moves),
            verbosity: Some(self.verbosity),
            quiet: Some(self.quiet),
        }
    }

    pub(crate) fn panel_label(&self) -> &'static str {
        "Categorize (embedding assisted)"
    }

    pub(crate) fn editable(&self, index: usize) -> bool {
        !matches!(
            index,
            3 | 6 | 8 | 11 | 16 | 21 | 22 | 23 | Self::RUN_BUTTON_INDEX
        )
    }

    pub(crate) fn toggle_selected(&mut self) {
        match self.selected {
            3 => self.embedding_provider = cycle_provider(self.embedding_provider, 1),
            6 => {
                self.embedding_api_key_source = self.embedding_api_key_source.next();
            }
            8 => self.genre_provider = cycle_provider(self.genre_provider, 1),
            11 => {
                self.genre_api_key_source = self.genre_api_key_source.next();
            }
            16 => self.linkage = cycle_linkage(self.linkage, 1),
            21 => self.apply_moves = !self.apply_moves,
            22 => self.verbosity = self.verbosity.next(),
            23 => self.quiet = !self.quiet,
            _ => self.cycle_selected(1),
        }
    }

    pub(crate) fn cycle_selected(&mut self, direction: i8) {
        match self.selected {
            3 => self.embedding_provider = cycle_provider(self.embedding_provider, direction),
            6 => {
                self.embedding_api_key_source = if direction >= 0 {
                    self.embedding_api_key_source.next()
                } else {
                    self.embedding_api_key_source.previous()
                };
            }
            8 => self.genre_provider = cycle_provider(self.genre_provider, direction),
            11 => {
                self.genre_api_key_source = if direction >= 0 {
                    self.genre_api_key_source.next()
                } else {
                    self.genre_api_key_source.previous()
                };
            }
            16 => self.linkage = cycle_linkage(self.linkage, direction),
            22 => {
                self.verbosity = if direction >= 0 {
                    self.verbosity.next()
                } else {
                    self.verbosity.previous()
                };
            }
            _ => {}
        }
    }

    pub(crate) fn apply_edit(&mut self, value: String) -> Result<()> {
        match self.selected {
            0 => self.reference_manifest_path = value,
            1 => self.output_dir = value,
            2 => self.pdf_extract_workers = value,
            4 => self.embedding_model = value,
            5 => self.embedding_base_url = value,
            7 => self.embedding_api_key_value = value,
            9 => self.genre_model = value,
            10 => self.genre_base_url = value,
            12 => self.genre_api_key_value = value,
            13 => self.umap_n_components = value,
            14 => self.umap_n_neighbors = value,
            15 => self.cluster_count = value,
            17 => self.merge_depth = value,
            18 => self.paper_keyword_batch_size = value,
            19 => self.max_keywords_per_paper = value,
            20 => self.max_child_keywords_per_merge_node = value,
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn value(&self, index: usize) -> String {
        match index {
            0 => self.reference_manifest_path.clone(),
            1 => self.destination_display_value(),
            2 => self.pdf_extract_workers.clone(),
            3 => provider_label(self.embedding_provider).to_string(),
            4 => self.embedding_model.clone(),
            5 => self.embedding_base_url.clone(),
            6 => self.embedding_api_key_source.label().to_string(),
            7 => {
                api_key_value_display(self.embedding_api_key_source, &self.embedding_api_key_value)
            }
            8 => provider_label(self.genre_provider).to_string(),
            9 => self.genre_model.clone(),
            10 => self.genre_base_url.clone(),
            11 => self.genre_api_key_source.label().to_string(),
            12 => api_key_value_display(self.genre_api_key_source, &self.genre_api_key_value),
            13 => self.umap_n_components.clone(),
            14 => self.umap_n_neighbors.clone(),
            15 => self.cluster_count.clone(),
            16 => linkage_label(self.linkage).to_string(),
            17 => self.merge_depth.clone(),
            18 => self.paper_keyword_batch_size.clone(),
            19 => self.max_keywords_per_paper.clone(),
            20 => self.max_child_keywords_per_merge_node.clone(),
            21 => bool_label(self.apply_moves).to_string(),
            22 => self.verbosity.label().to_string(),
            23 => bool_label(self.quiet).to_string(),
            Self::RUN_BUTTON_INDEX => {
                "Press `Enter`, `Space`, or `r` to run categorization.".to_string()
            }
            _ => String::new(),
        }
    }

    pub(crate) fn run_button_selected(&self) -> bool {
        self.selected == Self::RUN_BUTTON_INDEX
    }

    pub(crate) fn destination_display_value(&self) -> String {
        let trimmed_override = self.output_dir.trim();
        if !trimmed_override.is_empty() {
            return trimmed_override.to_string();
        }

        let trimmed_configured = self.configured_output_dir.trim();
        if trimmed_configured.is_empty() {
            "<default>".to_string()
        } else {
            trimmed_configured.to_string()
        }
    }

    pub(crate) fn select_next(&mut self) {
        if let Some(index) = Self::VISIBLE_FIELDS
            .iter()
            .position(|field| *field == self.selected)
        {
            self.selected = Self::VISIBLE_FIELDS[(index + 1).min(Self::VISIBLE_FIELDS.len() - 1)];
        } else {
            self.selected = Self::VISIBLE_FIELDS[0];
        }
    }

    pub(crate) fn select_previous(&mut self) {
        if let Some(index) = Self::VISIBLE_FIELDS
            .iter()
            .position(|field| *field == self.selected)
        {
            self.selected = Self::VISIBLE_FIELDS[index.saturating_sub(1)];
        } else {
            self.selected = Self::VISIBLE_FIELDS[0];
        }
    }

    pub(crate) fn move_column_left(&mut self) {
        self.move_column(-1);
    }

    pub(crate) fn move_column_right(&mut self) {
        self.move_column(1);
    }

    fn move_column(&mut self, direction: i8) {
        let Some((column_index, row_index)) = Self::column_position(self.selected) else {
            self.selected = Self::VISIBLE_FIELDS[0];
            return;
        };
        let target_column = if direction < 0 {
            column_index.saturating_sub(1)
        } else {
            (column_index + 1).min(Self::COLUMN_FIELDS.len() - 1)
        };
        if target_column == column_index {
            return;
        }

        let target_fields = Self::COLUMN_FIELDS[target_column];
        self.selected = target_fields[row_index.min(target_fields.len() - 1)];
    }

    fn column_position(field: usize) -> Option<(usize, usize)> {
        Self::COLUMN_FIELDS
            .iter()
            .enumerate()
            .find_map(|(column_index, fields)| {
                fields
                    .iter()
                    .position(|candidate| *candidate == field)
                    .map(|row_index| (column_index, row_index))
            })
    }

    pub(crate) fn build_request(&self) -> Result<EmbeddingGenreTreeLaunch> {
        let mut cli = CliArgs::default();
        cli.reference_manifest_path = Some(PathBuf::from(self.reference_manifest_path.trim()));
        cli.pdf_extract_workers = Some(parse_required_usize(
            "pdf_extract_workers",
            &self.pdf_extract_workers,
        )?);
        cli.llm_provider = Some(self.genre_provider);
        cli.llm_model = Some(self.genre_model.trim().to_string());
        cli.llm_base_url = trimmed_option(&self.genre_base_url);
        apply_api_key_fields(
            &mut cli.api_key,
            &mut cli.api_key_command,
            &mut cli.api_key_env,
            self.genre_api_key_source,
            &self.genre_api_key_value,
        );
        cli.embedding_provider = Some(self.embedding_provider);
        cli.embedding_model = Some(self.embedding_model.trim().to_string());
        cli.embedding_base_url = trimmed_option(&self.embedding_base_url);
        apply_api_key_fields(
            &mut cli.embedding_api_key,
            &mut cli.embedding_api_key_command,
            &mut cli.embedding_api_key_env,
            self.embedding_api_key_source,
            &self.embedding_api_key_value,
        );
        cli.verbosity = self.verbosity.raw();
        cli.quiet = self.quiet;
        cli.apply = self.apply_moves;

        let mut config = config::resolve_config(cli)?;
        if let Some(destination_dir) = trimmed_option(&self.output_dir) {
            config.output = PathBuf::from(destination_dir);
        }
        Ok(EmbeddingGenreTreeLaunch {
            config,
            apply_moves: self.apply_moves,
            cluster_count: parse_required_usize("cluster_count", &self.cluster_count)?,
            linkage: self.linkage,
            paper_keyword_batch_size: parse_required_usize(
                "paper_keyword_batch_size",
                &self.paper_keyword_batch_size,
            )?,
            umap_n_components: parse_required_usize("umap_n_components", &self.umap_n_components)?,
            umap_n_neighbors: parse_required_usize("umap_n_neighbors", &self.umap_n_neighbors)?,
            merge_depth: parse_optional_usize("merge_depth", &self.merge_depth)?,
            max_keywords_per_paper: parse_required_usize(
                "max_keywords_per_paper",
                &self.max_keywords_per_paper,
            )?,
            max_child_keywords_per_merge_node: parse_required_usize(
                "max_child_keywords_per_merge_node",
                &self.max_child_keywords_per_merge_node,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::llm::LlmProvider;
    use crate::papers::{
        placement::{PlacementAssistance, PlacementMode},
        taxonomy::{TaxonomyAssistance, TaxonomyMode},
    };

    #[test]
    fn build_request_uses_destination_override_for_config_output() {
        let temp = tempdir().expect("tempdir");
        let manifest_path = temp.path().join("references.toml");
        std::fs::write(
            &manifest_path,
            "set_id = 'demo'\n[[papers]]\nfile_id = 'p1'\n",
        )
        .expect("write manifest");

        let mut form = EmbeddingGenreTreeForm::from_config(&AppConfig {
            input: temp.path().join("input"),
            output: temp.path().join("configured-output"),
            recursive: false,
            max_file_size_mb: 8,
            page_cutoff: 5,
            pdf_extract_workers: 2,
            category_depth: 2,
            taxonomy_mode: TaxonomyMode::BatchMerge,
            taxonomy_assistance: TaxonomyAssistance::LlmOnly,
            taxonomy_batch_size: 2,
            reference_manifest_path: manifest_path.clone(),
            reference_top_k: 5,
            use_current_folder_tree: false,
            placement_batch_size: 2,
            placement_assistance: PlacementAssistance::LlmOnly,
            placement_mode: PlacementMode::AllowNew,
            placement_reference_top_k: 5,
            placement_candidate_top_k: 3,
            placement_min_similarity: 0.2,
            placement_min_margin: 0.05,
            placement_min_reference_support: 2,
            rebuild: false,
            dry_run: true,
            llm_provider: LlmProvider::Openai,
            llm_model: "gpt-4.1-mini".to_string(),
            llm_base_url: None,
            api_key: None,
            embedding_provider: LlmProvider::Openai,
            embedding_model: "text-embedding-3-large".to_string(),
            embedding_base_url: None,
            embedding_api_key: None,
            keyword_batch_size: 20,
            batch_start_delay_ms: 0,
            subcategories_suggestion_number: 4,
            verbose: false,
            debug: false,
            quiet: false,
        });
        form.reference_manifest_path = manifest_path.display().to_string();
        form.output_dir = temp
            .path()
            .join("destination-override")
            .display()
            .to_string();

        let request = form.build_request().expect("build request");

        assert_eq!(
            request.config.output,
            temp.path().join("destination-override")
        );
    }

    #[test]
    fn value_shows_configured_output_when_destination_override_is_blank() {
        let temp = tempdir().expect("tempdir");
        let form = EmbeddingGenreTreeForm::from_config(&AppConfig {
            output: temp.path().join("configured-output"),
            ..AppConfig::default()
        });

        assert_eq!(form.output_dir, "");
        assert_eq!(
            form.value(1),
            temp.path().join("configured-output").display().to_string()
        );
    }
}

fn api_key_source_mode(value: Option<&ApiKeySource>) -> ApiKeySourceMode {
    match value {
        Some(ApiKeySource::Command(_)) => ApiKeySourceMode::Command,
        Some(ApiKeySource::Env(_)) => ApiKeySourceMode::Env,
        Some(ApiKeySource::Text(_)) | None => ApiKeySourceMode::Text,
    }
}

fn api_key_value(value: Option<&ApiKeySource>) -> String {
    match value {
        Some(ApiKeySource::Text(value))
        | Some(ApiKeySource::Command(value))
        | Some(ApiKeySource::Env(value)) => value.clone(),
        None => String::new(),
    }
}

fn api_key_value_display(source: ApiKeySourceMode, value: &str) -> String {
    match source {
        ApiKeySourceMode::Text => {
            if value.is_empty() {
                String::new()
            } else {
                "*".repeat(value.len().min(8))
            }
        }
        ApiKeySourceMode::Command | ApiKeySourceMode::Env => value.to_string(),
    }
}

fn trimmed_option(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn parse_required_usize(field: &str, raw: &str) -> Result<usize> {
    raw.trim().parse::<usize>().map_err(|err| {
        crate::error::AppError::Validation(format!("{field} must be a whole number: {err}"))
    })
}

fn parse_optional_usize(field: &str, raw: &str) -> Result<Option<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    trimmed.parse::<usize>().map(Some).map_err(|err| {
        crate::error::AppError::Validation(format!("{field} must be a whole number: {err}"))
    })
}

fn apply_api_key_fields(
    text: &mut Option<String>,
    command: &mut Option<String>,
    env: &mut Option<String>,
    source: ApiKeySourceMode,
    value: &str,
) {
    *text = None;
    *command = None;
    *env = None;
    match source {
        ApiKeySourceMode::Text => *text = trimmed_option(value),
        ApiKeySourceMode::Command => *command = trimmed_option(value),
        ApiKeySourceMode::Env => *env = trimmed_option(value),
    }
}
