use std::{
    env,
    path::{Path, PathBuf},
};

use clap::{ArgAction, Args, Parser, Subcommand};
use syp_core::{
    config,
    defaults::{DEFAULT_PAGE_CUTOFF, DEFAULT_PDF_EXTRACT_WORKERS},
    error::{AppError, Result},
    inputs::{ExtractTextRequest, RunOverrides},
    llm::LlmProvider,
    papers::cluster::{
        ClusterLinkage, DEFAULT_FAST_UMAP_COMPONENTS, DEFAULT_FAST_UMAP_NEIGHBORS,
        DEFAULT_REFERENCE_CLUSTER_COUNT,
    },
    papers::extract::ExtractorMode,
    papers::placement::{PlacementAssistance, PlacementMode},
    papers::reference_taxonomy::{
        DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE,
        DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE,
        DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER,
    },
    papers::taxonomy::{TaxonomyAssistance, TaxonomyMode},
    session::RunStage,
    testsets,
};

const DEBUG_VERBOSITY: u8 = 2;
const MATERIALIZED_TESTSET_FILES_DIR: &str = "files";

#[derive(Debug, Parser)]
#[command(name = "syp", version, about = "Sort PDFs with LLMs")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[command(flatten)]
    pub run: CliArgs,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    Init(InitArgs),
    ExtractText(ExtractTextArgs),
    Reference(ReferenceArgs),
    Session(SessionArgs),
}

#[derive(Debug, Args)]
pub struct InitArgs {
    #[arg(short = 'f', long, action = ArgAction::SetTrue)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct ExtractTextArgs {
    #[arg(value_name = "PDF", required = true)]
    pub files: Vec<PathBuf>,

    #[arg(short = 'p', long, default_value_t = DEFAULT_PAGE_CUTOFF)]
    pub page_cutoff: u8,

    #[arg(short = 'e', long, value_enum, default_value_t = ExtractorMode::Auto)]
    pub extractor: ExtractorMode,

    #[arg(long, default_value_t = DEFAULT_PDF_EXTRACT_WORKERS)]
    pub pdf_extract_workers: usize,

    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    pub verbosity: u8,
}

#[derive(Debug, Args)]
pub struct SessionArgs {
    #[command(subcommand)]
    pub command: SessionCommands,
}

#[derive(Debug, Args)]
pub struct ReferenceArgs {
    #[command(subcommand)]
    pub command: ReferenceCommands,
}

#[derive(Debug, Subcommand)]
pub enum ReferenceCommands {
    Index(ReferenceIndexArgs),
    Cluster(ReferenceClusterArgs),
    Taxonomy(ReferenceTaxonomyArgs),
}

#[derive(Debug, Args)]
pub struct ReferenceIndexArgs {
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    #[arg(long, action = ArgAction::SetTrue)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct ReferenceClusterArgs {
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    #[arg(long, default_value_t = DEFAULT_REFERENCE_CLUSTER_COUNT)]
    pub cluster_count: usize,

    #[arg(long, value_enum, default_value_t = ClusterLinkage::Average)]
    pub linkage: ClusterLinkage,

    #[arg(long)]
    pub output_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct ReferenceTaxonomyArgs {
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    #[arg(long, default_value_t = DEFAULT_REFERENCE_CLUSTER_COUNT)]
    pub cluster_count: usize,

    #[arg(long, value_enum, default_value_t = ClusterLinkage::Ward)]
    pub linkage: ClusterLinkage,

    #[arg(long)]
    pub output_dir: Option<PathBuf>,

    #[arg(long, default_value_t = DEFAULT_REFERENCE_TAXONOMY_KEYWORD_BATCH_SIZE)]
    pub paper_keyword_batch_size: usize,

    #[arg(long, default_value_t = DEFAULT_FAST_UMAP_COMPONENTS)]
    pub umap_n_components: usize,

    #[arg(long, default_value_t = DEFAULT_FAST_UMAP_NEIGHBORS)]
    pub umap_n_neighbors: usize,

    #[arg(long)]
    pub merge_depth: Option<usize>,

    #[arg(long, default_value_t = DEFAULT_REFERENCE_TAXONOMY_MAX_KEYWORDS_PER_PAPER)]
    pub max_keywords_per_paper: usize,

    #[arg(long, default_value_t = DEFAULT_REFERENCE_TAXONOMY_MAX_CHILD_KEYWORDS_PER_MERGE_NODE)]
    pub max_child_keywords_per_merge_node: usize,
}

#[derive(Debug, Subcommand)]
pub enum SessionCommands {
    Resume(ResumeArgs),
    Rerun(RerunArgs),
    Review(SessionReviewArgs),
    List,
    Remove(SessionRemoveArgs),
    Clear,
}

#[derive(Debug, Args)]
pub struct ResumeArgs {
    #[arg(value_name = "RUN_ID")]
    pub run_id: Option<String>,

    #[arg(short = 'a', long, action = ArgAction::SetTrue)]
    pub apply: bool,

    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    pub verbosity: u8,

    #[arg(short = 'q', long, action = ArgAction::SetTrue)]
    pub quiet: bool,
}

#[derive(Debug, Args)]
pub struct RerunArgs {
    #[arg(value_name = "RUN_ID")]
    pub run_id: Option<String>,

    #[arg(short = 's', long, value_enum)]
    pub stage: Option<RunStage>,

    #[arg(short = 'a', long, action = ArgAction::SetTrue)]
    pub apply: bool,

    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    pub verbosity: u8,

    #[arg(short = 'q', long, action = ArgAction::SetTrue)]
    pub quiet: bool,
}

#[derive(Debug, Args)]
pub struct SessionReviewArgs {
    #[arg(value_name = "RUN_ID")]
    pub run_id: Option<String>,
}

#[derive(Debug, Args)]
pub struct SessionRemoveArgs {
    #[arg(value_name = "RUN_ID")]
    pub run_ids: Vec<String>,
}

#[derive(Debug, Parser, Clone)]
pub struct CliArgs {
    #[arg(short = 'i', long)]
    pub input: Option<PathBuf>,

    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    #[arg(short = 'r', long, num_args = 0..=1, default_missing_value = "true")]
    pub recursive: Option<bool>,

    #[arg(short = 's', long)]
    pub max_file_size_mb: Option<u64>,

    #[arg(short = 'p', long)]
    pub page_cutoff: Option<u8>,

    #[arg(long)]
    pub pdf_extract_workers: Option<usize>,

    #[arg(short = 'd', long)]
    pub category_depth: Option<u8>,

    #[arg(long)]
    pub taxonomy_mode: Option<TaxonomyMode>,

    #[arg(long)]
    pub taxonomy_assistance: Option<TaxonomyAssistance>,

    #[arg(long)]
    pub taxonomy_batch_size: Option<usize>,

    #[arg(long)]
    pub reference_manifest_path: Option<PathBuf>,

    #[arg(long)]
    pub reference_top_k: Option<usize>,

    #[arg(
        long = "use-output-folders-as-hints",
        alias = "use-current-folder-tree",
        num_args = 0..=1,
        default_missing_value = "true",
        help = "Feed existing output folder names into taxonomy merge as optional naming hints"
    )]
    pub use_current_folder_tree: Option<bool>,

    #[arg(long)]
    pub placement_batch_size: Option<usize>,

    #[arg(long)]
    pub placement_assistance: Option<PlacementAssistance>,

    #[arg(
        short = 'M',
        long,
        help = "Hard rule for final placement targets: existing-only restricts placements to folders already present in the output snapshot; allow-new lets placement introduce new destinations"
    )]
    pub placement_mode: Option<PlacementMode>,

    #[arg(long)]
    pub placement_reference_top_k: Option<usize>,

    #[arg(long)]
    pub placement_candidate_top_k: Option<usize>,

    #[arg(long)]
    pub placement_min_similarity: Option<f32>,

    #[arg(long)]
    pub placement_min_margin: Option<f32>,

    #[arg(long)]
    pub placement_min_reference_support: Option<usize>,

    #[arg(
        short = 'R',
        long = "overwrite-output-folder",
        alias = "rebuild",
        num_args = 0..=1,
        default_missing_value = "true",
        help = "Scan PDFs already in the output folder, ignore the current tree shape, and rebuild taxonomy before classifying"
    )]
    pub rebuild: Option<bool>,

    #[arg(short = 'a', long, action = ArgAction::SetTrue)]
    pub apply: bool,

    #[arg(short = 'P', long)]
    pub llm_provider: Option<LlmProvider>,

    #[arg(short = 'm', long)]
    pub llm_model: Option<String>,

    #[arg(short = 'u', long)]
    pub llm_base_url: Option<String>,

    #[arg(short = 'k', long, conflicts_with_all = ["api_key_command", "api_key_env"])]
    pub api_key: Option<String>,

    #[arg(long, conflicts_with_all = ["api_key", "api_key_env"])]
    pub api_key_command: Option<String>,

    #[arg(long, conflicts_with_all = ["api_key", "api_key_command"])]
    pub api_key_env: Option<String>,

    #[arg(long)]
    pub embedding_provider: Option<LlmProvider>,

    #[arg(long)]
    pub embedding_model: Option<String>,

    #[arg(long)]
    pub embedding_base_url: Option<String>,

    #[arg(long, conflicts_with_all = ["embedding_api_key_command", "embedding_api_key_env"])]
    pub embedding_api_key: Option<String>,

    #[arg(long, conflicts_with_all = ["embedding_api_key", "embedding_api_key_env"])]
    pub embedding_api_key_command: Option<String>,

    #[arg(long, conflicts_with_all = ["embedding_api_key", "embedding_api_key_command"])]
    pub embedding_api_key_env: Option<String>,

    #[arg(long)]
    pub keyword_batch_size: Option<usize>,

    #[arg(long)]
    pub subcategories_suggestion_number: Option<usize>,

    #[arg(
        long,
        action = ArgAction::SetTrue,
        help = "Enable debug verbosity and default the input path to the materialized test-set PDF cache from dev.toml when --input is omitted"
    )]
    pub debug: bool,

    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    pub verbosity: u8,

    #[arg(short = 'q', long, action = ArgAction::SetTrue)]
    pub quiet: bool,
}

impl CliArgs {
    /// Converts parsed CLI arguments into workflow overrides.
    ///
    /// # Errors
    /// Returns an error when debug mode cannot resolve the shared cached PDF
    /// input directory for the selected reference manifest.
    pub fn into_run_overrides(self) -> Result<RunOverrides> {
        let Self {
            input,
            output,
            recursive,
            max_file_size_mb,
            page_cutoff,
            pdf_extract_workers,
            category_depth,
            taxonomy_mode,
            taxonomy_assistance,
            taxonomy_batch_size,
            reference_manifest_path,
            reference_top_k,
            use_current_folder_tree,
            placement_batch_size,
            placement_assistance,
            placement_mode,
            placement_reference_top_k,
            placement_candidate_top_k,
            placement_min_similarity,
            placement_min_margin,
            placement_min_reference_support,
            rebuild,
            apply,
            llm_provider,
            llm_model,
            llm_base_url,
            api_key,
            api_key_command,
            api_key_env,
            embedding_provider,
            embedding_model,
            embedding_base_url,
            embedding_api_key,
            embedding_api_key_command,
            embedding_api_key_env,
            keyword_batch_size,
            subcategories_suggestion_number,
            debug,
            verbosity,
            quiet,
        } = self;

        let cache_root = if debug && input.is_none() {
            Some(config::shared_testset_cache_dir()?)
        } else {
            None
        };
        let input = resolve_debug_input(
            input,
            debug,
            reference_manifest_path.as_deref(),
            cache_root.as_deref(),
        )?;

        Ok(RunOverrides {
            input,
            output,
            recursive,
            max_file_size_mb,
            page_cutoff,
            pdf_extract_workers,
            category_depth,
            taxonomy_mode,
            taxonomy_assistance,
            taxonomy_batch_size,
            reference_manifest_path,
            reference_top_k,
            use_current_folder_tree,
            placement_batch_size,
            placement_assistance,
            placement_mode,
            placement_reference_top_k,
            placement_candidate_top_k,
            placement_min_similarity,
            placement_min_margin,
            placement_min_reference_support,
            rebuild,
            apply,
            llm_provider,
            llm_model,
            llm_base_url,
            api_key,
            api_key_command,
            api_key_env,
            embedding_provider,
            embedding_model,
            embedding_base_url,
            embedding_api_key,
            embedding_api_key_command,
            embedding_api_key_env,
            keyword_batch_size,
            subcategories_suggestion_number,
            verbosity: resolve_debug_verbosity(debug, verbosity),
            quiet,
        })
    }
}

impl ExtractTextArgs {
    pub fn into_request(self) -> ExtractTextRequest {
        ExtractTextRequest {
            files: self.files,
            page_cutoff: self.page_cutoff,
            extractor: self.extractor,
            pdf_extract_workers: self.pdf_extract_workers,
            verbosity: self.verbosity,
        }
    }
}

fn resolve_debug_verbosity(debug: bool, verbosity: u8) -> u8 {
    if debug {
        verbosity.max(DEBUG_VERBOSITY)
    } else {
        verbosity
    }
}

fn resolve_debug_input(
    input: Option<PathBuf>,
    debug: bool,
    reference_manifest_path: Option<&Path>,
    cache_root: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if input.is_some() || !debug {
        return Ok(input);
    }

    let manifest_path = resolve_reference_manifest_path(reference_manifest_path)?;
    let cache_root = cache_root.ok_or_else(|| {
        AppError::Config("could not resolve the shared test-set cache root".to_string())
    })?;
    let manifest = testsets::load_manifest_from_path(&manifest_path)?;
    let input = cache_root
        .join(&manifest.set_id)
        .join(MATERIALIZED_TESTSET_FILES_DIR);

    if !input.is_dir() {
        return Err(AppError::Config(format!(
            "debug mode expected materialized PDFs at {} (run `uv run --project python paperfetch materialize {}` first)",
            input.display(),
            manifest_path.display()
        )));
    }

    Ok(Some(input))
}

fn resolve_reference_manifest_path(reference_manifest_path: Option<&Path>) -> Result<PathBuf> {
    let cwd = env::current_dir()?;
    resolve_reference_manifest_path_from(reference_manifest_path, &cwd)
}

fn resolve_reference_manifest_path_from(
    reference_manifest_path: Option<&Path>,
    cwd: &Path,
) -> Result<PathBuf> {
    let Some(path) = reference_manifest_path else {
        let default = Path::new(testsets::DEFAULT_MANIFEST_PATH);
        if default.is_absolute() || default.is_file() {
            return Ok(default.to_path_buf());
        }

        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join(default);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }

        return Ok(default.to_path_buf());
    };

    Ok(path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use clap::Parser;
    use tempfile::tempdir;

    use super::{Cli, Commands, ReferenceCommands, SessionCommands};
    use syp_core::{
        papers::cluster::ClusterLinkage, papers::extract::ExtractorMode, session::RunStage,
    };

    #[test]
    fn parses_extract_text_subcommand() {
        let cli = Cli::parse_from([
            "syp",
            "extract-text",
            "--page-cutoff",
            "2",
            "--extractor",
            "pdf-oxide",
            "-vv",
            "/tmp/a.pdf",
            "/tmp/b.pdf",
        ]);

        match cli.command {
            Some(Commands::ExtractText(args)) => {
                assert_eq!(args.page_cutoff, 2);
                assert_eq!(args.extractor, ExtractorMode::PdfOxide);
                assert_eq!(args.pdf_extract_workers, 8);
                assert_eq!(args.verbosity, 2);
                assert_eq!(args.files.len(), 2);
            }
            _ => panic!("expected extract-text command"),
        }
    }

    #[test]
    fn parses_reference_index_subcommand() {
        let cli = Cli::parse_from([
            "syp",
            "reference",
            "index",
            "--manifest",
            "assets/testsets/scijudgebench-diverse.toml",
            "--force",
        ]);

        match cli.command {
            Some(Commands::Reference(args)) => match args.command {
                ReferenceCommands::Index(index) => {
                    assert_eq!(
                        index.manifest,
                        Some("assets/testsets/scijudgebench-diverse.toml".into())
                    );
                    assert!(index.force);
                }
                ReferenceCommands::Cluster(_) => panic!("expected reference index command"),
                ReferenceCommands::Taxonomy(_) => panic!("expected reference index command"),
            },
            other => panic!("expected reference index command, got {other:?}"),
        }
    }

    #[test]
    fn parses_reference_cluster_subcommand() {
        let cli = Cli::parse_from([
            "syp",
            "reference",
            "cluster",
            "--manifest",
            "assets/testsets/scijudgebench-diverse.toml",
            "--cluster-count",
            "12",
            "--linkage",
            "ward",
            "--output-dir",
            "tmp/rust-cluster",
        ]);

        match cli.command {
            Some(Commands::Reference(args)) => match args.command {
                ReferenceCommands::Cluster(cluster) => {
                    assert_eq!(
                        cluster.manifest,
                        Some("assets/testsets/scijudgebench-diverse.toml".into())
                    );
                    assert_eq!(cluster.cluster_count, 12);
                    assert_eq!(cluster.linkage, ClusterLinkage::Ward);
                    assert_eq!(cluster.output_dir, Some("tmp/rust-cluster".into()));
                }
                other => panic!("expected reference cluster command, got {other:?}"),
            },
            other => panic!("expected reference command, got {other:?}"),
        }
    }

    #[test]
    fn parses_reference_taxonomy_subcommand() {
        let cli = Cli::parse_from([
            "syp",
            "reference",
            "taxonomy",
            "--manifest",
            "assets/testsets/scijudgebench-diverse.toml",
            "--cluster-count",
            "16",
            "--linkage",
            "ward",
            "--output-dir",
            "tmp/rust-taxonomy",
            "--paper-keyword-batch-size",
            "12",
            "--umap-n-components",
            "8",
            "--umap-n-neighbors",
            "15",
            "--merge-depth",
            "4",
            "--max-keywords-per-paper",
            "9",
            "--max-child-keywords-per-merge-node",
            "22",
        ]);

        match cli.command {
            Some(Commands::Reference(args)) => match args.command {
                ReferenceCommands::Taxonomy(reference_taxonomy) => {
                    assert_eq!(
                        reference_taxonomy.manifest,
                        Some("assets/testsets/scijudgebench-diverse.toml".into())
                    );
                    assert_eq!(reference_taxonomy.cluster_count, 16);
                    assert_eq!(reference_taxonomy.linkage, ClusterLinkage::Ward);
                    assert_eq!(
                        reference_taxonomy.output_dir,
                        Some("tmp/rust-taxonomy".into())
                    );
                    assert_eq!(reference_taxonomy.paper_keyword_batch_size, 12);
                    assert_eq!(reference_taxonomy.umap_n_components, 8);
                    assert_eq!(reference_taxonomy.umap_n_neighbors, 15);
                    assert_eq!(reference_taxonomy.merge_depth, Some(4));
                    assert_eq!(reference_taxonomy.max_keywords_per_paper, 9);
                    assert_eq!(reference_taxonomy.max_child_keywords_per_merge_node, 22);
                }
                other => panic!("expected reference taxonomy command, got {other:?}"),
            },
            other => panic!("expected reference command, got {other:?}"),
        }
    }

    #[test]
    fn parses_session_rerun_subcommand_with_stage() {
        let cli = Cli::parse_from([
            "syp",
            "session",
            "rerun",
            "--stage",
            "extract-keywords",
            "--apply",
            "-v",
            "run-123",
        ]);

        match cli.command {
            Some(Commands::Session(args)) => match args.command {
                SessionCommands::Rerun(args) => {
                    assert_eq!(args.run_id.as_deref(), Some("run-123"));
                    assert_eq!(args.stage, Some(RunStage::ExtractKeywords));
                    assert!(args.apply);
                    assert_eq!(args.verbosity, 1);
                    assert!(!args.quiet);
                }
                _ => panic!("expected session rerun command"),
            },
            _ => panic!("expected session command"),
        }
    }

    #[test]
    fn rejects_bare_session_command() {
        let err = Cli::try_parse_from(["syp", "session"])
            .expect_err("session should require a subcommand");

        assert!(err.to_string().contains("subcommand"));
    }

    #[test]
    fn parses_debug_flag_on_root_run_args() {
        let cli = Cli::parse_from(["syp", "--debug"]);

        assert!(cli.run.debug);
    }

    #[test]
    fn parses_renamed_output_flags_on_root_run_args() {
        let cli = Cli::parse_from([
            "syp",
            "--use-output-folders-as-hints",
            "--overwrite-output-folder",
        ]);

        assert_eq!(cli.run.use_current_folder_tree, Some(true));
        assert_eq!(cli.run.rebuild, Some(true));
    }

    #[test]
    fn debug_mode_promotes_verbosity_to_debug_level() {
        assert_eq!(super::resolve_debug_verbosity(true, 0), 2);
        assert_eq!(super::resolve_debug_verbosity(true, 3), 3);
        assert_eq!(super::resolve_debug_verbosity(false, 1), 1);
    }

    #[test]
    fn debug_mode_resolves_materialized_testset_files_dir() {
        let dir = tempdir().expect("tempdir");
        let manifest_path = dir.path().join("demo.json");
        fs::write(
            &manifest_path,
            r#"{
  "id": "demo",
  "description": "Demo set",
  "source_dataset": "demo",
  "selection_policy": {
    "top_n_per_category": 1,
    "bottom_n_per_category": 1,
    "random_n_per_category": 1,
    "random_seed": 1,
    "per_subcategory_cap": 1
  },
  "generated_at_ms": 1,
  "papers": []
}"#,
        )
        .expect("write manifest");
        let cache_root = dir
            .path()
            .join(".cache")
            .join("sortyourpapers")
            .join("testsets");
        let files_dir = cache_root.join("demo").join("files");
        fs::create_dir_all(&files_dir).expect("mkdir files dir");

        let resolved = super::resolve_debug_input(
            None,
            true,
            Some(&manifest_path),
            Some(cache_root.as_path()),
        )
        .expect("resolve debug input");

        assert_eq!(resolved, Some(files_dir));
    }

    #[test]
    fn default_manifest_lookup_searches_repo_ancestors() {
        let dir = tempdir().expect("tempdir");
        let nested = dir.path().join("crates").join("syp");
        fs::create_dir_all(&nested).expect("mkdir nested");

        let manifest_path = dir
            .path()
            .join("assets")
            .join("testsets")
            .join("scijudgebench-diverse.toml");
        fs::create_dir_all(manifest_path.parent().expect("manifest parent"))
            .expect("mkdir manifest parent");
        fs::write(&manifest_path, "placeholder").expect("write manifest");

        let resolved =
            super::resolve_reference_manifest_path_from(None, &nested).expect("resolve manifest");

        assert_eq!(resolved, manifest_path);
    }

    #[test]
    fn debug_mode_preserves_explicit_input_and_upgrades_verbosity() {
        let overrides = Cli {
            command: None,
            run: super::CliArgs {
                input: Some(PathBuf::from("/tmp/custom-input")),
                output: None,
                recursive: None,
                max_file_size_mb: None,
                page_cutoff: None,
                pdf_extract_workers: None,
                category_depth: None,
                taxonomy_mode: None,
                taxonomy_assistance: None,
                taxonomy_batch_size: None,
                reference_manifest_path: None,
                reference_top_k: None,
                use_current_folder_tree: None,
                placement_batch_size: None,
                placement_assistance: None,
                placement_mode: None,
                placement_reference_top_k: None,
                placement_candidate_top_k: None,
                placement_min_similarity: None,
                placement_min_margin: None,
                placement_min_reference_support: None,
                rebuild: None,
                apply: false,
                llm_provider: None,
                llm_model: None,
                llm_base_url: None,
                api_key: None,
                api_key_command: None,
                api_key_env: None,
                embedding_provider: None,
                embedding_model: None,
                embedding_base_url: None,
                embedding_api_key: None,
                embedding_api_key_command: None,
                embedding_api_key_env: None,
                keyword_batch_size: None,
                subcategories_suggestion_number: None,
                debug: true,
                verbosity: 0,
                quiet: false,
            },
        }
        .run
        .into_run_overrides()
        .expect("build overrides");

        assert_eq!(overrides.input, Some(PathBuf::from("/tmp/custom-input")));
        assert_eq!(overrides.verbosity, 2);
    }
}
