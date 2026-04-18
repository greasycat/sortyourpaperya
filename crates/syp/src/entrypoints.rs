use syp_core::{
    app, config,
    error::{AppError, Result},
    session,
};

use crate::{Cli, Commands, ReferenceCommands, SessionCommands};

/// Dispatches the existing clap-based CLI surface.
///
/// # Errors
/// Returns an error when any selected command fails.
pub async fn run_cli(cli: Cli) -> Result<()> {
    if let Some(command) = cli.command {
        match command {
            Commands::Init(args) => {
                let path = config::init_xdg_config(args.force)?;
                println!("Wrote default config to {}", path.display());
            }
            Commands::ExtractText(args) => app::run_extract_text(args.into_request()).await?,
            Commands::Reference(args) => match args.command {
                ReferenceCommands::Index(args) => {
                    let config = config::resolve_config(Default::default())?;
                    app::index_reference_manifest(config, args.manifest, args.force).await?;
                }
                ReferenceCommands::Cluster(args) => {
                    let config = config::resolve_config(Default::default())?;
                    app::cluster_reference_manifest_report(
                        config,
                        args.manifest,
                        args.output_dir,
                        args.cluster_count,
                        args.linkage,
                    )
                    .await?;
                }
                ReferenceCommands::GenreTree(args) => {
                    let config = config::resolve_config(Default::default())?;
                    app::build_reference_genre_tree_report(
                        config,
                        args.manifest,
                        args.output_dir,
                        args.cluster_count,
                        args.linkage,
                        Some(args.paper_keyword_batch_size),
                        Some(args.umap_n_components),
                        Some(args.umap_n_neighbors),
                        args.merge_depth,
                        Some(args.max_keywords_per_paper),
                        Some(args.max_child_keywords_per_merge_node),
                    )
                    .await?;
                }
            },
            Commands::Session(args) => match args.command {
                SessionCommands::Resume(args) => {
                    session::resume_run(args.run_id, args.apply, args.verbosity, args.quiet)
                        .await
                        .map(|_| ())?;
                }
                SessionCommands::Rerun(args) => {
                    session::rerun_run(
                        args.run_id,
                        args.stage,
                        args.apply,
                        args.verbosity,
                        args.quiet,
                    )
                    .await
                    .map(|_| ())?;
                }
                SessionCommands::Review(args) => session::review_session(args.run_id)?,
                SessionCommands::List => session::list_sessions()?,
                SessionCommands::Remove(args) => session::remove_sessions(args.run_ids)?,
                SessionCommands::Clear => session::clear_sessions()?,
            },
        }
        return Ok(());
    }

    app::run_with_args(cli.run.into_run_overrides()?)
        .await
        .map(|_| ())
}

pub fn print_error_with_hints(err: &AppError) {
    eprintln!("error: {err}");

    if let AppError::MissingConfig(missing_key) = err
        && !missing_key.to_ascii_lowercase().contains("api_key")
    {
        if let Some(path) = config::xdg_config_path() {
            eprintln!(
                "hint: run `syp init` to create a default config at {}",
                path.display()
            );
        } else {
            eprintln!("hint: run `syp init` to create a default XDG config");
        }
    }
}
