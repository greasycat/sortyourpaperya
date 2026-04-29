mod debug_seed;
mod extract_text;
mod path_resolution;
mod reference_cluster;
mod reference_index;
mod reference_taxonomy;
mod run;

pub use debug_seed::run_debug_tui;
#[cfg(test)]
pub(crate) use debug_seed::{
    apply_debug_taxonomy_suggestion, seed_debug_stages, simulate_debug_taxonomy_review,
};
pub use extract_text::run_extract_text;
pub use reference_cluster::cluster_reference_manifest_report;
pub use reference_index::index_reference_manifest;
pub use reference_taxonomy::{
    build_reference_taxonomy_categorization, build_reference_taxonomy_report,
};
pub use run::{run, run_with_args};

#[cfg(test)]
mod tests;
