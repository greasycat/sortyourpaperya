mod draw;
mod state;
mod validation;

pub(crate) use self::state::{EmbeddingTaxonomyForm, EmbeddingTaxonomyFormPrefs};

struct EmbeddingFieldDescriptor {
    label: &'static str,
    help: &'static str,
}

const EMBEDDING_FIELDS: [EmbeddingFieldDescriptor; 25] = [
    EmbeddingFieldDescriptor {
        label: "Reference Manifest",
        help: "Curated test-set manifest used as the source corpus for the embedding-assisted taxonomy experiment.",
    },
    EmbeddingFieldDescriptor {
        label: "Destination Directory",
        help: "Optional move destination override. Leave blank to use the configured output directory. Artifacts are always saved into the session workspace.",
    },
    EmbeddingFieldDescriptor {
        label: "Extract Workers",
        help: "Parallel PDF extraction workers used before embedding and keyword generation.",
    },
    EmbeddingFieldDescriptor {
        label: "Embedding Provider",
        help: "Provider used to embed the materialized reference papers before UMAP and agglomerative clustering.",
    },
    EmbeddingFieldDescriptor {
        label: "Embedding Model",
        help: "Embedding model sent to the selected embedding provider.",
    },
    EmbeddingFieldDescriptor {
        label: "Embedding Base URL",
        help: "Optional custom endpoint for the embedding provider.",
    },
    EmbeddingFieldDescriptor {
        label: "Embedding API Key Source",
        help: "How the embedding API key is loaded: literal text, shell command output, or an environment variable name.",
    },
    EmbeddingFieldDescriptor {
        label: "Embedding API Key Value",
        help: "Literal key, shell command, or environment variable name for embedding authentication, depending on the selected source.",
    },
    EmbeddingFieldDescriptor {
        label: "Taxonomy Provider",
        help: "Provider used for paper-keyword extraction and bottom-up merge keyword generalization.",
    },
    EmbeddingFieldDescriptor {
        label: "Taxonomy Model",
        help: "Model used for the keyword-based taxonomy labeling passes.",
    },
    EmbeddingFieldDescriptor {
        label: "Taxonomy Base URL",
        help: "Optional custom endpoint for the taxonomy-model provider.",
    },
    EmbeddingFieldDescriptor {
        label: "Taxonomy API Key Source",
        help: "How the taxonomy-model API key is loaded: literal text, shell command output, or an environment variable name.",
    },
    EmbeddingFieldDescriptor {
        label: "Taxonomy API Key Value",
        help: "Literal key, shell command, or environment variable name for taxonomy-model authentication, depending on the selected source.",
    },
    EmbeddingFieldDescriptor {
        label: "UMAP Components",
        help: "Target dimension for the fast-UMAP reduction that feeds agglomerative clustering.",
    },
    EmbeddingFieldDescriptor {
        label: "UMAP Neighbors",
        help: "Nearest-neighbor count used by fast-UMAP when building the low-dimensional manifold.",
    },
    EmbeddingFieldDescriptor {
        label: "Cluster Count",
        help: "Target number of flat agglomerative clusters cut from the Ward dendrogram before keyword summarization starts.",
    },
    EmbeddingFieldDescriptor {
        label: "Agglomerative Linkage",
        help: "Hierarchical clustering linkage rule applied after the fast-UMAP reduction.",
    },
    EmbeddingFieldDescriptor {
        label: "Merge Depth",
        help: "Optional output-depth limit for the exported taxonomy. Leave blank to render the full hierarchy.",
    },
    EmbeddingFieldDescriptor {
        label: "Paper Keyword Batch Size",
        help: "Papers grouped into each paper-keyword extraction request.",
    },
    EmbeddingFieldDescriptor {
        label: "Max Keywords Per Paper",
        help: "Upper bound on normalized keywords kept for each paper before cluster summarization.",
    },
    EmbeddingFieldDescriptor {
        label: "Max Child Keywords Per Merge",
        help: "Maximum ranked child keywords passed into each merge-node keyword summarization request.",
    },
    EmbeddingFieldDescriptor {
        label: "Apply Moves",
        help: "Execute the generated file moves. Leave this off to preview the embedding-assisted categorization without moving anything.",
    },
    EmbeddingFieldDescriptor {
        label: "Verbosity",
        help: "Backend log detail level for the embedding-assisted experiment.",
    },
    EmbeddingFieldDescriptor {
        label: "Quiet Mode",
        help: "Reduce runtime output to warnings, errors, and essential summaries.",
    },
    EmbeddingFieldDescriptor {
        label: "Run Categorization",
        help: "Build the embedding-assisted Rust reference taxonomy, generate move actions, and then preview or apply them.",
    },
];

pub(crate) fn embedding_field_label(index: usize) -> &'static str {
    EMBEDDING_FIELDS[index].label
}

pub(crate) fn embedding_field_help(index: usize) -> &'static str {
    EMBEDDING_FIELDS[index].help
}
