use std::{
    collections::{BTreeMap, HashSet, hash_map::DefaultHasher},
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use directories::BaseDirs;
use duckdb::{Connection, params};
use thiserror::Error;

pub type Result<T> = std::result::Result<T, PaperDbError>;

const DEFAULT_DB_FILE: &str = "paper-db.duckdb";

#[derive(Debug, Error)]
pub enum PaperDbError {
    #[error("paper-db configuration error: {0}")]
    Config(String),

    #[error("paper-db validation error: {0}")]
    Validation(String),

    #[error("paper-db storage error: {0}")]
    Storage(#[from] duckdb::Error),

    #[error("paper-db io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("paper-db json error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingModelId {
    pub provider: String,
    pub model: String,
    storage_model: String,
}

impl EmbeddingModelId {
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            provider: provider.into(),
            storage_model: model.clone(),
            model,
        }
    }

    #[must_use]
    pub fn with_storage_model(
        provider: impl Into<String>,
        model: impl Into<String>,
        storage_model: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            storage_model: storage_model.into(),
        }
    }

    #[must_use]
    pub fn storage_model(&self) -> &str {
        &self.storage_model
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EmbeddingCallMetrics {
    pub provider: String,
    pub model: String,
    pub endpoint_kind: String,
    pub call_count: u64,
    pub request_chars: u64,
    pub response_chars: u64,
    pub http_attempt_count: u64,
    pub json_retry_count: u64,
    pub semantic_retry_count: u64,
    pub calls_with_observed_tokens: u64,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingVector {
    pub values: Vec<f32>,
}

impl EmbeddingVector {
    #[must_use]
    pub fn dimensions(&self) -> usize {
        self.values.len()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingRequest {
    pub inputs: Vec<String>,
}

impl EmbeddingRequest {
    #[must_use]
    pub fn from_texts<I, S>(inputs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            inputs: inputs.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResponse {
    pub embeddings: Vec<EmbeddingVector>,
    pub metrics: EmbeddingCallMetrics,
}

#[async_trait]
pub trait EmbeddingClient: Send + Sync {
    async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaperInput {
    pub file_id: String,
    pub source_path: PathBuf,
    pub extracted_text: String,
    pub llm_ready_text: String,
    pub pages_read: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedPaperInput {
    pub paper: PaperInput,
    pub embedding_source_text: String,
    pub embedding_chunks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PaperRecord {
    pub file_id: String,
    pub source_path: PathBuf,
    pub extracted_text: String,
    pub llm_ready_text: String,
    pub pages_read: u8,
    pub content_hash: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PaperEmbeddingRecord {
    pub file_id: String,
    pub provider: String,
    pub model: String,
    pub dimensions: usize,
    pub embedding: Vec<f32>,
    pub embedded_text_hash: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencePaperInput {
    pub paper_id: String,
    pub title: String,
    pub category: String,
    pub subcategory: String,
    pub abstract_excerpt: String,
    pub embedding_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedReferencePaperInput {
    pub paper: ReferencePaperInput,
    pub embedding_chunks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceSetInput {
    pub set_id: String,
    pub manifest_path: PathBuf,
    pub manifest_fingerprint: String,
    pub papers: Vec<ReferencePaperInput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedReferenceSetInput {
    pub set_id: String,
    pub manifest_path: PathBuf,
    pub manifest_fingerprint: String,
    pub papers: Vec<PreparedReferencePaperInput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceSetRecord {
    pub set_id: String,
    pub provider: String,
    pub model: String,
    pub manifest_path: PathBuf,
    pub manifest_fingerprint: String,
    pub paper_count: usize,
    pub indexed_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceMatchRecord {
    pub set_id: String,
    pub paper_id: String,
    pub title: String,
    pub category: String,
    pub subcategory: String,
    pub abstract_excerpt: String,
    pub embedding: Vec<f32>,
    pub similarity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingChunkRecord {
    pub chunk_index: usize,
    pub embedding: Vec<f32>,
    pub source_text_hash: String,
    pub chunk_text_hash: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Default)]
pub struct EmbeddingSyncResult {
    pub papers_upserted: usize,
    pub embeddings_upserted: usize,
    pub embeddings_skipped: usize,
    pub chunks_upserted: usize,
    pub chunks_reused: usize,
    pub metrics: Option<EmbeddingCallMetrics>,
}

#[derive(Debug, Clone, Default)]
pub struct ReferenceIndexSyncResult {
    pub papers_indexed: usize,
    pub embeddings_upserted: usize,
    pub embeddings_reused: usize,
    pub chunks_upserted: usize,
    pub chunks_reused: usize,
    pub skipped: bool,
    pub metrics: Option<EmbeddingCallMetrics>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkSyncProgressUpdate {
    Started { total_chunks: usize },
    Advanced { delta: usize },
    Finished,
}

#[derive(Debug, Clone)]
struct StoredChunkState {
    chunk_index: usize,
    embedding: Vec<f32>,
    chunk_text_hash: String,
}

pub struct PaperDb {
    conn: Connection,
}

impl PaperDb {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(path)?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn default_path() -> Result<PathBuf> {
        let Some(base) = BaseDirs::new() else {
            return Err(PaperDbError::Config(
                "could not resolve XDG data directory".to_string(),
            ));
        };
        Ok(base.data_dir().join("sortyourpapers").join(DEFAULT_DB_FILE))
    }

    pub fn open_default() -> Result<Self> {
        Self::open(Self::default_path()?)
    }

    pub fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS papers (
                file_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                extracted_text TEXT NOT NULL,
                llm_ready_text TEXT NOT NULL,
                pages_read INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS paper_embeddings (
                file_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                embedded_text_hash TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (file_id, provider, model)
            );

            CREATE TABLE IF NOT EXISTS paper_embedding_chunks (
                file_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                chunk_text_hash TEXT NOT NULL,
                source_text_hash TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (file_id, provider, model, chunk_index)
            );

            CREATE TABLE IF NOT EXISTS reference_sets (
                set_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                manifest_fingerprint TEXT NOT NULL,
                paper_count INTEGER NOT NULL,
                indexed_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (set_id, provider, model)
            );

            CREATE TABLE IF NOT EXISTS reference_papers (
                set_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                subcategory TEXT NOT NULL,
                abstract_excerpt TEXT NOT NULL,
                embedding_text TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (set_id, paper_id, provider, model)
            );

            CREATE TABLE IF NOT EXISTS reference_embeddings (
                set_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                embedded_text_hash TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (set_id, paper_id, provider, model)
            );

            CREATE TABLE IF NOT EXISTS reference_embedding_chunks (
                set_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                chunk_text_hash TEXT NOT NULL,
                source_text_hash TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY (set_id, paper_id, provider, model, chunk_index)
            );
            "#,
        )?;

        Ok(())
    }

    pub fn upsert_paper(&self, paper: &PaperInput) -> Result<PaperRecord> {
        let now = unix_ms()?;
        let content_hash = hash_paper_text(paper);

        self.conn.execute(
            r#"
            INSERT INTO papers (
                file_id, source_path, extracted_text, llm_ready_text, pages_read, content_hash, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_id) DO UPDATE SET
                source_path = excluded.source_path,
                extracted_text = excluded.extracted_text,
                llm_ready_text = excluded.llm_ready_text,
                pages_read = excluded.pages_read,
                content_hash = excluded.content_hash,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                paper.file_id,
                paper.source_path.display().to_string(),
                paper.extracted_text,
                paper.llm_ready_text,
                i64::from(paper.pages_read),
                content_hash,
                now,
                now,
            ],
        )?;

        self.get_paper(&paper.file_id)?
            .ok_or_else(|| PaperDbError::Config("paper row was not persisted".to_string()))
    }

    pub fn get_paper(&self, file_id: &str) -> Result<Option<PaperRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT file_id, source_path, extracted_text, llm_ready_text, pages_read, content_hash, created_at_ms, updated_at_ms
            FROM papers
            WHERE file_id = ?
            "#,
        )?;
        let mut rows = stmt.query(params![file_id])?;

        if let Some(row) = rows.next()? {
            return Ok(Some(PaperRecord {
                file_id: row.get(0)?,
                source_path: PathBuf::from(row.get::<_, String>(1)?),
                extracted_text: row.get(2)?,
                llm_ready_text: row.get(3)?,
                pages_read: u8::try_from(row.get::<_, i64>(4)?).map_err(|_| {
                    PaperDbError::Config("stored pages_read exceeded u8 range".to_string())
                })?,
                content_hash: row.get(5)?,
                created_at_ms: row.get(6)?,
                updated_at_ms: row.get(7)?,
            }));
        }

        Ok(None)
    }

    pub fn get_embedding(
        &self,
        file_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<Option<PaperEmbeddingRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT file_id, provider, model, dimensions, embedding_json, embedded_text_hash, created_at_ms, updated_at_ms
            FROM paper_embeddings
            WHERE file_id = ? AND provider = ? AND model = ?
            "#,
        )?;
        let mut rows = stmt.query(params![file_id, provider, model])?;

        if let Some(row) = rows.next()? {
            let embedding_json: String = row.get(4)?;
            let embedding = parse_embedding_json(&embedding_json)?;
            return Ok(Some(PaperEmbeddingRecord {
                file_id: row.get(0)?,
                provider: row.get(1)?,
                model: row.get(2)?,
                dimensions: usize::try_from(row.get::<_, i64>(3)?).map_err(|_| {
                    PaperDbError::Config("stored dimensions exceeded usize range".to_string())
                })?,
                embedding,
                embedded_text_hash: row.get(5)?,
                created_at_ms: row.get(6)?,
                updated_at_ms: row.get(7)?,
            }));
        }

        Ok(None)
    }

    pub fn get_embedding_chunks(
        &self,
        file_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<Vec<EmbeddingChunkRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT chunk_index, embedding_json, source_text_hash, chunk_text_hash, created_at_ms, updated_at_ms
            FROM paper_embedding_chunks
            WHERE file_id = ? AND provider = ? AND model = ?
            ORDER BY chunk_index
            "#,
        )?;
        let mut rows = stmt.query(params![file_id, provider, model])?;
        let mut chunks = Vec::new();

        while let Some(row) = rows.next()? {
            chunks.push(EmbeddingChunkRecord {
                chunk_index: usize::try_from(row.get::<_, i64>(0)?).map_err(|_| {
                    PaperDbError::Config("stored chunk_index exceeded usize range".to_string())
                })?,
                embedding: parse_embedding_json(&row.get::<_, String>(1)?)?,
                source_text_hash: row.get(2)?,
                chunk_text_hash: row.get(3)?,
                created_at_ms: row.get(4)?,
                updated_at_ms: row.get(5)?,
            });
        }

        Ok(chunks)
    }

    pub async fn sync_embeddings(
        &self,
        papers: &[PaperInput],
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
    ) -> Result<EmbeddingSyncResult> {
        let prepared = papers
            .iter()
            .cloned()
            .map(|paper| PreparedPaperInput {
                embedding_source_text: paper.llm_ready_text.clone(),
                embedding_chunks: vec![paper.llm_ready_text.clone()],
                paper,
            })
            .collect::<Vec<_>>();
        self.sync_prepared_papers(&prepared, client, model_id, papers.len().max(1))
            .await
    }

    pub fn get_reference_set_status(
        &self,
        set_id: &str,
        model_id: &EmbeddingModelId,
    ) -> Result<Option<ReferenceSetRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT set_id, provider, model, manifest_path, manifest_fingerprint, paper_count, indexed_at_ms, updated_at_ms
            FROM reference_sets
            WHERE set_id = ? AND provider = ? AND model = ?
            "#,
        )?;
        let mut rows = stmt.query(params![set_id, model_id.provider, model_id.storage_model()])?;

        if let Some(row) = rows.next()? {
            return Ok(Some(ReferenceSetRecord {
                set_id: row.get(0)?,
                provider: row.get(1)?,
                model: row.get(2)?,
                manifest_path: PathBuf::from(row.get::<_, String>(3)?),
                manifest_fingerprint: row.get(4)?,
                paper_count: usize::try_from(row.get::<_, i64>(5)?).map_err(|_| {
                    PaperDbError::Config("stored paper_count exceeded usize range".to_string())
                })?,
                indexed_at_ms: row.get(6)?,
                updated_at_ms: row.get(7)?,
            }));
        }

        Ok(None)
    }

    pub fn get_reference_embedding_chunks(
        &self,
        set_id: &str,
        paper_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<Vec<EmbeddingChunkRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT chunk_index, embedding_json, source_text_hash, chunk_text_hash, created_at_ms, updated_at_ms
            FROM reference_embedding_chunks
            WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?
            ORDER BY chunk_index
            "#,
        )?;
        let mut rows = stmt.query(params![set_id, paper_id, provider, model])?;
        let mut chunks = Vec::new();

        while let Some(row) = rows.next()? {
            chunks.push(EmbeddingChunkRecord {
                chunk_index: usize::try_from(row.get::<_, i64>(0)?).map_err(|_| {
                    PaperDbError::Config("stored chunk_index exceeded usize range".to_string())
                })?,
                embedding: parse_embedding_json(&row.get::<_, String>(1)?)?,
                source_text_hash: row.get(2)?,
                chunk_text_hash: row.get(3)?,
                created_at_ms: row.get(4)?,
                updated_at_ms: row.get(5)?,
            });
        }

        Ok(chunks)
    }

    pub async fn sync_reference_set(
        &self,
        set: &ReferenceSetInput,
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
        force: bool,
    ) -> Result<ReferenceIndexSyncResult> {
        let prepared = PreparedReferenceSetInput {
            set_id: set.set_id.clone(),
            manifest_path: set.manifest_path.clone(),
            manifest_fingerprint: set.manifest_fingerprint.clone(),
            papers: set
                .papers
                .iter()
                .cloned()
                .map(|paper| PreparedReferencePaperInput {
                    embedding_chunks: vec![paper.embedding_text.clone()],
                    paper,
                })
                .collect(),
        };
        self.sync_prepared_reference_set(
            &prepared,
            client,
            model_id,
            force,
            set.papers.len().max(1),
        )
        .await
    }

    pub async fn sync_prepared_papers(
        &self,
        papers: &[PreparedPaperInput],
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
        batch_size: usize,
    ) -> Result<EmbeddingSyncResult> {
        self.sync_prepared_papers_with_progress(papers, client, model_id, batch_size, |_| {})
            .await
    }

    pub async fn sync_prepared_papers_with_progress<F>(
        &self,
        papers: &[PreparedPaperInput],
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
        batch_size: usize,
        mut progress: F,
    ) -> Result<EmbeddingSyncResult>
    where
        F: FnMut(ChunkSyncProgressUpdate),
    {
        if papers.is_empty() {
            return Ok(EmbeddingSyncResult::default());
        }
        if batch_size == 0 {
            return Err(PaperDbError::Validation(
                "embedding batch_size must be greater than 0".to_string(),
            ));
        }

        let mut result = EmbeddingSyncResult::default();
        let mut plans = Vec::with_capacity(papers.len());

        for prepared in papers {
            self.upsert_paper(&prepared.paper)?;
            result.papers_upserted += 1;
            plans.push(PaperSyncPlan::new(
                prepared,
                self.get_embedding(
                    &prepared.paper.file_id,
                    &model_id.provider,
                    model_id.storage_model(),
                )?,
                self.get_stored_paper_chunks(
                    &prepared.paper.file_id,
                    &model_id.provider,
                    model_id.storage_model(),
                )?,
                &mut result,
            )?);
        }

        if plans.iter().all(PaperSyncPlan::is_reused) {
            return Ok(result);
        }

        let pending = plans
            .iter()
            .flat_map(PaperSyncPlan::pending_chunk_texts)
            .cloned()
            .collect::<Vec<_>>();
        let pending_total = pending.len();
        if pending_total > 0 {
            progress(ChunkSyncProgressUpdate::Started {
                total_chunks: pending_total,
            });
        }
        let sync_result = async {
            let embedded = self
                .embed_chunk_batches(
                    &pending,
                    batch_size,
                    client,
                    &mut result.metrics,
                    &mut progress,
                )
                .await?;
            let mut embedded_iter = embedded.into_iter();

            for plan in plans {
                if plan.reused {
                    continue;
                }
                let vectors = plan.resolve_vectors(&mut embedded_iter)?;
                result.chunks_upserted += plan.pending_chunk_count();
                self.upsert_embedding(
                    &plan.file_id,
                    model_id,
                    &plan.source_text_hash,
                    &EmbeddingVector {
                        values: mean_pool_vectors(&vectors)?,
                    },
                )?;
                self.replace_paper_chunks(&plan, &vectors, model_id)?;
                result.embeddings_upserted += 1;
            }

            Ok(result)
        }
        .await;
        if pending_total > 0 {
            progress(ChunkSyncProgressUpdate::Finished);
        }

        sync_result
    }

    pub async fn sync_prepared_reference_set(
        &self,
        set: &PreparedReferenceSetInput,
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
        force: bool,
        batch_size: usize,
    ) -> Result<ReferenceIndexSyncResult> {
        self.sync_prepared_reference_set_with_progress(
            set,
            client,
            model_id,
            force,
            batch_size,
            |_| {},
        )
        .await
    }

    pub async fn sync_prepared_reference_set_with_progress<F>(
        &self,
        set: &PreparedReferenceSetInput,
        client: &dyn EmbeddingClient,
        model_id: &EmbeddingModelId,
        force: bool,
        batch_size: usize,
        mut progress: F,
    ) -> Result<ReferenceIndexSyncResult>
    where
        F: FnMut(ChunkSyncProgressUpdate),
    {
        if set.papers.is_empty() {
            return Err(PaperDbError::Validation(
                "reference set must include at least one paper".to_string(),
            ));
        }
        if batch_size == 0 {
            return Err(PaperDbError::Validation(
                "embedding batch_size must be greater than 0".to_string(),
            ));
        }

        if force {
            self.delete_reference_rows(&set.set_id, model_id)?;
        } else if let Some(status) = self.get_reference_set_status(&set.set_id, model_id)?
            && status.manifest_fingerprint == set.manifest_fingerprint
            && status.paper_count == set.papers.len()
            && self.reference_set_rows_match(set, model_id)?
        {
            return Ok(ReferenceIndexSyncResult {
                papers_indexed: status.paper_count,
                embeddings_reused: status.paper_count,
                chunks_reused: set
                    .papers
                    .iter()
                    .map(|paper| paper.embedding_chunks.len())
                    .sum(),
                skipped: true,
                ..ReferenceIndexSyncResult::default()
            });
        }

        self.delete_missing_reference_rows(
            &set.set_id,
            model_id,
            &set.papers
                .iter()
                .map(|paper| paper.paper.paper_id.as_str())
                .collect::<Vec<_>>(),
        )?;

        let now = unix_ms()?;
        self.upsert_reference_set_metadata(set, model_id, now)?;

        let mut result = ReferenceIndexSyncResult {
            papers_indexed: set.papers.len(),
            ..ReferenceIndexSyncResult::default()
        };
        let mut plans = Vec::with_capacity(set.papers.len());

        for prepared in &set.papers {
            self.upsert_reference_paper(&set.set_id, &prepared.paper, model_id, now)?;
            plans.push(ReferenceSyncPlan::new(
                &set.set_id,
                prepared,
                self.get_reference_embedding(
                    &set.set_id,
                    &prepared.paper.paper_id,
                    &model_id.provider,
                    model_id.storage_model(),
                )?,
                self.get_stored_reference_chunks(
                    &set.set_id,
                    &prepared.paper.paper_id,
                    &model_id.provider,
                    model_id.storage_model(),
                )?,
                &mut result,
            )?);
        }

        let pending = plans
            .iter()
            .flat_map(ReferenceSyncPlan::pending_chunk_texts)
            .cloned()
            .collect::<Vec<_>>();
        let pending_total = pending.len();
        if pending_total > 0 {
            progress(ChunkSyncProgressUpdate::Started {
                total_chunks: pending_total,
            });
        }
        let sync_result = async {
            let embedded = self
                .embed_chunk_batches(
                    &pending,
                    batch_size,
                    client,
                    &mut result.metrics,
                    &mut progress,
                )
                .await?;
            let mut embedded_iter = embedded.into_iter();

            for plan in plans {
                if plan.reused {
                    continue;
                }
                let vectors = plan.resolve_vectors(&mut embedded_iter)?;
                result.chunks_upserted += plan.pending_chunk_count();
                self.upsert_reference_embedding(
                    &plan.set_id,
                    &plan.paper_id,
                    model_id,
                    &plan.source_text_hash,
                    &EmbeddingVector {
                        values: mean_pool_vectors(&vectors)?,
                    },
                )?;
                self.replace_reference_chunks(&plan, &vectors, model_id)?;
                result.embeddings_upserted += 1;
            }

            Ok(result)
        }
        .await;
        if pending_total > 0 {
            progress(ChunkSyncProgressUpdate::Finished);
        }

        sync_result
    }

    pub fn nearest_reference_matches(
        &self,
        model_id: &EmbeddingModelId,
        query_embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<ReferenceMatchRecord>> {
        if query_embedding.is_empty() {
            return Ok(Vec::new());
        }
        if limit == 0 {
            return Ok(Vec::new());
        }

        let mut stmt = self.conn.prepare(
            r#"
            SELECT rp.set_id, rp.paper_id, rp.title, rp.category, rp.subcategory, rp.abstract_excerpt, re.embedding_json
            FROM reference_papers rp
            JOIN reference_embeddings re
              ON rp.set_id = re.set_id
             AND rp.paper_id = re.paper_id
             AND rp.provider = re.provider
             AND rp.model = re.model
            WHERE rp.provider = ? AND rp.model = ?
            "#,
        )?;
        let mut rows = stmt.query(params![model_id.provider, model_id.storage_model()])?;
        let mut matches = Vec::new();

        while let Some(row) = rows.next()? {
            let embedding = parse_embedding_json(&row.get::<_, String>(6)?)?;
            if embedding.len() != query_embedding.len() {
                continue;
            }

            let similarity = cosine_similarity(query_embedding, &embedding);
            if similarity <= 0.0 {
                continue;
            }

            matches.push(ReferenceMatchRecord {
                set_id: row.get(0)?,
                paper_id: row.get(1)?,
                title: row.get(2)?,
                category: row.get(3)?,
                subcategory: row.get(4)?,
                abstract_excerpt: row.get(5)?,
                embedding,
                similarity,
            });
        }

        matches.sort_by(|left, right| {
            right
                .similarity
                .partial_cmp(&left.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.paper_id.cmp(&right.paper_id))
        });
        matches.truncate(limit);
        Ok(matches)
    }

    fn get_reference_embedding(
        &self,
        set_id: &str,
        paper_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<Option<PaperEmbeddingRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT dimensions, embedding_json, embedded_text_hash, created_at_ms, updated_at_ms
            FROM reference_embeddings
            WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?
            "#,
        )?;
        let mut rows = stmt.query(params![set_id, paper_id, provider, model])?;

        if let Some(row) = rows.next()? {
            let embedding_json: String = row.get(1)?;
            let embedding = parse_embedding_json(&embedding_json)?;
            return Ok(Some(PaperEmbeddingRecord {
                file_id: paper_id.to_string(),
                provider: provider.to_string(),
                model: model.to_string(),
                dimensions: usize::try_from(row.get::<_, i64>(0)?).map_err(|_| {
                    PaperDbError::Config("stored dimensions exceeded usize range".to_string())
                })?,
                embedding,
                embedded_text_hash: row.get(2)?,
                created_at_ms: row.get(3)?,
                updated_at_ms: row.get(4)?,
            }));
        }

        Ok(None)
    }

    fn upsert_embedding(
        &self,
        file_id: &str,
        model_id: &EmbeddingModelId,
        embedded_text_hash: &str,
        vector: &EmbeddingVector,
    ) -> Result<()> {
        let now = unix_ms()?;
        let embedding_json = serde_json::to_string(&vector.values)?;

        self.conn.execute(
            r#"
            INSERT INTO paper_embeddings (
                file_id, provider, model, dimensions, embedding_json, embedded_text_hash, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_id, provider, model) DO UPDATE SET
                dimensions = excluded.dimensions,
                embedding_json = excluded.embedding_json,
                embedded_text_hash = excluded.embedded_text_hash,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                file_id,
                model_id.provider,
                model_id.storage_model(),
                i64::try_from(vector.dimensions()).map_err(|_| {
                    PaperDbError::Config("embedding dimensions exceeded i64 range".to_string())
                })?,
                embedding_json,
                embedded_text_hash,
                now,
                now,
            ],
        )?;

        Ok(())
    }

    fn upsert_reference_embedding(
        &self,
        set_id: &str,
        paper_id: &str,
        model_id: &EmbeddingModelId,
        embedded_text_hash: &str,
        vector: &EmbeddingVector,
    ) -> Result<()> {
        let now = unix_ms()?;
        self.conn.execute(
            r#"
            INSERT INTO reference_embeddings (
                set_id, paper_id, provider, model, dimensions, embedding_json, embedded_text_hash, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(set_id, paper_id, provider, model) DO UPDATE SET
                dimensions = excluded.dimensions,
                embedding_json = excluded.embedding_json,
                embedded_text_hash = excluded.embedded_text_hash,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                set_id,
                paper_id,
                model_id.provider,
                model_id.storage_model(),
                i64::try_from(vector.dimensions()).map_err(|_| {
                    PaperDbError::Config("embedding dimensions exceeded i64 range".to_string())
                })?,
                serde_json::to_string(&vector.values)?,
                embedded_text_hash,
                now,
                now,
            ],
        )?;

        Ok(())
    }

    fn delete_reference_rows(&self, set_id: &str, model_id: &EmbeddingModelId) -> Result<()> {
        self.conn.execute(
            "DELETE FROM reference_embedding_chunks WHERE set_id = ? AND provider = ? AND model = ?",
            params![set_id, model_id.provider, model_id.storage_model()],
        )?;
        self.conn.execute(
            "DELETE FROM reference_embeddings WHERE set_id = ? AND provider = ? AND model = ?",
            params![set_id, model_id.provider, model_id.storage_model()],
        )?;
        self.conn.execute(
            "DELETE FROM reference_papers WHERE set_id = ? AND provider = ? AND model = ?",
            params![set_id, model_id.provider, model_id.storage_model()],
        )?;
        self.conn.execute(
            "DELETE FROM reference_sets WHERE set_id = ? AND provider = ? AND model = ?",
            params![set_id, model_id.provider, model_id.storage_model()],
        )?;
        Ok(())
    }

    fn get_stored_paper_chunks(
        &self,
        file_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<BTreeMap<usize, StoredChunkState>> {
        Ok(self
            .get_embedding_chunks(file_id, provider, model)?
            .into_iter()
            .map(|chunk| {
                (
                    chunk.chunk_index,
                    StoredChunkState {
                        chunk_index: chunk.chunk_index,
                        embedding: chunk.embedding,
                        chunk_text_hash: chunk.chunk_text_hash,
                    },
                )
            })
            .collect())
    }

    fn get_stored_reference_chunks(
        &self,
        set_id: &str,
        paper_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<BTreeMap<usize, StoredChunkState>> {
        Ok(self
            .get_reference_embedding_chunks(set_id, paper_id, provider, model)?
            .into_iter()
            .map(|chunk| {
                (
                    chunk.chunk_index,
                    StoredChunkState {
                        chunk_index: chunk.chunk_index,
                        embedding: chunk.embedding,
                        chunk_text_hash: chunk.chunk_text_hash,
                    },
                )
            })
            .collect())
    }

    async fn embed_chunk_batches<F>(
        &self,
        chunk_texts: &[String],
        batch_size: usize,
        client: &dyn EmbeddingClient,
        metrics: &mut Option<EmbeddingCallMetrics>,
        progress: &mut F,
    ) -> Result<Vec<Vec<f32>>>
    where
        F: FnMut(ChunkSyncProgressUpdate),
    {
        let mut embedded = Vec::with_capacity(chunk_texts.len());
        for batch in chunk_texts.chunks(batch_size) {
            let response = client
                .embed(&EmbeddingRequest::from_texts(batch.iter().cloned()))
                .await?;
            if response.embeddings.len() != batch.len() {
                return Err(PaperDbError::Validation(format!(
                    "embedding response count {} did not match request count {}",
                    response.embeddings.len(),
                    batch.len()
                )));
            }
            merge_embedding_metrics(metrics, &response.metrics);
            embedded.extend(response.embeddings.into_iter().map(|vector| vector.values));
            progress(ChunkSyncProgressUpdate::Advanced { delta: batch.len() });
        }
        Ok(embedded)
    }

    fn replace_paper_chunks(
        &self,
        plan: &PaperSyncPlan,
        vectors: &[Vec<f32>],
        model_id: &EmbeddingModelId,
    ) -> Result<()> {
        self.delete_paper_chunks(&plan.file_id, model_id)?;
        for (chunk_index, (chunk_text, vector)) in
            plan.chunk_texts.iter().zip(vectors.iter()).enumerate()
        {
            self.upsert_paper_chunk(
                &plan.file_id,
                model_id,
                chunk_index,
                chunk_text,
                &plan.source_text_hash,
                vector,
            )?;
        }
        Ok(())
    }

    fn replace_reference_chunks(
        &self,
        plan: &ReferenceSyncPlan,
        vectors: &[Vec<f32>],
        model_id: &EmbeddingModelId,
    ) -> Result<()> {
        self.delete_reference_paper_chunks(&plan.set_id, &plan.paper_id, model_id)?;
        for (chunk_index, (chunk_text, vector)) in
            plan.chunk_texts.iter().zip(vectors.iter()).enumerate()
        {
            self.upsert_reference_chunk(
                &plan.set_id,
                &plan.paper_id,
                model_id,
                chunk_index,
                chunk_text,
                &plan.source_text_hash,
                vector,
            )?;
        }
        Ok(())
    }

    fn upsert_paper_chunk(
        &self,
        file_id: &str,
        model_id: &EmbeddingModelId,
        chunk_index: usize,
        chunk_text: &str,
        source_text_hash: &str,
        vector: &[f32],
    ) -> Result<()> {
        let now = unix_ms()?;
        self.conn.execute(
            r#"
            INSERT INTO paper_embedding_chunks (
                file_id, provider, model, chunk_index, chunk_text, chunk_text_hash, source_text_hash, dimensions, embedding_json, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_id, provider, model, chunk_index) DO UPDATE SET
                chunk_text = excluded.chunk_text,
                chunk_text_hash = excluded.chunk_text_hash,
                source_text_hash = excluded.source_text_hash,
                dimensions = excluded.dimensions,
                embedding_json = excluded.embedding_json,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                file_id,
                model_id.provider,
                model_id.storage_model(),
                i64::try_from(chunk_index).map_err(|_| {
                    PaperDbError::Config("chunk index exceeded i64 range".to_string())
                })?,
                chunk_text,
                hash_text(chunk_text),
                source_text_hash,
                i64::try_from(vector.len()).map_err(|_| {
                    PaperDbError::Config("embedding dimensions exceeded i64 range".to_string())
                })?,
                serde_json::to_string(vector)?,
                now,
                now,
            ],
        )?;
        Ok(())
    }

    fn upsert_reference_chunk(
        &self,
        set_id: &str,
        paper_id: &str,
        model_id: &EmbeddingModelId,
        chunk_index: usize,
        chunk_text: &str,
        source_text_hash: &str,
        vector: &[f32],
    ) -> Result<()> {
        let now = unix_ms()?;
        self.conn.execute(
            r#"
            INSERT INTO reference_embedding_chunks (
                set_id, paper_id, provider, model, chunk_index, chunk_text, chunk_text_hash, source_text_hash, dimensions, embedding_json, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(set_id, paper_id, provider, model, chunk_index) DO UPDATE SET
                chunk_text = excluded.chunk_text,
                chunk_text_hash = excluded.chunk_text_hash,
                source_text_hash = excluded.source_text_hash,
                dimensions = excluded.dimensions,
                embedding_json = excluded.embedding_json,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                set_id,
                paper_id,
                model_id.provider,
                model_id.storage_model(),
                i64::try_from(chunk_index).map_err(|_| {
                    PaperDbError::Config("chunk index exceeded i64 range".to_string())
                })?,
                chunk_text,
                hash_text(chunk_text),
                source_text_hash,
                i64::try_from(vector.len()).map_err(|_| {
                    PaperDbError::Config("embedding dimensions exceeded i64 range".to_string())
                })?,
                serde_json::to_string(vector)?,
                now,
                now,
            ],
        )?;
        Ok(())
    }

    fn delete_paper_chunks(&self, file_id: &str, model_id: &EmbeddingModelId) -> Result<()> {
        self.conn.execute(
            "DELETE FROM paper_embedding_chunks WHERE file_id = ? AND provider = ? AND model = ?",
            params![file_id, model_id.provider, model_id.storage_model()],
        )?;
        Ok(())
    }

    fn delete_reference_paper_chunks(
        &self,
        set_id: &str,
        paper_id: &str,
        model_id: &EmbeddingModelId,
    ) -> Result<()> {
        self.conn.execute(
            "DELETE FROM reference_embedding_chunks WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?",
            params![set_id, paper_id, model_id.provider, model_id.storage_model()],
        )?;
        Ok(())
    }

    fn delete_missing_reference_rows(
        &self,
        set_id: &str,
        model_id: &EmbeddingModelId,
        keep_paper_ids: &[&str],
    ) -> Result<()> {
        let keep = keep_paper_ids
            .iter()
            .map(|paper_id| (*paper_id).to_string())
            .collect::<HashSet<_>>();
        let mut stmt = self.conn.prepare(
            r#"
            SELECT paper_id
            FROM reference_papers
            WHERE set_id = ? AND provider = ? AND model = ?
            "#,
        )?;
        let mut rows = stmt.query(params![set_id, model_id.provider, model_id.storage_model()])?;
        let mut stale = Vec::new();
        while let Some(row) = rows.next()? {
            let paper_id: String = row.get(0)?;
            if !keep.contains(&paper_id) {
                stale.push(paper_id);
            }
        }
        for paper_id in stale {
            self.conn.execute(
                "DELETE FROM reference_embedding_chunks WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?",
                params![set_id, paper_id, model_id.provider, model_id.storage_model()],
            )?;
            self.conn.execute(
                "DELETE FROM reference_embeddings WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?",
                params![set_id, paper_id, model_id.provider, model_id.storage_model()],
            )?;
            self.conn.execute(
                "DELETE FROM reference_papers WHERE set_id = ? AND paper_id = ? AND provider = ? AND model = ?",
                params![set_id, paper_id, model_id.provider, model_id.storage_model()],
            )?;
        }
        Ok(())
    }

    fn upsert_reference_set_metadata(
        &self,
        set: &PreparedReferenceSetInput,
        model_id: &EmbeddingModelId,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            r#"
            INSERT INTO reference_sets (
                set_id, provider, model, manifest_path, manifest_fingerprint, paper_count, indexed_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(set_id, provider, model) DO UPDATE SET
                manifest_path = excluded.manifest_path,
                manifest_fingerprint = excluded.manifest_fingerprint,
                paper_count = excluded.paper_count,
                updated_at_ms = excluded.updated_at_ms,
                indexed_at_ms = excluded.indexed_at_ms
            "#,
            params![
                set.set_id,
                model_id.provider,
                model_id.storage_model(),
                set.manifest_path.display().to_string(),
                set.manifest_fingerprint,
                i64::try_from(set.papers.len()).map_err(|_| {
                    PaperDbError::Config("paper count exceeded i64 range".to_string())
                })?,
                now,
                now,
            ],
        )?;
        Ok(())
    }

    fn upsert_reference_paper(
        &self,
        set_id: &str,
        paper: &ReferencePaperInput,
        model_id: &EmbeddingModelId,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            r#"
            INSERT INTO reference_papers (
                set_id, paper_id, provider, model, title, category, subcategory, abstract_excerpt, embedding_text, created_at_ms, updated_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(set_id, paper_id, provider, model) DO UPDATE SET
                title = excluded.title,
                category = excluded.category,
                subcategory = excluded.subcategory,
                abstract_excerpt = excluded.abstract_excerpt,
                embedding_text = excluded.embedding_text,
                updated_at_ms = excluded.updated_at_ms
            "#,
            params![
                set_id,
                paper.paper_id,
                model_id.provider,
                model_id.storage_model(),
                paper.title,
                paper.category,
                paper.subcategory,
                paper.abstract_excerpt,
                paper.embedding_text,
                now,
                now,
            ],
        )?;
        Ok(())
    }

    fn reference_set_rows_match(
        &self,
        set: &PreparedReferenceSetInput,
        model_id: &EmbeddingModelId,
    ) -> Result<bool> {
        for paper in &set.papers {
            let Some(existing) = self.get_reference_embedding(
                &set.set_id,
                &paper.paper.paper_id,
                &model_id.provider,
                model_id.storage_model(),
            )?
            else {
                return Ok(false);
            };
            let chunks = self.get_stored_reference_chunks(
                &set.set_id,
                &paper.paper.paper_id,
                &model_id.provider,
                model_id.storage_model(),
            )?;
            if !chunks_match(
                &paper.paper.embedding_text,
                &paper.embedding_chunks,
                existing.embedded_text_hash.as_str(),
                &chunks,
            ) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[derive(Debug, Clone)]
struct PaperSyncPlan {
    file_id: String,
    source_text_hash: String,
    chunk_texts: Vec<String>,
    chunk_vectors: Vec<Option<Vec<f32>>>,
    reused: bool,
}

impl PaperSyncPlan {
    fn new(
        prepared: &PreparedPaperInput,
        existing_embedding: Option<PaperEmbeddingRecord>,
        existing_chunks: BTreeMap<usize, StoredChunkState>,
        result: &mut EmbeddingSyncResult,
    ) -> Result<Self> {
        if prepared.embedding_chunks.is_empty() {
            return Err(PaperDbError::Validation(format!(
                "paper {} produced no embedding chunks",
                prepared.paper.file_id
            )));
        }

        let source_text_hash = hash_text(&prepared.embedding_source_text);
        let pooled_matches = existing_embedding
            .as_ref()
            .is_some_and(|record| record.embedded_text_hash == source_text_hash);
        let mut chunk_vectors = Vec::with_capacity(prepared.embedding_chunks.len());
        let mut reused_chunks = 0usize;

        for (chunk_index, chunk_text) in prepared.embedding_chunks.iter().enumerate() {
            let chunk_hash = hash_text(chunk_text);
            let reused = existing_chunks.get(&chunk_index).and_then(|chunk| {
                (chunk.chunk_text_hash == chunk_hash).then_some(chunk.embedding.clone())
            });
            if reused.is_some() {
                reused_chunks += 1;
            }
            chunk_vectors.push(reused);
        }

        result.chunks_reused += reused_chunks;
        let reused = pooled_matches && reused_chunks == prepared.embedding_chunks.len();
        if reused {
            result.embeddings_skipped += 1;
        }

        Ok(Self {
            file_id: prepared.paper.file_id.clone(),
            source_text_hash,
            chunk_texts: prepared.embedding_chunks.clone(),
            chunk_vectors,
            reused,
        })
    }

    fn is_reused(&self) -> bool {
        self.reused
    }

    fn pending_chunk_count(&self) -> usize {
        self.chunk_vectors
            .iter()
            .filter(|vector| vector.is_none())
            .count()
    }

    fn pending_chunk_texts(&self) -> impl Iterator<Item = &String> {
        self.chunk_texts
            .iter()
            .zip(self.chunk_vectors.iter())
            .filter_map(|(text, vector)| vector.is_none().then_some(text))
    }

    fn resolve_vectors(
        &self,
        pending_vectors: &mut impl Iterator<Item = Vec<f32>>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut resolved = Vec::with_capacity(self.chunk_vectors.len());
        for vector in &self.chunk_vectors {
            match vector {
                Some(existing) => resolved.push(existing.clone()),
                None => resolved.push(pending_vectors.next().ok_or_else(|| {
                    PaperDbError::Validation(format!(
                        "missing embedded chunk vector for paper {}",
                        self.file_id
                    ))
                })?),
            }
        }
        Ok(resolved)
    }
}

#[derive(Debug, Clone)]
struct ReferenceSyncPlan {
    set_id: String,
    paper_id: String,
    source_text_hash: String,
    chunk_texts: Vec<String>,
    chunk_vectors: Vec<Option<Vec<f32>>>,
    reused: bool,
}

impl ReferenceSyncPlan {
    fn new(
        set_id: &str,
        prepared: &PreparedReferencePaperInput,
        existing_embedding: Option<PaperEmbeddingRecord>,
        existing_chunks: BTreeMap<usize, StoredChunkState>,
        result: &mut ReferenceIndexSyncResult,
    ) -> Result<Self> {
        if prepared.embedding_chunks.is_empty() {
            return Err(PaperDbError::Validation(format!(
                "reference paper {} produced no embedding chunks",
                prepared.paper.paper_id
            )));
        }

        let source_text_hash = hash_text(&prepared.paper.embedding_text);
        let pooled_matches = existing_embedding
            .as_ref()
            .is_some_and(|record| record.embedded_text_hash == source_text_hash);
        let mut chunk_vectors = Vec::with_capacity(prepared.embedding_chunks.len());
        let mut reused_chunks = 0usize;

        for (chunk_index, chunk_text) in prepared.embedding_chunks.iter().enumerate() {
            let chunk_hash = hash_text(chunk_text);
            let reused = existing_chunks.get(&chunk_index).and_then(|chunk| {
                (chunk.chunk_text_hash == chunk_hash).then_some(chunk.embedding.clone())
            });
            if reused.is_some() {
                reused_chunks += 1;
            }
            chunk_vectors.push(reused);
        }

        result.chunks_reused += reused_chunks;
        let reused = pooled_matches && reused_chunks == prepared.embedding_chunks.len();
        if reused {
            result.embeddings_reused += 1;
        }

        Ok(Self {
            set_id: set_id.to_string(),
            paper_id: prepared.paper.paper_id.clone(),
            source_text_hash,
            chunk_texts: prepared.embedding_chunks.clone(),
            chunk_vectors,
            reused,
        })
    }

    fn pending_chunk_count(&self) -> usize {
        self.chunk_vectors
            .iter()
            .filter(|vector| vector.is_none())
            .count()
    }

    fn pending_chunk_texts(&self) -> impl Iterator<Item = &String> {
        self.chunk_texts
            .iter()
            .zip(self.chunk_vectors.iter())
            .filter_map(|(text, vector)| vector.is_none().then_some(text))
    }

    fn resolve_vectors(
        &self,
        pending_vectors: &mut impl Iterator<Item = Vec<f32>>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut resolved = Vec::with_capacity(self.chunk_vectors.len());
        for vector in &self.chunk_vectors {
            match vector {
                Some(existing) => resolved.push(existing.clone()),
                None => resolved.push(pending_vectors.next().ok_or_else(|| {
                    PaperDbError::Validation(format!(
                        "missing embedded chunk vector for reference paper {}",
                        self.paper_id
                    ))
                })?),
            }
        }
        Ok(resolved)
    }
}

fn hash_paper_text(paper: &PaperInput) -> String {
    let mut hasher = DefaultHasher::new();
    paper.file_id.hash(&mut hasher);
    paper.source_path.hash(&mut hasher);
    paper.extracted_text.hash(&mut hasher);
    paper.llm_ready_text.hash(&mut hasher);
    paper.pages_read.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn hash_text(text: &str) -> String {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn parse_embedding_json(raw: &str) -> Result<Vec<f32>> {
    serde_json::from_str(raw).map_err(PaperDbError::from)
}

fn chunks_match(
    source_text: &str,
    chunk_texts: &[String],
    embedded_text_hash: &str,
    stored_chunks: &BTreeMap<usize, StoredChunkState>,
) -> bool {
    let source_text_hash = hash_text(source_text);
    if embedded_text_hash != source_text_hash || stored_chunks.len() != chunk_texts.len() {
        return false;
    }
    chunk_texts
        .iter()
        .enumerate()
        .all(|(chunk_index, chunk_text)| {
            stored_chunks.get(&chunk_index).is_some_and(|chunk| {
                chunk.chunk_index == chunk_index && chunk.chunk_text_hash == hash_text(chunk_text)
            })
        })
}

fn mean_pool_vectors(vectors: &[Vec<f32>]) -> Result<Vec<f32>> {
    let Some(first) = vectors.first() else {
        return Err(PaperDbError::Validation(
            "cannot pool zero embedding vectors".to_string(),
        ));
    };
    let dimensions = first.len();
    if dimensions == 0 {
        return Err(PaperDbError::Validation(
            "cannot pool empty embedding vectors".to_string(),
        ));
    }

    let mut pooled = vec![0.0_f32; dimensions];
    for vector in vectors {
        if vector.len() != dimensions {
            return Err(PaperDbError::Validation(format!(
                "embedding dimensions changed within one sync: expected {dimensions}, found {}",
                vector.len()
            )));
        }
        for (slot, value) in pooled.iter_mut().zip(vector.iter()) {
            *slot += *value;
        }
    }
    let divisor = vectors.len() as f32;
    for slot in &mut pooled {
        *slot /= divisor;
    }
    Ok(pooled)
}

fn merge_embedding_metrics(
    total: &mut Option<EmbeddingCallMetrics>,
    current: &EmbeddingCallMetrics,
) {
    match total {
        Some(accumulated) => {
            accumulated.call_count += current.call_count;
            accumulated.request_chars += current.request_chars;
            accumulated.response_chars += current.response_chars;
            accumulated.http_attempt_count += current.http_attempt_count;
            accumulated.json_retry_count += current.json_retry_count;
            accumulated.semantic_retry_count += current.semantic_retry_count;
            accumulated.calls_with_observed_tokens += current.calls_with_observed_tokens;
            accumulated.input_tokens = sum_option(accumulated.input_tokens, current.input_tokens);
            accumulated.output_tokens =
                sum_option(accumulated.output_tokens, current.output_tokens);
            accumulated.total_tokens = sum_option(accumulated.total_tokens, current.total_tokens);
        }
        None => *total = Some(current.clone()),
    }
}

fn sum_option(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left + right),
        (Some(left), None) => Some(left),
        (None, Some(right)) => Some(right),
        (None, None) => None,
    }
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut left_norm = 0.0_f32;
    let mut right_norm = 0.0_f32;

    for (left_value, right_value) in left.iter().zip(right.iter()) {
        dot += left_value * right_value;
        left_norm += left_value * left_value;
        right_norm += right_value * right_value;
    }

    let denominator = left_norm.sqrt() * right_norm.sqrt();
    if denominator == 0.0 {
        0.0
    } else {
        dot / denominator
    }
}

fn unix_ms() -> Result<i64> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| PaperDbError::Config(format!("system clock error: {err}")))?;
    i64::try_from(now.as_millis())
        .map_err(|_| PaperDbError::Config("timestamp exceeded i64 range".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        env,
        sync::{Mutex, OnceLock},
    };
    use tempfile::tempdir;

    fn sample_paper(text: &str) -> PaperInput {
        PaperInput {
            file_id: "paper-001".to_string(),
            source_path: PathBuf::from("/papers/paper-001.pdf"),
            extracted_text: format!("raw {text}"),
            llm_ready_text: text.to_string(),
            pages_read: 2,
        }
    }

    fn sample_model_id() -> EmbeddingModelId {
        EmbeddingModelId::new("openai", "text-embedding-3-small")
    }

    #[derive(Default)]
    struct StubEmbeddingClient {
        calls: Mutex<usize>,
        requests: Mutex<Vec<Vec<String>>>,
    }

    #[async_trait]
    impl EmbeddingClient for StubEmbeddingClient {
        async fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
            *self.calls.lock().expect("calls lock") += 1;
            self.requests
                .lock()
                .expect("requests lock")
                .push(request.inputs.clone());
            Ok(EmbeddingResponse {
                embeddings: request
                    .inputs
                    .iter()
                    .map(|input| EmbeddingVector {
                        values: vector_for_input(input),
                    })
                    .collect(),
                metrics: EmbeddingCallMetrics {
                    provider: "openai".to_string(),
                    model: "text-embedding-3-small".to_string(),
                    endpoint_kind: "embeddings".to_string(),
                    call_count: 1,
                    request_chars: request.inputs.iter().map(|input| input.len() as u64).sum(),
                    response_chars: 0,
                    ..EmbeddingCallMetrics::default()
                },
            })
        }
    }

    fn vector_for_input(input: &str) -> Vec<f32> {
        if input.contains("vision") {
            vec![0.0, 1.0]
        } else if input.contains("revised") {
            vec![0.5, 0.5]
        } else if input.contains("category") {
            vec![0.25, 0.75]
        } else {
            vec![1.0, 0.0]
        }
    }

    #[test]
    fn merge_embedding_metrics_keeps_call_counts_and_best_effort_tokens() {
        let mut total = Some(EmbeddingCallMetrics {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            endpoint_kind: "embeddings".to_string(),
            call_count: 2,
            request_chars: 40,
            response_chars: 0,
            http_attempt_count: 2,
            json_retry_count: 0,
            semantic_retry_count: 0,
            calls_with_observed_tokens: 1,
            input_tokens: Some(12),
            output_tokens: None,
            total_tokens: Some(12),
        });
        let current = EmbeddingCallMetrics {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            endpoint_kind: "embeddings".to_string(),
            call_count: 3,
            request_chars: 60,
            response_chars: 0,
            http_attempt_count: 4,
            json_retry_count: 1,
            semantic_retry_count: 0,
            calls_with_observed_tokens: 2,
            input_tokens: Some(18),
            output_tokens: None,
            total_tokens: Some(18),
        };

        merge_embedding_metrics(&mut total, &current);
        let total = total.expect("merged metrics");

        assert_eq!(total.call_count, 5);
        assert_eq!(total.calls_with_observed_tokens, 3);
        assert_eq!(total.request_chars, 100);
        assert_eq!(total.http_attempt_count, 6);
        assert_eq!(total.json_retry_count, 1);
        assert_eq!(total.input_tokens, Some(30));
        assert_eq!(total.output_tokens, None);
        assert_eq!(total.total_tokens, Some(30));
    }

    fn sample_prepared_paper(source_text: &str, chunks: &[&str]) -> PreparedPaperInput {
        PreparedPaperInput {
            paper: sample_paper(source_text),
            embedding_source_text: source_text.to_string(),
            embedding_chunks: chunks.iter().map(|chunk| (*chunk).to_string()).collect(),
        }
    }

    fn sample_prepared_reference_set(
        fingerprint: &str,
        chunks: &[&str],
    ) -> PreparedReferenceSetInput {
        PreparedReferenceSetInput {
            set_id: "demo".to_string(),
            manifest_path: PathBuf::from("assets/testsets/demo.toml"),
            manifest_fingerprint: fingerprint.to_string(),
            papers: vec![PreparedReferencePaperInput {
                paper: ReferencePaperInput {
                    paper_id: "paper-a".to_string(),
                    title: "Graph paper".to_string(),
                    category: "Computer Science".to_string(),
                    subcategory: "cs.LG".to_string(),
                    abstract_excerpt: "Graph neural networks".to_string(),
                    embedding_text: format!(
                        "Title: Graph paper\n\nContent:\n{}",
                        chunks.join("\n\n")
                    ),
                },
                embedding_chunks: chunks.iter().map(|chunk| (*chunk).to_string()).collect(),
            }],
        }
    }

    #[test]
    fn default_path_uses_xdg_data_home() {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("xdg lock");

        let temp = tempdir().expect("tempdir");
        let previous = env::var_os("XDG_DATA_HOME");
        unsafe { env::set_var("XDG_DATA_HOME", temp.path()) };

        let path = PaperDb::default_path().expect("default path");

        match previous {
            Some(value) => unsafe { env::set_var("XDG_DATA_HOME", value) },
            None => unsafe { env::remove_var("XDG_DATA_HOME") },
        }

        assert_eq!(
            path,
            temp.path().join("sortyourpapers").join(DEFAULT_DB_FILE)
        );
    }

    #[test]
    fn upsert_paper_persists_round_trip_record() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let paper = sample_paper("embedding ready");

        let stored = db.upsert_paper(&paper).expect("upsert paper");

        assert_eq!(stored.file_id, paper.file_id);
        assert_eq!(stored.llm_ready_text, paper.llm_ready_text);
        assert_eq!(
            db.get_paper(&paper.file_id)
                .expect("get paper")
                .expect("stored paper"),
            stored
        );
    }

    #[tokio::test]
    async fn sync_embeddings_is_idempotent_for_unchanged_text() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let paper = sample_paper("embedding ready");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();

        let first = db
            .sync_embeddings(&[paper.clone()], &client, &model_id)
            .await
            .expect("first sync");
        let second = db
            .sync_embeddings(&[paper.clone()], &client, &model_id)
            .await
            .expect("second sync");

        assert_eq!(first.embeddings_upserted, 1);
        assert_eq!(second.embeddings_upserted, 0);
        assert_eq!(second.embeddings_skipped, 1);
        assert_eq!(*client.calls.lock().expect("calls lock"), 1);

        let stored = db
            .get_embedding(&paper.file_id, &model_id.provider, model_id.storage_model())
            .expect("get embedding")
            .expect("stored embedding");
        assert_eq!(stored.dimensions, 2);
    }

    #[tokio::test]
    async fn sync_embeddings_rewrites_stale_rows_when_text_changes() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let original = sample_paper("first text");
        let updated = sample_paper("second text");

        db.sync_embeddings(&[original.clone()], &client, &model_id)
            .await
            .expect("first sync");
        db.sync_embeddings(&[updated.clone()], &client, &model_id)
            .await
            .expect("second sync");

        assert_eq!(*client.calls.lock().expect("calls lock"), 2);
        let stored = db
            .get_embedding(
                &updated.file_id,
                &model_id.provider,
                model_id.storage_model(),
            )
            .expect("get embedding")
            .expect("stored embedding");
        assert_eq!(stored.embedding, vec![1.0, 0.0]);
    }

    #[tokio::test]
    async fn sync_prepared_papers_makes_no_requests_on_second_unchanged_run() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let paper = sample_prepared_paper(
            "graph intro\n\nvision section",
            &["graph intro", "vision section"],
        );

        let first = db
            .sync_prepared_papers(&[paper.clone()], &client, &model_id, 16)
            .await
            .expect("first prepared sync");
        let second = db
            .sync_prepared_papers(&[paper], &client, &model_id, 16)
            .await
            .expect("second prepared sync");

        assert_eq!(first.embeddings_upserted, 1);
        assert_eq!(first.chunks_upserted, 2);
        assert_eq!(second.embeddings_upserted, 0);
        assert_eq!(second.embeddings_skipped, 1);
        assert_eq!(second.chunks_upserted, 0);
        assert_eq!(second.chunks_reused, 2);
        assert!(second.metrics.is_none());
        assert_eq!(*client.calls.lock().expect("calls lock"), 1);
        assert_eq!(
            client.requests.lock().expect("requests lock").as_slice(),
            &[vec![
                "graph intro".to_string(),
                "vision section".to_string()
            ]]
        );
    }

    #[tokio::test]
    async fn sync_prepared_papers_reports_chunk_progress_for_pending_batches() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let paper = sample_prepared_paper(
            "graph intro\n\nvision section",
            &["graph intro", "vision section"],
        );
        let mut updates = Vec::new();

        db.sync_prepared_papers_with_progress(&[paper], &client, &model_id, 1, |update| {
            updates.push(update);
        })
        .await
        .expect("prepared sync with progress");

        assert_eq!(
            updates,
            vec![
                ChunkSyncProgressUpdate::Started { total_chunks: 2 },
                ChunkSyncProgressUpdate::Advanced { delta: 1 },
                ChunkSyncProgressUpdate::Advanced { delta: 1 },
                ChunkSyncProgressUpdate::Finished,
            ]
        );
    }

    #[tokio::test]
    async fn sync_prepared_papers_detects_small_source_pdf_change() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let original = sample_prepared_paper(
            "graph intro\n\nvision section",
            &["graph intro", "vision section"],
        );
        let updated = sample_prepared_paper(
            "graph intro\n\nvision revised",
            &["graph intro", "vision revised"],
        );
        let original_content_hash = db
            .upsert_paper(&original.paper)
            .expect("store original paper row")
            .content_hash;

        let first = db
            .sync_prepared_papers(&[original.clone()], &client, &model_id, 16)
            .await
            .expect("first prepared sync");
        let second = db
            .sync_prepared_papers(&[updated.clone()], &client, &model_id, 16)
            .await
            .expect("second prepared sync");
        let updated_paper = db
            .get_paper(&updated.paper.file_id)
            .expect("get updated paper")
            .expect("updated paper row");

        assert_eq!(first.chunks_upserted, 2);
        assert_eq!(second.chunks_reused, 1);
        assert_eq!(second.chunks_upserted, 1);
        assert_eq!(second.embeddings_upserted, 1);
        assert_ne!(updated_paper.content_hash, original_content_hash);
        assert_eq!(*client.calls.lock().expect("calls lock"), 2);
        assert_eq!(
            client.requests.lock().expect("requests lock").as_slice(),
            &[
                vec!["graph intro".to_string(), "vision section".to_string()],
                vec!["vision revised".to_string()],
            ]
        );

        let stored_chunks = db
            .get_embedding_chunks(
                &updated.paper.file_id,
                &model_id.provider,
                model_id.storage_model(),
            )
            .expect("get stored chunks");
        assert_eq!(stored_chunks.len(), 2);
        assert_eq!(stored_chunks[0].embedding, vector_for_input("graph intro"));
        assert_eq!(
            stored_chunks[1].embedding,
            vector_for_input("vision revised")
        );
    }

    #[tokio::test]
    async fn sync_reference_set_skips_unchanged_manifest() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let reference_set = ReferenceSetInput {
            set_id: "demo".to_string(),
            manifest_path: PathBuf::from("assets/testsets/demo.toml"),
            manifest_fingerprint: "abc123".to_string(),
            papers: vec![ReferencePaperInput {
                paper_id: "paper-a".to_string(),
                title: "Graph paper".to_string(),
                category: "Computer Science".to_string(),
                subcategory: "cs.LG".to_string(),
                abstract_excerpt: "Graph neural networks".to_string(),
                embedding_text: "graph neural networks".to_string(),
            }],
        };

        let first = db
            .sync_reference_set(&reference_set, &client, &model_id, false)
            .await
            .expect("first index");
        let second = db
            .sync_reference_set(&reference_set, &client, &model_id, false)
            .await
            .expect("second index");

        assert_eq!(first.papers_indexed, 1);
        assert!(second.skipped);
        assert_eq!(*client.calls.lock().expect("calls lock"), 1);
    }

    #[tokio::test]
    async fn sync_prepared_reference_set_rebuilds_missing_chunk_rows() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let reference_set =
            sample_prepared_reference_set("abc123", &["category graph", "vision abstract"]);

        db.sync_prepared_reference_set(&reference_set, &client, &model_id, false, 16)
            .await
            .expect("initial prepared reference sync");
        db.conn
            .execute("DELETE FROM reference_embedding_chunks", [])
            .expect("delete chunk rows");

        let rebuilt = db
            .sync_prepared_reference_set(&reference_set, &client, &model_id, false, 16)
            .await
            .expect("rebuilt prepared reference sync");

        assert!(!rebuilt.skipped);
        assert_eq!(rebuilt.embeddings_upserted, 1);
        assert_eq!(rebuilt.chunks_upserted, 2);
        assert_eq!(*client.calls.lock().expect("calls lock"), 2);
    }

    #[tokio::test]
    async fn nearest_reference_matches_returns_top_cosine_hits() {
        let dir = tempdir().expect("tempdir");
        let db = PaperDb::open(dir.path().join("paper-db.duckdb")).expect("open db");
        let client = StubEmbeddingClient::default();
        let model_id = sample_model_id();
        let reference_set = ReferenceSetInput {
            set_id: "demo".to_string(),
            manifest_path: PathBuf::from("assets/testsets/demo.toml"),
            manifest_fingerprint: "fingerprint".to_string(),
            papers: vec![
                ReferencePaperInput {
                    paper_id: "graph-paper".to_string(),
                    title: "Graph paper".to_string(),
                    category: "Computer Science".to_string(),
                    subcategory: "cs.LG".to_string(),
                    abstract_excerpt: "graph methods".to_string(),
                    embedding_text: "graph learning".to_string(),
                },
                ReferencePaperInput {
                    paper_id: "vision-paper".to_string(),
                    title: "Vision paper".to_string(),
                    category: "Computer Science".to_string(),
                    subcategory: "cs.CV".to_string(),
                    abstract_excerpt: "vision methods".to_string(),
                    embedding_text: "vision transformer".to_string(),
                },
            ],
        };

        db.sync_reference_set(&reference_set, &client, &model_id, true)
            .await
            .expect("index reference set");

        let matches = db
            .nearest_reference_matches(&model_id, &[0.9, 0.1], 1)
            .expect("nearest matches");

        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].paper_id, "graph-paper");
        assert!(matches[0].similarity > 0.9);
    }
}
