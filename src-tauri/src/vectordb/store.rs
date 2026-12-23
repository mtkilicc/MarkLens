use super::chunker::{chunk_markdown, DocChunk};
use super::embedder::{
    cosine_similarity_bytes, floats_to_bytes, EmbedderConfig, FolderRule,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexingState {
    pub active: bool,
    pub pid: u32,
    pub phase: String,
    pub indexed: usize,
    pub skipped: usize,
    pub total: usize,
    pub heartbeat_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResult {
    pub path: String,
    pub file_name: String,
    pub title: String,
    pub heading: String,
    pub start_line: usize,
    pub end_line: usize,
    pub snippet: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub score: f32,
    pub semantic_score: f32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub duplicate_count: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    Hybrid,
    Exact,
    Semantic,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchFilter {
    pub folder: Option<String>,
    pub collection: Option<String>,
    pub tag: Option<String>,
    pub extension: Option<String>,
    #[serde(default)]
    pub include_content: bool,
    #[serde(default)]
    pub include_isolated: bool,
    #[serde(default)]
    pub mode: SearchMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSummary {
    pub path: String,
    pub file_name: String,
    pub title: String,
    pub tags: Vec<String>,
    pub chunk_count: usize,
    pub mtime: i64,
    pub indexed_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TagCount {
    pub tag: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RelatedDoc {
    pub path: String,
    pub file_name: String,
    pub title: String,
    pub score: f32,
    pub heading: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoreStats {
    pub db_path: String,
    #[serde(default)]
    pub db_size_bytes: u64,
    pub document_count: usize,
    #[serde(default)]
    pub unique_document_count: usize,
    #[serde(default)]
    pub stale_document_count: usize,
    #[serde(default)]
    pub active_model: String,
    pub chunk_count: usize,
    pub folders: Vec<String>,
    pub folder_rules: Vec<FolderRule>,
    #[serde(default)]
    pub standalone_files: Vec<String>,
    pub config: EmbedderConfig,
}

pub struct VectorStore {
    conn: Connection,
    db_path: PathBuf,
}

impl VectorStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(db_path).map_err(|e| format!("SQLite open failed: {e}"))?;
        let store = Self {
            conn,
            db_path: db_path.to_path_buf(),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<(), String> {
        self.conn
            .execute_batch(
                "
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;
                PRAGMA busy_timeout = 5000;
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    path TEXT PRIMARY KEY,
                    mtime INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    indexed_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_path TEXT NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    heading TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    model_id TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_model ON chunks(model_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_path UNINDEXED,
                    heading,
                    text,
                    tokenize = 'unicode61'
                );
                ",
            )
            .map_err(|e| format!("SQLite schema init failed: {e}"))
    }

    pub fn get_setting(&self, key: &str) -> Option<String> {
        self.conn
            .query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| r.get(0))
            .optional()
            .ok()
            .flatten()
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT INTO settings(key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn get_config(&self) -> EmbedderConfig {
        let Some(raw) = self.get_setting("embedder_config") else {
            return EmbedderConfig::default();
        };
        let legacy_hash = raw.contains("fast_local_hash");
        let mut cfg = serde_json::from_str::<EmbedderConfig>(&raw).unwrap_or_default();
        let mut migrated = false;
        if legacy_hash {
            migrated = true;
            if cfg.provider == super::embedder::EmbedderProvider::OnnxMultilingual
                && cfg.model_name.trim() == "text-embedding-3-small"
            {
                cfg.model_name.clear();
            }
        }
        if migrated {
            let _ = self.set_config(&cfg);
        }
        cfg
    }

    pub fn set_config(&self, cfg: &EmbedderConfig) -> Result<(), String> {
        let json = serde_json::to_string(cfg).map_err(|e| e.to_string())?;
        self.set_setting("embedder_config", &json)
    }

    pub fn get_folder_rules(&self) -> Vec<FolderRule> {
        let Some(raw) = self.get_setting("indexed_folders") else {
            return Vec::new();
        };
        if let Ok(rules) = serde_json::from_str::<Vec<FolderRule>>(&raw) {
            return rules;
        }
        // Backward-compatible migration from legacy Vec<String>
        if let Ok(legacy) = serde_json::from_str::<Vec<String>>(&raw) {
            let migrated: Vec<FolderRule> = legacy.into_iter().map(FolderRule::new).collect();
            let _ = self.set_folder_rules(&migrated);
            return migrated;
        }
        Vec::new()
    }

    pub fn set_folder_rules(&self, rules: &[FolderRule]) -> Result<(), String> {
        let json = serde_json::to_string(rules).map_err(|e| e.to_string())?;
        self.set_setting("indexed_folders", &json)
    }

    pub fn get_folders(&self) -> Vec<String> {
        self.get_folder_rules().into_iter().map(|r| r.path).collect()
    }

    pub fn set_folders(&self, folders: &[String]) -> Result<(), String> {
        let rules: Vec<FolderRule> = folders.iter().cloned().map(FolderRule::new).collect();
        self.set_folder_rules(&rules)
    }

    pub fn get_standalone_files(&self) -> Vec<String> {
        self.get_setting("standalone_files")
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
            .unwrap_or_default()
    }

    pub fn set_standalone_files(&self, files: &[String]) -> Result<(), String> {
        let json = serde_json::to_string(files).map_err(|e| e.to_string())?;
        self.set_setting("standalone_files", &json)
    }

    pub fn db_size_bytes(&self) -> u64 {
        let mut total = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        for suffix in ["-wal", "-shm"] {
            let mut os = self.db_path.as_os_str().to_os_string();
            os.push(suffix);
            total += std::fs::metadata(PathBuf::from(os))
                .map(|m| m.len())
                .unwrap_or(0);
        }
        total
    }

    pub fn compact(&self) -> Result<u64, String> {
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        self.conn
            .execute_batch("VACUUM;")
            .map_err(|e| format!("SQLite compact (VACUUM) failed: {e}"))?;
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        Ok(self.db_size_bytes())
    }

    pub fn set_indexing_state(&self, st: &IndexingState) -> Result<(), String> {
        let json = serde_json::to_string(st).map_err(|e| e.to_string())?;
        self.set_setting("indexing_state", &json)
    }

    pub fn clear_indexing_state(&self, pid: u32) {
        if let Some(raw) = self.get_setting("indexing_state") {
            if let Ok(mut cur) = serde_json::from_str::<IndexingState>(&raw) {
                if pid == 0 || cur.pid == pid {
                    cur.active = false;
                    cur.phase = "idle".to_string();
                    cur.heartbeat_ms = now_millis();
                    let _ = self.set_indexing_state(&cur);
                }
            }
        }
    }

    pub fn get_active_indexing_state(&self) -> Option<IndexingState> {
        let raw = self.get_setting("indexing_state")?;
        let st = serde_json::from_str::<IndexingState>(&raw).ok()?;
        if st.active && now_millis().saturating_sub(st.heartbeat_ms) <= 20_000 {
            Some(st)
        } else {
            None
        }
    }

    pub fn find_embeddings_by_content_hash(
        &self,
        content_hash: &str,
        model_id: &str,
        expected_chunks: usize,
    ) -> Option<Vec<Vec<f32>>> {
        if expected_chunks == 0 {
            return None;
        }
        let donor_path: String = self
            .conn
            .query_row(
                "SELECT d.path FROM documents d
                 WHERE d.content_hash = ?1
                   AND EXISTS (SELECT 1 FROM chunks c WHERE c.doc_path = d.path AND c.model_id = ?2)
                 LIMIT 1",
                params![content_hash, model_id],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()?;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT embedding FROM chunks
                 WHERE doc_path = ?1 AND model_id = ?2
                 ORDER BY chunk_index ASC",
            )
            .ok()?;
        let vecs: Vec<Vec<f32>> = stmt
            .query_map(params![donor_path, model_id], |r| r.get::<_, Vec<u8>>(0))
            .ok()?
            .flatten()
            .map(|blob| super::embedder::bytes_to_floats(&blob))
            .collect();
        if vecs.len() == expected_chunks {
            Some(vecs)
        } else {
            None
        }
    }

    pub fn prune_stale_model_chunks(&mut self, active_model_id: &str) -> Result<usize, String> {
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        tx.execute(
            "DELETE FROM chunks_fts WHERE CAST(chunk_id AS INTEGER) IN (SELECT id FROM chunks WHERE model_id != ?1)",
            [active_model_id],
        )
        .map_err(|e| e.to_string())?;
        let deleted = tx
            .execute("DELETE FROM chunks WHERE model_id != ?1", [active_model_id])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;
        Ok(deleted)
    }

    pub fn stats(&self) -> StoreStats {
        let config = self.get_config();
        let active_model = config.model_id();
        let doc_count: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM documents", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        let unique_doc_count: usize = self
            .conn
            .query_row("SELECT COUNT(DISTINCT content_hash) FROM documents", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        let stale_doc_count: usize = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM documents d
                 WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.doc_path = d.path AND c.model_id = ?1)",
                [&active_model],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize;
        let chunk_count: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        let folder_rules = self.get_folder_rules();
        let folders = folder_rules.iter().map(|r| r.path.clone()).collect();
        let standalone_files = self.get_standalone_files();
        StoreStats {
            db_path: self.db_path.to_string_lossy().to_string(),
            db_size_bytes: self.db_size_bytes(),
            document_count: doc_count,
            unique_document_count: unique_doc_count,
            stale_document_count: stale_doc_count,
            active_model,
            chunk_count,
            folders,
            folder_rules,
            standalone_files,
            config,
        }
    }

    /// Check whether a file needs re-indexing for the given model_id.
    pub fn needs_reindex(&self, path: &str, mtime: i64, content_hash: &str, model_id: &str) -> bool {
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT mtime, content_hash FROM documents WHERE path = ?1",
                [path],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()
            .flatten();
        let Some((old_mtime, old_hash)) = row else {
            return true;
        };
        if old_mtime != mtime || old_hash != content_hash {
            return true;
        }
        let matching_chunks: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM chunks WHERE doc_path = ?1 AND model_id = ?2",
                params![path, model_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        matching_chunks == 0
    }

    pub fn prepare_document_chunks(raw: &str, path: &Path) -> (String, String, Vec<String>, Vec<DocChunk>) {
        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Document");
        let parsed = chunk_markdown(raw, fallback_title);
        let hash = sha256_hex(raw);
        (hash, parsed.title, parsed.tags, parsed.chunks)
    }

    pub fn upsert_document(
        &mut self,
        path: &str,
        mtime: i64,
        content_hash: &str,
        title: &str,
        tags: &[String],
        chunks: &[DocChunk],
        embeddings: &[Vec<f32>],
        model_id: &str,
    ) -> Result<(), String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let tags_json = serde_json::to_string(tags).unwrap_or_else(|_| "[]".to_string());

        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        // Remove previous chunks from FTS + chunks table
        tx.execute("DELETE FROM chunks_fts WHERE doc_path = ?1", [path])
            .map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM chunks WHERE doc_path = ?1", [path])
            .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO documents(path, mtime, content_hash, title, tags_json, indexed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET
               mtime = excluded.mtime,
               content_hash = excluded.content_hash,
               title = excluded.title,
               tags_json = excluded.tags_json,
               indexed_at = excluded.indexed_at",
            params![path, mtime, content_hash, title, tags_json, now],
        )
        .map_err(|e| e.to_string())?;

        for (chunk, emb) in chunks.iter().zip(embeddings.iter()) {
            let blob = floats_to_bytes(emb);
            let dim = emb.len() as i64;
            tx.execute(
                "INSERT INTO chunks(doc_path, chunk_index, heading, start_line, end_line, text, embedding, dim, model_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    path,
                    chunk.chunk_index as i64,
                    chunk.heading,
                    chunk.start_line as i64,
                    chunk.end_line as i64,
                    chunk.text,
                    blob,
                    dim,
                    model_id
                ],
            )
            .map_err(|e| e.to_string())?;
            let cid = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO chunks_fts(chunk_id, doc_path, heading, text) VALUES (?1, ?2, ?3, ?4)",
                params![cid, path, chunk.heading, chunk.text],
            )
            .map_err(|e| e.to_string())?;
        }

        tx.commit().map_err(|e| e.to_string())
    }

    pub fn prune_missing_documents(&mut self, valid_paths: &HashSet<String>) -> Result<usize, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM documents")
            .map_err(|e| e.to_string())?;
        let existing: Vec<String> = stmt
            .query_map([], |r| r.get(0))
            .map_err(|e| e.to_string())?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);

        let mut removed = 0usize;
        for p in existing {
            if !valid_paths.contains(&p) {
                self.remove_document(&p)?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn remove_document(&mut self, path: &str) -> Result<(), String> {
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM chunks_fts WHERE doc_path = ?1", [path])
            .map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM documents WHERE path = ?1", [path])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    pub fn remove_documents_under_prefix(&mut self, prefix: &str) -> Result<usize, String> {
        let norm_prefix = prefix.trim_end_matches(['/', '\\']);
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM documents")
            .map_err(|e| e.to_string())?;
        let existing: Vec<String> = stmt
            .query_map([], |r| r.get(0))
            .map_err(|e| e.to_string())?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);

        let mut removed = 0usize;
        for p in existing {
            if path_matches_prefix(&p, norm_prefix) {
                self.remove_document(&p)?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Preload `(mtime, content_hash)` for all documents already indexed with `model_id`
    /// so incremental reindex can skip unchanged files without reading them from disk.
    pub fn get_indexed_mtimes(&self, model_id: &str) -> HashMap<String, (i64, String)> {
        let mut out = HashMap::new();
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT d.path, d.mtime, d.content_hash
             FROM documents d
             WHERE EXISTS (SELECT 1 FROM chunks c WHERE c.doc_path = d.path AND c.model_id = ?1)",
        ) else {
            return out;
        };
        if let Ok(rows) = stmt.query_map([model_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
            ))
        }) {
            for (p, m, h) in rows.flatten() {
                out.insert(p, (m, h));
            }
        }
        out
    }

    pub fn touch_document_mtime(&self, path: &str, mtime: i64) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE documents SET mtime = ?2 WHERE path = ?1",
                params![path, mtime],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Hybrid Search: SQLite FTS5 BM25 + exact cosine similarity fused with RRF,
    /// canonical deduplication (non-archive & newest preferred), and isolated-folder filtering.
    pub fn hybrid_search(
        &self,
        query: &str,
        query_vec: &[f32],
        model_id: &str,
        top_k: usize,
    ) -> Result<Vec<SearchResult>, String> {
        self.hybrid_search_filtered(
            query,
            query_vec,
            model_id,
            top_k,
            &SearchFilter::default(),
            None,
            &[],
        )
    }

    pub fn hybrid_search_filtered(
        &self,
        query: &str,
        query_vec: &[f32],
        model_id: &str,
        top_k: usize,
        filter: &SearchFilter,
        allowed_prefixes: Option<&[String]>,
        excluded_prefixes: &[String],
    ) -> Result<Vec<SearchResult>, String> {
        let k_rrf = 60.0f32;
        if let Some(prefixes) = allowed_prefixes {
            if prefixes.is_empty() {
                return Ok(Vec::new());
            }
        }
        let pool = (top_k.max(1) * 8).max(80);

        let mut chunk_meta: HashMap<i64, ChunkRow> = HashMap::new();
        let mut scores: HashMap<i64, f32> = HashMap::new();
        let mut sem_scores: HashMap<i64, f32> = HashMap::new();

        // 1. Exact mode: instant FTS5 AND / quoted-phrase query (skips vector scan completely)
        if filter.mode == SearchMode::Exact {
            let fts_exact = build_fts_exact_query(query);
            if !fts_exact.is_empty() {
                let exact_hits = self.run_fts_query(&fts_exact, filter, allowed_prefixes, excluded_prefixes, pool);
                for (rank, (id, bm25_score, chunk)) in exact_hits.into_iter().enumerate() {
                    if rank >= pool {
                        break;
                    }
                    let rank_score = (-bm25_score).max(0.01) as f32;
                    scores.insert(id, rank_score);
                    chunk_meta.entry(id).or_insert(chunk);
                }
            }
        } else {
            // 2. Zero-alloc vector similarity scan (used by Semantic and Hybrid)
            let mut vec_hits: Vec<(i64, f32, ChunkRow)> = Vec::new();
            if !query_vec.is_empty() {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT c.id, c.doc_path, d.title, d.tags_json, d.content_hash, d.mtime,
                                c.heading, c.start_line, c.end_line, c.text, c.embedding
                         FROM chunks c
                         JOIN documents d ON d.path = c.doc_path
                         WHERE c.model_id = ?1",
                    )
                    .map_err(|e| e.to_string())?;
                let rows = stmt
                    .query_map([model_id], |r| {
                        let id: i64 = r.get(0)?;
                        let doc_path: String = r.get(1)?;
                        let tags_json: String = r.get(3)?;
                        let blob: Vec<u8> = r.get(10)?;
                        Ok((
                            id,
                            ChunkRow {
                                doc_path,
                                title: r.get(2)?,
                                tags: parse_tags_json(&tags_json),
                                content_hash: r.get(4)?,
                                mtime: r.get(5)?,
                                heading: r.get(6)?,
                                start_line: r.get::<_, i64>(7)? as usize,
                                end_line: r.get::<_, i64>(8)? as usize,
                                text: r.get(9)?,
                            },
                            blob,
                        ))
                    })
                    .map_err(|e| e.to_string())?;

                for row in rows.flatten() {
                    let (id, chunk, blob) = row;
                    if !matches_doc_filter(&chunk.doc_path, &chunk.tags, filter, allowed_prefixes, excluded_prefixes) {
                        continue;
                    }
                    let sim = cosine_similarity_bytes(query_vec, &blob);
                    if sim > 0.02 {
                        vec_hits.push((id, sim, chunk));
                    }
                }
            }
            vec_hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            if filter.mode == SearchMode::Semantic {
                for (id, sim, row) in vec_hits.into_iter().take(pool) {
                    if sim > 0.03 {
                        scores.insert(id, sim);
                        sem_scores.insert(id, sim);
                        chunk_meta.insert(id, row);
                    }
                }
            } else {
                // Hybrid: neural-weighted vector RRF + exact AND boost + stopword-filtered OR boost
                for (rank, (id, sim, row)) in vec_hits.into_iter().take(pool).enumerate() {
                    let bonus = (sim - 0.65).max(0.0) * 0.04;
                    *scores.entry(id).or_insert(0.0) += 1.8 / (k_rrf + (rank as f32) + 1.0) + bonus;
                    sem_scores.insert(id, sim);
                    chunk_meta.insert(id, row);
                }

                let fts_exact = build_fts_exact_query(query);
                if !fts_exact.is_empty() {
                    let exact_hits = self.run_fts_query(&fts_exact, filter, allowed_prefixes, excluded_prefixes, pool);
                    for (rank, (id, _, chunk)) in exact_hits.into_iter().take(pool).enumerate() {
                        *scores.entry(id).or_insert(0.0) += 1.4 / (k_rrf + (rank as f32) + 1.0);
                        chunk_meta.entry(id).or_insert(chunk);
                    }
                }

                let fts_or = build_fts_query(query);
                if !fts_or.is_empty() && fts_or != fts_exact {
                    let or_hits = self.run_fts_query(&fts_or, filter, allowed_prefixes, excluded_prefixes, pool);
                    for (rank, (id, _, chunk)) in or_hits.into_iter().take(pool).enumerate() {
                        *scores.entry(id).or_insert(0.0) += 0.45 / (k_rrf + (rank as f32) + 1.0);
                        chunk_meta.entry(id).or_insert(chunk);
                    }
                }
            }
        }

        // 3. Apply archive demotion (unless explicitly scoped into archive) & recency tie-breaker
        let explicit_archive = filter.folder.as_deref().map(is_archive_path).unwrap_or(false);
        let (min_mtime, max_mtime) = chunk_meta.values().fold((i64::MAX, i64::MIN), |(mn, mx), r| {
            (mn.min(r.mtime), mx.max(r.mtime))
        });
        let mtime_span = if max_mtime > min_mtime {
            (max_mtime - min_mtime) as f32
        } else {
            0.0
        };

        struct Candidate {
            id: i64,
            score: f32,
            raw_score: f32,
            sem: f32,
            row: ChunkRow,
            is_archive: bool,
            chunk_fp: String,
        }

        let mut candidates: Vec<Candidate> = Vec::with_capacity(scores.len());
        for (id, raw_score) in scores {
            if let Some(row) = chunk_meta.remove(&id) {
                let is_arch = is_archive_path(&row.doc_path);
                let mut adj = raw_score;
                if !explicit_archive && is_arch {
                    adj *= 0.82;
                }
                if mtime_span > 0.0 {
                    let norm = ((row.mtime - min_mtime) as f32 / mtime_span).clamp(0.0, 1.0);
                    adj *= 1.0 + 0.04 * norm;
                }
                let sem = sem_scores.get(&id).copied().unwrap_or(0.0);
                let chunk_fp = normalized_chunk_fingerprint(&row.text);
                candidates.push(Candidate {
                    id,
                    score: adj,
                    raw_score,
                    sem,
                    row,
                    is_archive: is_arch,
                    chunk_fp,
                });
            }
        }

        // 4. Deduplicate identical files (content_hash) and identical chunk text (chunk_fp).
        //    Winner prefers non-archive > newest mtime > highest score > shortest path.
        let mut group_idx: HashMap<String, usize> = HashMap::new();
        let mut groups: Vec<(Candidate, f32, HashSet<String>)> = Vec::new();
        for cand in candidates {
            let hash_key = format!("h:{}", cand.row.content_hash);
            let fp_key = format!("c:{}", cand.chunk_fp);
            let existing = group_idx
                .get(&fp_key)
                .copied()
                .or_else(|| group_idx.get(&hash_key).copied());
            if let Some(idx) = existing {
                let (best, best_raw, paths) = &mut groups[idx];
                paths.insert(cand.row.doc_path.clone());
                let cand_better_canon = match (cand.is_archive, best.is_archive) {
                    (false, true) => true,
                    (true, false) => false,
                    _ => match cand.row.mtime.cmp(&best.row.mtime) {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Less => false,
                        std::cmp::Ordering::Equal => {
                            if (cand.score - best.score).abs() > 1e-6 {
                                cand.score > best.score
                            } else {
                                cand.row.doc_path.len() < best.row.doc_path.len()
                            }
                        }
                    },
                };
                if cand.raw_score > *best_raw {
                    *best_raw = cand.raw_score;
                }
                if cand.score > best.score {
                    best.score = cand.score;
                }
                if cand_better_canon {
                    let keep_score = best.score.max(cand.score);
                    let keep_sem = best.sem.max(cand.sem);
                    *best = cand;
                    best.score = keep_score;
                    best.sem = keep_sem;
                }
                group_idx.insert(hash_key, idx);
                group_idx.insert(fp_key, idx);
            } else {
                let idx = groups.len();
                let mut paths = HashSet::new();
                paths.insert(cand.row.doc_path.clone());
                let raw = cand.raw_score;
                group_idx.insert(hash_key, idx);
                group_idx.insert(fp_key, idx);
                groups.push((cand, raw, paths));
            }
        }

        // Re-apply archive penalty relative to winner so active copy outranks archive-only groups cleanly
        let mut deduped: Vec<(Candidate, usize)> = groups
            .into_iter()
            .map(|(mut c, best_raw, paths)| {
                let dup_count = paths.len().saturating_sub(1);
                let mut final_score = best_raw;
                if !explicit_archive && c.is_archive {
                    final_score *= 0.82;
                }
                if mtime_span > 0.0 {
                    let norm = ((c.row.mtime - min_mtime) as f32 / mtime_span).clamp(0.0, 1.0);
                    final_score *= 1.0 + 0.04 * norm;
                }
                c.score = final_score;
                let _ = c.id;
                (c, dup_count)
            })
            .collect();
        deduped.sort_by(|a, b| b.0.score.partial_cmp(&a.0.score).unwrap_or(std::cmp::Ordering::Equal));

        // 5. Enforce per-document diversity (max 2 chunks per doc while filling top_k)
        let mut selected: Vec<(Candidate, usize)> = Vec::with_capacity(top_k);
        let mut overflow: Vec<(Candidate, usize)> = Vec::new();
        let mut per_doc: HashMap<String, usize> = HashMap::new();
        for item in deduped {
            let cnt = per_doc.entry(item.0.row.doc_path.clone()).or_insert(0);
            if *cnt < 2 && selected.len() < top_k {
                *cnt += 1;
                selected.push(item);
            } else {
                overflow.push(item);
            }
        }
        for item in overflow {
            if selected.len() >= top_k {
                break;
            }
            selected.push(item);
        }

        let mut out = Vec::with_capacity(selected.len());
        for (cand, duplicate_count) in selected {
            let row = cand.row;
            let file_name = Path::new(&row.doc_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&row.doc_path)
                .to_string();
            let snippet = make_snippet(&row.text, query);
            let text = if filter.include_content {
                Some(row.text)
            } else {
                None
            };
            out.push(SearchResult {
                path: row.doc_path,
                file_name,
                title: row.title,
                heading: row.heading,
                start_line: row.start_line,
                end_line: row.end_line,
                snippet,
                text,
                tags: row.tags,
                score: cand.score,
                semantic_score: cand.sem,
                duplicate_count,
            });
        }
        Ok(out)
    }

    fn run_fts_query(
        &self,
        fts_query: &str,
        filter: &SearchFilter,
        allowed_prefixes: Option<&[String]>,
        excluded_prefixes: &[String],
        limit: usize,
    ) -> Vec<(i64, f64, ChunkRow)> {
        let mut out = Vec::new();
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT CAST(f.chunk_id AS INTEGER), bm25(chunks_fts) AS rank_score,
                    c.doc_path, d.title, d.tags_json, d.content_hash, d.mtime,
                    c.heading, c.start_line, c.end_line, c.text
             FROM chunks_fts f
             JOIN chunks c ON c.id = CAST(f.chunk_id AS INTEGER)
             JOIN documents d ON d.path = c.doc_path
             WHERE chunks_fts MATCH ?1
             ORDER BY rank_score
             LIMIT ?2",
        ) else {
            return out;
        };
        if let Ok(rows) = stmt.query_map(params![fts_query, limit as i64], |r| {
            let doc_path: String = r.get(2)?;
            let tags_json: String = r.get(4)?;
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, f64>(1)?,
                ChunkRow {
                    doc_path,
                    title: r.get(3)?,
                    tags: parse_tags_json(&tags_json),
                    content_hash: r.get(5)?,
                    mtime: r.get(6)?,
                    heading: r.get(7)?,
                    start_line: r.get::<_, i64>(8)? as usize,
                    end_line: r.get::<_, i64>(9)? as usize,
                    text: r.get(10)?,
                },
            ))
        }) {
            for (id, bm25, chunk) in rows.flatten() {
                if matches_doc_filter(&chunk.doc_path, &chunk.tags, filter, allowed_prefixes, excluded_prefixes) {
                    out.push((id, bm25, chunk));
                }
            }
        }
        out
    }

    pub fn related_documents(
        &self,
        active_path: &str,
        fallback_vec: Option<&[f32]>,
        model_id: &str,
        top_k: usize,
    ) -> Result<Vec<RelatedDoc>, String> {
        self.related_documents_filtered(
            active_path,
            fallback_vec,
            model_id,
            top_k,
            &SearchFilter::default(),
            None,
            &[],
        )
    }

    pub fn related_documents_filtered(
        &self,
        active_path: &str,
        fallback_vec: Option<&[f32]>,
        model_id: &str,
        top_k: usize,
        filter: &SearchFilter,
        allowed_prefixes: Option<&[String]>,
        excluded_prefixes: &[String],
    ) -> Result<Vec<RelatedDoc>, String> {
        if let Some(prefixes) = allowed_prefixes {
            if prefixes.is_empty() {
                return Ok(Vec::new());
            }
        }
        // Lookup active doc content_hash so identical duplicates are excluded from Related
        let active_hash: Option<String> = if !active_path.is_empty() {
            self.conn
                .query_row(
                    "SELECT content_hash FROM documents WHERE path = ?1",
                    [active_path],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
        } else {
            None
        };

        // Compute centroid of active document's chunks if indexed
        let mut active_vecs: Vec<Vec<f32>> = Vec::new();
        if !active_path.is_empty() {
            let mut stmt = self
                .conn
                .prepare("SELECT embedding FROM chunks WHERE doc_path = ?1 AND model_id = ?2")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![active_path, model_id], |r| r.get::<_, Vec<u8>>(0))
                .map_err(|e| e.to_string())?;
            for blob in rows.flatten() {
                active_vecs.push(super::embedder::bytes_to_floats(&blob));
            }
        }

        let query_vec: Vec<f32> = if !active_vecs.is_empty() {
            let dim = active_vecs[0].len();
            let mut centroid = vec![0.0f32; dim];
            for v in &active_vecs {
                if v.len() == dim {
                    for (i, x) in v.iter().enumerate() {
                        centroid[i] += x;
                    }
                }
            }
            super::embedder::l2_normalize(centroid)
        } else if let Some(fv) = fallback_vec {
            fv.to_vec()
        } else {
            return Ok(Vec::new());
        };

        // Best chunk per unique content_hash (prefer non-archive & newest mtime)
        let mut best_by_hash: HashMap<String, (f32, bool, i64, String, String, String)> = HashMap::new();
        {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT c.doc_path, d.title, d.tags_json, d.content_hash, d.mtime, c.heading, c.embedding
                     FROM chunks c
                     JOIN documents d ON d.path = c.doc_path
                     WHERE c.model_id = ?1 AND c.doc_path != ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![model_id, active_path], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, Vec<u8>>(6)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row in rows.flatten() {
                let (p, title, tags_json, content_hash, mtime, heading, blob) = row;
                if active_hash.as_deref() == Some(content_hash.as_str()) {
                    continue;
                }
                let tags = parse_tags_json(&tags_json);
                if !matches_doc_filter(&p, &tags, filter, allowed_prefixes, excluded_prefixes) {
                    continue;
                }
                let sim = cosine_similarity_bytes(&query_vec, &blob);
                if sim <= 0.05 {
                    continue;
                }
                let is_arch = is_archive_path(&p);
                match best_by_hash.get_mut(&content_hash) {
                    Some((prev_sim, prev_arch, prev_mtime, prev_p, prev_title, prev_heading)) => {
                        let better_canon = match (is_arch, *prev_arch) {
                            (false, true) => true,
                            (true, false) => false,
                            _ => mtime > *prev_mtime || (mtime == *prev_mtime && sim > *prev_sim),
                        };
                        if sim > *prev_sim {
                            *prev_sim = sim;
                        }
                        if better_canon {
                            *prev_arch = is_arch;
                            *prev_mtime = mtime;
                            *prev_p = p;
                            *prev_title = title;
                            *prev_heading = heading;
                        }
                    }
                    None => {
                        best_by_hash.insert(content_hash, (sim, is_arch, mtime, p, title, heading));
                    }
                }
            }
        }

        let explicit_archive = filter.folder.as_deref().map(is_archive_path).unwrap_or(false);
        let mut docs: Vec<RelatedDoc> = best_by_hash
            .into_values()
            .map(|(score, is_arch, _mtime, path, title, heading)| {
                let adj = if !explicit_archive && is_arch { score * 0.85 } else { score };
                let file_name = Path::new(&path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&path)
                    .to_string();
                RelatedDoc {
                    path,
                    file_name,
                    title,
                    score: adj,
                    heading,
                }
            })
            .collect();
        docs.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        docs.truncate(top_k);
        Ok(docs)
    }

    pub fn list_documents(
        &self,
        filter: &SearchFilter,
        allowed_prefixes: Option<&[String]>,
        excluded_prefixes: &[String],
        query_substr: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<DocumentSummary>, String> {
        if let Some(prefixes) = allowed_prefixes {
            if prefixes.is_empty() {
                return Ok(Vec::new());
            }
        }
        let q_lower = query_substr
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());

        let mut stmt = self
            .conn
            .prepare(
                "SELECT d.path, d.title, d.tags_json, d.mtime, d.indexed_at, COUNT(c.id) AS chunk_count
                 FROM documents d
                 LEFT JOIN chunks c ON c.doc_path = d.path
                 GROUP BY d.path
                 ORDER BY d.indexed_at DESC, d.path ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)? as usize,
                ))
            })
            .map_err(|e| e.to_string())?;

        let mut matched = Vec::new();
        for row in rows.flatten() {
            let (path, title, tags_json, mtime, indexed_at, chunk_count) = row;
            let tags = parse_tags_json(&tags_json);
            if !matches_doc_filter(&path, &tags, filter, allowed_prefixes, excluded_prefixes) {
                continue;
            }
            if let Some(ref ql) = q_lower {
                let p_low = path.to_lowercase();
                let t_low = title.to_lowercase();
                if !p_low.contains(ql) && !t_low.contains(ql) {
                    continue;
                }
            }
            let file_name = Path::new(&path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&path)
                .to_string();
            matched.push(DocumentSummary {
                path,
                file_name,
                title,
                tags,
                chunk_count,
                mtime,
                indexed_at,
            });
        }
        Ok(matched.into_iter().skip(offset).take(limit).collect())
    }

    pub fn list_tags(
        &self,
        filter: &SearchFilter,
        allowed_prefixes: Option<&[String]>,
        excluded_prefixes: &[String],
    ) -> Result<Vec<TagCount>, String> {
        if let Some(prefixes) = allowed_prefixes {
            if prefixes.is_empty() {
                return Ok(Vec::new());
            }
        }
        let mut stmt = self
            .conn
            .prepare("SELECT path, tags_json FROM documents")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .map_err(|e| e.to_string())?;

        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut display: HashMap<String, String> = HashMap::new();
        for row in rows.flatten() {
            let (path, tags_json) = row;
            let tags = parse_tags_json(&tags_json);
            if !matches_doc_filter(&path, &tags, filter, allowed_prefixes, excluded_prefixes) {
                continue;
            }
            let mut seen_in_doc = HashSet::new();
            for t in tags {
                let key = t.to_lowercase();
                if seen_in_doc.insert(key.clone()) {
                    *counts.entry(key.clone()).or_insert(0) += 1;
                    display.entry(key).or_insert(t);
                }
            }
        }
        let mut out: Vec<TagCount> = counts
            .into_iter()
            .map(|(k, count)| TagCount {
                tag: display.remove(&k).unwrap_or(k),
                count,
            })
            .collect();
        out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tag.cmp(&b.tag)));
        Ok(out)
    }

    pub fn is_indexed_document(&self, path: &str) -> bool {
        self.conn
            .query_row("SELECT 1 FROM documents WHERE path = ?1 LIMIT 1", [path], |_| Ok(true))
            .optional()
            .ok()
            .flatten()
            .unwrap_or(false)
    }
}

struct ChunkRow {
    doc_path: String,
    title: String,
    tags: Vec<String>,
    content_hash: String,
    mtime: i64,
    heading: String,
    start_line: usize,
    end_line: usize,
    text: String,
}

const ARCHIVE_SEGMENTS: &[&str] = &[
    "archive", "archives", "arsiv", "arşiv", "backup", "backups", "yedek",
    "old", "legacy", "deprecated", "obsolete", "trash", "history", ".history",
    "previous", "bak",
];

pub fn is_archive_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() <= 1 {
        return false;
    }
    parts[..parts.len() - 1]
        .iter()
        .any(|seg| ARCHIVE_SEGMENTS.contains(&seg.to_lowercase().as_str()))
}

pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn normalized_chunk_fingerprint(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len().min(512));
    for word in text.split_whitespace() {
        if !normalized.is_empty() {
            normalized.push(' ');
        }
        for ch in word.chars().flat_map(|c| c.to_lowercase()) {
            normalized.push(ch);
        }
    }
    sha256_hex(&normalized)
}

fn parse_tags_json(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

pub fn path_matches_prefix(path: &str, prefix: &str) -> bool {
    let norm_p = path.replace('\\', "/");
    let norm_pref = prefix.replace('\\', "/").trim_end_matches('/').to_string();
    if norm_pref.is_empty() {
        return false;
    }
    norm_p == norm_pref || norm_p.starts_with(&format!("{norm_pref}/"))
}

fn matches_doc_filter(
    doc_path: &str,
    tags: &[String],
    filter: &SearchFilter,
    allowed_prefixes: Option<&[String]>,
    excluded_prefixes: &[String],
) -> bool {
    if excluded_prefixes.iter().any(|pref| path_matches_prefix(doc_path, pref)) {
        return false;
    }
    if let Some(prefixes) = allowed_prefixes {
        if !prefixes.iter().any(|pref| path_matches_prefix(doc_path, pref)) {
            return false;
        }
    }
    if let Some(ref folder) = filter.folder {
        let f = folder.trim();
        if !f.is_empty() {
            let canon = std::fs::canonicalize(f)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| f.to_string());
            if !path_matches_prefix(doc_path, f) && !path_matches_prefix(doc_path, &canon) {
                return false;
            }
        }
    }
    if let Some(ref ext) = filter.extension {
        let want = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        if !want.is_empty() {
            let got = Path::new(doc_path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if got != want {
                return false;
            }
        }
    }
    if let Some(ref tag) = filter.tag {
        let want = tag.trim().trim_start_matches('#').to_lowercase();
        if !want.is_empty() && !tags.iter().any(|t| t.to_lowercase() == want) {
            return false;
        }
    }
    true
}

pub fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

const FTS_STOPWORDS: &[&str] = &[
    "neden", "nasıl", "nedir", "ne", "mi", "mı", "mu", "mü", "ve", "veya",
    "ile", "için", "bir", "bu", "şu", "daha", "gibi", "olan", "dili",
    "the", "and", "for", "with", "why", "how", "what", "was", "were",
    "are", "is", "from", "that", "this",
];

fn build_fts_query(raw: &str) -> String {
    let all: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_string())
        .collect();
    let substantive: Vec<String> = all
        .iter()
        .filter(|t| !FTS_STOPWORDS.contains(&t.to_lowercase().as_str()))
        .cloned()
        .collect();
    let chosen = if substantive.is_empty() { all } else { substantive };
    let tokens: Vec<String> = chosen
        .into_iter()
        .map(|t| format!("\"{}\"*", t.replace('"', "")))
        .collect();
    tokens.join(" OR ")
}

/// Exact FTS5 query preserving `"quoted phrases"` and requiring ALL terms via `AND`.
fn build_fts_exact_query(raw: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut rest = raw.trim();
    while !rest.is_empty() {
        if let Some(after_open) = rest.strip_prefix('"') {
            if let Some(close) = after_open.find('"') {
                let phrase = after_open[..close].trim().replace('"', "");
                if !phrase.is_empty() {
                    parts.push(format!("\"{phrase}\""));
                }
                rest = after_open[(close + 1)..].trim();
                continue;
            }
            rest = after_open.trim();
        }
        let next_quote = rest.find('"').unwrap_or(rest.len());
        let chunk = &rest[..next_quote];
        for tok in chunk
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.chars().count() >= 2)
        {
            parts.push(format!("\"{}\"*", tok.replace('"', "")));
        }
        rest = rest[next_quote..].trim();
    }
    parts.join(" AND ")
}

fn make_snippet(text: &str, query: &str) -> String {
    let body = text
        .split_once('\n')
        .map(|(_, rest)| rest)
        .unwrap_or(text)
        .replace('\n', " ");
    let clean = body.trim();
    if clean.chars().count() <= 180 {
        return clean.to_string();
    }
    let q_first = query
        .to_lowercase()
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    if !q_first.is_empty() {
        let lower = clean.to_lowercase();
        if let Some(byte_pos) = lower.find(&q_first) {
            let char_pos = clean[..byte_pos].chars().count();
            let start = char_pos.saturating_sub(50);
            let slice: String = clean.chars().skip(start).take(180).collect();
            return format!("{}{slice}…", if start > 0 { "…" } else { "" });
        }
    }
    let slice: String = clean.chars().take(180).collect();
    format!("{slice}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectordb::embedder::{l2_normalize, test_hash_embed as fast_local_hash_embed};

    #[test]
    fn sqlite_hybrid_search_and_related_notes() {
        let tmp_db = std::env::temp_dir().join("marklens-vectordb-unit.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).expect("open store");
        let model_id = "fast-local-hash-384";

        let samples = vec![
            ("/tmp/sample-alpha.md", "# Alpha Gateway\nREST API kimlik doğrulama, token yenileme ve önbellek stratejisi."),
            ("/tmp/sample-beta.md", "# Beta Pipeline\nGünlük veri akışı, kuyruk izleme ve otomatik yedekleme notları."),
            ("/tmp/sample-gamma.md", "# Gamma Auth\nOAuth token doğrulama, oturum yönetimi ve REST API güvenlik kuralları."),
        ];

        for (path, md) in &samples {
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(md, Path::new(path));
            let vecs: Vec<Vec<f32>> = chunks
                .iter()
                .map(|c| l2_normalize(fast_local_hash_embed(&c.text)))
                .collect();
            store
                .upsert_document(path, 100, &hash, &title, &tags, &chunks, &vecs, model_id)
                .unwrap();
        }

        let q = "REST API token doğrulama";
        let qvec = l2_normalize(fast_local_hash_embed(q));
        let hits = store.hybrid_search(q, &qvec, model_id, 5).unwrap();
        assert!(!hits.is_empty(), "Expected search hits");
        assert!(
            hits[0].path.contains("alpha") || hits[0].path.contains("gamma"),
            "Unexpected top hit: {:?}",
            hits[0]
        );

        let related = store.related_documents("/tmp/sample-alpha.md", None, model_id, 5).unwrap();
        assert!(!related.is_empty());
        assert_eq!(related[0].path, "/tmp/sample-gamma.md");

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn bilingual_knowledge_base_smoke_test() {
        let tmp_dir = std::env::temp_dir().join("marklens-kb-smoke");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("guides")).unwrap();

        let docs = vec![
            ("guides/pdf-engine.md", "---\ntitle: PDF Engine\ntags: [pdf, a4, print]\n---\n# PDF Export\nÇok sayfalı A4 PDF çıktısı ve headless tarayıcı ayarları.\n"),
            ("guides/vector-db.md", "---\ntitle: Hybrid Vector DB\ntags: [sqlite, search, embeddings]\n---\n# Vector Search\nSQLite FTS5 BM25 ve kosinüs benzerliği ile Türkçe arama.\n"),
            ("guides/mermaid.md", "---\ntitle: Diagrams\ntags: [mermaid, svg, dark-mode]\n---\n# Mermaid\nSVG foreignObject etiketleri ve koyu tema kontrastı.\n"),
            ("guides/shortcuts.md", "---\ntitle: Keyboard Shortcuts\ntags: [ux, macos, windows]\n---\n# Shortcuts\nSplit view mode and quick A4 preview toggles.\n"),
        ];
        for (rel, body) in &docs {
            std::fs::write(tmp_dir.join(rel), body).unwrap();
        }

        let tmp_db = tmp_dir.join("vectors.db");
        let mut store = VectorStore::open(&tmp_db).unwrap();
        let model_id = "fast-local-hash-384";

        let mut count = 0usize;
        for entry in walk_md_files(&tmp_dir) {
            let Ok(raw) = std::fs::read_to_string(&entry) else { continue };
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(&raw, &entry);
            let vecs: Vec<Vec<f32>> = chunks
                .iter()
                .map(|c| l2_normalize(fast_local_hash_embed(&c.text)))
                .collect();
            store
                .upsert_document(&entry.to_string_lossy(), 1, &hash, &title, &tags, &chunks, &vecs, model_id)
                .unwrap();
            count += 1;
        }
        assert_eq!(count, 4);

        let q = "SQLite FTS5 Türkçe arama";
        let qvec = l2_normalize(fast_local_hash_embed(q));
        let hits = store.hybrid_search(q, &qvec, model_id, 5).unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].path.contains("vector-db"), "Expected vector-db top hit, got {:?}", hits[0]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn search_modes_exact_semantic_and_hybrid() {
        let tmp_db = std::env::temp_dir().join("marklens-search-modes-unit.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        let model_id = "fast-local-hash-384";

        let samples = vec![
            ("/tmp/m1.md", "# IDOR Pentest\nIDOR pentesti sırasında yetkisiz nesne erişimi ve API token kontrolü."),
            ("/tmp/m2.md", "# Pentest Checklist\nGenel ağ keşfi ve port tarama adımları."),
            ("/tmp/m3.md", "# Auth Notes\nOturum çerezleri ve parola politikası."),
        ];
        for (path, md) in &samples {
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(md, Path::new(path));
            let vecs: Vec<Vec<f32>> = chunks
                .iter()
                .map(|c| l2_normalize(fast_local_hash_embed(&c.text)))
                .collect();
            store
                .upsert_document(path, 1, &hash, &title, &tags, &chunks, &vecs, model_id)
                .unwrap();
        }

        // Exact requires ALL tokens (idor AND pentest*)
        let exact_hits = store
            .hybrid_search_filtered(
                "idor pentest",
                &[],
                model_id,
                5,
                &SearchFilter {
                    mode: SearchMode::Exact,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        assert_eq!(exact_hits.len(), 1);
        assert_eq!(exact_hits[0].path, "/tmp/m1.md");
        assert_eq!(exact_hits[0].semantic_score, 0.0);

        // Semantic uses cosine similarity only
        let qvec = l2_normalize(fast_local_hash_embed("idor pentesti"));
        let sem_hits = store
            .hybrid_search_filtered(
                "idor pentesti",
                &qvec,
                model_id,
                5,
                &SearchFilter {
                    mode: SearchMode::Semantic,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        assert!(!sem_hits.is_empty());
        assert_eq!(sem_hits[0].path, "/tmp/m1.md");
        assert!(sem_hits[0].semantic_score > 0.0);

        // Hybrid puts exact multi-term match #1
        let hyb_hits = store
            .hybrid_search_filtered(
                "idor pentesti",
                &qvec,
                model_id,
                5,
                &SearchFilter {
                    mode: SearchMode::Hybrid,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        assert!(!hyb_hits.is_empty());
        assert_eq!(hyb_hits[0].path, "/tmp/m1.md");

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn subfolder_prefix_filter_and_compact() {
        let tmp_db = std::env::temp_dir().join("marklens-subfolder-compact-unit.db");
        let _ = std::fs::remove_file(&tmp_db);
        let _ = std::fs::remove_file(format!("{}-wal", tmp_db.display()));
        let _ = std::fs::remove_file(format!("{}-shm", tmp_db.display()));
        let mut store = VectorStore::open(&tmp_db).unwrap();
        let model_id = "fast-local-hash-384";

        let samples = vec![
            ("/tmp/root/a.md", "# Root\nKeyword target alpha."),
            ("/tmp/root/sub/nested/b.md", "# Nested\nKeyword target beta."),
            ("/tmp/root/sub/nested-other/c.md", "# Sibling\nKeyword target gamma."),
        ];
        for (path, md) in &samples {
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(md, Path::new(path));
            let vecs: Vec<Vec<f32>> = chunks
                .iter()
                .map(|c| l2_normalize(fast_local_hash_embed(&c.text)))
                .collect();
            store
                .upsert_document(path, 1, &hash, &title, &tags, &chunks, &vecs, model_id)
                .unwrap();
        }

        let hits = store
            .hybrid_search_filtered(
                "target",
                &[],
                model_id,
                10,
                &SearchFilter {
                    folder: Some("/tmp/root/sub/nested".to_string()),
                    mode: SearchMode::Exact,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "/tmp/root/sub/nested/b.md");

        assert!(store.stats().db_size_bytes > 0);
        let after = store.compact().unwrap();
        assert!(after > 0);

        let _ = std::fs::remove_file(&tmp_db);
        let _ = std::fs::remove_file(format!("{}-wal", tmp_db.display()));
        let _ = std::fs::remove_file(format!("{}-shm", tmp_db.display()));
    }

    #[test]
    fn dedup_collapses_copies_and_prefers_active_over_archive() {
        let tmp_db = std::env::temp_dir().join("marklens-dedup-unit.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        let model_id = "onnx-multilingual-e5-small-384";
        let shared = "# Architecture Decision\nChosen runtime for concurrency and single binary distribution.";
        for (p, mtime) in [
            ("/tmp/ws/Archive/2024/decision.md", 100i64),
            ("/tmp/ws/Active/decision.md", 200i64),
            ("/tmp/ws/Backup/decision-copy.md", 300i64),
        ] {
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(shared, Path::new(p));
            let vecs: Vec<Vec<f32>> = chunks.iter().map(|c| l2_normalize(fast_local_hash_embed(&c.text))).collect();
            store.upsert_document(p, mtime, &hash, &title, &tags, &chunks, &vecs, model_id).unwrap();
        }
        let qvec = l2_normalize(fast_local_hash_embed("concurrency single binary"));
        let hits = store
            .hybrid_search_filtered("concurrency single binary", &qvec, model_id, 5, &SearchFilter::default(), None, &[])
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "/tmp/ws/Active/decision.md");
        assert_eq!(hits[0].duplicate_count, 2);

        // Related documents also hide duplicates of the active doc
        let rel = store
            .related_documents_filtered("/tmp/ws/Active/decision.md", None, model_id, 5, &SearchFilter::default(), None, &[])
            .unwrap();
        assert!(rel.is_empty());

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn legacy_fast_local_hash_migrates_to_onnx_and_counts_stale_docs() {
        let tmp_db = std::env::temp_dir().join("marklens-migrate-onnx.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        store
            .set_setting(
                "embedder_config",
                r#"{"provider":"fast_local_hash","endpointUrl":"http://127.0.0.1:8000/v1/embeddings","modelName":"text-embedding-3-small","apiKey":"","indexedExtensions":["md"],"excludeExtensions":[],"excludePatterns":[]}"#,
            )
            .unwrap();
        let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks("# Note\nOld hash chunk.", Path::new("/tmp/old.md"));
        let vecs: Vec<Vec<f32>> = chunks.iter().map(|c| l2_normalize(fast_local_hash_embed(&c.text))).collect();
        store.upsert_document("/tmp/old.md", 1, &hash, &title, &tags, &chunks, &vecs, "fast-local-hash-384").unwrap();

        let st = store.stats();
        assert_eq!(st.config.provider, crate::vectordb::embedder::EmbedderProvider::OnnxMultilingual);
        assert_eq!(st.active_model, "onnx-multilingual-e5-small-384");
        assert_eq!(st.config.model_name, "");
        assert_eq!(st.stale_document_count, 1);
        assert_eq!(st.unique_document_count, 1);

        let _ = std::fs::remove_file(&tmp_db);
    }

    fn walk_md_files(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if crate::navigator::is_markdown_path(&p) {
                    out.push(p);
                }
            }
        }
        out
    }
}
