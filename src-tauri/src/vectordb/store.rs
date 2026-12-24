use super::chunker::{chunk_markdown, DocChunk};
use super::embedder::{
    cosine_similarity_bytes, floats_to_bytes, EmbedderConfig, FolderRule,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
    /// Same for all copies of a text. Only the app needs it, so it stays out of the CLI and MCP output.
    #[serde(skip)]
    pub content_key: String,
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

// The model's documents are collected once and then looked up. A correlated EXISTS made SQLite walk all
// chunks of the model for each document: over 25 s with 25,000 documents.
const STALE_DOCUMENT_COUNT_SQL: &str = "SELECT COUNT(*) FROM documents
     WHERE path NOT IN (SELECT doc_path FROM chunks WHERE model_id = ?1)";
const INDEXED_MTIMES_SQL: &str = "SELECT path, mtime, content_hash FROM documents
     WHERE path IN (SELECT doc_path FROM chunks WHERE model_id = ?1)";

// `doc_path` is not indexed in the FTS table, so filtering on it reads the whole table. Rows are found by
// rowid instead, which equals the chunk id (`align_fts_rowids` ensures it for older databases). The second
// condition makes sure that a row of another chunk is never deleted where the two still differ.
const DELETE_DOC_FTS_SQL: &str = "DELETE FROM chunks_fts
     WHERE rowid IN (SELECT id FROM chunks WHERE doc_path = ?1) AND CAST(chunk_id AS INTEGER) = rowid";

const CHUNK_ROW_SQL: &str = "SELECT c.doc_path, d.tags_json, d.title, d.content_hash, d.mtime,
            c.heading, c.start_line, c.end_line, c.text
     FROM chunks c
     JOIN documents d ON d.path = c.doc_path
     WHERE c.id = ?1";

/// Set once the full-text rows hold `i` in place of `ı` (`fold_fts_dotless_i`).
const FTS_DOTLESS_I_KEY: &str = "fts_dotless_i_folded";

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
        let mut store = Self {
            conn,
            db_path: db_path.to_path_buf(),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Second, read-only connection to a database that `open` has already set up. In WAL mode it
    /// never waits for the connection that writes, so status reads stay fast while indexing.
    pub fn open_reader(db_path: &Path) -> Result<Self, String> {
        let conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| format!("SQLite open failed: {e}"))?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            conn,
            db_path: db_path.to_path_buf(),
        })
    }

    /// One-time upgrades for databases made by older versions; does nothing once they are done.
    /// Each reads a whole table (seconds on a large database), so keep this off the UI thread.
    pub fn optimize_schema(&mut self) -> Result<(), String> {
        self.ensure_model_index()?;
        self.align_fts_rowids()?;
        self.fold_fts_dotless_i()
    }

    /// The tokenizer lowercases `I` and `İ` to `i` but keeps `ı`, so "SIZMA" and "sızma" were different
    /// words. Only the full-text copy is changed; `chunks` keeps the original text.
    fn fold_fts_dotless_i(&mut self) -> Result<(), String> {
        if self.get_setting(FTS_DOTLESS_I_KEY).is_some() {
            return Ok(());
        }
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        tx.execute(
            "UPDATE chunks_fts SET heading = replace(heading, 'ı', 'i'), text = replace(text, 'ı', 'i')
             WHERE instr(heading, 'ı') > 0 OR instr(text, 'ı') > 0",
            [],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO settings(key, value) VALUES (?1, '1') ON CONFLICT(key) DO NOTHING",
            [FTS_DOTLESS_I_KEY],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    /// Full-text rows are deleted by rowid, so it has to equal the chunk id.
    fn align_fts_rowids(&mut self) -> Result<(), String> {
        const DONE_KEY: &str = "fts_rowid_aligned";
        if self.get_setting(DONE_KEY).is_some() {
            return Ok(());
        }
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        let removed = tx
            .execute(
                "DELETE FROM chunks_fts WHERE rowid IN (
                     SELECT rowid FROM chunks_fts WHERE CAST(chunk_id AS INTEGER) <> rowid)",
                [],
            )
            .map_err(|e| e.to_string())?;
        if removed > 0 {
            tx.execute(
                "INSERT INTO chunks_fts(rowid, chunk_id, doc_path, heading, text)
                 SELECT id, id, doc_path, heading, text FROM chunks
                 WHERE id NOT IN (SELECT rowid FROM chunks_fts)",
                [],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.execute(
            "INSERT INTO settings(key, value) VALUES (?1, '1') ON CONFLICT(key) DO NOTHING",
            [DONE_KEY],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())
    }

    /// Replace the single-column model index with one that also covers `doc_path`, so finding a model's
    /// documents never reads the chunk rows themselves.
    fn ensure_model_index(&self) -> Result<(), String> {
        let has_index = |name: &str| -> Result<bool, String> {
            self.conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1)",
                    [name],
                    |r| r.get(0),
                )
                .map_err(|e| e.to_string())
        };
        if !has_index("idx_chunks_model_doc")? {
            self.conn
                .execute_batch(
                    "CREATE INDEX IF NOT EXISTS idx_chunks_model_doc ON chunks(model_id, doc_path);",
                )
                .map_err(|e| format!("SQLite index creation failed: {e}"))?;
        }
        if has_index("idx_chunks_model")? {
            self.conn
                .execute_batch("DROP INDEX IF EXISTS idx_chunks_model;")
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn init_schema(&mut self) -> Result<(), String> {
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
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_path UNINDEXED,
                    heading,
                    text,
                    tokenize = 'unicode61'
                );
                ",
            )
            .map_err(|e| format!("SQLite schema init failed: {e}"))?;
        // Instant while there are no chunks; a filled database gets this later, off the UI thread.
        let has_chunks: bool = self
            .conn
            .query_row("SELECT EXISTS(SELECT 1 FROM chunks)", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if !has_chunks {
            self.optimize_schema()?;
        }
        Ok(())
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
                   AND EXISTS (SELECT 1 FROM chunks c WHERE c.doc_path = d.path AND +c.model_id = ?2)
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

    /// Delete up to `limit` chunks that belong to another model. Returns how many were deleted, so the
    /// caller can release the store between batches; 0 means none are left.
    pub fn prune_stale_model_chunks(&mut self, active_model_id: &str, limit: usize) -> Result<usize, String> {
        let stale_model: Option<String> = self
            .conn
            .query_row(
                "SELECT model_id FROM chunks WHERE model_id < ?1
                 UNION ALL SELECT model_id FROM chunks WHERE model_id > ?1 LIMIT 1",
                [active_model_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(stale_model) = stale_model else {
            return Ok(0);
        };
        let ids: Vec<i64> = {
            let mut stmt = self
                .conn
                .prepare("SELECT id FROM chunks WHERE model_id = ?1 LIMIT ?2")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![stale_model, limit as i64], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<_, _>>().map_err(|e| e.to_string())?
        };
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        {
            let mut del_fts = tx
                .prepare("DELETE FROM chunks_fts WHERE rowid = ?1 AND CAST(chunk_id AS INTEGER) = rowid")
                .map_err(|e| e.to_string())?;
            let mut del_chunk = tx
                .prepare("DELETE FROM chunks WHERE id = ?1")
                .map_err(|e| e.to_string())?;
            for id in &ids {
                del_fts.execute([id]).map_err(|e| e.to_string())?;
                del_chunk.execute([id]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(ids.len())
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
                STALE_DOCUMENT_COUNT_SQL,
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
        // Remove previous chunks from FTS + chunks table (FTS first: it looks the ids up in chunks)
        tx.execute(DELETE_DOC_FTS_SQL, [path])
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
                "INSERT INTO chunks_fts(rowid, chunk_id, doc_path, heading, text) VALUES (?1, ?1, ?2, ?3, ?4)",
                params![cid, path, fold_dotless_i(&chunk.heading), fold_dotless_i(&chunk.text)],
            )
            .map_err(|e| e.to_string())?;
        }

        tx.commit().map_err(|e| e.to_string())
    }

    pub fn document_paths(&self) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM documents")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
    }

    pub fn remove_document(&mut self, path: &str) -> Result<(), String> {
        self.remove_documents(std::slice::from_ref(&path))
    }

    /// Remove the documents in one transaction.
    pub fn remove_documents<S: AsRef<str>>(&mut self, paths: &[S]) -> Result<(), String> {
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        {
            let mut del_fts = tx.prepare(DELETE_DOC_FTS_SQL).map_err(|e| e.to_string())?;
            let mut del_doc = tx
                .prepare("DELETE FROM documents WHERE path = ?1")
                .map_err(|e| e.to_string())?;
            for path in paths {
                del_fts.execute([path.as_ref()]).map_err(|e| e.to_string())?;
                del_doc.execute([path.as_ref()]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())
    }

    pub fn indexed_mtime(&self, path: &str) -> Option<i64> {
        self.conn
            .query_row("SELECT mtime FROM documents WHERE path = ?1", [path], |r| r.get(0))
            .ok()
    }

    #[cfg(test)]
    pub fn chunk_ids_for_tests(&self) -> Vec<i64> {
        let mut stmt = self.conn.prepare("SELECT id FROM chunks ORDER BY id").unwrap();
        let rows = stmt.query_map([], |r| r.get(0)).unwrap();
        rows.map(Result::unwrap).collect()
    }

    /// Give the documents under a renamed or moved folder their new paths. Their embeddings stay.
    pub fn move_documents(&mut self, old: &str, new: &str) -> Result<usize, String> {
        let mut paths = self.document_paths()?;
        paths.retain(|p| path_matches_prefix(p, old));
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        {
            // Chunks point to their document, so the reference is checked at the end.
            tx.execute_batch("PRAGMA defer_foreign_keys = ON;").map_err(|e| e.to_string())?;
            let mut del_fts = tx.prepare(DELETE_DOC_FTS_SQL).map_err(|e| e.to_string())?;
            let mut del_doc = tx.prepare("DELETE FROM documents WHERE path = ?1").map_err(|e| e.to_string())?;
            let mut move_doc = tx
                .prepare("UPDATE documents SET path = ?2 WHERE path = ?1")
                .map_err(|e| e.to_string())?;
            let mut move_chunks = tx
                .prepare("UPDATE chunks SET doc_path = ?2 WHERE doc_path = ?1")
                .map_err(|e| e.to_string())?;
            for path in &paths {
                let target = format!("{new}{}", &path[old.len()..]);
                // An entry of a file that was at the new place before.
                del_fts.execute([&target]).map_err(|e| e.to_string())?;
                del_doc.execute([&target]).map_err(|e| e.to_string())?;
                move_doc.execute([path, &target]).map_err(|e| e.to_string())?;
                move_chunks.execute([path, &target]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(paths.len())
    }

    pub fn remove_documents_under_prefix(&mut self, prefix: &str) -> Result<usize, String> {
        let norm_prefix = prefix.trim_end_matches(['/', '\\']);
        let mut under = self.document_paths()?;
        under.retain(|p| path_matches_prefix(p, norm_prefix));
        self.remove_documents(&under)?;
        Ok(under.len())
    }

    /// Preload `(mtime, content_hash)` for all documents already indexed with `model_id`
    /// so incremental reindex can skip unchanged files without reading them from disk.
    pub fn get_indexed_mtimes(&self, model_id: &str) -> HashMap<String, (i64, String)> {
        let mut out = HashMap::new();
        let Ok(mut stmt) = self.conn.prepare(INDEXED_MTIMES_SQL) else {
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
        let scope = DocScope::new(filter, allowed_prefixes, excluded_prefixes);
        // Until an older database is upgraded, its full-text rows still hold `ı`.
        let fts_input = if self.get_setting(FTS_DOTLESS_I_KEY).is_some() {
            fold_dotless_i(query)
        } else {
            query.to_string()
        };

        let mut chunk_meta: HashMap<i64, ChunkRow> = HashMap::new();
        let mut scores: HashMap<i64, f32> = HashMap::new();
        let mut sem_scores: HashMap<i64, f32> = HashMap::new();

        // 1. Exact mode: instant FTS5 AND / quoted-phrase query (skips vector scan completely)
        if filter.mode == SearchMode::Exact {
            let fts_exact = build_fts_exact_query(&fts_input);
            if !fts_exact.is_empty() {
                let exact_hits = self.run_fts_query(&fts_exact, &scope, pool);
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
            // 2. Vector similarity scan (used by Semantic and Hybrid). Only the best `pool` ids are kept
            //    while scanning; chunk texts are read afterwards, for those ids alone.
            let mut best: Vec<(i64, f32)> = Vec::with_capacity(pool * 2);
            let by_score = |a: &(i64, f32), b: &(i64, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if !query_vec.is_empty() {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT c.id, c.doc_path, d.tags_json, c.embedding
                         FROM chunks c
                         JOIN documents d ON d.path = c.doc_path
                         WHERE c.model_id = ?1",
                    )
                    .map_err(|e| e.to_string())?;
                let mut rows = stmt.query([model_id]).map_err(|e| e.to_string())?;
                while let Some(r) = rows.next().map_err(|e| e.to_string())? {
                    let (Ok(id), Ok(doc_path), Ok(tags_json)) =
                        (r.get::<_, i64>(0), r.get::<_, String>(1), r.get::<_, String>(2))
                    else {
                        continue;
                    };
                    let tags = parse_tags_json(&tags_json);
                    if !scope.matches(&doc_path, &tags) {
                        continue;
                    }
                    let Some(blob) = r.get_ref(3).ok().and_then(|v| v.as_blob().ok()) else {
                        continue;
                    };
                    let sim = cosine_similarity_bytes(query_vec, blob);
                    if sim > 0.02 {
                        best.push((id, sim));
                        if best.len() >= pool * 2 {
                            best.sort_unstable_by(by_score);
                            best.truncate(pool);
                        }
                    }
                }
            }
            best.sort_unstable_by(by_score);
            best.truncate(pool);

            let mut vec_hits: Vec<(i64, f32, ChunkRow)> = Vec::with_capacity(best.len());
            if !best.is_empty() {
                let mut stmt = self.conn.prepare(CHUNK_ROW_SQL).map_err(|e| e.to_string())?;
                for (id, sim) in best {
                    let row = stmt
                        .query_row([id], |r| ChunkRow::read(r, |_, _| true))
                        .optional()
                        .map_err(|e| e.to_string())?
                        .flatten();
                    if let Some(row) = row {
                        vec_hits.push((id, sim, row));
                    }
                }
            }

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

                let fts_exact = build_fts_exact_query(&fts_input);
                if !fts_exact.is_empty() {
                    let exact_hits = self.run_fts_query(&fts_exact, &scope, pool);
                    for (rank, (id, _, chunk)) in exact_hits.into_iter().take(pool).enumerate() {
                        *scores.entry(id).or_insert(0.0) += 1.4 / (k_rrf + (rank as f32) + 1.0);
                        chunk_meta.entry(id).or_insert(chunk);
                    }
                }

                let fts_or = build_fts_query(&fts_input);
                if !fts_or.is_empty() && fts_or != fts_exact {
                    let or_hits = self.run_fts_query(&fts_or, &scope, pool);
                    for (rank, (id, _, chunk)) in or_hits.into_iter().take(pool).enumerate() {
                        *scores.entry(id).or_insert(0.0) += 0.45 / (k_rrf + (rank as f32) + 1.0);
                        chunk_meta.entry(id).or_insert(chunk);
                    }
                }
            }
        }

        // 3. Apply archive demotion (unless explicitly scoped into archive) & recency boost.
        //    Semantic mode ranks by similarity alone: its best candidates are often within 0.02 of each
        //    other, so either factor would reorder the whole list. There they only break ties.
        let adjust_scores = filter.mode != SearchMode::Semantic;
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
                if adjust_scores && !explicit_archive && is_arch {
                    adj *= 0.82;
                }
                if adjust_scores && mtime_span > 0.0 {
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

        // 4. Deduplicate identical files (content_hash + line range) and identical chunk text (chunk_fp).
        //    The line range keeps different sections of one document as separate results.
        //    Winner prefers non-archive > newest mtime > highest score > shortest path.
        let mut group_idx: HashMap<String, usize> = HashMap::new();
        let mut groups: Vec<(Candidate, f32, HashSet<String>)> = Vec::new();
        for cand in candidates {
            let hash_key = format!(
                "h:{}:{}-{}",
                cand.row.content_hash, cand.row.start_line, cand.row.end_line
            );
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
                if adjust_scores && !explicit_archive && c.is_archive {
                    final_score *= 0.82;
                }
                if adjust_scores && mtime_span > 0.0 {
                    let norm = ((c.row.mtime - min_mtime) as f32 / mtime_span).clamp(0.0, 1.0);
                    final_score *= 1.0 + 0.04 * norm;
                }
                c.score = final_score;
                (c, dup_count)
            })
            .collect();
        deduped.sort_by(|(a, _), (b, _)| {
            b.score
                .total_cmp(&a.score)
                .then(a.is_archive.cmp(&b.is_archive))
                .then(b.row.mtime.cmp(&a.row.mtime))
                .then(a.id.cmp(&b.id))
        });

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
                content_key: cand.chunk_fp,
            });
        }
        Ok(out)
    }

    /// The best `limit` full-text matches inside `scope`. Matches are read in rank order until enough of
    /// them are in scope; limiting before that check would lose a small folder's matches.
    fn run_fts_query(&self, fts_query: &str, scope: &DocScope, limit: usize) -> Vec<(i64, f64, ChunkRow)> {
        let mut out = Vec::new();
        let (Ok(mut ranked), Ok(mut chunk)) = (
            self.conn.prepare(
                "SELECT CAST(chunk_id AS INTEGER), rank FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY rank",
            ),
            self.conn.prepare(CHUNK_ROW_SQL),
        ) else {
            return out;
        };
        let Ok(rows) = ranked.query_map([fts_query], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))) else {
            return out;
        };
        for (id, bm25) in rows.flatten() {
            let row = chunk.query_row([id], |r| ChunkRow::read(r, |path, tags| scope.matches(path, tags)));
            if let Ok(Some(row)) = row {
                out.push((id, bm25, row));
                if out.len() >= limit {
                    break;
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
        let scope = DocScope::new(filter, allowed_prefixes, excluded_prefixes);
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
                if !scope.matches(&p, &tags) {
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
        let scope = DocScope::new(filter, allowed_prefixes, excluded_prefixes);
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
            if !scope.matches(&path, &tags) {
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
        let scope = DocScope::new(filter, allowed_prefixes, excluded_prefixes);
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
            if !scope.matches(&path, &tags) {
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

impl ChunkRow {
    /// Read a `CHUNK_ROW_SQL` row, or `None` when `keep(path, tags)` rejects it. The text comes last, so
    /// it is not loaded for rejected rows.
    fn read(
        r: &rusqlite::Row,
        keep: impl Fn(&str, &[String]) -> bool,
    ) -> rusqlite::Result<Option<Self>> {
        let doc_path: String = r.get(0)?;
        let tags = parse_tags_json(&r.get::<_, String>(1)?);
        if !keep(&doc_path, &tags) {
            return Ok(None);
        }
        Ok(Some(Self {
            doc_path,
            tags,
            title: r.get(2)?,
            content_hash: r.get(3)?,
            mtime: r.get(4)?,
            heading: r.get(5)?,
            start_line: r.get::<_, i64>(6)? as usize,
            end_line: r.get::<_, i64>(7)? as usize,
            text: r.get(8)?,
        }))
    }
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

/// Which documents a search may return. Built once per search, because resolving the folder asks the
/// file system and `matches` runs for every candidate.
struct DocScope<'a> {
    allowed_prefixes: Option<&'a [String]>,
    excluded_prefixes: &'a [String],
    /// The folder as given and with symlinks resolved.
    folder: Option<[String; 2]>,
    extension: Option<String>,
    tag: Option<String>,
}

impl<'a> DocScope<'a> {
    fn new(
        filter: &SearchFilter,
        allowed_prefixes: Option<&'a [String]>,
        excluded_prefixes: &'a [String],
    ) -> Self {
        let folder = filter.folder.as_deref().map(str::trim).filter(|f| !f.is_empty()).map(|f| {
            let canon = std::fs::canonicalize(f)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| f.to_string());
            [f.to_string(), canon]
        });
        let extension = filter
            .extension
            .as_deref()
            .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|e| !e.is_empty());
        let tag = filter
            .tag
            .as_deref()
            .map(|t| t.trim().trim_start_matches('#').to_lowercase())
            .filter(|t| !t.is_empty());
        Self {
            allowed_prefixes,
            excluded_prefixes,
            folder,
            extension,
            tag,
        }
    }

    fn matches(&self, doc_path: &str, tags: &[String]) -> bool {
        let inside = |prefix: &String| path_matches_prefix(doc_path, prefix);
        if self.excluded_prefixes.iter().any(inside) {
            return false;
        }
        if self.allowed_prefixes.is_some_and(|prefixes| !prefixes.iter().any(inside)) {
            return false;
        }
        if self.folder.as_ref().is_some_and(|folder| !folder.iter().any(inside)) {
            return false;
        }
        if let Some(want) = &self.extension {
            let got = Path::new(doc_path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("");
            if !got.eq_ignore_ascii_case(want) {
                return false;
            }
        }
        self.tag
            .as_ref()
            .map_or(true, |want| tags.iter().any(|t| t.to_lowercase() == *want))
    }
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

fn fold_dotless_i(text: &str) -> String {
    text.replace('ı', "i")
}

/// Lowercase one character to exactly one character, so positions in the folded text stay those of the
/// original. (`str::to_lowercase` turns `İ` into two.) All forms of the Turkish i become `i`.
fn fold_char(c: char) -> char {
    match c {
        'I' | 'İ' | 'ı' => 'i',
        _ => {
            let mut lower = c.to_lowercase();
            match (lower.next(), lower.next()) {
                (Some(l), None) => l,
                _ => c,
            }
        }
    }
}

fn is_stopword(word: &str) -> bool {
    FTS_STOPWORDS
        .iter()
        .any(|s| s.chars().map(fold_char).eq(word.chars().map(fold_char)))
}

/// The words of a query without stopwords, or all of them if nothing else is left.
fn query_words(raw: &str) -> Vec<&str> {
    let all: Vec<&str> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .collect();
    let substantive: Vec<&str> = all.iter().copied().filter(|t| !is_stopword(t)).collect();
    if substantive.is_empty() {
        all
    } else {
        substantive
    }
}

fn build_fts_query(raw: &str) -> String {
    query_words(raw)
        .into_iter()
        .map(|t| format!("\"{t}\"*"))
        .collect::<Vec<_>>()
        .join(" OR ")
}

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

/// Up to `SNIPPET_CHARS` characters of the chunk, starting shortly before the first query word it has.
fn make_snippet(text: &str, query: &str) -> String {
    const SNIPPET_CHARS: usize = 180;
    const LEAD_CHARS: usize = 50;
    let body = text
        .split_once('\n')
        .map(|(_, rest)| rest)
        .unwrap_or(text)
        .replace('\n', " ");
    let clean: Vec<char> = body.trim().chars().collect();
    if clean.len() <= SNIPPET_CHARS {
        return clean.into_iter().collect();
    }
    let folded: Vec<char> = clean.iter().map(|&c| fold_char(c)).collect();
    let hit = query_words(query).into_iter().find_map(|word| {
        let word: Vec<char> = word.chars().map(fold_char).collect();
        folded.windows(word.len()).position(|w| w == word)
    });
    let start = hit.unwrap_or(0).saturating_sub(LEAD_CHARS);
    let slice: String = clean.iter().skip(start).take(SNIPPET_CHARS).collect();
    format!("{}{slice}…", if start > 0 { "…" } else { "" })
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

        // Whichever copy is shown, the app recognizes it as the same result.
        let archive_only = SearchFilter { folder: Some("/tmp/ws/Archive".to_string()), ..Default::default() };
        let copy = store
            .hybrid_search_filtered("concurrency single binary", &qvec, model_id, 5, &archive_only, None, &[])
            .unwrap();
        assert_ne!(copy[0].path, hits[0].path);
        assert_eq!(copy[0].content_key, hits[0].content_key);

        // Related documents also hide duplicates of the active doc
        let rel = store
            .related_documents_filtered("/tmp/ws/Active/decision.md", None, model_id, 5, &SearchFilter::default(), None, &[])
            .unwrap();
        assert!(rel.is_empty());

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn dedup_keeps_distinct_sections_of_one_document() {
        let tmp_db = std::env::temp_dir().join("marklens-dedup-sections-unit.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        let model_id = "onnx-multilingual-e5-small-384";
        let multi = "# Gateway\n\n## Scope\nThe gateway checks scope first.\n\n## Rate\nThe gateway enforces a rate limit.\n\n## Vault\nThe gateway injects vault identities.";
        let other = "# Notes\nThe gateway is mentioned here too.";
        for (p, mtime, raw) in [
            ("/tmp/ws/docs/gateway.md", 200i64, multi),
            ("/tmp/ws/Archive/gateway.md", 100i64, multi),
            ("/tmp/ws/docs/notes.md", 200i64, other),
        ] {
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(raw, Path::new(p));
            let vecs: Vec<Vec<f32>> = chunks.iter().map(|c| l2_normalize(fast_local_hash_embed(&c.text))).collect();
            store.upsert_document(p, mtime, &hash, &title, &tags, &chunks, &vecs, model_id).unwrap();
        }
        let qvec = l2_normalize(fast_local_hash_embed("gateway"));
        for mode in [SearchMode::Hybrid, SearchMode::Exact, SearchMode::Semantic] {
            let filter = SearchFilter { mode, ..Default::default() };
            let search = |top_k: usize| {
                store
                    .hybrid_search_filtered("gateway", &qvec, model_id, top_k, &filter, None, &[])
                    .unwrap()
            };

            // Every section is its own result, and the archived copy still collapses into the active one.
            let hits = search(10);
            let mut sections: Vec<&str> = hits
                .iter()
                .filter(|h| h.path == "/tmp/ws/docs/gateway.md")
                .map(|h| h.heading.as_str())
                .collect();
            sections.sort_unstable();
            sections.dedup();
            assert!(["Rate", "Scope", "Vault"].iter().all(|s| sections.contains(s)), "{sections:?}");
            assert!(hits.iter().all(|h| h.path != "/tmp/ws/Archive/gateway.md"));
            assert!(hits
                .iter()
                .filter(|h| h.path == "/tmp/ws/docs/gateway.md")
                .all(|h| h.duplicate_count == 1));

            // At most two sections per document while other documents can still fill top_k.
            let top = search(3);
            assert_eq!(top.len(), 3);
            assert_eq!(top.iter().filter(|h| h.path == "/tmp/ws/docs/gateway.md").count(), 2);
        }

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

    fn add_doc(store: &mut VectorStore, path: &str, raw: &str, model_id: &str) {
        let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(raw, Path::new(path));
        let vecs: Vec<Vec<f32>> = chunks.iter().map(|c| l2_normalize(fast_local_hash_embed(&c.text))).collect();
        store.upsert_document(path, 1, &hash, &title, &tags, &chunks, &vecs, model_id).unwrap();
    }

    fn count(store: &VectorStore, sql: &str) -> i64 {
        store.conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    fn plan(store: &VectorStore, sql: &str) -> String {
        let mut stmt = store.conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
        let rows = stmt.query_map(["x"], |r| r.get::<_, String>(3)).unwrap();
        rows.flatten().collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn hot_queries_do_not_scan_chunks_or_the_fts_table() {
        let tmp_db = std::env::temp_dir().join("marklens-query-plans.db");
        let _ = std::fs::remove_file(&tmp_db);
        let store = VectorStore::open(&tmp_db).unwrap();
        for sql in [STALE_DOCUMENT_COUNT_SQL, INDEXED_MTIMES_SQL] {
            let p = plan(&store, sql);
            assert!(p.contains("COVERING INDEX idx_chunks_model_doc"), "{p}");
            assert!(!p.contains("CORRELATED"), "{p}");
        }
        // FTS5 reports a rowid lookup as "INDEX 0:=" and a full scan as "INDEX 0:".
        let p = plan(&store, DELETE_DOC_FTS_SQL);
        assert!(p.contains("VIRTUAL TABLE INDEX 0:="), "{p}");
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn older_database_is_upgraded_and_keeps_its_search_results() {
        let tmp_db = std::env::temp_dir().join("marklens-upgrade.db");
        let _ = std::fs::remove_file(&tmp_db);
        let model = "onnx-multilingual-e5-small-384";
        {
            let mut store = VectorStore::open(&tmp_db).unwrap();
            add_doc(&mut store, "/tmp/gone.md", "# Gone\nremoved again", model);
            store.remove_document("/tmp/gone.md").unwrap();
            add_doc(&mut store, "/tmp/a.md", "# A\nalpha gateway text", model);
            add_doc(&mut store, "/tmp/b.md", "# B\nbravo gateway text", model);
            // What an older version leaves behind: its index, and full-text rows numbered on their own.
            // Those numbers fall behind the chunk ids, which are never reused after a delete.
            store
                .conn
                .execute_batch(
                    "DROP INDEX idx_chunks_model_doc;
                     CREATE INDEX idx_chunks_model ON chunks(model_id);
                     DELETE FROM settings WHERE key = 'fts_rowid_aligned';
                     DELETE FROM chunks_fts;
                     INSERT INTO chunks_fts(rowid, chunk_id, doc_path, heading, text)
                         SELECT id - 1, id, doc_path, heading, text FROM chunks;",
                )
                .unwrap();
        }
        let mut store = VectorStore::open(&tmp_db).unwrap();
        // Before the upgrade, replacing a document must not touch rows of another one.
        add_doc(&mut store, "/tmp/a.md", "# A\nalpha gateway text, edited", model);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts WHERE doc_path = '/tmp/b.md'"), 1);

        store.optimize_schema().unwrap();
        store.optimize_schema().unwrap();
        assert_eq!(count(&store, "SELECT COUNT(*) FROM sqlite_master WHERE name = 'idx_chunks_model_doc'"), 1);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM sqlite_master WHERE name = 'idx_chunks_model'"), 0);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts WHERE rowid <> CAST(chunk_id AS INTEGER)"), 0);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts"), count(&store, "SELECT COUNT(*) FROM chunks"));
        let filter = SearchFilter { mode: SearchMode::Exact, ..Default::default() };
        let hits = store.hybrid_search_filtered("gateway", &[], model, 10, &filter, None, &[]).unwrap();
        assert_eq!(hits.len(), 2);

        store.remove_document("/tmp/a.md").unwrap();
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts WHERE doc_path = '/tmp/a.md'"), 0);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts WHERE doc_path = '/tmp/b.md'"), 1);
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn stale_model_chunks_are_removed_in_batches() {
        let tmp_db = std::env::temp_dir().join("marklens-stale-batches.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        for (i, model) in ["old-a", "old-b", "old-b", "new"].iter().enumerate() {
            add_doc(&mut store, &format!("/tmp/{i}.md"), &format!("# T{i}\ntext number {i}"), model);
        }
        assert_eq!(store.get_indexed_mtimes("new").len(), 1);
        assert_eq!(store.prune_stale_model_chunks("new", 1).unwrap(), 1);
        let mut removed = 1;
        while let n @ 1.. = store.prune_stale_model_chunks("new", 2).unwrap() {
            removed += n;
        }
        assert_eq!(removed, 3);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks"), 1);
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks_fts"), 1);
        let _ = std::fs::remove_file(&tmp_db);
    }

    fn paths_for(store: &VectorStore, query: &str, qvec: &[f32], model: &str, filter: &SearchFilter) -> Vec<String> {
        store
            .hybrid_search_filtered(query, qvec, model, 10, filter, None, &[])
            .unwrap()
            .into_iter()
            .map(|h| h.path)
            .collect()
    }

    #[test]
    fn snippet_survives_letters_that_grow_when_lowercased() {
        // `İ` is 2 bytes and 3 when lowercased. A position found in the lowercased text pointed into the
        // middle of a letter here, and the search panicked.
        for shift in 1..4 {
            let text = format!("# Başlık\n{} üüüü güvenlik açığı {}", "İ".repeat(shift), "ü".repeat(300));
            let snippet = make_snippet(&text, "güvenlik");
            assert!(snippet.contains("güvenlik açığı"), "{snippet}");
        }
        let long = format!("# T\n{} KULLANICI girişi {}", "İı ".repeat(100), "x ".repeat(200));
        for query in ["kullanıcı", "KULLANICI", "nasıl kullanıcı", "\"kullanıcı girişi\""] {
            let snippet = make_snippet(&long, query);
            assert!(snippet.starts_with('…') && snippet.contains("KULLANICI girişi"), "{query}: {snippet}");
            assert_eq!(snippet.chars().count(), 182);
        }
        assert!(make_snippet(&long, "yok").starts_with("İı"));
    }

    #[test]
    fn exact_search_finds_matches_in_a_small_folder() {
        let tmp_db = std::env::temp_dir().join("marklens-exact-scope.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        // The short notes outside the folder rank higher and outnumber the candidate pool.
        for i in 0..150 {
            add_doc(&mut store, &format!("/tmp/big/{i}.md"), &format!("# N{i}\ngateway note {i}"), "m");
        }
        for i in 0..3 {
            let filler = "unrelated words that make this chunk longer ".repeat(8);
            add_doc(&mut store, &format!("/tmp/small/{i}.md"), &format!("# S{i}\n{filler} gateway {i}"), "m");
        }
        let small = ["/tmp/small".to_string()];
        let big = ["/tmp/big".to_string()];
        let exact = SearchFilter { mode: SearchMode::Exact, ..Default::default() };
        let in_folder = SearchFilter { folder: Some("/tmp/small".to_string()), ..exact.clone() };
        for (filter, allowed, excluded) in [
            (&in_folder, None, &[][..]),
            (&exact, Some(&small[..]), &[][..]),
            (&exact, None, &big[..]),
        ] {
            let hits = store.hybrid_search_filtered("gateway", &[], "m", 10, filter, allowed, excluded).unwrap();
            assert_eq!(hits.len(), 3);
            assert!(hits.iter().all(|h| h.path.starts_with("/tmp/small/")));
        }
        assert_eq!(paths_for(&store, "gateway", &[], "m", &exact).len(), 10);
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn semantic_mode_ranks_by_similarity_alone() {
        let tmp_db = std::env::temp_dir().join("marklens-semantic-order.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        // Similarities as close together as those of the real model.
        for (path, mtime, sim) in [
            ("/tmp/ws/new.md", 900i64, 0.861f32),
            ("/tmp/ws/archive/best.md", 100, 0.874),
            ("/tmp/ws/old.md", 100, 0.868),
            ("/tmp/ws/archive/tie.md", 900, 0.850),
            ("/tmp/ws/tie.md", 100, 0.850),
        ] {
            let raw = format!("# {path}\nbody of {path}");
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(&raw, Path::new(path));
            assert_eq!(chunks.len(), 1);
            let vecs = vec![vec![sim, (1.0 - sim * sim).sqrt()]];
            store.upsert_document(path, mtime, &hash, &title, &tags, &chunks, &vecs, "m").unwrap();
        }
        let filter = SearchFilter { mode: SearchMode::Semantic, ..Default::default() };
        assert_eq!(
            paths_for(&store, "anything", &[1.0, 0.0], "m", &filter),
            [
                "/tmp/ws/archive/best.md",
                "/tmp/ws/old.md",
                "/tmp/ws/new.md",
                "/tmp/ws/tie.md",
                "/tmp/ws/archive/tie.md"
            ]
        );
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn dotted_and_dotless_i_match_in_every_case() {
        let tmp_db = std::env::temp_dir().join("marklens-dotless-i.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        add_doc(&mut store, "/tmp/lower.md", "# Rapor\nsızma testi ve kullanıcı girişi", "m");
        add_doc(&mut store, "/tmp/upper.md", "# RAPOR\nSIZMA TESTİ VE KULLANICI GİRİŞİ", "m");
        let filter = SearchFilter { mode: SearchMode::Exact, ..Default::default() };
        let found = |store: &VectorStore, q: &str| paths_for(store, q, &[], "m", &filter).len();
        let queries = ["sızma", "SIZMA", "Sızma", "sizma", "KULLANICI girişi", "\"sızma testi\"", "\"SIZMA TESTİ\""];
        for q in queries {
            assert_eq!(found(&store, q), 2, "{q}");
        }

        // A database from before this change finds what it did before, and everything once upgraded.
        store
            .conn
            .execute_batch(
                "DELETE FROM settings WHERE key = 'fts_dotless_i_folded';
                 DELETE FROM chunks_fts;
                 INSERT INTO chunks_fts(rowid, chunk_id, doc_path, heading, text)
                     SELECT id, id, doc_path, heading, text FROM chunks;",
            )
            .unwrap();
        assert_eq!(found(&store, "sızma"), 1);
        assert_eq!(found(&store, "SIZMA"), 1);
        store.optimize_schema().unwrap();
        for q in queries {
            assert_eq!(found(&store, q), 2, "{q}");
        }
        // The stored note itself keeps its letters.
        assert_eq!(count(&store, "SELECT COUNT(*) FROM chunks WHERE text LIKE '%sızma testi%'"), 1);
        store.remove_document("/tmp/lower.md").unwrap();
        assert_eq!(found(&store, "sızma"), 1);
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn asking_for_more_results_reaches_every_match() {
        let tmp_db = std::env::temp_dir().join("marklens-more-results.db");
        let _ = std::fs::remove_file(&tmp_db);
        let mut store = VectorStore::open(&tmp_db).unwrap();
        for i in 0..70 {
            let words = "filler ".repeat(i % 9);
            add_doc(&mut store, &format!("/tmp/{i}.md"), &format!("# N{i}\ngateway {words} note {i}"), "m");
        }
        let qvec = l2_normalize(fast_local_hash_embed("gateway"));
        for mode in [SearchMode::Hybrid, SearchMode::Exact, SearchMode::Semantic] {
            let filter = SearchFilter { mode, ..Default::default() };
            // The app asks for one more than it shows, to know whether there is a next page.
            let mut shown = HashSet::new();
            for limit in [15, 30, 45, 60, 75] {
                let hits = store
                    .hybrid_search_filtered("gateway", &qvec, "m", limit + 1, &filter, None, &[])
                    .unwrap();
                assert_eq!(hits.len(), (limit + 1).min(70), "{mode:?} {limit}");
                shown.extend(hits.into_iter().take(limit).map(|h| h.path));
                assert!(shown.len() >= limit.min(70));
            }
            assert_eq!(shown.len(), 70, "{mode:?}");
        }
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
