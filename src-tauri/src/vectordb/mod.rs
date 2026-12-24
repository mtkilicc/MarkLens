pub mod chunker;
pub mod embedder;
mod onnx_mapped;
pub mod store;

use crate::navigator::should_skip_dir;
use chunker::{extract_outline, extract_section, HeadingOutline};
use embedder::{
    default_shared_models_dir, has_nul_byte, normalize_ext_list, normalize_pattern_list, Embedder,
    EmbedderConfig, EmbedderProvider, FolderRule, MAX_INDEX_FILE_BYTES,
};
use serde::Serialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};
use store::{
    now_millis, path_matches_prefix, sha256_hex, DocumentSummary, IndexingState, RelatedDoc,
    SearchFilter, SearchMode, SearchResult, StoreStats, TagCount, VectorStore,
};
use tauri::{AppHandle, Emitter};

pub fn default_app_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("MARKLENS_DATA_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::data_dir()
        .map(|d| d.join("com.marklens.desktop"))
        .unwrap_or_else(|| std::env::temp_dir().join("marklens"))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReindexSummary {
    pub indexed: usize,
    pub skipped: usize,
    pub pruned: usize,
    pub total: usize,
    pub stats: StoreStats,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentReadResult {
    pub path: String,
    pub file_name: String,
    pub title: String,
    pub tags: Vec<String>,
    pub total_lines: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub outline: Vec<HeadingOutline>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorStatus {
    pub stats: StoreStats,
    pub onnx_loaded: bool,
    pub indexing: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexing_progress: Option<IndexingState>,
}

struct IndexingGuard {
    store: Arc<Mutex<VectorStore>>,
    local_flag: Arc<Mutex<bool>>,
    pid: u32,
}

impl Drop for IndexingGuard {
    fn drop(&mut self) {
        if let Ok(mut flag) = self.local_flag.lock() {
            *flag = false;
        }
        if let Ok(store) = self.store.lock() {
            store.clear_indexing_state(self.pid);
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorProgressEvent {
    #[serde(default)]
    pub phase: String,
    pub indexed: usize,
    pub skipped: usize,
    pub total: usize,
    pub current_file: String,
    /// Position inside the current step: chunks of `current_file` while indexing, removed documents
    /// while cleaning. `part_total` is 0 when there is nothing to show.
    pub part_done: usize,
    pub part_total: usize,
    pub done: bool,
    pub error: Option<String>,
}

/// Sends progress to the caller and to the heartbeat other processes read, each at its own pace.
struct Progress<'a, F: FnMut(VectorProgressEvent)> {
    store: Arc<Mutex<VectorStore>>,
    pid: u32,
    emit: &'a mut F,
    last_emit: Option<Instant>,
    last_heartbeat: Option<Instant>,
}

impl<F: FnMut(VectorProgressEvent)> Progress<'_, F> {
    const EMIT_EVERY: Duration = Duration::from_millis(120);
    const HEARTBEAT_EVERY: Duration = Duration::from_millis(1200);

    /// Dropped when the last report was a moment ago.
    fn report(&mut self, ev: VectorProgressEvent) {
        let due = |last: Option<Instant>, every: Duration| last.map_or(true, |t| t.elapsed() >= every);
        if due(self.last_heartbeat, Self::HEARTBEAT_EVERY) {
            self.heartbeat(&ev);
        }
        if due(self.last_emit, Self::EMIT_EVERY) {
            self.last_emit = Some(Instant::now());
            (self.emit)(ev);
        }
    }

    /// Always delivered: the start of a phase, or the end of the run.
    fn announce(&mut self, ev: VectorProgressEvent) {
        self.heartbeat(&ev);
        self.last_emit = Some(Instant::now());
        (self.emit)(ev);
    }

    fn heartbeat(&mut self, ev: &VectorProgressEvent) {
        self.last_heartbeat = Some(Instant::now());
        if let Ok(store) = self.store.lock() {
            let _ = store.set_indexing_state(&IndexingState {
                active: true,
                pid: self.pid,
                phase: ev.phase.clone(),
                indexed: ev.indexed,
                skipped: ev.skipped,
                total: ev.total,
                heartbeat_ms: now_millis(),
            });
        }
    }
}

/// A document that waits for its embeddings.
struct PendingDoc {
    path: String,
    mtime: i64,
    hash: String,
    title: String,
    tags: Vec<String>,
    chunks: Vec<chunker::DocChunk>,
}

/// Chunks embedded per step. Progress, heartbeat and cancellation happen between steps.
const EMBED_BATCH_CHUNKS: usize = 32;
/// Documents, or chunks of an older model, removed per transaction.
const PRUNE_BATCH: usize = 200;
const PRUNE_BATCH_CHUNKS: usize = 2000;

fn short_file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string()
}

/// The document that chunk number `chunk` (0-based, counted over the batch) belongs to, and the
/// position inside that document.
fn locate_chunk(batch: &[PendingDoc], chunk: usize) -> Option<(&PendingDoc, usize)> {
    let mut offset = 0usize;
    for doc in batch {
        if chunk < offset + doc.chunks.len() {
            return Some((doc, chunk - offset));
        }
        offset += doc.chunks.len();
    }
    None
}

#[derive(Clone)]
pub struct VectorEngine {
    data_dir: PathBuf,
    store: Arc<Mutex<VectorStore>>,
    /// Read-only connection for quick lookups. `store` can be busy for a long time while indexing.
    reader: Arc<Mutex<VectorStore>>,
    embedder: Embedder,
    indexing: Arc<Mutex<bool>>,
    cancel_flag: Arc<AtomicBool>,
    last_job: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
}

impl VectorEngine {
    pub fn new(app_data_dir: PathBuf) -> Result<Self, String> {
        let db_path = app_data_dir.join("vectors.db");
        let models_dir = default_shared_models_dir();
        let store = VectorStore::open(&db_path)?;
        let reader = VectorStore::open_reader(&db_path)?;
        Ok(Self {
            data_dir: app_data_dir,
            store: Arc::new(Mutex::new(store)),
            reader: Arc::new(Mutex::new(reader)),
            embedder: Embedder::new(models_dir),
            indexing: Arc::new(Mutex::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            last_job: Arc::default(),
        })
    }

    #[cfg(test)]
    pub fn new_for_tests(app_data_dir: PathBuf) -> Result<Self, String> {
        let db_path = app_data_dir.join("vectors.db");
        let models_dir = app_data_dir.join("models");
        let store = VectorStore::open(&db_path)?;
        let reader = VectorStore::open_reader(&db_path)?;
        Ok(Self {
            data_dir: app_data_dir,
            store: Arc::new(Mutex::new(store)),
            reader: Arc::new(Mutex::new(reader)),
            embedder: Embedder::new_mock_for_tests(models_dir),
            indexing: Arc::new(Mutex::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            last_job: Arc::default(),
        })
    }

    /// One-time upgrades of an older database. Can take seconds, so call it from a background thread.
    pub fn optimize_storage(&self) -> Result<(), String> {
        self.store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?
            .optimize_schema()
    }

    pub fn cancel_reindex(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn status(&self) -> Result<VectorStatus, String> {
        let (stats, persisted) = {
            let store = self
                .reader
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            (store.stats(), store.get_active_indexing_state())
        };
        let local_indexing = *self.indexing.lock().unwrap_or_else(|e| e.into_inner());
        let indexing = local_indexing || persisted.is_some();
        Ok(VectorStatus {
            stats,
            onnx_loaded: self.embedder.is_onnx_loaded(),
            indexing,
            indexing_progress: persisted,
        })
    }

    pub fn update_config(&self, mut cfg: EmbedderConfig) -> Result<VectorStatus, String> {
        cfg.indexed_extensions = normalize_ext_list(&cfg.indexed_extensions);
        if cfg.indexed_extensions.is_empty() {
            cfg.indexed_extensions = vec!["md".to_string()];
        }
        cfg.exclude_extensions = normalize_ext_list(&cfg.exclude_extensions);
        cfg.exclude_patterns = normalize_pattern_list(&cfg.exclude_patterns);
        {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.set_config(&cfg)?;
        }
        self.status()
    }

    pub fn add_folder(&self, folder: String) -> Result<VectorStatus, String> {
        let p = Path::new(&folder);
        if !p.is_dir() {
            return Err(format!("Folder does not exist: {folder}"));
        }
        let canon = std::fs::canonicalize(p)
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .to_string();
        {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let mut rules = store.get_folder_rules();
            if !rules.iter().any(|r| r.path == canon) {
                rules.push(FolderRule::new(canon));
                store.set_folder_rules(&rules)?;
            }
        }
        self.status()
    }

    pub fn update_folder_rule(&self, mut rule: FolderRule) -> Result<VectorStatus, String> {
        let p = Path::new(&rule.path);
        if !p.is_dir() {
            return Err(format!("Folder does not exist: {}", rule.path));
        }
        rule.collection = rule.collection.trim().to_string();
        rule.include_extensions = normalize_ext_list(&rule.include_extensions);
        rule.exclude_extensions = normalize_ext_list(&rule.exclude_extensions);
        rule.include_patterns = normalize_pattern_list(&rule.include_patterns);
        rule.exclude_patterns = normalize_pattern_list(&rule.exclude_patterns);
        let target_canon = std::fs::canonicalize(p)
            .map(|c| c.to_string_lossy().to_string())
            .unwrap_or_else(|_| rule.path.clone());
        {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let mut rules = store.get_folder_rules();
            if let Some(existing) = rules
                .iter_mut()
                .find(|r| r.path == rule.path || r.path == target_canon)
            {
                existing.collection = rule.collection;
                existing.include_extensions = rule.include_extensions;
                existing.exclude_extensions = rule.exclude_extensions;
                existing.include_patterns = rule.include_patterns;
                existing.exclude_patterns = rule.exclude_patterns;
                existing.isolated = rule.isolated;
            } else {
                rule.path = target_canon;
                rules.push(rule);
            }
            store.set_folder_rules(&rules)?;
        }
        self.status()
    }

    pub fn remove_folder(&self, folder: String) -> Result<VectorStatus, String> {
        let (status, _) = self.remove_folder_with_prune(folder, true)?;
        Ok(status)
    }

    pub fn remove_folder_with_prune(
        &self,
        folder: String,
        prune: bool,
    ) -> Result<(VectorStatus, usize), String> {
        let target_canon = std::fs::canonicalize(&folder)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| folder.clone());
        let pruned = {
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let mut rules = store.get_folder_rules();
            rules.retain(|r| r.path != folder && r.path != target_canon);
            store.set_folder_rules(&rules)?;
            if prune {
                let mut n = store.remove_documents_under_prefix(&target_canon)?;
                if target_canon != folder {
                    n += store.remove_documents_under_prefix(&folder)?;
                }
                if n >= 10 {
                    let _ = store.compact();
                }
                n
            } else {
                0
            }
        };
        Ok((self.status()?, pruned))
    }

    pub async fn compact(&self) -> Result<VectorStatus, String> {
        let store_arc = Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || {
            let store = store_arc
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.compact()
        })
        .await
        .map_err(|e| format!("Compact task failed: {e}"))??;
        self.status()
    }

    /// Runs index updates of single files in the background, one after another in the order of the calls.
    /// Side by side, the update of a rename could write old text over that of a later save.
    pub fn run_in_order(&self, job: impl std::future::Future<Output = ()> + Send + 'static) {
        let mut last = self.last_job.lock().unwrap_or_else(|e| e.into_inner());
        let before = last.take();
        *last = Some(tauri::async_runtime::spawn(async move {
            if let Some(before) = before {
                let _ = before.await;
            }
            job.await;
        }));
    }

    /// Takes over a renamed or moved file or folder, so that it need not be embedded again.
    /// Folder rules and standalone files under the old path follow it.
    pub async fn path_moved(&self, old: &Path, new: &Path) -> Result<(), String> {
        let (old_s, new_s) = (old.to_string_lossy().to_string(), new.to_string_lossy().to_string());
        let is_dir = new.is_dir();
        let store_arc = Arc::clone(&self.store);
        let has_new_files = tokio::task::spawn_blocking(move || {
            let mut store = store_arc.lock().map_err(|_| "Store lock poisoned".to_string())?;
            let cfg = store.get_config();
            let mut rules = store.get_folder_rules();
            let mut standalone = store.get_standalone_files();
            let follow = |p: &String| path_matches_prefix(p, &old_s).then(|| format!("{new_s}{}", &p[old_s.len()..]));
            let targets: Vec<String> = rules.iter().map(|r| &r.path).chain(&standalone).filter_map(follow).collect();
            if !targets.is_empty() {
                // The rule of a folder that was at the new place before, and is in the Trash now, gives way.
                rules.retain(|r| !targets.contains(&r.path));
                standalone.retain(|f| !targets.contains(f));
                for path in rules.iter_mut().map(|r| &mut r.path).chain(standalone.iter_mut()) {
                    if let Some(target) = follow(path) {
                        *path = target;
                    }
                }
                store.set_folder_rules(&rules)?;
                store.set_standalone_files(&standalone)?;
            }
            if !is_dir {
                // The title of a note without a heading is its file name, so index it anew.
                return store.remove_document(&old_s).map(|_| false);
            }
            store.move_documents(&old_s, &new_s)?;
            let mut known = store.document_paths()?;
            known.retain(|p| path_matches_prefix(p, &new_s));
            // Documents that no indexed folder covers any more would stay in the results for good.
            let (kept, gone): (Vec<String>, Vec<String>) = known.into_iter().partition(|p| {
                let path = Path::new(p);
                standalone.contains(p)
                    || find_most_specific_rule(path, &rules)
                        .is_some_and(|r| cfg.should_index_file(path, Path::new(&r.path), Some(&r)))
            });
            store.remove_documents(&gone)?;
            drop(store);

            let Some(rule) = find_most_specific_rule(Path::new(&new_s), &rules) else { return Ok(false) };
            let kept: HashSet<String> = kept.into_iter().collect();
            let on_disk = collect_files_cancellable(
                Path::new(&new_s), &cfg, Some(&rule), &AtomicBool::new(false), |_, _, _| {},
            );
            Ok(on_disk.iter().any(|f| !kept.contains(f.to_string_lossy().as_ref())))
        })
        .await
        .map_err(|e| e.to_string())??;

        let standalone = self.store.lock().is_ok_and(|s| s.get_standalone_files().iter().any(|f| Path::new(f) == new));
        if !is_dir && (standalone || self.is_path_in_indexed_folders(new)) {
            return self.index_single_file(new).await;
        }
        if has_new_files {
            // Files that were not indexed at the old place.
            self.reindex_with_progress(Some(&new.to_string_lossy()), None, |_| {}).await?;
        }
        Ok(())
    }

    /// Forgets the documents of a file or folder that went to the Trash. Folder rules stay, so that
    /// putting it back brings everything back.
    pub fn path_removed(&self, path: &Path) -> Result<usize, String> {
        let mut store = self.store.lock().map_err(|_| "Store lock poisoned".to_string())?;
        store.remove_documents_under_prefix(&path.to_string_lossy())
    }

    pub fn is_path_in_indexed_folders(&self, path: &Path) -> bool {
        let Ok(store) = self.reader.lock() else { return false };
        let rules = store.get_folder_rules();
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        rules.iter().any(|r| canon.starts_with(Path::new(&r.path)))
    }

    pub fn is_allowed_resource_path(&self, path: &Path) -> bool {
        let Ok(store) = self.reader.lock() else { return false };
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let p_str = canon.to_string_lossy().to_string();
        if store.is_indexed_document(&p_str) {
            return true;
        }
        let rules = store.get_folder_rules();
        if rules.iter().any(|r| canon.starts_with(Path::new(&r.path))) {
            return true;
        }
        let standalone = store.get_standalone_files();
        standalone.iter().any(|f| f == &p_str)
    }

    pub async fn init_onnx(&self) -> Result<VectorStatus, String> {
        self.embedder.ensure_onnx_ready().await?;
        self.status()
    }

    pub async fn index_single_file(&self, path: &Path) -> Result<(), String> {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let (cfg, matched_rule) = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let cfg = store.get_config();
            let rules = store.get_folder_rules();
            let rule = find_most_specific_rule(&canon, &rules);
            (cfg, rule)
        };
        let model_id = cfg.model_id();
        let root_ref = matched_rule
            .as_ref()
            .map(|r| Path::new(r.path.as_str()))
            .unwrap_or_else(|| canon.parent().unwrap_or(&canon));
        let p_str = canon.to_string_lossy().to_string();
        if !cfg.should_index_file(&canon, root_ref, matched_rule.as_ref()) {
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let _ = store.remove_document(&p_str);
            return Ok(());
        }
        let raw = std::fs::read_to_string(&canon).map_err(|e| e.to_string())?;
        let mtime = file_mtime(&canon);
        let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(&raw, &canon);

        let needs = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.needs_reindex(&p_str, mtime, &hash, &model_id)
        };
        if !needs {
            return Ok(());
        }

        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let vecs = self.embedder.embed_documents(&cfg, &texts).await?;

        let mut store = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?;
        store.upsert_document(&p_str, mtime, &hash, &title, &tags, &chunks, &vecs, &model_id)
    }

    pub async fn index_single_file_ad_hoc(
        &self,
        path: &Path,
        force: bool,
    ) -> Result<VectorStatus, String> {
        if !path.is_file() {
            return Err(format!("File does not exist: {}", path.display()));
        }
        let canon = std::fs::canonicalize(path).map_err(|e| format!("Invalid path: {e}"))?;
        let meta = std::fs::metadata(&canon).map_err(|e| e.to_string())?;
        if meta.len() > MAX_INDEX_FILE_BYTES {
            return Err(format!(
                "File exceeds maximum index size ({} bytes > {} bytes)",
                meta.len(),
                MAX_INDEX_FILE_BYTES
            ));
        }
        if has_nul_byte(&canon) {
            return Err("Binary file cannot be indexed.".to_string());
        }
        let raw = std::fs::read_to_string(&canon).map_err(|e| format!("File is not valid UTF-8: {e}"))?;
        let p_str = canon.to_string_lossy().to_string();

        let cfg = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let rules = store.get_folder_rules();
            if !rules.iter().any(|r| canon.starts_with(Path::new(&r.path))) {
                let mut standalone = store.get_standalone_files();
                if !standalone.contains(&p_str) {
                    standalone.push(p_str.clone());
                    store.set_standalone_files(&standalone)?;
                }
            }
            store.get_config()
        };

        let model_id = cfg.model_id();
        let mtime = file_mtime(&canon);
        let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(&raw, &canon);

        let needs = if force {
            true
        } else {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.needs_reindex(&p_str, mtime, &hash, &model_id)
        };

        if needs && !chunks.is_empty() {
            let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
            let vecs = self.embedder.embed_documents(&cfg, &texts).await?;
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.upsert_document(&p_str, mtime, &hash, &title, &tags, &chunks, &vecs, &model_id)?;
        }
        self.status()
    }

    pub async fn reindex_all(&self, app: AppHandle) -> Result<VectorStatus, String> {
        let summary = self
            .reindex_with_progress(None, None, |ev| {
                let _ = app.emit("vector-progress", ev);
            })
            .await;
        match summary {
            Ok(s) => Ok(VectorStatus {
                stats: s.stats,
                onnx_loaded: self.embedder.is_onnx_loaded(),
                indexing: false,
                indexing_progress: None,
            }),
            Err(e) => {
                let _ = app.emit(
                    "vector-progress",
                    VectorProgressEvent {
                        phase: "error".to_string(),
                        done: true,
                        error: Some(e.clone()),
                        ..Default::default()
                    },
                );
                Err(e)
            }
        }
    }

    pub async fn reindex_with_progress<F>(
        &self,
        filter_folder: Option<&str>,
        filter_collection: Option<&str>,
        mut on_progress: F,
    ) -> Result<ReindexSummary, String>
    where
        F: FnMut(VectorProgressEvent),
    {
        {
            let mut flag = self.indexing.lock().unwrap_or_else(|e| e.into_inner());
            if *flag {
                return Err("Indexing is already running.".to_string());
            }
            *flag = true;
        }
        let pid = std::process::id();
        let _guard = IndexingGuard {
            store: Arc::clone(&self.store),
            local_flag: Arc::clone(&self.indexing),
            pid,
        };
        // Declared after the guard: a refused run must not hold or outlive the machine-wide lock.
        let _machine_lock = acquire_indexing_lock(self.embedder.models_dir())?;
        // macOS slows an app down to background priority while its window is hidden.
        let _activity = crate::app_nap::prevent("Indexing documents");
        self.cancel_flag.store(false, Ordering::Relaxed);
        let mut progress = Progress {
            store: Arc::clone(&self.store),
            pid,
            emit: &mut on_progress,
            last_emit: None,
            last_heartbeat: None,
        };
        self.run_reindex_inner(filter_folder, filter_collection, &mut progress)
            .await
    }

    async fn run_reindex_inner<F>(
        &self,
        filter_folder: Option<&str>,
        filter_collection: Option<&str>,
        progress: &mut Progress<'_, F>,
    ) -> Result<ReindexSummary, String>
    where
        F: FnMut(VectorProgressEvent),
    {
        progress.announce(VectorProgressEvent {
            phase: "preparing".to_string(),
            ..Default::default()
        });
        let this = self.clone();
        // Best effort: indexing also works, only slower, without the upgrades.
        let _ = tokio::task::spawn_blocking(move || this.optimize_storage()).await;

        let (rules, standalone, cfg) = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            (
                store.get_folder_rules(),
                store.get_standalone_files(),
                store.get_config(),
            )
        };
        let model_id = cfg.model_id();
        let scoped = filter_folder.is_some() || filter_collection.is_some();

        let target_folder_canon = filter_folder.map(|f| {
            std::fs::canonicalize(f)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| f.to_string())
        });
        let target_collection = filter_collection
            .map(|c| c.trim().to_lowercase())
            .filter(|c| !c.is_empty());

        let selected_rules: Vec<FolderRule> = rules
            .into_iter()
            .filter(|r| {
                if let Some(ref tf) = target_folder_canon {
                    if !path_matches_prefix(&r.path, tf) && !path_matches_prefix(tf, &r.path) {
                        return false;
                    }
                }
                if let Some(ref tc) = target_collection {
                    if r.collection.trim().to_lowercase() != *tc {
                        return false;
                    }
                }
                true
            })
            .collect();

        let cancel_flag = Arc::clone(&self.cancel_flag);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<VectorProgressEvent>();

        // Taken before the scan: a file that is indexed while the scan runs is not in its list, but not gone.
        let known: Vec<String> = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            if scoped {
                let filter = SearchFilter {
                    include_isolated: true,
                    ..Default::default()
                };
                let prefixes: Vec<String> = selected_rules.iter().map(|r| r.path.clone()).collect();
                store
                    .list_documents(&filter, Some(&prefixes), &[], None, 100_000, 0)?
                    .into_iter()
                    .map(|d| d.path)
                    .collect()
            } else {
                store.document_paths()?
            }
        };

        let selected_rules_scan = selected_rules.clone();
        let cfg_scan = cfg.clone();
        let standalone_scan = standalone.clone();
        let scan_handle = tokio::task::spawn_blocking(move || {
            let mut files: Vec<PathBuf> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for rule in &selected_rules_scan {
                if cancel_flag.load(Ordering::Relaxed) {
                    break;
                }
                let found = collect_files_cancellable(
                    Path::new(&rule.path),
                    &cfg_scan,
                    Some(rule),
                    &cancel_flag,
                    |dirs_scanned, files_found, cur_dir| {
                        let _ = tx.send(VectorProgressEvent {
                            phase: "scanning".to_string(),
                            total: files_found,
                            current_file: format!("{dirs_scanned} dirs · {cur_dir}"),
                            ..Default::default()
                        });
                    },
                );
                for p in found {
                    let ps = p.to_string_lossy().to_string();
                    if seen.insert(ps) {
                        files.push(p);
                    }
                }
            }
            if !scoped && !cancel_flag.load(Ordering::Relaxed) {
                for f in &standalone_scan {
                    let p = PathBuf::from(f);
                    if p.is_file() {
                        let canon = std::fs::canonicalize(&p).unwrap_or(p);
                        let ps = canon.to_string_lossy().to_string();
                        if seen.insert(ps) {
                            files.push(canon);
                        }
                    }
                }
            }
            (files, seen)
        });

        while let Some(ev) = rx.recv().await {
            progress.report(ev);
        }
        let (files, seen) = scan_handle
            .await
            .map_err(|e| format!("Scan task failed: {e}"))?;

        let total = files.len();
        let mut indexed = 0usize;
        let mut skipped = 0usize;
        if self.is_cancelled() {
            return self.finish_reindex(progress, "cancelled", indexed, skipped, 0, total);
        }

        // Preload (mtime, content_hash) once so unchanged files skip disk reads & SHA-256 completely.
        let existing_mtimes = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            store.get_indexed_mtimes(&model_id)
        };

        let mut pending: Vec<PendingDoc> = Vec::new();
        let mut pending_chunks = 0usize;

        for (i, file) in files.iter().enumerate() {
            if self.is_cancelled() {
                break;
            }
            if i % 8 == 0 {
                tokio::task::yield_now().await;
            }

            let p_str = file.to_string_lossy().to_string();
            progress.report(VectorProgressEvent {
                phase: "indexing".to_string(),
                indexed,
                skipped,
                total,
                current_file: short_file_name(&p_str),
                ..Default::default()
            });

            // Fast path: unchanged mtime + existing chunks for current model_id => skip without reading file.
            let mtime = file_mtime(file);
            let known = existing_mtimes.get(&p_str);
            if known.is_some_and(|(old_mtime, _)| *old_mtime == mtime) {
                skipped += 1;
                continue;
            }

            let Ok(raw) = std::fs::read_to_string(file) else {
                skipped += 1;
                continue;
            };
            let hash = sha256_hex(&raw);
            if known.is_some_and(|(_, old_hash)| *old_hash == hash) {
                if let Ok(store) = self.store.lock() {
                    let _ = store.touch_document_mtime(&p_str, mtime);
                }
                skipped += 1;
                continue;
            }

            let (_, title, tags, chunks) = VectorStore::prepare_document_chunks(&raw, file);
            if chunks.is_empty() {
                skipped += 1;
                continue;
            }

            // Content-hash embedding reuse: identical duplicate files never recompute ONNX vectors!
            {
                let mut store = self
                    .store
                    .lock()
                    .map_err(|_| "Store lock poisoned".to_string())?;
                if let Some(vecs) =
                    store.find_embeddings_by_content_hash(&hash, &model_id, chunks.len())
                {
                    store.upsert_document(&p_str, mtime, &hash, &title, &tags, &chunks, &vecs, &model_id)?;
                    indexed += 1;
                    continue;
                }
            }

            pending_chunks += chunks.len();
            pending.push(PendingDoc {
                path: p_str,
                mtime,
                hash,
                title,
                tags,
                chunks,
            });
            if pending_chunks >= EMBED_BATCH_CHUNKS {
                let batch = std::mem::take(&mut pending);
                pending_chunks = 0;
                indexed = self
                    .embed_and_store(&cfg, &model_id, batch, progress, indexed, skipped, total)
                    .await?;
            }
        }
        if !pending.is_empty() && !self.is_cancelled() {
            indexed = self
                .embed_and_store(&cfg, &model_id, pending, progress, indexed, skipped, total)
                .await?;
        }
        if self.is_cancelled() {
            return self.finish_reindex(progress, "cancelled", indexed, skipped, 0, total);
        }

        let missing: Vec<String> = known.into_iter().filter(|p| !seen.contains(p)).collect();

        // Removed in batches: the store is free in between, and Stop works here too.
        let mut pruned = 0usize;
        for batch in missing.chunks(PRUNE_BATCH) {
            if self.is_cancelled() {
                break;
            }
            self.store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?
                .remove_documents(batch)?;
            pruned += batch.len();
            progress.report(VectorProgressEvent {
                phase: "cleaning".to_string(),
                indexed,
                skipped,
                total,
                part_done: pruned,
                part_total: missing.len(),
                ..Default::default()
            });
            tokio::task::yield_now().await;
        }
        let mut stale_chunks = 0usize;
        while !scoped && !self.is_cancelled() {
            let n = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?
                .prune_stale_model_chunks(&model_id, PRUNE_BATCH_CHUNKS)
                .unwrap_or(0);
            if n == 0 {
                break;
            }
            stale_chunks += n;
            tokio::task::yield_now().await;
        }
        if self.is_cancelled() {
            return self.finish_reindex(progress, "cancelled", indexed, skipped, pruned, total);
        }

        if pruned + stale_chunks >= 50 {
            progress.announce(VectorProgressEvent {
                phase: "compacting".to_string(),
                indexed,
                skipped,
                total,
                ..Default::default()
            });
            let store_arc = Arc::clone(&self.store);
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(store) = store_arc.lock() {
                    let _ = store.compact();
                }
            })
            .await;
        }
        self.finish_reindex(progress, "done", indexed, skipped, pruned, total)
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed)
    }

    /// Embed the batch step by step, then write its documents. Returns the new number of indexed
    /// documents. When cancelled midway, documents that are fully embedded are still written.
    #[allow(clippy::too_many_arguments)]
    async fn embed_and_store<F>(
        &self,
        cfg: &EmbedderConfig,
        model_id: &str,
        batch: Vec<PendingDoc>,
        progress: &mut Progress<'_, F>,
        mut indexed: usize,
        skipped: usize,
        total: usize,
    ) -> Result<usize, String>
    where
        F: FnMut(VectorProgressEvent),
    {
        if cfg.provider == EmbedderProvider::OnnxMultilingual && !self.embedder.is_onnx_loaded() {
            progress.announce(VectorProgressEvent {
                phase: "loading_model".to_string(),
                indexed,
                skipped,
                total,
                current_file: "MultilingualE5Small ONNX".to_string(),
                ..Default::default()
            });
        }
        let texts: Vec<String> = batch
            .iter()
            .flat_map(|d| d.chunks.iter().map(|c| c.text.clone()))
            .collect();
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        for step in texts.chunks(EMBED_BATCH_CHUNKS) {
            if self.is_cancelled() {
                break;
            }
            vecs.extend(self.embedder.embed_documents(cfg, step).await?);
            if let Some((doc, pos)) = locate_chunk(&batch, vecs.len().saturating_sub(1)) {
                progress.report(VectorProgressEvent {
                    phase: "indexing".to_string(),
                    indexed,
                    skipped,
                    total,
                    current_file: short_file_name(&doc.path),
                    part_done: pos + 1,
                    part_total: doc.chunks.len(),
                    ..Default::default()
                });
            }
        }

        let mut rest = vecs.as_slice();
        for doc in &batch {
            if rest.len() < doc.chunks.len() {
                break;
            }
            let (doc_vecs, tail) = rest.split_at(doc.chunks.len());
            rest = tail;
            // Locked per document, so searches do not wait for the whole batch.
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            // Renamed, deleted, or saved in MarkLens since it was read: do not bring the old state back.
            let path = Path::new(&doc.path);
            let mtime = file_mtime(path);
            if !path.is_file() || (mtime != doc.mtime && store.indexed_mtime(&doc.path) == Some(mtime)) {
                continue;
            }
            store.upsert_document(
                &doc.path,
                doc.mtime,
                &doc.hash,
                &doc.title,
                &doc.tags,
                &doc.chunks,
                doc_vecs,
                model_id,
            )?;
            indexed += 1;
        }
        Ok(indexed)
    }

    fn finish_reindex<F>(
        &self,
        progress: &mut Progress<'_, F>,
        phase: &str,
        indexed: usize,
        skipped: usize,
        pruned: usize,
        total: usize,
    ) -> Result<ReindexSummary, String>
    where
        F: FnMut(VectorProgressEvent),
    {
        progress.announce(VectorProgressEvent {
            phase: phase.to_string(),
            indexed,
            skipped,
            total,
            done: true,
            ..Default::default()
        });
        let stats = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?
            .stats();
        Ok(ReindexSummary {
            indexed,
            skipped,
            pruned,
            total,
            stats,
        })
    }

    pub async fn search(&self, query: &str, top_k: usize) -> Result<Vec<SearchResult>, String> {
        self.search_filtered(query, top_k, SearchFilter::default()).await
    }

    pub async fn search_filtered(
        &self,
        query: &str,
        top_k: usize,
        filter: SearchFilter,
    ) -> Result<Vec<SearchResult>, String> {
        let q = query.trim();
        if q.is_empty() {
            return Ok(Vec::new());
        }
        let (cfg, allowed_prefixes, excluded_prefixes) = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let cfg = store.get_config();
            let prefixes = resolve_collection_prefixes(&store, filter.collection.as_deref());
            let excluded = resolve_excluded_isolated_prefixes(&store, &filter);
            (cfg, prefixes, excluded)
        };
        if let Some(ref p) = allowed_prefixes {
            if p.is_empty() {
                return Ok(Vec::new());
            }
        }
        let qvec = if filter.mode == SearchMode::Exact {
            Vec::new()
        } else {
            self.embedder.embed_query(&cfg, q).await?
        };
        let store = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?;
        store.hybrid_search_filtered(
            q,
            &qvec,
            &cfg.model_id(),
            top_k,
            &filter,
            allowed_prefixes.as_deref(),
            &excluded_prefixes,
        )
    }

    pub async fn related(
        &self,
        path: &str,
        content_preview: Option<&str>,
        top_k: usize,
    ) -> Result<Vec<RelatedDoc>, String> {
        self.related_filtered(path, content_preview, top_k, SearchFilter::default())
            .await
    }

    pub async fn related_filtered(
        &self,
        path: &str,
        content_preview: Option<&str>,
        top_k: usize,
        filter: SearchFilter,
    ) -> Result<Vec<RelatedDoc>, String> {
        let (cfg, allowed_prefixes, excluded_prefixes) = {
            let store = self
                .store
                .lock()
                .map_err(|_| "Store lock poisoned".to_string())?;
            let cfg = store.get_config();
            let prefixes = resolve_collection_prefixes(&store, filter.collection.as_deref());
            let excluded = resolve_excluded_isolated_prefixes(&store, &filter);
            (cfg, prefixes, excluded)
        };
        if let Some(ref p) = allowed_prefixes {
            if p.is_empty() {
                return Ok(Vec::new());
            }
        }
        let fallback_vec = if let Some(txt) = content_preview {
            let snippet: String = txt.chars().take(1200).collect();
            if !snippet.trim().is_empty() {
                self.embedder.embed_query(&cfg, &snippet).await.ok()
            } else {
                None
            }
        } else {
            None
        };
        let canon = if !path.is_empty() {
            std::fs::canonicalize(path)
                .unwrap_or_else(|_| PathBuf::from(path))
                .to_string_lossy()
                .to_string()
        } else {
            String::new()
        };
        let store = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?;
        store.related_documents_filtered(
            &canon,
            fallback_vec.as_deref(),
            &cfg.model_id(),
            top_k,
            &filter,
            allowed_prefixes.as_deref(),
            &excluded_prefixes,
        )
    }

    pub fn list_documents(
        &self,
        filter: SearchFilter,
        query_substr: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<DocumentSummary>, String> {
        let store = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?;
        let prefixes = resolve_collection_prefixes(&store, filter.collection.as_deref());
        let excluded = resolve_excluded_isolated_prefixes(&store, &filter);
        store.list_documents(&filter, prefixes.as_deref(), &excluded, query_substr, limit, offset)
    }

    pub fn list_tags(&self, filter: SearchFilter) -> Result<Vec<TagCount>, String> {
        let store = self
            .store
            .lock()
            .map_err(|_| "Store lock poisoned".to_string())?;
        let prefixes = resolve_collection_prefixes(&store, filter.collection.as_deref());
        let excluded = resolve_excluded_isolated_prefixes(&store, &filter);
        store.list_tags(&filter, prefixes.as_deref(), &excluded)
    }

    pub fn read_document_slice(
        &self,
        path: &str,
        start_line: Option<usize>,
        end_line: Option<usize>,
        heading: Option<&str>,
        outline_only: bool,
    ) -> Result<DocumentReadResult, String> {
        let p = Path::new(path);
        if !p.is_file() {
            return Err(format!("File does not exist: {path}"));
        }
        let canon = std::fs::canonicalize(p).map_err(|e| format!("Invalid path: {e}"))?;
        let raw = std::fs::read_to_string(&canon).map_err(|e| format!("Failed to read file: {e}"))?;
        let normalized = raw.replace("\r\n", "\n");
        let lines: Vec<&str> = normalized.split('\n').collect();
        let total_lines = lines.len().max(1);
        let fallback_title = canon
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Document");
        let parsed = chunker::chunk_markdown(&normalized, fallback_title);
        let outline = extract_outline(&normalized);
        let file_name = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("document")
            .to_string();

        if outline_only {
            return Ok(DocumentReadResult {
                path: canon.to_string_lossy().to_string(),
                file_name,
                title: parsed.title,
                tags: parsed.tags,
                total_lines,
                start_line: 1,
                end_line: total_lines,
                outline,
                content: None,
            });
        }

        if let Some(hq) = heading.map(str::trim).filter(|s| !s.is_empty()) {
            let Some((s, e, content)) = extract_section(&normalized, hq) else {
                return Err(format!("Heading not found: {hq}"));
            };
            return Ok(DocumentReadResult {
                path: canon.to_string_lossy().to_string(),
                file_name,
                title: parsed.title,
                tags: parsed.tags,
                total_lines,
                start_line: s,
                end_line: e,
                outline,
                content: Some(content),
            });
        }

        let s_line = start_line.unwrap_or(1).max(1).min(total_lines);
        let e_line = end_line.unwrap_or(total_lines).max(s_line).min(total_lines);
        let mut content = lines[(s_line - 1)..e_line].join("\n");
        const MAX_CONTENT_BYTES: usize = 100 * 1024;
        if content.len() > MAX_CONTENT_BYTES {
            let mut cut = MAX_CONTENT_BYTES;
            while !content.is_char_boundary(cut) {
                cut -= 1;
            }
            content.truncate(cut);
            content.push_str("\n\n...[truncated at 100 KB — use startLine/endLine or heading to read more]");
        }

        Ok(DocumentReadResult {
            path: canon.to_string_lossy().to_string(),
            file_name,
            title: parsed.title,
            tags: parsed.tags,
            total_lines,
            start_line: s_line,
            end_line: e_line,
            outline,
            content: Some(content),
        })
    }
}

pub fn open_in_desktop_app(path: &str) -> Result<String, String> {
    let p = Path::new(path);
    if !p.exists() {
        return Err(format!("Path does not exist: {path}"));
    }
    let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let target = canon.to_string_lossy().to_string();

    #[cfg(target_os = "macos")]
    {
        let mut bundle: Option<PathBuf> = std::env::current_exe().ok().and_then(|exe| {
            exe.ancestors()
                .find(|a| a.extension().and_then(|e| e.to_str()) == Some("app"))
                .map(|a| a.to_path_buf())
        });
        if bundle.is_none() {
            let apps_bundle = PathBuf::from("/Applications/MarkLens.app");
            if apps_bundle.is_dir() {
                bundle = Some(apps_bundle);
            }
        }
        let mut cmd = std::process::Command::new("open");
        if let Some(b) = bundle {
            cmd.arg("-a").arg(b);
        }
        cmd.arg(&canon).spawn().map_err(|e| e.to_string())?;
        return Ok(target);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let gui_exe = if exe
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("marklens-cli"))
            .unwrap_or(false)
        {
            let sib = exe.with_file_name(if cfg!(windows) {
                "marklens.exe"
            } else {
                "marklens"
            });
            if sib.is_file() {
                sib
            } else {
                exe
            }
        } else {
            exe
        };
        std::process::Command::new(gui_exe)
            .arg(&canon)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(target);
    }
}

/// One indexing job per machine (app, CLI and MCP servers share the models folder, whatever their
/// data folder). The system releases the lock when the process ends, even after a crash.
fn acquire_indexing_lock(models_dir: &Path) -> Result<Option<std::fs::File>, String> {
    let _ = std::fs::create_dir_all(models_dir);
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(models_dir.join("indexing.lock"))
    else {
        return Ok(None);
    };
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => {
            Err("Indexing is already running in another MarkLens process.".to_string())
        }
        // File systems without lock support must not block indexing.
        Err(std::fs::TryLockError::Error(_)) => Ok(None),
    }
}

fn resolve_excluded_isolated_prefixes(
    store: &VectorStore,
    filter: &SearchFilter,
) -> Vec<String> {
    if filter.include_isolated {
        return Vec::new();
    }
    let want_col = filter
        .collection
        .as_deref()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());
    let target_folder = filter
        .folder
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|f| {
            std::fs::canonicalize(f)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| f.to_string())
        });

    store
        .get_folder_rules()
        .into_iter()
        .filter(|r| r.isolated)
        .filter(|r| {
            if let Some(ref wc) = want_col {
                if r.collection.trim().to_lowercase() == *wc {
                    return false;
                }
            }
            if let Some(ref tf) = target_folder {
                if path_matches_prefix(tf, &r.path) {
                    return false;
                }
            }
            true
        })
        .map(|r| r.path)
        .collect()
}

fn resolve_collection_prefixes(
    store: &VectorStore,
    collection: Option<&str>,
) -> Option<Vec<String>> {
    let want = collection?.trim().to_lowercase();
    if want.is_empty() {
        return None;
    }
    let prefixes = store
        .get_folder_rules()
        .into_iter()
        .filter(|r| r.collection.trim().to_lowercase() == want)
        .map(|r| r.path)
        .collect();
    Some(prefixes)
}

fn file_mtime(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .and_then(|t| t.duration_since(UNIX_EPOCH).map_err(std::io::Error::other))
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn find_most_specific_rule(file_path: &Path, rules: &[FolderRule]) -> Option<FolderRule> {
    rules
        .iter()
        .filter(|r| file_path.starts_with(Path::new(&r.path)))
        .max_by_key(|r| r.path.len())
        .cloned()
}

pub fn collect_files_for_rule(
    root: &Path,
    cfg: &EmbedderConfig,
    rule: Option<&FolderRule>,
) -> Vec<PathBuf> {
    let cancel = AtomicBool::new(false);
    collect_files_cancellable(root, cfg, rule, &cancel, |_, _, _| {})
}

/// Parallel, symlink-safe, extension-first directory walker using `entry.file_type()` (zero extra `stat()`).
pub fn collect_files_cancellable<F>(
    root: &Path,
    cfg: &EmbedderConfig,
    rule: Option<&FolderRule>,
    cancel_flag: &AtomicBool,
    on_scan_progress: F,
) -> Vec<PathBuf>
where
    F: Fn(usize, usize, &str) + Sync,
{
    if !root.is_dir() {
        return Vec::new();
    }
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let compiled = cfg.compile_rule(rule);

    // Seed initial queue from root synchronously so top-level subdirs fan out evenly across workers.
    let mut initial_dirs: Vec<PathBuf> = Vec::new();
    let mut initial_files: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&canon_root) {
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else { continue };
            let p = entry.path();
            if ft.is_dir() {
                if !should_skip_dir(name) && !compiled.is_dir_excluded(name, name) {
                    initial_dirs.push(p);
                }
            } else if ft.is_file() && compiled.matches_file_fast(&p, &canon_root, name) {
                initial_files.push(p);
            }
        }
    }

    if initial_dirs.is_empty() {
        return initial_files;
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 6))
        .unwrap_or(4)
        .min(initial_dirs.len());

    let work = Mutex::new(initial_dirs);
    let results = Mutex::new(initial_files);
    let dirs_scanned = AtomicUsize::new(1);
    let files_found = AtomicUsize::new(results.lock().map(|v| v.len()).unwrap_or(0));
    let active_workers = AtomicUsize::new(0);
    let last_emit = Mutex::new(Instant::now() - Duration::from_secs(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local_files: Vec<PathBuf> = Vec::new();
                let mut local_dirs: Vec<PathBuf> = Vec::new();
                loop {
                    if cancel_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let next_dir = {
                        let mut q = work.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(d) = q.pop() {
                            active_workers.fetch_add(1, Ordering::Relaxed);
                            Some(d)
                        } else {
                            None
                        }
                    };

                    let Some(dir) = next_dir else {
                        if active_workers.load(Ordering::Relaxed) == 0 {
                            break;
                        }
                        std::thread::yield_now();
                        continue;
                    };

                    if let Ok(rd) = std::fs::read_dir(&dir) {
                        for entry in rd.flatten() {
                            let Ok(ft) = entry.file_type() else { continue };
                            if ft.is_symlink() {
                                continue;
                            }
                            let name_os = entry.file_name();
                            let Some(name) = name_os.to_str() else { continue };
                            if ft.is_dir() {
                                if should_skip_dir(name) {
                                    continue;
                                }
                                let p = entry.path();
                                let excluded = if compiled.glob_excludes.is_empty() {
                                    compiled.is_dir_excluded(name, name)
                                } else {
                                    let rel = p
                                        .strip_prefix(&canon_root)
                                        .unwrap_or(&p)
                                        .to_string_lossy()
                                        .replace('\\', "/");
                                    compiled.is_dir_excluded(name, &rel)
                                };
                                if !excluded {
                                    local_dirs.push(p);
                                }
                            } else if ft.is_file() {
                                let p = entry.path();
                                if compiled.matches_file_fast(&p, &canon_root, name) {
                                    local_files.push(p);
                                    files_found.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }

                    if !local_dirs.is_empty() {
                        let mut q = work.lock().unwrap_or_else(|e| e.into_inner());
                        q.append(&mut local_dirs);
                    }
                    let d_count = dirs_scanned.fetch_add(1, Ordering::Relaxed) + 1;
                    active_workers.fetch_sub(1, Ordering::Relaxed);

                    if d_count % 64 == 0 {
                        let should_emit = last_emit
                            .try_lock()
                            .ok()
                            .map(|mut t| {
                                if t.elapsed() >= Duration::from_millis(150) {
                                    *t = Instant::now();
                                    true
                                } else {
                                    false
                                }
                            })
                            .unwrap_or(false);
                        if should_emit {
                            let label = dir
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("");
                            on_scan_progress(
                                d_count,
                                files_found.load(Ordering::Relaxed),
                                label,
                            );
                        }
                    }

                    if local_files.len() >= 128 {
                        let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                        r.append(&mut local_files);
                    }
                }
                if !local_files.is_empty() {
                    let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                    r.append(&mut local_files);
                }
            });
        }
    });

    results.into_inner().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
fn collect_markdown_files(root: &Path, cfg: &EmbedderConfig) -> Vec<PathBuf> {
    collect_files_for_rule(root, cfg, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_index_only_indexes_md_files() {
        let tmp = std::env::temp_dir().join("marklens-md-only-default");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        for name in ["a.md", "b.markdown", "c.mdx", "d.txt", "e.rs"] {
            std::fs::write(tmp.join(name), "# Test\ncontent").unwrap();
        }

        let default_cfg = EmbedderConfig::default();
        assert_eq!(default_cfg.indexed_extensions, vec!["md"]);
        let found = collect_markdown_files(&tmp, &default_cfg);
        assert_eq!(found.len(), 1);
        assert!(found[0].ends_with("a.md"));

        let mut extended = default_cfg.clone();
        extended.indexed_extensions = vec!["md".to_string(), "markdown".to_string()];
        let found2 = collect_markdown_files(&tmp, &extended);
        assert_eq!(found2.len(), 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn flexible_global_and_per_folder_rules() {
        let tmp = std::env::temp_dir().join("marklens-flexible-rules-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("Archive/old")).unwrap();
        std::fs::create_dir_all(tmp.join("notes")).unwrap();
        std::fs::write(tmp.join("readme.md"), "# Root").unwrap();
        std::fs::write(tmp.join("todo.txt"), "Buy milk").unwrap();
        std::fs::write(tmp.join("draft-plan.md"), "# Draft").unwrap();
        std::fs::write(tmp.join("notes/guide.md"), "# Guide").unwrap();
        std::fs::write(tmp.join("notes/extra.txt"), "Extra notes").unwrap();
        std::fs::write(tmp.join("notes/app.log"), "debug line").unwrap();
        std::fs::write(tmp.join("Archive/old/legacy.md"), "# Old").unwrap();
        std::fs::write(tmp.join("image.png"), b"\x89PNG\r\n\x1a\n\0\0").unwrap();
        std::fs::write(tmp.join("blob.custom"), b"hello\0world").unwrap();

        // Global md + txt
        let mut cfg = EmbedderConfig::default();
        cfg.indexed_extensions = vec!["md".to_string(), "txt".to_string()];
        let files = collect_files_for_rule(&tmp, &cfg, None);
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert!(names.contains(&"readme.md".to_string()));
        assert!(names.contains(&"todo.txt".to_string()));
        assert!(names.contains(&"extra.txt".to_string()));
        assert!(!names.contains(&"app.log".to_string()));
        assert!(!names.contains(&"image.png".to_string()));

        // Per-folder override: exclude draft* and Archive/**, exclude txt
        let rule = FolderRule {
            path: tmp.to_string_lossy().to_string(),
            collection: String::new(),
            include_extensions: vec!["md".to_string(), "txt".to_string()],
            exclude_extensions: vec!["txt".to_string()],
            include_patterns: Vec::new(),
            exclude_patterns: vec!["draft*".to_string(), "Archive/**".to_string()],
            isolated: false,
        };
        let filtered = collect_files_for_rule(&tmp, &cfg, Some(&rule));
        let fnames: Vec<String> = filtered
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(fnames.len(), 2, "got {fnames:?}");
        assert!(fnames.contains(&"readme.md".to_string()));
        assert!(fnames.contains(&"guide.md".to_string()));

        // Folder include_patterns restriction
        let only_notes = FolderRule {
            path: tmp.to_string_lossy().to_string(),
            collection: String::new(),
            include_extensions: vec!["md".to_string()],
            exclude_extensions: Vec::new(),
            include_patterns: vec!["notes/**".to_string()],
            exclude_patterns: Vec::new(),
            isolated: false,
        };
        let nfiles = collect_files_for_rule(&tmp, &cfg, Some(&only_notes));
        assert_eq!(nfiles.len(), 1);
        assert!(nfiles[0].ends_with("guide.md"));

        // Wildcard `*` includes text files, skips known binaries, NUL-byte blobs, and excluded exts
        let mut wild = EmbedderConfig::default();
        wild.indexed_extensions = vec!["*".to_string()];
        wild.exclude_extensions = vec!["log".to_string()];
        let wfiles = collect_files_for_rule(&tmp, &wild, None);
        let wnames: Vec<String> = wfiles
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert!(wnames.contains(&"readme.md".to_string()));
        assert!(wnames.contains(&"todo.txt".to_string()));
        assert!(!wnames.contains(&"app.log".to_string()));
        assert!(!wnames.contains(&"image.png".to_string()));
        assert!(!wnames.contains(&"blob.custom".to_string()));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn migrates_legacy_folder_strings_to_rules() {
        let tmp_db = std::env::temp_dir().join("marklens-legacy-folders.db");
        let _ = std::fs::remove_file(&tmp_db);
        let store = VectorStore::open(&tmp_db).unwrap();
        store
            .set_setting("indexed_folders", r#"["/tmp/docs","/tmp/notes"]"#)
            .unwrap();
        let rules = store.get_folder_rules();
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[0].path, "/tmp/docs");
        assert!(rules[0].include_extensions.is_empty());
        assert_eq!(store.stats().folders, vec!["/tmp/docs", "/tmp/notes"]);
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[tokio::test]
    async fn collections_inline_tags_adhoc_and_outline_slices() {
        let base = std::env::temp_dir().join("marklens-mcp-engine-test");
        let _ = std::fs::remove_dir_all(&base);
        let data_dir = base.join("data");
        let docs_a = base.join("guides");
        let docs_b = base.join("journal");
        std::fs::create_dir_all(&docs_a).unwrap();
        std::fs::create_dir_all(&docs_b).unwrap();

        std::fs::write(
            docs_a.join("arch.md"),
            "---\ntitle: Architecture Guide\ntags: [design]\n---\n# Architecture\nOverview text with #architecture and #rust-core.\n\n## Storage\nSQLite WAL mode keeps concurrent reads fast.\n\n## Search\nHybrid BM25 and cosine similarity.\n",
        )
        .unwrap();
        std::fs::write(
            docs_b.join("daily.md"),
            "# Daily Note\nReviewed storage benchmarks today #daily-log.\n",
        )
        .unwrap();
        let adhoc = base.join("standalone.md");
        std::fs::write(&adhoc, "# Standalone Spec\nSpecial standalone token #spec-note.\n").unwrap();

        let engine = VectorEngine::new_for_tests(data_dir).unwrap();
        engine
            .update_folder_rule(FolderRule {
                path: docs_a.to_string_lossy().to_string(),
                collection: "docs".to_string(),
                include_extensions: vec!["md".to_string()],
                exclude_extensions: Vec::new(),
                include_patterns: Vec::new(),
                exclude_patterns: Vec::new(),
                isolated: false,
            })
            .unwrap();
        engine
            .update_folder_rule(FolderRule {
                path: docs_b.to_string_lossy().to_string(),
                collection: "logs".to_string(),
                include_extensions: vec!["md".to_string()],
                exclude_extensions: Vec::new(),
                include_patterns: Vec::new(),
                exclude_patterns: Vec::new(),
                isolated: false,
            })
            .unwrap();

        let summary = engine.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert_eq!(summary.indexed, 2);

        // Ad-hoc file persists across subsequent full reindex
        engine.index_single_file_ad_hoc(&adhoc, false).await.unwrap();
        let summary2 = engine.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert_eq!(summary2.stats.document_count, 3);
        assert_eq!(summary2.pruned, 0);

        // Collection filter
        let hits = engine
            .search_filtered(
                "storage",
                5,
                SearchFilter {
                    collection: Some("docs".to_string()),
                    include_content: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| h.path.contains("guides")));
        assert!(hits[0].text.as_deref().unwrap_or("").contains("SQLite WAL"));

        // Tag filter (inline tag)
        let tag_docs = engine
            .list_documents(
                SearchFilter {
                    tag: Some("rust-core".to_string()),
                    ..Default::default()
                },
                None,
                20,
                0,
            )
            .unwrap();
        assert_eq!(tag_docs.len(), 1);
        assert!(tag_docs[0].file_name == "arch.md");

        let tags = engine.list_tags(SearchFilter::default()).unwrap();
        assert!(tags.iter().any(|t| t.tag == "rust-core"));
        assert!(tags.iter().any(|t| t.tag == "spec-note"));

        // Outline & heading read slice
        let outline_res = engine
            .read_document_slice(&docs_a.join("arch.md").to_string_lossy(), None, None, None, true)
            .unwrap();
        assert!(outline_res.content.is_none());
        assert!(outline_res.outline.iter().any(|h| h.heading == "Storage"));

        let sec_res = engine
            .read_document_slice(
                &docs_a.join("arch.md").to_string_lossy(),
                None,
                None,
                Some("Storage"),
                false,
            )
            .unwrap();
        assert!(sec_res.content.as_deref().unwrap_or("").contains("SQLite WAL mode"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn symlink_cycle_fast_mtime_skip_and_cancel() {
        let base = std::env::temp_dir().join("marklens-symlink-cycle-test");
        let _ = std::fs::remove_dir_all(&base);
        let docs = base.join("docs");
        let data = base.join("data");
        std::fs::create_dir_all(docs.join("sub")).unwrap();
        std::fs::write(docs.join("note.md"), "# Note\nSymlink cycle safety check.").unwrap();
        std::fs::write(docs.join("sub/deep.md"), "# Deep\nNested note content.").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&docs, docs.join("sub/loop")).unwrap();

        let engine = VectorEngine::new_for_tests(data).unwrap();
        engine.add_folder(docs.to_string_lossy().to_string()).unwrap();

        let t0 = Instant::now();
        let s1 = engine.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2), "Walker hung on symlink cycle!");
        assert_eq!(s1.indexed, 2);

        // Second reindex skips unchanged files via mtime fast path
        let s2 = engine.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert_eq!(s2.indexed, 0);
        assert_eq!(s2.skipped, 2);

        // Exact search does not require embedding and matches exact term
        let hits = engine
            .search_filtered(
                "symlink cycle",
                5,
                SearchFilter {
                    mode: SearchMode::Exact,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].file_name == "note.md");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn second_indexing_job_on_the_machine_is_refused() {
        let base = std::env::temp_dir().join(format!("marklens-index-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        let held = acquire_indexing_lock(engine.embedder.models_dir()).unwrap();
        assert!(held.is_some());
        let err = engine.reindex_with_progress(None, None, |_| {}).await.unwrap_err();
        assert!(err.contains("another MarkLens process"), "{err}");
        assert!(!engine.status().unwrap().indexing);
        drop(held);
        assert!(engine.reindex_with_progress(None, None, |_| {}).await.is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A document that is split into many chunks.
    fn long_markdown(sections: usize) -> String {
        (0..sections)
            .map(|i| format!("## Section {i}\nParagraph number {i} about topic {i}.\n\n"))
            .collect()
    }

    #[tokio::test]
    async fn status_does_not_wait_for_a_busy_store() {
        let base = std::env::temp_dir().join(format!("marklens-busy-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        let busy = engine.store.lock().unwrap();
        let other = engine.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(other.status().map(|s| s.stats.document_count));
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).expect("status() waited for the store"), Ok(0));
        drop(busy);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn long_document_reports_chunk_progress_and_can_be_stopped() {
        let base = std::env::temp_dir().join(format!("marklens-chunk-progress-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let docs = base.join("docs");
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(docs.join("long.md"), long_markdown(EMBED_BATCH_CHUNKS * 5)).unwrap();
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        engine.add_folder(docs.to_string_lossy().to_string()).unwrap();

        // Stop in the middle of the document: nothing half-indexed is written.
        let mut beats = 0;
        let mut progress = Progress {
            store: Arc::clone(&engine.store),
            pid: std::process::id(),
            emit: &mut |ev: VectorProgressEvent| {
                if ev.part_total > 0 {
                    beats += 1;
                    engine.cancel_reindex();
                }
            },
            last_emit: None,
            last_heartbeat: None,
        };
        let raw = std::fs::read_to_string(docs.join("long.md")).unwrap();
        let (hash, title, tags, chunks) =
            VectorStore::prepare_document_chunks(&raw, &docs.join("long.md"));
        let n_chunks = chunks.len();
        assert!(n_chunks > EMBED_BATCH_CHUNKS * 2);
        let doc = PendingDoc { path: "/long.md".into(), mtime: 1, hash, title, tags, chunks };
        let cfg = EmbedderConfig::default();
        let indexed = engine
            .embed_and_store(&cfg, &cfg.model_id(), vec![doc], &mut progress, 0, 0, 1)
            .await
            .unwrap();
        assert_eq!((indexed, beats), (0, 1));
        assert_eq!(engine.status().unwrap().stats.document_count, 0);

        // A normal run indexes it completely.
        let summary = engine.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert_eq!(summary.indexed, 1);
        assert_eq!(summary.stats.chunk_count, n_chunks);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn deleted_files_are_cleaned_up_in_batches_with_progress() {
        let base = std::env::temp_dir().join(format!("marklens-clean-batches-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let docs = base.join("docs");
        std::fs::create_dir_all(&docs).unwrap();
        let n = PRUNE_BATCH + 5;
        for i in 0..n {
            std::fs::write(docs.join(format!("n{i}.md")), format!("# Note {i}\nBody of note {i}.")).unwrap();
        }
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        engine.add_folder(docs.to_string_lossy().to_string()).unwrap();
        assert_eq!(engine.reindex_with_progress(None, None, |_| {}).await.unwrap().indexed, n);

        for i in 1..n {
            std::fs::remove_file(docs.join(format!("n{i}.md"))).unwrap();
        }
        let mut phases: Vec<String> = Vec::new();
        let summary = engine
            .reindex_with_progress(None, None, |ev| {
                if phases.last() != Some(&ev.phase) {
                    phases.push(ev.phase);
                }
            })
            .await
            .unwrap();
        assert_eq!((summary.pruned, summary.skipped), (n - 1, 1));
        assert_eq!(summary.stats.document_count, 1);
        assert_eq!(phases.first().map(String::as_str), Some("preparing"));
        assert!(phases.iter().any(|p| p == "compacting"), "{phases:?}");
        assert_eq!(phases.last().map(String::as_str), Some("done"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn chunk_position_is_found_inside_the_batch() {
        let doc = |path: &str, n: usize| PendingDoc {
            path: path.into(),
            mtime: 0,
            hash: String::new(),
            title: String::new(),
            tags: Vec::new(),
            chunks: chunker::chunk_markdown(&long_markdown(n), "t").chunks,
        };
        let batch = [doc("a", 3), doc("b", 40)];
        let first = batch[0].chunks.len();
        let at = |i| locate_chunk(&batch, i).map(|(d, pos)| (d.path.as_str(), pos));
        assert_eq!(at(0), Some(("a", 0)));
        assert_eq!(at(first), Some(("b", 0)));
        assert_eq!(at(first + batch[1].chunks.len()), None);
    }

    #[tokio::test]
    async fn isolated_folder_excluded_from_unfiltered_search_and_opt_in_works() {
        let base = std::env::temp_dir().join("marklens-isolated-test");
        let _ = std::fs::remove_dir_all(&base);
        let pub_dir = base.join("public");
        let priv_dir = base.join("private");
        let data = base.join("data");
        std::fs::create_dir_all(&pub_dir).unwrap();
        std::fs::create_dir_all(&priv_dir).unwrap();
        std::fs::write(pub_dir.join("general.md"), "# General\nShared keyword alpha architecture.").unwrap();
        std::fs::write(priv_dir.join("secret.md"), "# Secret\nShared keyword alpha confidential #priv-tag.").unwrap();

        let engine = VectorEngine::new_for_tests(data).unwrap();
        engine.add_folder(pub_dir.to_string_lossy().to_string()).unwrap();
        engine
            .update_folder_rule(FolderRule {
                path: priv_dir.to_string_lossy().to_string(),
                collection: "confidential".to_string(),
                include_extensions: vec!["md".to_string()],
                exclude_extensions: Vec::new(),
                include_patterns: Vec::new(),
                exclude_patterns: Vec::new(),
                isolated: true,
            })
            .unwrap();
        engine.reindex_with_progress(None, None, |_| {}).await.unwrap();

        // Unfiltered search excludes isolated folder
        let hits = engine.search_filtered("alpha", 10, SearchFilter::default()).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_name, "general.md");

        // Unfiltered tags exclude isolated tags
        let tags = engine.list_tags(SearchFilter::default()).unwrap();
        assert!(!tags.iter().any(|t| t.tag == "priv-tag"));

        // Explicit collection scope accesses isolated folder
        let col_hits = engine
            .search_filtered(
                "alpha",
                10,
                SearchFilter {
                    collection: Some("confidential".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(col_hits.len(), 1);
        assert_eq!(col_hits[0].file_name, "secret.md");

        // Explicit include_isolated opt-in returns both
        let all_hits = engine
            .search_filtered(
                "alpha",
                10,
                SearchFilter {
                    include_isolated: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(all_hits.len(), 2);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn cross_process_indexing_state_and_go_modcache_skip() {
        let base = std::env::temp_dir().join("marklens-xproc-state-test");
        let _ = std::fs::remove_dir_all(&base);
        let docs = base.join("ws");
        let data = base.join("data");
        std::fs::create_dir_all(docs.join("go-modcache/pkg")).unwrap();
        std::fs::write(docs.join("clean.md"), "# Clean\nUnique doc content.").unwrap();
        std::fs::write(docs.join("copy.md"), "# Clean\nUnique doc content.").unwrap();
        std::fs::write(docs.join("go-modcache/pkg/noise.md"), "# Noise\nShould be skipped.").unwrap();

        let eng_a = VectorEngine::new_for_tests(data.clone()).unwrap();
        let eng_b = VectorEngine::new_for_tests(data).unwrap();
        eng_a.add_folder(docs.to_string_lossy().to_string()).unwrap();

        let sum = eng_a.reindex_with_progress(None, None, |_| {}).await.unwrap();
        assert_eq!(sum.total, 2, "go-modcache must be skipped");
        assert_eq!(sum.stats.unique_document_count, 1);

        // Simulate active heartbeat written by eng_a; sibling eng_b sees indexing: true
        eng_a
            .store
            .lock()
            .unwrap()
            .set_indexing_state(&IndexingState {
                active: true,
                pid: 99999,
                phase: "indexing".to_string(),
                indexed: 1,
                skipped: 0,
                total: 2,
                heartbeat_ms: now_millis(),
            })
            .unwrap();
        let st_b = eng_b.status().unwrap();
        assert!(st_b.indexing);
        assert_eq!(st_b.indexing_progress.as_ref().unwrap().phase, "indexing");
        eng_a.store.lock().unwrap().clear_indexing_state(99999);
        assert!(!eng_b.status().unwrap().indexing);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn a_run_keeps_what_changes_while_it_is_going_on() {
        let base = std::env::temp_dir().join("marklens-run-race-test");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("docs")).unwrap();
        let docs = std::fs::canonicalize(base.join("docs")).unwrap();
        for name in ["a", "b", "gone"] {
            std::fs::write(docs.join(format!("{name}.md")), format!("# {name}\n\ntext {name}\n")).unwrap();
        }
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        engine.update_folder_rule(FolderRule::new(docs.to_string_lossy().to_string())).unwrap();
        let mut done = false;
        let summary = engine
            .reindex_with_progress(None, None, |ev| {
                if ev.phase != "indexing" || done {
                    // Progress is reported only now and then; wait, so that the first file is reported.
                    std::thread::sleep(std::time::Duration::from_millis(if done { 0 } else { 300 }));
                    return;
                }
                done = true;
                // After the scan: a note is created and indexed, and another one is deleted.
                let new = docs.join("new.md");
                std::fs::write(&new, "# New\n\nfresh\n").unwrap();
                std::fs::remove_file(docs.join("gone.md")).unwrap();
                let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks("# New\n\nfresh\n", &new);
                let vecs = vec![vec![0.5f32; 8]; chunks.len()];
                let model = EmbedderConfig::default().model_id();
                engine.store.lock().unwrap()
                    .upsert_document(&new.to_string_lossy(), file_mtime(&new), &hash, &title, &tags, &chunks, &vecs, &model)
                    .unwrap();
            })
            .await
            .unwrap();
        assert!(done);
        assert_eq!(summary.pruned, 0);
        let mut left: Vec<String> = engine.store.lock().unwrap().document_paths().unwrap();
        left.sort();
        let names: Vec<_> = left.iter().map(|p| short_file_name(p)).collect();
        assert_eq!(names, ["a.md", "b.md", "new.md"]);

        // Read by a run, but deleted or saved again before the run writes them.
        let pending = |name: &str, text: &str, mtime: i64| {
            let path = docs.join(name);
            let (hash, title, tags, chunks) = VectorStore::prepare_document_chunks(text, &path);
            PendingDoc { path: path.to_string_lossy().to_string(), mtime, hash, title, tags, chunks }
        };
        let batch = vec![pending("gone.md", "# Gone", 1), pending("a.md", "# Old", 1), pending("b.md", "# Same", file_mtime(&docs.join("b.md")))];
        let mut emit = |_| {};
        let mut progress = Progress {
            store: Arc::clone(&engine.store),
            pid: 0,
            emit: &mut emit,
            last_emit: None,
            last_heartbeat: None,
        };
        let cfg = EmbedderConfig::default();
        let n = engine.embed_and_store(&cfg, &cfg.model_id(), batch, &mut progress, 0, 0, 3).await.unwrap();
        assert_eq!(n, 1);
        let mut titles: Vec<String> = engine.list_documents(SearchFilter::default(), None, 10, 0).unwrap().into_iter().map(|d| d.title).collect();
        titles.sort();
        assert_eq!(titles, ["New", "Same", "a"]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn background_jobs_run_in_the_order_of_the_calls() {
        let base = std::env::temp_dir().join("marklens-job-order-test");
        let _ = std::fs::remove_dir_all(&base);
        let engine = VectorEngine::new_for_tests(base.clone()).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        for i in 0..20u64 {
            let tx = tx.clone();
            engine.run_in_order(async move {
                tokio::time::sleep(std::time::Duration::from_millis(20 - i)).await;
                tx.send(i).unwrap();
            });
        }
        drop(tx);
        let mut got = Vec::new();
        while let Some(i) = rx.recv().await {
            got.push(i);
        }
        assert_eq!(got, (0..20).collect::<Vec<_>>());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn index_follows_renamed_moved_and_removed_paths() {
        let base = std::env::temp_dir().join("marklens-path-moved-test");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("a/x/deep")).unwrap();
        std::fs::create_dir_all(base.join("a/x-other")).unwrap();
        std::fs::create_dir_all(base.join("outside")).unwrap();
        let base = std::fs::canonicalize(&base).unwrap();
        let write = |p: &str, text: &str| std::fs::write(base.join(p), text).unwrap();
        write("a/x/one.md", "# One\nzebra\n");
        write("a/x/deep/two.md", "# Two\ngiraffe\n");
        write("a/x-other/three.md", "# Three\nlion\n");
        write("a/untitled.md", "text without a heading\n");
        let engine = VectorEngine::new_for_tests(base.join("data")).unwrap();
        let mut rule = FolderRule::new(base.join("a").to_string_lossy().to_string());
        rule.collection = "zoo".to_string();
        engine.update_folder_rule(rule).unwrap();
        engine.reindex_with_progress(None, None, |_| {}).await.unwrap();

        let docs = || {
            let mut d: Vec<(String, String)> = engine
                .list_documents(SearchFilter::default(), None, 100, 0)
                .unwrap()
                .into_iter()
                .map(|d| (Path::new(&d.path).strip_prefix(&base).unwrap().to_string_lossy().to_string(), d.title))
                .collect();
            d.sort();
            d.into_iter().map(|(p, t)| format!("{p}={t}")).collect::<Vec<_>>()
        };
        let chunk_ids = || engine.store.lock().unwrap().chunk_ids_for_tests();
        let mv = |from: &str, to: &str| {
            std::fs::rename(base.join(from), base.join(to)).unwrap();
            (base.join(from), base.join(to))
        };

        // A folder: new paths, same embeddings, and a neighbour whose name starts the same stays.
        let before = chunk_ids();
        let (old, new) = mv("a/x", "a/y");
        engine.path_moved(&old, &new).await.unwrap();
        assert_eq!(docs(), ["a/untitled.md=untitled", "a/x-other/three.md=Three", "a/y/deep/two.md=Two", "a/y/one.md=One"]);
        assert_eq!(chunk_ids(), before);
        let hits = engine.search_filtered("giraffe", 5, SearchFilter { mode: SearchMode::Exact, ..Default::default() }).await.unwrap();
        assert!(hits.len() == 1 && hits[0].path.ends_with("a/y/deep/two.md"), "{hits:?}");

        // A file: the title that comes from its name follows.
        let (old, new) = mv("a/untitled.md", "a/plan.md");
        engine.path_moved(&old, &new).await.unwrap();
        assert_eq!(docs()[0], "a/plan.md=plan");

        // Out of the indexed folders and back in.
        let (old, new) = mv("a/y/deep", "outside/deep");
        engine.path_moved(&old, &new).await.unwrap();
        assert_eq!(docs().len(), 3);
        let (old, new) = mv("outside/deep", "a/deep");
        engine.path_moved(&old, &new).await.unwrap();
        assert!(docs().contains(&"a/deep/two.md=Two".to_string()), "{:?}", docs());

        // The indexed folder itself: its rule follows with its settings.
        let (old, new) = mv("a", "b");
        engine.path_moved(&old, &new).await.unwrap();
        assert!(docs().len() == 4 && docs().iter().all(|d| d.starts_with("b/")), "{:?}", docs());
        let rules = engine.status().unwrap().stats.folder_rules;
        assert!(rules.len() == 1 && rules[0].path == new.to_string_lossy() && rules[0].collection == "zoo");

        // Trash and undo.
        let (old, new) = mv("b/x-other", "outside/trash");
        assert_eq!(engine.path_removed(&old).unwrap(), 1);
        assert_eq!(docs().len(), 3);
        std::fs::rename(&new, &old).unwrap();
        engine.path_moved(&new, &old).await.unwrap();
        assert_eq!(docs().len(), 4);

        // An indexed folder takes the name of an indexed folder that went to the Trash: one rule stays.
        std::fs::create_dir_all(base.join("c")).unwrap();
        write("c/four.md", "# Four\nwolf\n");
        let mut rule = FolderRule::new(base.join("c").to_string_lossy().to_string());
        rule.collection = "wild".to_string();
        engine.update_folder_rule(rule).unwrap();
        let (old, _) = mv("b", "outside/b");
        engine.path_removed(&old).unwrap();
        let (old, new) = mv("c", "b");
        engine.path_moved(&old, &new).await.unwrap();
        let rules = engine.status().unwrap().stats.folder_rules;
        assert!(rules.len() == 1 && rules[0].collection == "wild", "{rules:?}");
        assert_eq!(docs(), ["b/four.md=Four"]);
        let _ = std::fs::remove_dir_all(&base);
    }
}
