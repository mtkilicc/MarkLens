use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileChangedEvent {
    pub path: String,
    pub content: String,
}

struct WatchState {
    target_path: Option<PathBuf>,
    last_self_save: Instant,
    last_content_hash: Option<u64>,
    _watcher: Option<RecommendedWatcher>,
}

#[derive(Clone)]
pub struct FileWatcher {
    inner: Arc<Mutex<WatchState>>,
}

impl Default for FileWatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl FileWatcher {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(WatchState {
                target_path: None,
                last_self_save: Instant::now() - Duration::from_secs(10),
                last_content_hash: None,
                _watcher: None,
            })),
        }
    }

    pub fn mark_self_save(&self, content: &str) {
        if let Ok(mut st) = self.inner.lock() {
            st.last_self_save = Instant::now();
            st.last_content_hash = Some(simple_hash(content));
        }
    }

    pub fn watch(&self, app: AppHandle, path: &Path, current_content: &str) {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let Some(parent) = canonical.parent() else {
            return;
        };
        let parent_buf = parent.to_path_buf();
        let target_name = canonical.file_name().map(|n| n.to_os_string());
        let inner_ref = Arc::clone(&self.inner);

        let watcher = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| {
                let Ok(event) = res else { return };
                match event.kind {
                    EventKind::Modify(_) | EventKind::Create(_) => {}
                    _ => return,
                }
                let matches = event.paths.iter().any(|p| p.file_name() == target_name.as_deref());
                if !matches {
                    return;
                }

                let target = {
                    let Ok(st) = inner_ref.lock() else { return };
                    if st.last_self_save.elapsed() < Duration::from_millis(600) {
                        return;
                    }
                    st.target_path.clone()
                };
                let Some(tp) = target else { return };
                let Ok(disk_text) = std::fs::read_to_string(&tp) else {
                    return;
                };
                let h = simple_hash(&disk_text);
                {
                    let Ok(mut st) = inner_ref.lock() else { return };
                    if st.last_content_hash == Some(h) {
                        return;
                    }
                    st.last_content_hash = Some(h);
                }

                let _ = app.emit(
                    "file-changed",
                    FileChangedEvent {
                        path: tp.to_string_lossy().to_string(),
                        content: disk_text,
                    },
                );
            },
            Config::default(),
        );

        if let Ok(mut w) = watcher {
            if w.watch(&parent_buf, RecursiveMode::NonRecursive).is_ok() {
                if let Ok(mut st) = self.inner.lock() {
                    st.target_path = Some(canonical);
                    st.last_content_hash = Some(simple_hash(current_content));
                    st._watcher = Some(w);
                }
            }
        }
    }

    /// The watched file when it is `path` or inside it.
    pub fn target_under(&self, path: &Path) -> Option<PathBuf> {
        let st = self.inner.lock().ok()?;
        st.target_path.clone().filter(|t| t.starts_with(path))
    }

    pub fn stop(&self) {
        if let Ok(mut st) = self.inner.lock() {
            st.target_path = None;
            st._watcher = None;
        }
    }
}

fn simple_hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut hasher);
    hasher.finish()
}

/// Watches `app_data_dir` for external writes to `vectors.db` / `vectors.db-wal` (e.g. from MCP or CLI)
/// and notifies the Tauri webview via `"vector-db-updated"` so the UI stays live in sync.
pub struct VectorDbWatcher {
    _watcher: Option<RecommendedWatcher>,
}

impl VectorDbWatcher {
    pub fn start(app: AppHandle, data_dir: &Path) -> Self {
        let _ = std::fs::create_dir_all(data_dir);
        let last_emit = Arc::new(Mutex::new(Instant::now() - Duration::from_secs(5)));
        let watcher = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| {
                let Ok(event) = res else { return };
                match event.kind {
                    EventKind::Modify(_) | EventKind::Create(_) => {}
                    _ => return,
                }
                let touches_db = event.paths.iter().any(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n == "vectors.db" || n == "vectors.db-wal")
                        .unwrap_or(false)
                });
                if !touches_db {
                    return;
                }
                if let Ok(mut last) = last_emit.lock() {
                    if last.elapsed() < Duration::from_millis(600) {
                        return;
                    }
                    *last = Instant::now();
                }
                let _ = app.emit("vector-db-updated", ());
            },
            Config::default(),
        );
        let started = watcher.ok().and_then(|mut w| {
            w.watch(data_dir, RecursiveMode::NonRecursive)
                .ok()
                .map(|_| w)
        });
        Self { _watcher: started }
    }
}
