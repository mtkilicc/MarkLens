use crate::cli::build_mcp_client_config;
use crate::file_ops;
use crate::navigator::{
    expand_folder_bounded as nav_expand_folder_bounded, list_directory_listing, resolve_link,
    resolve_wikilink, reveal_in_file_manager, scan_folder_tree, BoundedExpandResult, DirListing,
    FolderTreeNode, LinkResolution, DEFAULT_EXPAND_MAX_DEPTH, DEFAULT_EXPAND_MAX_FOLDERS,
    DEFAULT_EXPAND_MAX_NODES,
};
use crate::pdf::{export_html_to_pdf_with_fonts, PdfExportResult};
use crate::vectordb::embedder::{EmbedderConfig, FolderRule};
use crate::vectordb::store::{RelatedDoc, SearchFilter, SearchMode, SearchResult};
use crate::vectordb::{VectorEngine, VectorStatus};
use crate::watcher::FileWatcher;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

#[derive(Default)]
pub struct AppState {
    pub active_base_dir: Mutex<Option<PathBuf>>,
    pub pending_open_files: Mutex<Vec<String>>,
    pub watcher: FileWatcher,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadFileResponse {
    pub path: String,
    pub name: String,
    pub base_dir: String,
    pub content: String,
}

#[tauri::command]
pub fn read_markdown_file(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> Result<ReadFileResponse, String> {
    let p = PathBuf::from(&path);
    let canon = std::fs::canonicalize(&p).unwrap_or(p);
    let content = std::fs::read_to_string(&canon).map_err(|e| format!("Failed to read file: {e}"))?;
    let name = canon
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Untitled.md")
        .to_string();
    let base_dir = canon
        .parent()
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    if let Ok(mut b) = state.active_base_dir.lock() {
        *b = Some(base_dir.clone());
    }
    state.watcher.watch(app, &canon, &content);

    Ok(ReadFileResponse {
        path: canon.to_string_lossy().to_string(),
        name,
        base_dir: base_dir.to_string_lossy().to_string(),
        content,
    })
}

#[tauri::command]
pub fn save_markdown_file(
    app: AppHandle,
    state: State<'_, AppState>,
    vector: State<'_, VectorEngine>,
    path: String,
    content: String,
) -> Result<ReadFileResponse, String> {
    let p = PathBuf::from(&path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    state.watcher.mark_self_save(&content);
    std::fs::write(&p, content.as_bytes()).map_err(|e| format!("Failed to save file: {e}"))?;
    let canon = std::fs::canonicalize(&p).unwrap_or(p);
    let name = canon
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Untitled.md")
        .to_string();
    let base_dir = canon
        .parent()
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    if let Ok(mut b) = state.active_base_dir.lock() {
        *b = Some(base_dir.clone());
    }
    state.watcher.watch(app, &canon, &content);

    // Auto-reindex in background if file sits inside an indexed Vector DB folder
    index_in_background(vector.inner(), canon.clone());

    Ok(ReadFileResponse {
        path: canon.to_string_lossy().to_string(),
        name,
        base_dir: base_dir.to_string_lossy().to_string(),
        content,
    })
}

#[tauri::command]
pub fn consume_pending_files(state: State<'_, AppState>) -> Vec<String> {
    if let Ok(mut q) = state.pending_open_files.lock() {
        std::mem::take(&mut *q)
    } else {
        Vec::new()
    }
}

#[tauri::command]
pub fn scan_folder(path: String) -> FolderTreeNode {
    scan_folder_tree(Path::new(&path), 3, 400)
}

#[tauri::command]
pub fn list_dir_entries(path: String) -> DirListing {
    list_directory_listing(Path::new(&path))
}

#[tauri::command]
pub async fn expand_folder_bounded(
    path: String,
    max_depth: Option<usize>,
    max_folders: Option<usize>,
    max_nodes: Option<usize>,
) -> Result<BoundedExpandResult, String> {
    let p = PathBuf::from(path);
    let depth = max_depth.unwrap_or(DEFAULT_EXPAND_MAX_DEPTH).clamp(1, 6);
    let folders = max_folders.unwrap_or(DEFAULT_EXPAND_MAX_FOLDERS).clamp(1, 250);
    let nodes = max_nodes.unwrap_or(DEFAULT_EXPAND_MAX_NODES).clamp(1, 1000);
    tokio::task::spawn_blocking(move || nav_expand_folder_bounded(&p, depth, folders, nodes))
        .await
        .map_err(|e| format!("Expand failed: {e}"))
}

#[tauri::command]
pub fn get_parent_dir(path: String) -> Option<String> {
    let p = PathBuf::from(&path);
    let canon = std::fs::canonicalize(&p).unwrap_or(p);
    canon
        .parent()
        .filter(|par| *par != canon.as_path())
        .map(|par| par.to_string_lossy().to_string())
}

#[tauri::command]
pub fn resolve_md_link(href: String, base_dir: Option<String>) -> LinkResolution {
    resolve_link(&href, base_dir.as_deref().map(Path::new))
}

#[tauri::command]
pub fn resolve_md_wikilink(target: String, base_dir: Option<String>) -> LinkResolution {
    resolve_wikilink(&target, base_dir.as_deref().map(Path::new))
}

#[tauri::command]
pub fn reveal_path(path: String) -> Result<(), String> {
    reveal_in_file_manager(Path::new(&path))
}

/// Follows a renamed or moved path: the open document, its image folder, and the search index.
fn after_move(app: AppHandle, state: &AppState, vector: &VectorEngine, old: PathBuf, new: &Path) {
    if let Some(target) = state.watcher.target_under(&old) {
        if let Ok(rest) = target.strip_prefix(&old) {
            let target = if rest.as_os_str().is_empty() { new.to_path_buf() } else { new.join(rest) };
            if let Ok(mut b) = state.active_base_dir.lock() {
                *b = target.parent().map(Path::to_path_buf);
            }
            if let Ok(content) = std::fs::read_to_string(&target) {
                state.watcher.watch(app, &target, &content);
            }
        }
    }
    let (ve, new) = (vector.clone(), new.to_path_buf());
    vector.run_in_order(async move {
        let _ = ve.path_moved(&old, &new).await;
    });
}

fn index_in_background(vector: &VectorEngine, path: PathBuf) {
    let ve = vector.clone();
    vector.run_in_order(async move {
        if ve.is_path_in_indexed_folders(&path) {
            let _ = ve.index_single_file(&path).await;
        }
    });
}

#[tauri::command]
pub fn file_create(vector: State<'_, VectorEngine>, dir: String, name: String, folder: bool) -> Result<PathBuf, String> {
    if folder {
        return file_ops::create_folder(Path::new(&dir), &name);
    }
    let path = file_ops::create_note(Path::new(&dir), &name)?;
    index_in_background(vector.inner(), path.clone());
    Ok(path)
}

#[tauri::command]
pub fn file_rename(
    app: AppHandle,
    state: State<'_, AppState>,
    vector: State<'_, VectorEngine>,
    path: String,
    name: String,
) -> Result<PathBuf, String> {
    let new = file_ops::rename(Path::new(&path), &name)?;
    after_move(app, state.inner(), vector.inner(), PathBuf::from(path), &new);
    Ok(new)
}

#[tauri::command]
pub fn file_move(
    app: AppHandle,
    state: State<'_, AppState>,
    vector: State<'_, VectorEngine>,
    path: String,
    dir: String,
) -> Result<PathBuf, String> {
    let new = file_ops::move_into(Path::new(&path), Path::new(&dir))?;
    after_move(app, state.inner(), vector.inner(), PathBuf::from(path), &new);
    Ok(new)
}

/// Undo of `file_rename`, `file_move`, and `file_trash`.
#[tauri::command]
pub fn file_put_back(
    app: AppHandle,
    state: State<'_, AppState>,
    vector: State<'_, VectorEngine>,
    from: String,
    to: String,
) -> Result<PathBuf, String> {
    let new = file_ops::put_back(Path::new(&from), Path::new(&to))?;
    after_move(app, state.inner(), vector.inner(), PathBuf::from(from), &new);
    Ok(new)
}

#[tauri::command]
pub fn file_duplicate(vector: State<'_, VectorEngine>, path: String) -> Result<PathBuf, String> {
    let copy = file_ops::duplicate(Path::new(&path))?;
    index_in_background(vector.inner(), copy.clone());
    Ok(copy)
}

/// Files in a folder for the question before it goes to the Trash, at most 1000.
#[tauri::command]
pub async fn file_count(path: String) -> usize {
    tokio::task::spawn_blocking(move || file_ops::count_files(Path::new(&path), 1000))
        .await
        .unwrap_or(0)
}

#[tauri::command]
pub async fn file_trash(
    state: State<'_, AppState>,
    vector: State<'_, VectorEngine>,
    path: String,
) -> Result<Option<PathBuf>, String> {
    let old = PathBuf::from(path);
    let target = old.clone();
    let place = tokio::task::spawn_blocking(move || file_ops::trash(&target))
        .await
        .map_err(|e| e.to_string())??;
    if state.watcher.target_under(&old).is_some() {
        state.watcher.stop();
    }
    let ve = vector.inner().clone();
    vector.run_in_order(async move {
        let _ = tokio::task::spawn_blocking(move || ve.path_removed(&old)).await;
    });
    Ok(place)
}

#[tauri::command]
pub async fn export_pdf_file(
    app: AppHandle,
    html: String,
    output_path: String,
) -> Result<PdfExportResult, String> {
    let out = PathBuf::from(output_path);
    let mut fonts_dir = app.path().resource_dir().ok().map(|d| d.join("fonts"));
    if fonts_dir.as_deref().map(|p| !p.is_dir()).unwrap_or(true) {
        let exe_fonts = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("../Resources/fonts")));
        if exe_fonts.as_deref().map(|p| p.is_dir()).unwrap_or(false) {
            fonts_dir = exe_fonts;
        } else {
            fonts_dir = None;
        }
    }
    tokio::task::spawn_blocking(move || {
        export_html_to_pdf_with_fonts(&html, &out, fonts_dir.as_deref())
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn pick_markdown_file(app: AppHandle) -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(move || {
        let picked = app
            .dialog()
            .file()
            .add_filter("Markdown", &["md", "markdown", "mdx", "mkd", "mdown", "txt"])
            .blocking_pick_file();
        picked.and_then(|fp| fp.into_path().ok().map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn pick_folder(app: AppHandle) -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(move || {
        let picked = app.dialog().file().blocking_pick_folder();
        picked.and_then(|fp| fp.into_path().ok().map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn pick_save_path(
    app: AppHandle,
    default_name: Option<String>,
    default_dir: Option<String>,
    filter_name: Option<String>,
    extensions: Option<Vec<String>>,
) -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(move || {
        let mut builder = app.dialog().file();
        if let Some(dir) = default_dir.filter(|s| !s.is_empty()) {
            builder = builder.set_directory(dir);
        }
        if let Some(name) = default_name.filter(|s| !s.is_empty()) {
            builder = builder.set_file_name(name);
        }
        if let (Some(fname), Some(exts)) = (filter_name, extensions) {
            let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
            if !ext_refs.is_empty() {
                builder = builder.add_filter(fname, &ext_refs);
            }
        }
        let picked = builder.blocking_save_file();
        picked.and_then(|fp| fp.into_path().ok().map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn open_external(app: AppHandle, target: String) -> Result<(), String> {
    let lower = target.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("mailto:") {
        app.opener()
            .open_url(&target, None::<&str>)
            .map_err(|e| e.to_string())
    } else {
        app.opener()
            .open_path(&target, None::<&str>)
            .map_err(|e| e.to_string())
    }
}

#[tauri::command]
pub fn save_html_file(html: String, output_path: String) -> Result<String, String> {
    let p = PathBuf::from(&output_path);
    std::fs::write(&p, html.as_bytes()).map_err(|e| e.to_string())?;
    Ok(output_path)
}

#[tauri::command]
pub fn get_home_dir() -> String {
    dirs::home_dir()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default()
}

// ---------- Vector DB commands ----------

/// Commands without `async` run on the UI thread, where a slow query or a busy database freezes the
/// window. Everything that touches the database goes through here instead.
async fn run_blocking<T, F>(vector: State<'_, VectorEngine>, job: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(VectorEngine) -> Result<T, String> + Send + 'static,
{
    let engine = vector.inner().clone();
    tauri::async_runtime::spawn_blocking(move || job(engine))
        .await
        .map_err(|e| format!("Vector DB task failed: {e}"))?
}

#[tauri::command]
pub async fn vector_get_status(vector: State<'_, VectorEngine>) -> Result<VectorStatus, String> {
    run_blocking(vector, |v| v.status()).await
}

#[tauri::command]
pub async fn vector_update_config(
    vector: State<'_, VectorEngine>,
    config: EmbedderConfig,
) -> Result<VectorStatus, String> {
    run_blocking(vector, move |v| v.update_config(config)).await
}

#[tauri::command]
pub async fn vector_add_folder(
    vector: State<'_, VectorEngine>,
    folder: String,
) -> Result<VectorStatus, String> {
    run_blocking(vector, move |v| v.add_folder(folder)).await
}

#[tauri::command]
pub async fn vector_update_folder_rule(
    vector: State<'_, VectorEngine>,
    rule: FolderRule,
) -> Result<VectorStatus, String> {
    run_blocking(vector, move |v| v.update_folder_rule(rule)).await
}

#[tauri::command]
pub async fn vector_remove_folder(
    vector: State<'_, VectorEngine>,
    folder: String,
) -> Result<VectorStatus, String> {
    run_blocking(vector, move |v| v.remove_folder(folder)).await
}

#[tauri::command]
pub async fn vector_reindex(
    app: AppHandle,
    vector: State<'_, VectorEngine>,
) -> Result<VectorStatus, String> {
    vector.reindex_all(app).await
}

#[tauri::command]
pub fn vector_cancel_reindex(vector: State<'_, VectorEngine>) {
    vector.cancel_reindex();
}

#[tauri::command]
pub async fn vector_compact(vector: State<'_, VectorEngine>) -> Result<VectorStatus, String> {
    vector.compact().await
}

#[tauri::command]
pub async fn vector_init_onnx(vector: State<'_, VectorEngine>) -> Result<VectorStatus, String> {
    vector.init_onnx().await
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSearchResult {
    content_key: String,
    #[serde(flatten)]
    result: SearchResult,
}

#[tauri::command]
pub async fn vector_search(
    vector: State<'_, VectorEngine>,
    query: String,
    top_k: Option<usize>,
    folder: Option<String>,
    collection: Option<String>,
    tag: Option<String>,
    extension: Option<String>,
    include_isolated: Option<bool>,
    mode: Option<SearchMode>,
) -> Result<Vec<AppSearchResult>, String> {
    let filter = SearchFilter {
        folder,
        collection,
        tag,
        extension,
        include_content: false,
        include_isolated: include_isolated.unwrap_or(false),
        mode: mode.unwrap_or_default(),
    };
    let hits = vector
        .search_filtered(&query, top_k.unwrap_or(15), filter)
        .await?;
    Ok(hits
        .into_iter()
        .map(|result| AppSearchResult {
            content_key: result.content_key.clone(),
            result,
        })
        .collect())
}

#[tauri::command]
pub fn vector_get_mcp_config(vector: State<'_, VectorEngine>) -> Result<serde_json::Value, String> {
    let custom_dir = std::env::var("MARKLENS_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut cfg = build_mcp_client_config(custom_dir.as_deref());
    if let Some(obj) = cfg.as_object_mut() {
        obj.insert(
            "dbPath".to_string(),
            serde_json::Value::String(vector.data_dir().join("vectors.db").to_string_lossy().to_string()),
        );
    }
    Ok(cfg)
}

#[tauri::command]
pub async fn vector_related(
    vector: State<'_, VectorEngine>,
    path: String,
    content_preview: Option<String>,
    top_k: Option<usize>,
) -> Result<Vec<RelatedDoc>, String> {
    vector
        .related(&path, content_preview.as_deref(), top_k.unwrap_or(8))
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_results_carry_the_content_key_next_to_the_other_fields() {
        let result: SearchResult = serde_json::from_value(serde_json::json!({
            "path": "/tmp/a.md", "fileName": "a.md", "title": "A", "heading": "A", "startLine": 1,
            "endLine": 2, "snippet": "text", "score": 1.0, "semanticScore": 0.5
        }))
        .unwrap();
        let json = serde_json::to_value(AppSearchResult { content_key: "k1".to_string(), result }).unwrap();
        assert_eq!(json["contentKey"], "k1");
        assert_eq!(json["path"], "/tmp/a.md");
        assert_eq!(json["semanticScore"], 0.5);
    }
}
