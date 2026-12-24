mod app_nap;
pub mod cli;
pub mod commands;
mod file_ops;
pub mod mcp;
pub mod navigator;
pub mod pdf;
pub mod prompts;
pub mod vectordb;
pub mod watcher;

use commands::AppState;
use percent_encoding::percent_decode_str;
use std::path::{Path, PathBuf};
use tauri::http::{header, Response, StatusCode};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::{Emitter, Manager};
use vectordb::VectorEngine;

fn image_mime(ext: &str) -> Option<&'static str> {
    match ext.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        "ico" => Some("image/x-icon"),
        "avif" => Some("image/avif"),
        "svg" => Some("image/svg+xml"),
        _ => None,
    }
}

fn handle_mdlocal(ctx_base_dir: Option<PathBuf>, req_uri: &tauri::http::Uri) -> Response<Vec<u8>> {
    let parsed = url::Url::parse(&req_uri.to_string()).ok();
    let raw_path = parsed
        .as_ref()
        .and_then(|u| u.query_pairs().find(|(k, _)| k == "path").map(|(_, v)| v.to_string()))
        .unwrap_or_default();

    if raw_path.is_empty() {
        return Response::builder()
            .status(StatusCode::BAD_REQUEST)
            .body(b"Missing path".to_vec())
            .unwrap();
    }

    let decoded = percent_decode_str(&raw_path).decode_utf8_lossy().to_string();
    let resolved = if decoded.starts_with("file://") {
        url::Url::parse(&decoded)
            .ok()
            .and_then(|u| u.to_file_path().ok())
            .unwrap_or_else(|| PathBuf::from(&decoded))
    } else if Path::new(&decoded).is_absolute() {
        PathBuf::from(&decoded)
    } else if let Some(base) = ctx_base_dir {
        base.join(&decoded)
    } else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(b"No base directory".to_vec())
            .unwrap();
    };

    let canon = match std::fs::canonicalize(&resolved) {
        Ok(c) => c,
        Err(_) => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(b"File not found".to_vec())
                .unwrap();
        }
    };

    let ext = canon.extension().and_then(|e| e.to_str()).unwrap_or("");
    let Some(mime) = image_mime(ext) else {
        return Response::builder()
            .status(StatusCode::FORBIDDEN)
            .body(b"Unsupported file type".to_vec())
            .unwrap();
    };

    // Restrict local image access to user's home directory tree
    if let Some(home) = dirs::home_dir() {
        let h_canon = std::fs::canonicalize(&home).unwrap_or(home);
        if !canon.starts_with(&h_canon) {
            return Response::builder()
                .status(StatusCode::FORBIDDEN)
                .body(b"Outside allowed root".to_vec())
                .unwrap();
        }
    }

    let Ok(bytes) = std::fs::read(&canon) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(b"Read failed".to_vec())
            .unwrap();
    };

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header("X-Content-Type-Options", "nosniff");
    if ext.eq_ignore_ascii_case("svg") {
        builder = builder.header(
            header::CONTENT_SECURITY_POLICY,
            "default-src 'none'; style-src 'unsafe-inline'",
        );
    }
    builder.body(bytes).unwrap()
}

fn build_menu(app: &tauri::AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let new_i = MenuItem::with_id(app, "new", "New", true, Some("CmdOrCtrl+N"))?;
    let open_i = MenuItem::with_id(app, "open", "Open…", true, Some("CmdOrCtrl+O"))?;
    let save_i = MenuItem::with_id(app, "save", "Save", true, Some("CmdOrCtrl+S"))?;
    let save_as_i = MenuItem::with_id(app, "save-as", "Save As…", true, Some("CmdOrCtrl+Shift+S"))?;
    let pdf_quick_i = MenuItem::with_id(app, "export-pdf-quick", "Export PDF Next to MD", true, Some("CmdOrCtrl+Alt+E"))?;
    let pdf_as_i = MenuItem::with_id(app, "export-pdf", "Export PDF As…", true, Some("CmdOrCtrl+Shift+E"))?;
    let html_i = MenuItem::with_id(app, "export-html", "Export HTML…", true, None::<&str>)?;
    let print_i = MenuItem::with_id(app, "print", "Print…", true, Some("CmdOrCtrl+P"))?;

    let file_menu = Submenu::with_items(
        app,
        "File",
        true,
        &[
            &new_i,
            &open_i,
            &PredefinedMenuItem::separator(app)?,
            &save_i,
            &save_as_i,
            &PredefinedMenuItem::separator(app)?,
            &pdf_quick_i,
            &pdf_as_i,
            &html_i,
            &print_i,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    let find_i = MenuItem::with_id(app, "find", "Find in Document…", true, Some("CmdOrCtrl+F"))?;
    let vsearch_i = MenuItem::with_id(app, "vector-search", "Vector Search…", true, Some("CmdOrCtrl+Shift+K"))?;
    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &find_i,
            &vsearch_i,
        ],
    )?;

    let mode_edit = MenuItem::with_id(app, "mode-edit", "Edit Only", true, Some("CmdOrCtrl+1"))?;
    let mode_split = MenuItem::with_id(app, "mode-split", "Split Edit + View", true, Some("CmdOrCtrl+2"))?;
    let mode_view = MenuItem::with_id(app, "mode-view", "View Only", true, Some("CmdOrCtrl+3"))?;
    let mode_a4 = MenuItem::with_id(app, "toggle-a4", "Toggle A4 Page Preview", true, Some("CmdOrCtrl+Shift+P"))?;
    let sidebar_i = MenuItem::with_id(app, "toggle-sidebar", "Toggle Sidebar", true, Some("CmdOrCtrl+B"))?;
    let sync_i = MenuItem::with_id(app, "toggle-sync", "Toggle Scroll Sync", true, Some("CmdOrCtrl+Shift+L"))?;
    let theme_i = MenuItem::with_id(app, "cycle-theme", "Toggle Theme", true, Some("CmdOrCtrl+Shift+T"))?;
    let zoom_in = MenuItem::with_id(app, "zoom-in", "Zoom In", true, Some("CmdOrCtrl+="))?;
    let zoom_out = MenuItem::with_id(app, "zoom-out", "Zoom Out", true, Some("CmdOrCtrl+-"))?;
    let zoom_reset = MenuItem::with_id(app, "zoom-reset", "Actual Size", true, Some("CmdOrCtrl+0"))?;

    let view_menu = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &mode_edit,
            &mode_split,
            &mode_view,
            &PredefinedMenuItem::separator(app)?,
            &mode_a4,
            &sidebar_i,
            &sync_i,
            &theme_i,
            &PredefinedMenuItem::separator(app)?,
            &zoom_in,
            &zoom_out,
            &zoom_reset,
        ],
    )?;

    let back_i = MenuItem::with_id(app, "nav-back", "Back", true, Some("CmdOrCtrl+["))?;
    let fwd_i = MenuItem::with_id(app, "nav-forward", "Forward", true, Some("CmdOrCtrl+]"))?;
    let expand_all_i = MenuItem::with_id(
        app,
        "explorer-expand-all",
        "Expand All Folders",
        true,
        Some("CmdOrCtrl+Alt+]"),
    )?;
    let collapse_all_i = MenuItem::with_id(
        app,
        "explorer-collapse-all",
        "Collapse All Folders",
        true,
        Some("CmdOrCtrl+Alt+["),
    )?;
    let reveal_i = MenuItem::with_id(app, "reveal-finder", "Reveal in File Manager", true, None::<&str>)?;
    let nav_menu = Submenu::with_items(
        app,
        "Navigate",
        true,
        &[
            &back_i,
            &fwd_i,
            &PredefinedMenuItem::separator(app)?,
            &expand_all_i,
            &collapse_all_i,
            &PredefinedMenuItem::separator(app)?,
            &reveal_i,
        ],
    )?;

    let window_menu = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::maximize(app, None)?,
        ],
    )?;

    #[cfg(target_os = "macos")]
    {
        let app_menu = Submenu::with_items(
            app,
            "MarkLens",
            true,
            &[
                &PredefinedMenuItem::about(app, Some("About MarkLens"), None)?,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::hide(app, None)?,
                &PredefinedMenuItem::hide_others(app, None)?,
                &PredefinedMenuItem::show_all(app, None)?,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::quit(app, None)?,
            ],
        )?;
        return Menu::with_items(app, &[&app_menu, &file_menu, &edit_menu, &view_menu, &nav_menu, &window_menu]);
    }

    #[cfg(not(target_os = "macos"))]
    {
        Menu::with_items(app, &[&file_menu, &edit_menu, &view_menu, &nav_menu, &window_menu])
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let cli_files: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-') && Path::new(a).is_file())
        .collect();

    let app_state = AppState::default();
    if !cli_files.is_empty() {
        if let Ok(mut q) = app_state.pending_open_files.lock() {
            q.extend(cli_files);
        }
    }

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(app_state)
        .register_uri_scheme_protocol("mdlocal", |ctx, req| {
            let base = ctx
                .app_handle()
                .try_state::<AppState>()
                .and_then(|st| st.active_base_dir.lock().ok().and_then(|g| g.clone()));
            handle_mdlocal(base, req.uri())
        })
        .setup(|app| {
            let data_dir = if std::env::var("MARKLENS_DATA_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .is_some()
            {
                vectordb::default_app_data_dir()
            } else {
                app.path()
                    .app_data_dir()
                    .unwrap_or_else(|_| vectordb::default_app_data_dir())
            };
            let vector = VectorEngine::new(data_dir.clone())
                .map_err(|e| std::io::Error::other(e))?;
            // Upgrading an older database reads it completely, so the window does not wait for it.
            let upgrade = vector.clone();
            std::thread::spawn(move || {
                let _ = upgrade.optimize_storage();
            });
            app.manage(vector);
            let db_watcher = watcher::VectorDbWatcher::start(app.handle().clone(), &data_dir);
            app.manage(db_watcher);

            let menu = build_menu(app.handle())?;
            app.set_menu(menu)?;

            app.on_menu_event(|app_handle, event| {
                let id = event.id().as_ref().to_string();
                let _ = app_handle.emit("menu-action", id);
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::read_markdown_file,
            commands::save_markdown_file,
            commands::consume_pending_files,
            commands::scan_folder,
            commands::list_dir_entries,
            commands::expand_folder_bounded,
            commands::get_parent_dir,
            commands::resolve_md_link,
            commands::resolve_md_wikilink,
            commands::reveal_path,
            commands::file_create,
            commands::file_rename,
            commands::file_move,
            commands::file_put_back,
            commands::file_duplicate,
            commands::file_count,
            commands::file_trash,
            commands::export_pdf_file,
            commands::pick_markdown_file,
            commands::pick_folder,
            commands::pick_save_path,
            commands::open_external,
            commands::save_html_file,
            commands::get_home_dir,
            commands::vector_get_status,
            commands::vector_update_config,
            commands::vector_add_folder,
            commands::vector_update_folder_rule,
            commands::vector_remove_folder,
            commands::vector_reindex,
            commands::vector_cancel_reindex,
            commands::vector_compact,
            commands::vector_init_onnx,
            commands::vector_search,
            commands::vector_related,
            commands::vector_get_mcp_config,
        ])
        .build(tauri::generate_context!())
        .expect("error while building MarkLens");

    app.run(|app_handle, event| {
        #[cfg(target_os = "macos")]
        if let tauri::RunEvent::Opened { urls } = event {
            let paths: Vec<String> = urls
                .into_iter()
                .filter_map(|u| u.to_file_path().ok().map(|p| p.to_string_lossy().to_string()))
                .collect();
            if !paths.is_empty() {
                if let Some(st) = app_handle.try_state::<AppState>() {
                    if let Ok(mut q) = st.pending_open_files.lock() {
                        q.extend(paths.clone());
                    }
                }
                let _ = app_handle.emit("open-files", paths);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (app_handle, event);
    });
}
