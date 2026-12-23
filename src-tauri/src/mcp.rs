use crate::vectordb::embedder::{EmbedderProvider, FolderRule};
use crate::vectordb::store::{SearchFilter, SearchMode};
use crate::vectordb::{open_in_desktop_app, VectorEngine};
use percent_encoding::percent_decode_str;
use serde_json::{json, Value};
use std::path::Path;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const SUPPORTED_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

/// Run the MCP server over stdio using newline-delimited JSON-RPC 2.0.
/// IMPORTANT: Never write logs or diagnostics to stdout — only JSON-RPC responses go to stdout.
pub async fn run_stdio_server(engine: VectorEngine) -> Result<(), String> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await.map_err(|e| e.to_string())? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let mut buf = serde_json::to_string(&err_resp).map_err(|er| er.to_string())?;
                buf.push('\n');
                stdout.write_all(buf.as_bytes()).await.map_err(|er| er.to_string())?;
                stdout.flush().await.map_err(|er| er.to_string())?;
                continue;
            }
        };

        if let Some(resp) = handle_rpc_request(&engine, req).await {
            let mut buf = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
            buf.push('\n');
            stdout.write_all(buf.as_bytes()).await.map_err(|e| e.to_string())?;
            stdout.flush().await.map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub async fn handle_rpc_request(engine: &VectorEngine, req: Value) -> Option<Value> {
    if !req.is_object() {
        return Some(err_response(
            Value::Null,
            -32600,
            "Invalid Request: expected a JSON object",
        ));
    }
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications carry no `id` and expect no response.
    let id = id?;
    if method.starts_with("notifications/") {
        return None;
    }

    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let version = if SUPPORTED_VERSIONS.contains(&requested) {
                requested
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            Some(ok_response(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                        "prompts": {}
                    },
                    "serverInfo": {
                        "name": "marklens",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ))
        }
        "ping" => Some(ok_response(id, json!({}))),
        "tools/list" => Some(ok_response(id, json!({ "tools": tool_definitions() }))),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match call_tool(engine, name, args).await {
                Ok(payload) => {
                    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
                    Some(ok_response(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": payload,
                            "isError": false
                        }),
                    ))
                }
                Err(msg) => Some(ok_response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }),
                )),
            }
        }
        "resources/list" => Some(ok_response(
            id,
            json!({
                "resources": [
                    {
                        "uri": "marklens://status",
                        "name": "MarkLens Vector DB Status",
                        "description": "Index counts, active embedder config, folder rules, collections, and standalone files.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "marklens://tags",
                        "name": "Indexed Tags",
                        "description": "All YAML frontmatter and inline #tags with document counts.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "marklens://documents",
                        "name": "Indexed Documents",
                        "description": "Recent indexed documents with titles, tags, and chunk counts.",
                        "mimeType": "application/json"
                    }
                ]
            }),
        )),
        "resources/templates/list" => Some(ok_response(
            id,
            json!({
                "resourceTemplates": [
                    {
                        "uriTemplate": "marklens://doc/{path}",
                        "name": "Indexed Document Content",
                        "description": "Read a Markdown/text document that belongs to MarkLens indexed folders or standalone files.",
                        "mimeType": "text/markdown"
                    }
                ]
            }),
        )),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            match read_resource(engine, uri) {
                Ok((mime, text)) => Some(ok_response(
                    id,
                    json!({
                        "contents": [{ "uri": uri, "mimeType": mime, "text": text }]
                    }),
                )),
                Err((code, msg)) => Some(err_response(id, code, msg)),
            }
        }
        "prompts/list" => Some(ok_response(
            id,
            json!({
                "prompts": [
                    {
                        "name": "search_and_synthesize",
                        "description": "Search MarkLens Vector DB and synthesize an answer with file & line citations.",
                        "arguments": [
                            { "name": "topic", "description": "Topic or question to research", "required": true },
                            { "name": "collection", "description": "Optional collection name to scope search", "required": false }
                        ]
                    },
                    {
                        "name": "index_workspace",
                        "description": "Index a folder into MarkLens Vector DB with clean extension and glob rules.",
                        "arguments": [
                            { "name": "path", "description": "Absolute folder path to index", "required": true }
                        ]
                    }
                ]
            }),
        )),
        "prompts/get" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match name {
                "search_and_synthesize" => {
                    let topic = args.get("topic").and_then(Value::as_str).unwrap_or("");
                    let collection = args
                        .get("collection")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty());
                    let scope_note = collection
                        .map(|c| format!(" inside collection \"{c}\""))
                        .unwrap_or_default();
                    Some(ok_response(
                        id,
                        json!({
                            "description": "Search and synthesize notes from MarkLens",
                            "messages": [{
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": format!(
                                        "Use `marklens_search` to look up \"{topic}\"{scope_note}. Read relevant sections with `marklens_read_document` if needed, then produce a concise grounded summary citing exact file paths and line ranges."
                                    )
                                }
                            }]
                        }),
                    ))
                }
                "index_workspace" => {
                    let path = args.get("path").and_then(Value::as_str).unwrap_or("");
                    Some(ok_response(
                        id,
                        json!({
                            "description": "Index a local folder into MarkLens Vector DB",
                            "messages": [{
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": format!(
                                        "Call `marklens_index_folder` on \"{path}\". Keep defaults (`.md` only unless asked otherwise), report how many documents and chunks were indexed, and list the top tags with `marklens_list_tags`."
                                    )
                                }
                            }]
                        }),
                    ))
                }
                _ => Some(err_response(id, -32602, format!("Unknown prompt: {name}"))),
            }
        }
        _ => Some(err_response(id, -32601, format!("Method not found: {method}"))),
    }
}

fn ok_response(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn err_response(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message.into() }
    })
}

fn read_resource(engine: &VectorEngine, uri: &str) -> Result<(&'static str, String), (i32, String)> {
    match uri {
        "marklens://status" => {
            let st = engine.status().map_err(|e| (-32603, e))?;
            Ok(("application/json", serde_json::to_string_pretty(&st).unwrap_or_default()))
        }
        "marklens://tags" => {
            let tags = engine.list_tags(SearchFilter::default()).map_err(|e| (-32603, e))?;
            Ok(("application/json", serde_json::to_string_pretty(&tags).unwrap_or_default()))
        }
        "marklens://documents" => {
            let docs = engine
                .list_documents(SearchFilter::default(), None, 200, 0)
                .map_err(|e| (-32603, e))?;
            Ok(("application/json", serde_json::to_string_pretty(&docs).unwrap_or_default()))
        }
        other if other.starts_with("marklens://doc/") => {
            let raw = &other["marklens://doc/".len()..];
            let decoded = percent_decode_str(raw).decode_utf8_lossy().to_string();
            let p = Path::new(&decoded);
            if !engine.is_allowed_resource_path(p) {
                return Err((
                    -32001,
                    "Resource path is not indexed or inside any indexed MarkLens folder.".to_string(),
                ));
            }
            let content = std::fs::read_to_string(p).map_err(|e| (-32603, e.to_string()))?;
            Ok(("text/markdown", content))
        }
        _ => Err((-32002, format!("Resource not found: {uri}"))),
    }
}

async fn call_tool(engine: &VectorEngine, name: &str, args: Value) -> Result<Value, String> {
    match name {
        "marklens_status" => serde_json::to_value(engine.status()?).map_err(|e| e.to_string()),
        "marklens_index_folder" => {
            let path = req_str(&args, "path")?;
            let p = Path::new(&path);
            if !p.is_dir() {
                return Err(format!("Folder does not exist: {path}"));
            }
            let canon = std::fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .to_string();
            let existing = engine
                .status()?
                .stats
                .folder_rules
                .into_iter()
                .find(|r| r.path == canon || r.path == path);
            let mut rule = existing.unwrap_or_else(|| FolderRule::new(canon.clone()));
            rule.path = canon.clone();
            if let Some(col) = opt_str(&args, "collection") {
                rule.collection = col;
            }
            if let Some(v) = opt_str_vec(&args, "includeExtensions") {
                rule.include_extensions = v;
            }
            if let Some(v) = opt_str_vec(&args, "excludeExtensions") {
                rule.exclude_extensions = v;
            }
            if let Some(v) = opt_str_vec(&args, "includePatterns") {
                rule.include_patterns = v;
            }
            if let Some(v) = opt_str_vec(&args, "excludePatterns") {
                rule.exclude_patterns = v;
            }
            if let Some(iso) = args.get("isolated").and_then(Value::as_bool) {
                rule.isolated = iso;
            }
            let st = engine.update_folder_rule(rule)?;
            let do_reindex = args.get("reindex").and_then(Value::as_bool).unwrap_or(true);
            if do_reindex {
                let summary = engine
                    .reindex_with_progress(Some(&canon), None, |_| {})
                    .await?;
                serde_json::to_value(summary).map_err(|e| e.to_string())
            } else {
                serde_json::to_value(st).map_err(|e| e.to_string())
            }
        }
        "marklens_index_file" => {
            let path = req_str(&args, "path")?;
            let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
            let st = engine.index_single_file_ad_hoc(Path::new(&path), force).await?;
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        "marklens_remove_folder" => {
            let path = req_str(&args, "path")?;
            let prune = args.get("prune").and_then(Value::as_bool).unwrap_or(true);
            let (st, pruned) = engine.remove_folder_with_prune(path, prune)?;
            Ok(json!({ "pruned": pruned, "status": st }))
        }
        "marklens_reindex" => {
            let folder = opt_str(&args, "folder");
            let collection = opt_str(&args, "collection");
            let summary = engine
                .reindex_with_progress(folder.as_deref(), collection.as_deref(), |_| {})
                .await?;
            serde_json::to_value(summary).map_err(|e| e.to_string())
        }
        "marklens_search" => {
            let query = req_str(&args, "query")?;
            let top_k = args
                .get("topK")
                .and_then(Value::as_u64)
                .map(|n| n.clamp(1, 50) as usize)
                .unwrap_or(10);
            let mode = match opt_str(&args, "mode")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "" | "hybrid" => SearchMode::Hybrid,
                "exact" => SearchMode::Exact,
                "semantic" => SearchMode::Semantic,
                other => {
                    return Err(format!(
                        "Unknown search mode: {other}. Expected hybrid, exact, or semantic."
                    ))
                }
            };
            let filter = SearchFilter {
                folder: opt_str(&args, "folder"),
                collection: opt_str(&args, "collection"),
                tag: opt_str(&args, "tag"),
                extension: opt_str(&args, "extension"),
                include_content: args
                    .get("includeContent")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                include_isolated: args
                    .get("includeIsolated")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                mode,
            };
            let hits = engine.search_filtered(&query, top_k, filter).await?;
            Ok(json!({ "query": query, "count": hits.len(), "results": hits }))
        }
        "marklens_related" => {
            let path = opt_str(&args, "path").unwrap_or_default();
            let text = opt_str(&args, "text");
            if path.is_empty() && text.is_none() {
                return Err("Provide either `path` or `text`.".to_string());
            }
            let top_k = args
                .get("topK")
                .and_then(Value::as_u64)
                .map(|n| n.clamp(1, 30) as usize)
                .unwrap_or(8);
            let filter = SearchFilter {
                folder: opt_str(&args, "folder"),
                collection: opt_str(&args, "collection"),
                include_isolated: args
                    .get("includeIsolated")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                ..Default::default()
            };
            let docs = engine
                .related_filtered(&path, text.as_deref(), top_k, filter)
                .await?;
            Ok(json!({ "count": docs.len(), "results": docs }))
        }
        "marklens_list_documents" => {
            let filter = SearchFilter {
                folder: opt_str(&args, "folder"),
                collection: opt_str(&args, "collection"),
                tag: opt_str(&args, "tag"),
                extension: opt_str(&args, "extension"),
                include_content: false,
                include_isolated: args
                    .get("includeIsolated")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                mode: SearchMode::Hybrid,
            };
            let query = opt_str(&args, "query");
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| n.clamp(1, 500) as usize)
                .unwrap_or(50);
            let offset = args
                .get("offset")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let docs = engine.list_documents(filter, query.as_deref(), limit, offset)?;
            Ok(json!({ "count": docs.len(), "documents": docs }))
        }
        "marklens_read_document" => {
            let path = req_str(&args, "path")?;
            let p = Path::new(&path);
            if !engine.is_allowed_resource_path(p) {
                return Err("Path is not indexed or inside any indexed MarkLens folder.".to_string());
            }
            let start_line = args.get("startLine").and_then(Value::as_u64).map(|n| n as usize);
            let end_line = args.get("endLine").and_then(Value::as_u64).map(|n| n as usize);
            let heading = opt_str(&args, "heading");
            let outline_only = args
                .get("outlineOnly")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let doc = engine.read_document_slice(
                &path,
                start_line,
                end_line,
                heading.as_deref(),
                outline_only,
            )?;
            serde_json::to_value(doc).map_err(|e| e.to_string())
        }
        "marklens_list_tags" => {
            let filter = SearchFilter {
                folder: opt_str(&args, "folder"),
                collection: opt_str(&args, "collection"),
                include_isolated: args
                    .get("includeIsolated")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                ..Default::default()
            };
            let tags = engine.list_tags(filter)?;
            Ok(json!({ "count": tags.len(), "tags": tags }))
        }
        "marklens_configure" => {
            let mut cfg = engine.status()?.stats.config;
            if let Some(p) = opt_str(&args, "provider") {
                cfg.provider = match p.trim().to_ascii_lowercase().as_str() {
                    "onnx_multilingual" | "onnx" => EmbedderProvider::OnnxMultilingual,
                    "local_http" | "http" => EmbedderProvider::LocalHttp,
                    "fast_local_hash" | "local" | "hash" => {
                        return Err("fast_local_hash has been removed. Use 'onnx_multilingual' (default) or 'local_http'.".to_string())
                    }
                    other => return Err(format!("Unknown provider: {other}")),
                };
            }
            if let Some(v) = opt_str_vec(&args, "indexedExtensions") {
                cfg.indexed_extensions = v;
            }
            if let Some(v) = opt_str_vec(&args, "excludeExtensions") {
                cfg.exclude_extensions = v;
            }
            if let Some(v) = opt_str_vec(&args, "excludePatterns") {
                cfg.exclude_patterns = v;
            }
            if let Some(v) = opt_str(&args, "endpointUrl") {
                cfg.endpoint_url = v;
            }
            if let Some(v) = opt_str(&args, "modelName") {
                cfg.model_name = v;
            }
            if let Some(v) = opt_str(&args, "apiKey") {
                cfg.api_key = v;
            }
            let st = engine.update_config(cfg)?;
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        "marklens_open_in_app" => {
            let path = req_str(&args, "path")?;
            let opened = open_in_desktop_app(&path)?;
            Ok(json!({ "opened": opened }))
        }
        _ => Err(format!("Unknown tool: {name}")),
    }
}

fn req_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .ok_or_else(|| format!("Missing required string argument: {key}"))
}

fn opt_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .map(String::from)
}

fn opt_str_vec(args: &Value, key: &str) -> Option<Vec<String>> {
    args.get(key).and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "marklens_status",
            "description": "Inspect MarkLens Vector DB stats, active embedding engine, global rules, indexed folders/collections, and standalone files.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "marklens_index_folder",
            "description": "Register or update a folder rule (with optional collection label, include/exclude extensions, and globs) and incrementally index it into MarkLens's shared SQLite Vector DB. Default global rule is `.md`-only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Folder path to index" },
                    "collection": { "type": "string", "description": "Optional logical collection label (e.g. 'docs', 'notes')" },
                    "includeExtensions": { "type": "array", "items": { "type": "string" }, "description": "Override extensions (e.g. ['md','txt'] or ['*'] for text files)" },
                    "excludeExtensions": { "type": "array", "items": { "type": "string" } },
                    "includePatterns": { "type": "array", "items": { "type": "string" }, "description": "Optional glob allowlist (e.g. ['guides/**'])" },
                    "excludePatterns": { "type": "array", "items": { "type": "string" }, "description": "Glob exclusions (e.g. ['draft*', 'Archive/**'])" },
                    "isolated": { "type": "boolean", "description": "Exclude from unfiltered searches unless explicitly scoped by folder or collection" },
                    "reindex": { "type": "boolean", "description": "Run incremental reindex immediately (default true)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "marklens_index_file",
            "description": "Index a single UTF-8 file ad-hoc (tracked across future reindexes even if outside configured folders).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path to index" },
                    "force": { "type": "boolean", "description": "Force re-embedding even if unchanged" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "marklens_remove_folder",
            "description": "Unregister an indexed folder and optionally prune its documents/chunks from the Vector DB.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Folder path to remove" },
                    "prune": { "type": "boolean", "description": "Delete indexed chunks under this folder (default true)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "marklens_reindex",
            "description": "Incrementally reindex all configured folders and standalone files, or scope to a specific folder/collection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string" },
                    "collection": { "type": "string" }
                }
            }
        },
        {
            "name": "marklens_search",
            "description": "Search across the MarkLens Vector DB in hybrid (default), exact (all terms / quoted phrases via FTS5), or semantic (pure vector similarity) mode with optional folder, collection, tag, and extension filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query (supports Turkish & English; quotes work in exact mode)" },
                    "mode": { "type": "string", "enum": ["hybrid", "exact", "semantic"], "description": "Search mode: hybrid (default), exact (instant FTS5 AND/phrase match), or semantic (pure vector similarity)" },
                    "topK": { "type": "integer", "minimum": 1, "maximum": 50 },
                    "folder": { "type": "string" },
                    "collection": { "type": "string" },
                    "tag": { "type": "string" },
                    "extension": { "type": "string" },
                    "includeContent": { "type": "boolean", "description": "Include full matching chunk text (default true)" },
                    "includeIsolated": { "type": "boolean", "description": "Include isolated folders in results (default false)" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "marklens_related",
            "description": "Find semantically similar documents by indexed file path or raw text snippet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "text": { "type": "string" },
                    "topK": { "type": "integer", "minimum": 1, "maximum": 30 },
                    "folder": { "type": "string" },
                    "collection": { "type": "string" },
                    "includeIsolated": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "marklens_list_documents",
            "description": "List indexed documents with optional folder, collection, tag, extension, and substring filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string" },
                    "collection": { "type": "string" },
                    "tag": { "type": "string" },
                    "extension": { "type": "string" },
                    "query": { "type": "string", "description": "Substring match against path or title" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500 },
                    "offset": { "type": "integer", "minimum": 0 },
                    "includeIsolated": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "marklens_read_document",
            "description": "Read a document's heading outline, a specific section by heading, or a 1-based line range without loading giant files into context.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "startLine": { "type": "integer", "minimum": 1 },
                    "endLine": { "type": "integer", "minimum": 1 },
                    "heading": { "type": "string", "description": "Extract section under this heading (case-insensitive)" },
                    "outlineOnly": { "type": "boolean", "description": "Return heading outline only (default false)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "marklens_list_tags",
            "description": "List all indexed YAML frontmatter and inline #tags with document counts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string" },
                    "collection": { "type": "string" },
                    "includeIsolated": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "marklens_configure",
            "description": "Update global MarkLens Vector DB rules or embedding engine (only supplied fields are modified).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": { "type": "string", "enum": ["onnx_multilingual", "local_http"] },
                    "indexedExtensions": { "type": "array", "items": { "type": "string" } },
                    "excludeExtensions": { "type": "array", "items": { "type": "string" } },
                    "excludePatterns": { "type": "array", "items": { "type": "string" } },
                    "endpointUrl": { "type": "string" },
                    "modelName": { "type": "string" },
                    "apiKey": { "type": "string" }
                }
            }
        },
        {
            "name": "marklens_open_in_app",
            "description": "Open a local Markdown/text file directly in the MarkLens desktop application.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"]
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mcp_protocol_end_to_end_in_memory() {
        let base = std::env::temp_dir().join("marklens-mcp-rpc-test");
        let _ = std::fs::remove_dir_all(&base);
        let data_dir = base.join("data");
        let docs_dir = base.join("notes");
        std::fs::create_dir_all(&docs_dir).unwrap();
        let file_a = docs_dir.join("guide.md");
        std::fs::write(
            &file_a,
            "---\ntitle: MCP Guide\ntags: [mcp, rust]\n---\n# Intro\nUsing MarkLens as an MCP server #automation.\n\n## Search Flow\nHybrid BM25 and vector search.\n",
        )
        .unwrap();
        let file_draft = docs_dir.join("draft-temp.md");
        std::fs::write(&file_draft, "# Draft\nShould be excluded.\n").unwrap();

        let engine = VectorEngine::new_for_tests(data_dir).unwrap();

        // 1. initialize
        let init_res = handle_rpc_request(
            &engine,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2024-11-05" } }),
        )
        .await
        .unwrap();
        assert_eq!(init_res["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(init_res["result"]["serverInfo"]["name"], "marklens");

        // notification returns None
        assert!(
            handle_rpc_request(
                &engine,
                json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            )
            .await
            .is_none()
        );

        // 2. tools/list has 12 tools
        let tools_res = handle_rpc_request(
            &engine,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .await
        .unwrap();
        assert_eq!(tools_res["result"]["tools"].as_array().unwrap().len(), 12);

        // 3. index folder with collection + excludePatterns
        let idx_res = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "marklens_index_folder",
                    "arguments": {
                        "path": docs_dir.to_string_lossy(),
                        "collection": "handbook",
                        "excludePatterns": ["draft*"]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(idx_res["result"]["isError"], false);
        assert_eq!(idx_res["result"]["structuredContent"]["indexed"], 1);

        // 4. search scoped to collection
        let s_res = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "marklens_search",
                    "arguments": { "query": "Hybrid BM25", "collection": "handbook", "includeContent": true }
                }
            }),
        )
        .await
        .unwrap();
        assert!(s_res["result"]["structuredContent"]["count"].as_u64().unwrap() >= 1);
        assert!(
            s_res["result"]["structuredContent"]["results"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Hybrid BM25")
        );

        // 5. read outline + heading section
        let read_res = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "marklens_read_document",
                    "arguments": { "path": file_a.to_string_lossy(), "heading": "Search Flow" }
                }
            }),
        )
        .await
        .unwrap();
        assert!(read_res["result"]["structuredContent"]["content"]
            .as_str()
            .unwrap()
            .contains("vector search"));

        // 6. list tags
        let tags_res = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "marklens_list_tags", "arguments": {} }
            }),
        )
        .await
        .unwrap();
        let tag_names: Vec<&str> = tags_res["result"]["structuredContent"]["tags"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["tag"].as_str())
            .collect();
        assert!(tag_names.contains(&"mcp"));
        assert!(tag_names.contains(&"automation"));

        // 7. resources/read
        let r_res = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "resources/read",
                "params": { "uri": "marklens://status" }
            }),
        )
        .await
        .unwrap();
        assert!(r_res["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("handbook"));

        // 8. Security & validation checks: non-object JSON-RPC, unindexed read_document, invalid search mode
        let bad_rpc = handle_rpc_request(&engine, json!(42)).await.unwrap();
        assert_eq!(bad_rpc["error"]["code"], -32600);

        let outside_file = base.join("outside_secret.md");
        std::fs::write(&outside_file, "SECRET_OUTSIDE_CONTENT").unwrap();
        let blocked_read = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "marklens_read_document",
                    "arguments": { "path": outside_file.to_string_lossy() }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(blocked_read["result"]["isError"], true);
        assert!(!blocked_read.to_string().contains("SECRET_OUTSIDE_CONTENT"));

        let bad_mode = handle_rpc_request(
            &engine,
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "marklens_search",
                    "arguments": { "query": "vector", "mode": "invalid_mode" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(bad_mode["result"]["isError"], true);

        let _ = std::fs::remove_dir_all(&base);
    }
}
