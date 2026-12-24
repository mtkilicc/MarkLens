use crate::mcp;
use crate::prompts;
use crate::vectordb::embedder::{EmbedderProvider, FolderRule};
use crate::vectordb::store::{SearchFilter, SearchMode};
use crate::vectordb::{default_app_data_dir, open_in_desktop_app, VectorEngine, VectorProgressEvent};
use serde_json::{json, Value};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const SUBCOMMANDS: &[&str] = &[
    "mcp",
    "status",
    "index",
    "reindex",
    "search",
    "related",
    "read",
    "list",
    "tags",
    "remove",
    "compact",
    "config",
    "open",
    "mcp-config",
    "prompt",
];

pub fn build_mcp_client_config(data_dir: Option<&Path>) -> Value {
    let exe_path = std::env::current_exe()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| "marklens".to_string());
    let mut args = Vec::new();
    let mut cli_parts = vec![shell_quote(&exe_path)];
    if let Some(dir) = data_dir {
        let ds = dir.to_string_lossy().to_string();
        args.push("--data-dir".to_string());
        args.push(ds.clone());
        cli_parts.push("--data-dir".to_string());
        cli_parts.push(shell_quote(&ds));
    }
    args.push("mcp".to_string());
    cli_parts.push("mcp".to_string());

    let db_path = data_dir
        .map(|d| d.join("vectors.db"))
        .unwrap_or_else(|| default_app_data_dir().join("vectors.db"))
        .to_string_lossy()
        .to_string();

    let server_obj = json!({
        "mcpServers": {
            "marklens": {
                "command": exe_path,
                "args": args
            }
        }
    });
    let mcp_json = serde_json::to_string_pretty(&server_obj).unwrap_or_default();

    json!({
        "command": exe_path,
        "args": args,
        "dbPath": db_path,
        "mcpServers": server_obj["mcpServers"],
        "mcpJson": mcp_json,
        "cliCommand": cli_parts.join(" ")
    })
}

fn shell_quote(s: &str) -> String {
    if s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | ':' | '\\')) {
        s.to_string()
    } else {
        format!("\"{}\"", s.replace('"', "\\\""))
    }
}

/// Inspect process args. Returns `Some(exit_code)` when a CLI/MCP subcommand ran,
/// or `None` when the desktop GUI should launch normally.
pub fn try_run_cli() -> Option<i32> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.is_empty() {
        return None;
    }
    if raw_args[0].starts_with("-psn_") {
        return None;
    }

    // Parse optional `--data-dir <path>` anywhere in argv (respecting `--`)
    let mut data_dir_override: Option<PathBuf> = None;
    let mut cleaned: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0usize;
    let mut after_double_dash = false;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        if !after_double_dash && a == "--" {
            after_double_dash = true;
            cleaned.push(raw_args[i].clone());
            i += 1;
            continue;
        }
        if !after_double_dash && a == "--data-dir" && i + 1 < raw_args.len() {
            data_dir_override = Some(PathBuf::from(&raw_args[i + 1]));
            i += 2;
            continue;
        }
        if !after_double_dash {
            if let Some(val) = a.strip_prefix("--data-dir=") {
                data_dir_override = Some(PathBuf::from(val));
                i += 1;
                continue;
            }
        }
        cleaned.push(raw_args[i].clone());
        i += 1;
    }

    if cleaned.is_empty() {
        if let Some(d) = data_dir_override {
            std::env::set_var("MARKLENS_DATA_DIR", d);
        }
        return None;
    }

    let first = cleaned[0].as_str();
    if matches!(first, "--help" | "-h" | "help") {
        print_help();
        return Some(0);
    }
    if matches!(first, "--version" | "-V") {
        println!("marklens {}", env!("CARGO_PKG_VERSION"));
        return Some(0);
    }

    if !SUBCOMMANDS.contains(&first) {
        if let Some(d) = data_dir_override {
            std::env::set_var("MARKLENS_DATA_DIR", d);
        }
        return None;
    }

    let sub_args = &cleaned[1..];
    let resolved_data_dir = data_dir_override.clone().unwrap_or_else(default_app_data_dir);

    let rt = match tokio::runtime::Runtime::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error starting async runtime: {e}");
            return Some(1);
        }
    };

    let code = rt.block_on(async move {
        match run_subcommand(first, sub_args, data_dir_override, resolved_data_dir).await {
            Ok(()) => 0,
            Err(msg) => {
                eprintln!("Error: {msg}");
                1
            }
        }
    });
    Some(code)
}

pub fn print_help() {
    println!(
        "MarkLens {} — Markdown Editor, Viewer, PDF Exporter, CLI & MCP Server

USAGE:
  marklens [FILE]                        Launch desktop GUI (optionally opening FILE)
  marklens [--data-dir DIR] <COMMAND>

COMMANDS:
  mcp                                    Run stdio JSON-RPC 2.0 MCP server (12 tools)
  mcp-config [--client generic|claude|cursor|codex]
                                         Print ready-to-paste MCP client config
  prompt [FOLDER] [--mode ask|auto|plan] [--folders A,B|keep]
                                         Print a prompt for your AI client: put FOLDER in order and write its notes
  status [--json]                        Show Vector DB stats, rules & collections
  index <PATH> [OPTIONS]                 Index a folder or single file
    --collection <NAME>                  Assign a logical collection name
    --include-ext <a,b>                  Override extensions (e.g. md,txt or *)
    --exclude-ext <a,b>                  Exclude extensions
    --include-glob <a,b>                 Include glob patterns
    --exclude-glob <a,b>                 Exclude glob patterns (e.g. draft*,Archive/**)
    --isolated / --no-isolated           Isolate folder from unfiltered searches
    --file / --force / --no-reindex / --json
  reindex [--folder P] [--collection C] [--json]
  search <QUERY...> [--mode hybrid|exact|semantic] [--top-k N] [--folder P] [--collection C] [--tag T] [--ext E] [--content] [--include-isolated] [--json]
  related <PATH> [--top-k N] [--folder P] [--collection C] [--include-isolated] [--json]
  read <PATH> [--start-line N] [--end-line N] [--heading H] [--outline] [--json]
  list [--folder P] [--collection C] [--tag T] [--ext E] [--query Q] [--limit N] [--include-isolated] [--json]
  tags [--folder P] [--collection C] [--include-isolated] [--json]
  remove <FOLDER> [--no-prune] [--json]
  compact [--json]                       Reclaim unused SQLite disk space (VACUUM)
  config [--provider onnx_multilingual|local_http]
         [--include-ext a,b] [--exclude-ext a,b] [--exclude-glob a,b]
         [--endpoint URL] [--model NAME] [--json]
  open <PATH>                            Open file in MarkLens desktop GUI",
        env!("CARGO_PKG_VERSION")
    );
}

/// One line per progress event, without the elapsed time.
fn progress_line(ev: &VectorProgressEvent) -> String {
    let part = if ev.part_total > 0 {
        format!(" ({}/{})", ev.part_done, ev.part_total)
    } else {
        String::new()
    };
    match ev.phase.as_str() {
        "preparing" => "Preparing database".to_string(),
        "scanning" => format!("Scanning: {} files found", ev.total),
        "loading_model" => "Loading embedding model".to_string(),
        "cleaning" => format!("Removing old entries{part}"),
        "compacting" => "Compacting database".to_string(),
        "indexing" => {
            let done = ev.indexed + ev.skipped;
            let pct = done as f64 * 100.0 / ev.total.max(1) as f64;
            let part = if ev.part_total > 0 {
                format!(" (chunk {}/{})", ev.part_done, ev.part_total)
            } else {
                String::new()
            };
            format!(
                "{pct:5.1}%  {done}/{}  {} updated, {} unchanged  {}{part}",
                ev.total, ev.indexed, ev.skipped, ev.current_file
            )
        }
        other => other.to_string(),
    }
}

/// Shows indexing progress on stderr, so stdout keeps only the result (also with `--json`).
/// A terminal gets one line that is rewritten; a log file gets a line per phase and every 10 seconds.
struct ProgressPrinter {
    tty: bool,
    started: Instant,
    last_line: Option<Instant>,
    last_phase: String,
}

impl ProgressPrinter {
    const LOG_EVERY: Duration = Duration::from_secs(10);
    const MAX_WIDTH: usize = 110;

    fn new() -> Self {
        Self {
            tty: std::io::stderr().is_terminal(),
            started: Instant::now(),
            last_line: None,
            last_phase: String::new(),
        }
    }

    fn show(&mut self, ev: &VectorProgressEvent) {
        if ev.done {
            return;
        }
        let secs = self.started.elapsed().as_secs();
        let line = format!("[{:02}:{:02}] {}", secs / 60, secs % 60, progress_line(ev));
        let mut err = std::io::stderr().lock();
        if self.tty {
            // Cut to one row: a wrapped line could not be rewritten.
            let line: String = line.chars().take(Self::MAX_WIDTH).collect();
            let _ = write!(err, "\r\x1b[2K{line}");
            let _ = err.flush();
        } else if ev.phase != self.last_phase
            || self.last_line.map_or(true, |t| t.elapsed() >= Self::LOG_EVERY)
        {
            let _ = writeln!(err, "{line}");
            self.last_line = Some(Instant::now());
        }
        self.last_phase.clone_from(&ev.phase);
    }

    fn finish(&self) {
        if self.tty {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
        }
    }
}

async fn run_subcommand(
    cmd: &str,
    args: &[String],
    data_dir_override: Option<PathBuf>,
    data_dir: PathBuf,
) -> Result<(), String> {
    if cmd == "mcp-config" {
        let client = flag_val(args, "--client").unwrap_or_else(|| "generic".to_string());
        let cfg = build_mcp_client_config(data_dir_override.as_deref());
        match client.to_ascii_lowercase().as_str() {
            "codex" => {
                let command = cfg["command"].as_str().unwrap_or("marklens");
                let a = cfg["args"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(|s| format!("\"{s}\""))
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_else(|| "\"mcp\"".to_string());
                println!("[mcp_servers.marklens]\ncommand = \"{command}\"\nargs = [{a}]");
            }
            _ => {
                println!("{}", cfg["mcpJson"].as_str().unwrap_or("{}"));
            }
        }
        return Ok(());
    }

    if cmd == "prompt" {
        // The AI client may run in another folder, so print an absolute path.
        let path = positional(args).into_iter().next().map(|p| match std::fs::canonicalize(&p) {
            Ok(abs) => abs.to_string_lossy().to_string(),
            Err(_) => p,
        });
        let prompt_args = json!({
            "path": path,
            "mode": flag_val(args, "--mode"),
            "folders": flag_val(args, "--folders"),
        });
        println!("{}", prompts::render("organize_workspace", &prompt_args)?.1);
        return Ok(());
    }

    if cmd == "open" {
        let path = positional(args)
            .into_iter()
            .next()
            .ok_or_else(|| "Usage: marklens open <PATH>".to_string())?;
        let opened = open_in_desktop_app(&path)?;
        println!("Opened: {opened}");
        return Ok(());
    }

    let engine = VectorEngine::new(data_dir)?;
    let as_json = has_flag(args, "--json");

    match cmd {
        "mcp" => mcp::run_stdio_server(engine).await,
        "status" => {
            let st = engine.status()?;
            if as_json {
                print_json(&st)?;
            } else {
                println!("Database:   {}", st.stats.db_path);
                println!("Size:       {}", format_bytes(st.stats.db_size_bytes));
                println!(
                    "Documents:  {} ({} unique, {} chunks)",
                    st.stats.document_count, st.stats.unique_document_count, st.stats.chunk_count
                );
                if st.stats.stale_document_count > 0 {
                    println!(
                        "Stale docs: {} (run `marklens reindex` to upgrade embeddings)",
                        st.stats.stale_document_count
                    );
                }
                println!("Engine:     {:?} ({})", st.stats.config.provider, st.stats.active_model);
                if st.indexing {
                    if let Some(ref p) = st.indexing_progress {
                        println!(
                            "Indexing:   active ({}, {}/{} processed, {} updated)",
                            p.phase,
                            p.indexed + p.skipped,
                            p.total,
                            p.indexed
                        );
                    } else {
                        println!("Indexing:   active");
                    }
                }
                println!("Global ext: {}", st.stats.config.indexed_extensions.join(", "));
                if !st.stats.folder_rules.is_empty() {
                    println!("Folders:");
                    for r in &st.stats.folder_rules {
                        let col = if r.collection.is_empty() {
                            String::new()
                        } else {
                            format!(" [@{}]", r.collection)
                        };
                        let iso = if r.isolated { " [isolated]" } else { "" };
                        println!("  - {}{}{}", r.path, col, iso);
                    }
                }
                if !st.stats.standalone_files.is_empty() {
                    println!("Standalone files: {}", st.stats.standalone_files.len());
                }
            }
            Ok(())
        }
        "index" => {
            let target = positional(args)
                .into_iter()
                .next()
                .ok_or_else(|| "Usage: marklens index <PATH> [OPTIONS]".to_string())?;
            let p = Path::new(&target);
            let is_file = has_flag(args, "--file") || p.is_file();
            if is_file {
                let force = has_flag(args, "--force");
                let st = engine.index_single_file_ad_hoc(p, force).await?;
                if as_json {
                    print_json(&st)?;
                } else {
                    println!("Indexed file: {} (total docs: {})", target, st.stats.document_count);
                }
                return Ok(());
            }
            if !p.is_dir() {
                return Err(format!("Path does not exist: {target}"));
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
                .find(|r| r.path == canon || r.path == target);
            let mut rule = existing.unwrap_or_else(|| FolderRule::new(canon.clone()));
            rule.path = canon.clone();
            if let Some(col) = flag_val(args, "--collection") {
                rule.collection = col;
            }
            if let Some(v) = flag_csv(args, "--include-ext") {
                rule.include_extensions = v;
            }
            if let Some(v) = flag_csv(args, "--exclude-ext") {
                rule.exclude_extensions = v;
            }
            if let Some(v) = flag_csv(args, "--include-glob") {
                rule.include_patterns = v;
            }
            if let Some(v) = flag_csv(args, "--exclude-glob") {
                rule.exclude_patterns = v;
            }
            if has_flag(args, "--isolated") {
                rule.isolated = true;
            } else if has_flag(args, "--no-isolated") {
                rule.isolated = false;
            }
            let st = engine.update_folder_rule(rule)?;
            if has_flag(args, "--no-reindex") {
                if as_json {
                    print_json(&st)?;
                } else {
                    println!("Saved rule for: {canon}");
                }
            } else {
                let mut progress = ProgressPrinter::new();
                let summary = engine
                    .reindex_with_progress(Some(&canon), None, |ev| progress.show(&ev))
                    .await;
                progress.finish();
                let summary = summary?;
                if as_json {
                    print_json(&summary)?;
                } else {
                    println!(
                        "Indexed {} ({} updated, {} unchanged, {} pruned) — total docs: {}",
                        canon, summary.indexed, summary.skipped, summary.pruned, summary.stats.document_count
                    );
                }
            }
            Ok(())
        }
        "reindex" => {
            let folder = flag_val(args, "--folder");
            let collection = flag_val(args, "--collection");
            let mut progress = ProgressPrinter::new();
            let summary = engine
                .reindex_with_progress(folder.as_deref(), collection.as_deref(), |ev| progress.show(&ev))
                .await;
            progress.finish();
            let summary = summary?;
            if as_json {
                print_json(&summary)?;
            } else {
                println!(
                    "Reindexed: {} updated, {} unchanged, {} pruned — total docs: {} ({} chunks)",
                    summary.indexed,
                    summary.skipped,
                    summary.pruned,
                    summary.stats.document_count,
                    summary.stats.chunk_count
                );
            }
            Ok(())
        }
        "search" => {
            let query = positional(args).join(" ");
            if query.trim().is_empty() {
                return Err("Usage: marklens search <QUERY>".to_string());
            }
            let top_k = flag_val(args, "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            let mode = match flag_val(args, "--mode")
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
                folder: flag_val(args, "--folder"),
                collection: flag_val(args, "--collection"),
                tag: flag_val(args, "--tag"),
                extension: flag_val(args, "--ext"),
                include_content: has_flag(args, "--content"),
                include_isolated: has_flag(args, "--include-isolated"),
                mode,
            };
            let hits = engine.search_filtered(&query, top_k, filter).await?;
            if as_json {
                print_json(&json!({ "query": query, "count": hits.len(), "results": hits }))?;
            } else if hits.is_empty() {
                println!("No matches found.");
            } else {
                for (i, h) in hits.iter().enumerate() {
                    println!(
                        "{}. [{}] {} — {} (L{}-L{})\n   {}\n   {}",
                        i + 1,
                        if h.semantic_score > 0.0 {
                            format!("{:.0}%", h.semantic_score * 100.0)
                        } else {
                            format!("{:.3}", h.score)
                        },
                        h.title,
                        h.heading,
                        h.start_line,
                        h.end_line,
                        h.path,
                        h.snippet
                    );
                }
            }
            Ok(())
        }
        "related" => {
            let path = positional(args)
                .into_iter()
                .next()
                .ok_or_else(|| "Usage: marklens related <PATH>".to_string())?;
            let top_k = flag_val(args, "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let filter = SearchFilter {
                folder: flag_val(args, "--folder"),
                collection: flag_val(args, "--collection"),
                include_isolated: has_flag(args, "--include-isolated"),
                ..Default::default()
            };
            let docs = engine.related_filtered(&path, None, top_k, filter).await?;
            if as_json {
                print_json(&json!({ "count": docs.len(), "results": docs }))?;
            } else {
                for d in docs {
                    println!("- [{:.0}%] {} ({}) — {}", d.score * 100.0, d.title, d.heading, d.path);
                }
            }
            Ok(())
        }
        "read" => {
            let path = positional(args)
                .into_iter()
                .next()
                .ok_or_else(|| "Usage: marklens read <PATH>".to_string())?;
            let start_line = flag_val(args, "--start-line").and_then(|s| s.parse::<usize>().ok());
            let end_line = flag_val(args, "--end-line").and_then(|s| s.parse::<usize>().ok());
            let heading = flag_val(args, "--heading");
            let outline_only = has_flag(args, "--outline");
            let doc = engine.read_document_slice(
                &path,
                start_line,
                end_line,
                heading.as_deref(),
                outline_only,
            )?;
            if as_json {
                print_json(&doc)?;
            } else if outline_only {
                println!("{} ({} lines)", doc.title, doc.total_lines);
                for h in doc.outline {
                    println!("  {} {} (L{}-L{})", "#".repeat(h.level), h.heading, h.start_line, h.end_line);
                }
            } else if let Some(c) = doc.content {
                println!("{c}");
            }
            Ok(())
        }
        "list" => {
            let filter = SearchFilter {
                folder: flag_val(args, "--folder"),
                collection: flag_val(args, "--collection"),
                tag: flag_val(args, "--tag"),
                extension: flag_val(args, "--ext"),
                include_content: false,
                include_isolated: has_flag(args, "--include-isolated"),
                mode: SearchMode::Hybrid,
            };
            let query = flag_val(args, "--query");
            let limit = flag_val(args, "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let docs = engine.list_documents(filter, query.as_deref(), limit, 0)?;
            if as_json {
                print_json(&json!({ "count": docs.len(), "documents": docs }))?;
            } else {
                for d in docs {
                    println!("- {} ({} chunks) — {}", d.title, d.chunk_count, d.path);
                }
            }
            Ok(())
        }
        "tags" => {
            let filter = SearchFilter {
                folder: flag_val(args, "--folder"),
                collection: flag_val(args, "--collection"),
                include_isolated: has_flag(args, "--include-isolated"),
                ..Default::default()
            };
            let tags = engine.list_tags(filter)?;
            if as_json {
                print_json(&json!({ "count": tags.len(), "tags": tags }))?;
            } else {
                for t in tags {
                    println!("#{:<24} {}", t.tag, t.count);
                }
            }
            Ok(())
        }
        "remove" => {
            let folder = positional(args)
                .into_iter()
                .next()
                .ok_or_else(|| "Usage: marklens remove <FOLDER>".to_string())?;
            let prune = !has_flag(args, "--no-prune");
            let (st, pruned) = engine.remove_folder_with_prune(folder, prune)?;
            if as_json {
                print_json(&json!({ "pruned": pruned, "status": st }))?;
            } else {
                println!("Removed folder (pruned {} docs). Remaining: {}", pruned, st.stats.document_count);
            }
            Ok(())
        }
        "compact" => {
            let st = engine.compact().await?;
            if as_json {
                print_json(&st)?;
            } else {
                println!(
                    "Compacted database: {} ({} docs, {} chunks)",
                    format_bytes(st.stats.db_size_bytes),
                    st.stats.document_count,
                    st.stats.chunk_count
                );
            }
            Ok(())
        }
        "config" => {
            let mut cfg = engine.status()?.stats.config;
            if let Some(p) = flag_val(args, "--provider") {
                cfg.provider = match p.trim().to_ascii_lowercase().as_str() {
                    "onnx_multilingual" | "onnx" => EmbedderProvider::OnnxMultilingual,
                    "local_http" | "http" => EmbedderProvider::LocalHttp,
                    "fast_local_hash" | "local" | "hash" => {
                        return Err("fast_local_hash has been removed. Use 'onnx_multilingual' (default) or 'local_http'.".to_string())
                    }
                    other => return Err(format!("Unknown provider: {other}")),
                };
            }
            if let Some(v) = flag_csv(args, "--include-ext") {
                cfg.indexed_extensions = v;
            }
            if let Some(v) = flag_csv(args, "--exclude-ext") {
                cfg.exclude_extensions = v;
            }
            if let Some(v) = flag_csv(args, "--exclude-glob") {
                cfg.exclude_patterns = v;
            }
            if let Some(v) = flag_val(args, "--endpoint") {
                cfg.endpoint_url = v;
            }
            if let Some(v) = flag_val(args, "--model") {
                cfg.model_name = v;
            }
            let st = engine.update_config(cfg)?;
            if as_json {
                print_json(&st)?;
            } else {
                println!("Updated config. Provider: {:?}, Extensions: {}", st.stats.config.provider, st.stats.config.indexed_extensions.join(", "));
            }
            Ok(())
        }
        _ => Err(format!("Unknown command: {cmd}")),
    }
}

fn print_json<T: serde::Serialize>(val: &T) -> Result<(), String> {
    let s = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    println!("{s}");
    Ok(())
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let kb = bytes as f64 / 1024.0;
    if kb < 1024.0 {
        return format!("{kb:.1} KB");
    }
    let mb = kb / 1024.0;
    if mb < 1024.0 {
        return format!("{mb:.1} MB");
    }
    format!("{:.2} GB", mb / 1024.0)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn flag_val(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        if let Some(v) = args[i].strip_prefix(&prefix) {
            return Some(v.to_string());
        }
    }
    None
}

fn flag_csv(args: &[String], flag: &str) -> Option<Vec<String>> {
    flag_val(args, flag).map(|raw| {
        raw.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn positional(args: &[String]) -> Vec<String> {
    let value_flags = [
        "--data-dir",
        "--collection",
        "--include-ext",
        "--exclude-ext",
        "--include-glob",
        "--exclude-glob",
        "--folder",
        "--folders",
        "--tag",
        "--ext",
        "--mode",
        "--query",
        "--top-k",
        "--start-line",
        "--end-line",
        "--heading",
        "--limit",
        "--provider",
        "--endpoint",
        "--model",
        "--client",
    ];
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            for rest in &args[(i + 1)..] {
                out.push(rest.clone());
            }
            break;
        }
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if a.starts_with("--") && a.as_bytes().get(2).is_some_and(|b| b.is_ascii_alphabetic()) {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines_show_counts_and_chunk_position() {
        let mut ev = VectorProgressEvent {
            phase: "indexing".into(),
            indexed: 500,
            skipped: 56,
            total: 10573,
            current_file: "big.md".into(),
            part_done: 64,
            part_total: 2729,
            ..Default::default()
        };
        assert_eq!(
            progress_line(&ev),
            "  5.3%  556/10573  500 updated, 56 unchanged  big.md (chunk 64/2729)"
        );
        ev.phase = "cleaning".into();
        assert_eq!(progress_line(&ev), "Removing old entries (64/2729)");
        assert!(progress_line(&VectorProgressEvent { phase: "indexing".into(), ..Default::default() })
            .contains("0/0"));
    }

    #[test]
    fn positional_preserves_dashes_and_double_dash_terminator() {
        let args: Vec<String> = ["---", "--mode", "exact", "--data-dir", "/tmp/db"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(positional(&args), vec!["---"]);

        let args2: Vec<String> = ["--mode", "exact", "--", "--literal-query"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(positional(&args2), vec!["--literal-query"]);
    }
}
