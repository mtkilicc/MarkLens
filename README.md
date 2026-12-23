# MarkLens

Lightweight, cross-platform (**macOS, Windows, Linux**) Markdown **Edit + View** desktop application built with **Tauri v2 (Rust) + CodeMirror 6 + `markdown-it` + offline Mermaid/KaTeX + local SQLite hybrid Vector DB**.

> **Status:** `v0.2.0` pre-release — **macOS (Apple Silicon / arm64)** is built, signed (ad-hoc), and verified. **Windows, Linux, live ONNX model download, and local HTTP embedding endpoints** are implemented and ready to build/test, but have **not yet been verified on real target environments** (see the [Test & Verification Matrix](#test--verification-matrix) below).

## Key Features
- **Single-screen Split Edit + View:** `Cmd/Ctrl+1` Edit · `Cmd/Ctrl+2` Split · `Cmd/Ctrl+3` View.
- **Real Multi-Page A4 Markdown → PDF:**
  - Click **PDF** (`Cmd/Ctrl+Alt+E`) to export `<same-folder>/<filename>.pdf` directly (with an **Open PDF** toast), or `Cmd/Ctrl+Shift+E` (**Export PDF As…**).
  - Toggle **A4** (`Cmd/Ctrl+Shift+P`) for a crisp white A4 paper preview even when editing in Dark Mode.
  - Uses headless Chrome / Edge / Chromium / Brave across macOS, Windows, and Linux; includes a bundled macOS `marklens-pdf` (`WKWebView` + `NSPrintOperation`) fallback and OS Print dialog fallback.
- **Local SQLite Hybrid Vector DB (`vectors.db` in app data — zero files added to your notes folder):**
  - Combines **SQLite FTS5 BM25** + **exact float32 cosine similarity** fused via **Reciprocal Rank Fusion (RRF)** for bilingual Turkish/English search and **Related Notes**.
  - 3 selectable embedding modes:
    1. **Fast Local (Default):** Zero-download 384-dim feature-hash vectors (words + character trigrams), works instantly offline.
    2. **Offline Multilingual ONNX (`fastembed` v8.1):** `MultilingualE5Small` cached locally in app data (~118 MB first download; offline afterwards).
    3. **Local Endpoint:** OpenAI-compatible `/v1/embeddings` (e.g. oMLX `http://127.0.0.1:8000/v1/embeddings` or Ollama `http://127.0.0.1:11434/v1/embeddings`).
  - **Live DB Size & `Compact` (`VACUUM`):** View exact `vectors.db` disk usage (including `-wal`/`-shm`) right inside the **Vector DB** badge, status bar, Storage row, CLI (`marklens status`, `marklens compact`), and MCP (`marklens_status`), with automatic compaction after large prunes.
  - **Subfolder Search Scoping:** Narrow any search to a specific collection, indexed root, current file's folder, **any arbitrary subfolder** (`📁` picker), or jump straight from a folder's hover `⌕` button in the **Files** sidebar.
  - **Search Modes (`Hybrid` | `Exact` | `Semantic`):** Toggle right beneath the search bar (or pass `mode` in MCP / `--mode` in CLI) between **Hybrid** (vector + FTS5 BM25 RRF fusion), **Exact** (instant FTS5 `AND` & `"quoted phrase"` match, skips vector scan), and **Semantic** (pure cosine vector similarity).
  - **Fast Parallel Scanner & Live Cancel:** Pre-compiled extension-first matcher, zero-`stat()` `d_type` traversal (skips symlink cycles and heavy build/bundle dirs like `node_modules`, `site-packages`, `Pods`, `DerivedData`, `.app`/`.framework`), `mtime` skip pre-check (0 disk reads for unchanged files), live scanning progress, and a **Stop** button to cancel cleanly without losing indexed data.
  - **Flexible global + per-folder indexing rules (`.md`-only by default) & Collections:** Configure `Include Extensions`, `Exclude Extensions`, and `Exclude Globs` (e.g. `draft*, Archive/**`) globally with quick chips (`md`, `txt`, `markdown`, `mdx`, `*`), or override per folder via the inline rule editor (`⚙`). Group folders under named **Collections** (e.g. `docs`, `notes`) and filter search from the dropdown or MCP/CLI. The `*` wildcard indexes text files while skipping known binaries, NUL-byte files, and files over 2 MB.
  - **Native MCP Server (stdio JSON-RPC 2.0) & Client CLI:** Give any AI client (Claude Desktop, Cursor, Claude Code, Codex, Antigravity) direct access to index folders/files, search by collection/tag/extension, read heading outlines/sections, list tags, and open docs in the GUI — sharing the exact same SQLite **WAL** `vectors.db` with **live GUI sync** (`notify` watcher). Click **Copy MCP Config** inside **Vector DB → MCP & CLI**.
  - Auto-reindexes saved files belonging to indexed folders according to the most-specific matching folder rule.
- **Pinned Lazy Files Explorer:** Browse deeply nested folders without losing your root when opening a nested `README.md` — double-click a folder (or hover `→`) to drill in with clickable breadcrumbs, bounded **Expand All** (`Cmd/Ctrl+Alt+]`) / **Collapse All** (`Cmd/Ctrl+Alt+[`), instant in-memory filename filter, **Locate active file** (`◎`), hover `⌕` search-in-folder, `↑` parent (`Backspace`), folder picker (`📁`), refresh (`↻`), and `d_type` symlink/bundle-safe listing capped at 500 entries per folder.
- **Direct Keyboard Shortcuts & 1-Click Dark Mode:** Capture-phase `Cmd/Ctrl` shortcuts work directly from the keyboard (with menu-accelerator dedup), and the theme button toggles Dark ↔ Light in one click (`Alt/Option+Click` restores System theme).
- **Clean Search & Find UI:** Debounced live search with `<mark>` snippet highlights, collapsible Vector DB footer bar, rule summary pills, and theme-matched CodeMirror Find/Replace bar.
- **Full Offline Markdown Support:** CommonMark + GFM, YAML frontmatter cards (`YYYY-MM-DD` date formatting), GitHub Alerts, interactive task lists, footnotes, definition lists, `==mark==`, `~sub~`, `^sup^`, syntax-highlighted code blocks (with Copy), cached **Mermaid v11** diagrams (with `<foreignObject>` + `<style>` preserved & click-to-zoom lightbox), **KaTeX** math, relative `.md` links, `[[Wikilinks]]`, safe local images (`mdlocal://`), and **DOMPurify** XSS sanitization + strict CSP.

## MCP Server & CLI

MarkLens ships a native zero-dependency **stdio JSON-RPC 2.0 MCP server** and **CLI** inside the desktop binary on macOS/Linux (`marklens mcp`) and as a dedicated console binary on Windows (`marklens-cli.exe mcp`).

### Quick Setup (Claude Desktop, Cursor, Claude Code, Antigravity, Codex)
Run `marklens mcp-config` (or click **Copy MCP Config** in the app's **Vector DB → MCP & CLI** panel):

```json
{
  "mcpServers": {
    "marklens": {
      "command": "/Applications/MarkLens.app/Contents/MacOS/marklens",
      "args": ["mcp"]
    }
  }
}
```

For Codex (`~/.codex/config.toml`), run `marklens mcp-config --client codex`. Pass `--data-dir <DIR>` (or `MARKLENS_DATA_DIR`) to isolate a separate Vector DB.

### MCP Tools (12)
| Tool | Purpose |
| --- | --- |
| `marklens_status` | DB stats, embedder config, folder rules, collections & standalone files |
| `marklens_index_folder` | Register/update folder rule (`collection`, extensions, globs) & incrementally index |
| `marklens_index_file` | Index a single UTF-8 file ad-hoc (tracked across future reindexes) |
| `marklens_remove_folder` | Unregister a folder and optionally prune its indexed chunks |
| `marklens_reindex` | Incremental reindex for all or scoped `folder` / `collection` |
| `marklens_search` | Search in `hybrid`, `exact` (`AND`/quoted phrases), or `semantic` mode filtered by `folder`, `collection`, `tag`, `extension` |
| `marklens_related` | Find semantically similar notes by file path or raw text |
| `marklens_list_documents` | Browse indexed docs with filters and substring query |
| `marklens_read_document` | Read `outlineOnly`, a specific `heading` section, or `startLine..endLine` slice |
| `marklens_list_tags` | List YAML frontmatter and inline `#tags` with counts |
| `marklens_configure` | Update global rules or embedding engine (partial updates) |
| `marklens_open_in_app` | Open a local file directly in the MarkLens desktop GUI |

Also exposes MCP **Resources** (`marklens://status`, `marklens://tags`, `marklens://documents`, `marklens://doc/{path}`) and **Prompts** (`search_and_synthesize`, `index_workspace`). Any writes made via MCP or CLI update the open MarkLens GUI automatically via SQLite WAL + filesystem watching.

### CLI Examples
```zsh
marklens status
marklens compact
marklens index ~/Notes --collection docs --include-ext md,txt --exclude-glob "draft*"
marklens search "hybrid search" --mode hybrid --collection docs --json
marklens search '"quoted phrase"' --mode exact --json
marklens read ~/Notes/guide.md --outline
marklens list --tag architecture
marklens tags --collection docs
marklens open ~/Notes/guide.md
marklens mcp
```

## Keyboard Shortcuts (`Cmd` on macOS / `Ctrl` on Windows & Linux)
| Shortcut | Action |
| --- | --- |
| `Cmd/Ctrl+1 / 2 / 3` | Edit Only / Split / View Only |
| `Cmd/Ctrl+Shift+P` | Toggle A4 Page Preview |
| `Cmd/Ctrl+Alt+E` | Quick Export PDF Next to `.md` |
| `Cmd/Ctrl+Shift+E` | Export PDF As… |
| `Cmd/Ctrl+Shift+K` | Vector Search Sidebar |
| `Cmd/Ctrl+B` | Toggle Sidebar (`TOC` · `Files` · `Search` · `Related`) |
| `Cmd/Ctrl+Shift+L` | Toggle Scroll Sync |
| `Cmd/Ctrl+Shift+T` | Toggle Dark / Light Mode (`⌥Click` toolbar icon for System) |
| `Cmd/Ctrl+F` | Find in Document |
| `Cmd/Ctrl+S / Shift+S` | Save / Save As… |
| `Cmd/Ctrl+O / N` | Open / New Document |
| `Cmd/Ctrl+= / - / 0` | Zoom In / Out / Reset |
| `Cmd/Ctrl+[` / `]` | Back / Forward |
| `Cmd/Ctrl+Alt+]` / `[` | Expand All / Collapse All Folders (Files Explorer, bounded) |

## Test & Verification Matrix (`v0.2.0`)

### Tested & Verified
- **JavaScript Renderer & Security (`node --test tests/renderer.test.mjs`):** 14/14 passed — YAML frontmatter & `YYYY-MM-DD` dates, GFM tables/strikethrough/mark/sub/sup/footnotes/deflist, interactive task lists, GitHub Alerts, KaTeX vs currency safety, Mermaid encoding + `sanitizeMermaidSvg` (`<foreignObject>` & `<style>` preserved, `<script>`/`onerror` stripped), code highlighting, wikilinks, `mdlocal://` rewrite, DOMPurify XSS neutralization, and `buildStandalonePdfHtml`.
- **Rust Backend (`cargo test`):** 13/13 passed — Markdown-aware chunker, **`.md`-only default + flexible global/per-folder Vector DB rules** (`txt`, `draft*`, `Archive/**`, include/exclude globs, `*` text wildcard excluding binaries/NUL-byte blobs), legacy `Vec<String>` → `Vec<FolderRule>` migration, **collections, inline `#tags`, ad-hoc files, heading outline/section slices**, **symlink-cycle safety, fast `mtime` skip, cancellation**, **`Exact` / `Semantic` / `Hybrid` search modes**, **subfolder prefix isolation & `VACUUM` compact**, **in-memory MCP JSON-RPC 2.0 protocol end-to-end test**, SQLite FTS5 + cosine hybrid search & related notes, bilingual Turkish/English knowledge-base smoke test, link/wikilink resolver, and real multi-page A4 Turkish PDF generation via Chrome headless (with bundled KaTeX fonts).
- **Real Compiled Binary MCP & CLI E2E (stdio JSON-RPC 2.0):** 7/7 passed against `MarkLens.app/Contents/MacOS/marklens` with an isolated temp `--data-dir` — `initialize`, `tools/list` (12 tools), `marklens_index_folder` (`collection` + `includeExtensions` + `excludePatterns`), `marklens_search` (`collection` + `includeContent`), `marklens_read_document` (`outlineOnly` + `heading`), `marklens_index_file` (ad-hoc) + `marklens_list_tags` (YAML + `#inline`), `resources/read`, and CLI (`status`, `search`, `list`, `tags`, `mcp-config`) sharing the same SQLite WAL DB with zero unexpected stderr.
- **Interactive Click & Keyboard E2E (Headless Chrome DevTools Protocol):** Passed with **0 console errors / 0 exceptions** — 1-click Dark/Light theme toggle (`Alt+Click` System), direct `Cmd/Ctrl` keyboard shortcuts (`1/2/3`, `Shift+P`, `Shift+L`, `Shift+T`, `B`, `Shift+K`, `F`), pinned lazy Files explorer (deep `projects/alpha/README.md` + `↑` parent), redesigned Search sidebar with **`Hybrid` / `Exact` / `Semantic` mode bar + semantic tip**, **scope dropdown (`Collection:` / `Folder:`)**, debounced live `<mark>` highlights, auto-collapsing Vector DB bar, **live scanning progress + `Stop` cancellation**, quick extension chips, per-folder rule + collection editor (`@collection` pill), **Copy MCP Config** button, **live `vector-db-updated` sync**, theme-styled Dark CodeMirror Find bar, interactive checkboxes, Copy button, Mermaid lightbox, A4 white-paper preview, and Dark UI → Light A4 PDF export.
- **Visual PDF & Mermaid Verification:** Inspected rendered PNG screenshots of real Dark/Light Mermaid flowcharts, A4 Preview Mode, Page 1 of the exported 2-page A4 PDF (verified KaTeX integral formula, Mermaid vector diagram, metadata card, checklist, zero toolbar/editor bleed), and updated Search/Collection/MCP UI.
- **macOS arm64 Bundle:** Built release `MarkLens.app` (`38M`, `com.marklens.desktop`, stripped symbols + remapped build paths, duplicate `marklens-cli` removed on macOS), ad-hoc signed (`codesign --verify --deep --strict: OK`), `plutil -lint: OK`, `strings` audit clean of personal/client paths, live launch smoke test passed with 0 crash reports.

### Not Yet Tested / Experimental
- **Windows (`.msi` / NSIS `.exe` + `marklens-cli.exe`):** Build script ([`scripts/build-windows.ps1`](scripts/build-windows.ps1)), console CLI/MCP helper, and `http://mdlocal.localhost` image path handling are implemented, but have **not** been compiled or runtime-tested on Windows / WebView2 yet.
- **Linux (`.deb` / `.AppImage`):** Dockerfile ([`docker/Dockerfile.linux`](docker/Dockerfile.linux)) and helper script ([`scripts/build-linux-docker.sh`](scripts/build-linux-docker.sh)) are provided, but have **not** been built or runtime-tested on Linux / WebKitGTK yet.
- **Offline Multilingual ONNX (`MultilingualE5Small`):** `fastembed` v8.1 compiles into the binary, but the first-time ~118 MB model download and live ONNX inference pass have **not** been tested end-to-end yet.
- **Local HTTP Embedding Endpoint (oMLX / Ollama):** `/v1/embeddings` client is implemented, but has **not** been tested against a live local inference server yet.
- **macOS Tier-2 `marklens-pdf` Helper:** Compiled and embedded into `MarkLens.app`, but **not** tested on a Mac without Chrome/Edge/Chromium installed.
- **Apple Developer Notarization & Clean-System Default Association:** macOS builds are **ad-hoc signed** (not notarized); Finder/`duti` default `.md` registration has **not** been tested on a fresh machine.
- **GitHub Actions Release Workflow:** [`.github/workflows/release.yml`](.github/workflows/release.yml) has **not** yet executed a full 3-OS release run.

## Build from Source

```bash
git clone https://github.com/mtkilicc/MarkLens.git
cd MarkLens
npm --prefix web ci
```

### macOS
```zsh
./scripts/build.sh
./scripts/install.sh
```

### Linux (`.deb` + `.AppImage` via Docker)
```bash
./scripts/build-linux-docker.sh   # outputs to dist-linux/
```

### Windows (`.msi` + NSIS `.exe`)
```powershell
.\scripts\build-windows.ps1       # outputs to dist-windows\
```

### Set as Default `.md` App (macOS)
Right-click any `.md` file → **Get Info** → **Open with: MarkLens** → **Change All…**, or:
```zsh
brew install duti
duti -s com.marklens.desktop .md all
duti -s com.marklens.desktop .markdown all
```

## License
[MIT](LICENSE)
