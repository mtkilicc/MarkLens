# MarkLens

Lightweight, cross-platform (**macOS, Windows, Linux**) Markdown **Edit + View** desktop application built with **Tauri v2 (Rust) + CodeMirror 6 + `markdown-it` + offline Mermaid/KaTeX + local SQLite hybrid Vector DB**.

> **Status:** `v0.6.0` pre-release — **macOS (Apple Silicon / arm64)** is built, signed (ad-hoc), and verified, including **live offline Multilingual E5 ONNX** (`intfloat/multilingual-e5-small`). **Linux** packages (`.deb` / `.AppImage`, Ubuntu 24.04 or newer) pass install, CLI, MCP, search, and window start checks in containers, but have **not been used on a real desktop yet**. **Windows and local HTTP embedding endpoints** are implemented, but have **not yet been verified on real target environments** (see the [Test & Verification Matrix](#test--verification-matrix) below).

## Key Features
- **Single-screen Split Edit + View:** `Cmd/Ctrl+1` Edit · `Cmd/Ctrl+2` Split · `Cmd/Ctrl+3` View.
- **Real Multi-Page A4 Markdown → PDF:**
  - Click **PDF** (`Cmd/Ctrl+Alt+E`) to export `<same-folder>/<filename>.pdf` directly (a message names the folder and offers **Open PDF** and **Reveal in Finder**), or `Cmd/Ctrl+Shift+E` (**Export PDF As…**).
  - Toggle **A4** (`Cmd/Ctrl+Shift+P`) for a crisp white A4 paper preview even when editing in Dark Mode.
  - Uses headless Chrome / Edge / Chromium / Brave across macOS, Windows, and Linux; includes a bundled macOS `marklens-pdf` (`WKWebView` + `NSPrintOperation`) fallback and OS Print dialog fallback.
- **Local SQLite Hybrid Vector DB (`vectors.db` in app data — zero files added to your notes folder):**
  - Combines **SQLite FTS5 BM25** (TR/EN stopword-filtered) + **exact float32 cosine similarity** fused via **Reciprocal Rank Fusion (RRF)** for bilingual Turkish/English search and **Related Notes**.
  - 2 selectable embedding modes (hash embedder removed completely):
    1. **Offline Multilingual ONNX (Default):** `intfloat/multilingual-e5-small` (384-dim, 100+ languages incl. Turkish & English) downloaded once via unauthenticated HTTPS and cached locally in app data (~480 MB; fully offline afterwards), with `content_hash` vector reuse across identical copies.
    2. **Local Endpoint:** OpenAI-compatible `/v1/embeddings` (e.g. oMLX `http://127.0.0.1:8000/v1/embeddings` or Ollama `http://127.0.0.1:11434/v1/embeddings`).
  - **Duplicate Collapse & Active-over-Archive Ranking:** Identical content (`content_hash` and normalized chunk fingerprint) collapses into a single search result with a duplicate count badge, preferring active/non-archive and newer copies over archived ones unless explicitly scoped into an archive folder.
  - **Isolated Folders:** Mark sensitive folders as **isolated** (`--isolated` in CLI, `isolated: true` in MCP, or the checkbox in the folder rule editor) so they never leak into unfiltered searches — query them explicitly by folder/collection scope or `--include-isolated` / `includeIsolated`.
  - **Live DB Size, Cross-Process Status & `Compact` (`VACUUM`):** View exact `vectors.db` disk usage (including `-wal`/`-shm`), active model, unique vs total doc counts, stale-model re-index banner, and live SQLite heartbeat `indexing` progress across GUI/CLI/MCP.
  - **Subfolder Search Scoping:** Narrow any search to a specific collection, indexed root, current file's folder, **any arbitrary subfolder** (`📁` picker), or jump straight from a folder's hover `⌕` button in the **Files** sidebar.
  - **Search Modes (`Hybrid` | `Exact` | `Semantic`):** Toggle right beneath the search bar (or pass `mode` in MCP / `--mode` in CLI) between **Hybrid** (vector + FTS5 BM25 RRF fusion), **Exact** (instant FTS5 `AND` & `"quoted phrase"` match, skips vector scan), and **Semantic** (pure cosine vector similarity, no archive or recency adjustment). Turkish `I/ı/İ/i` match in every case.
  - **Show More:** Results open 15 at a time; **Show more** continues to the last match. Use `--top-k` in the CLI and `topK` (up to 50) in MCP.
  - **Fast Parallel Scanner & Live Cancel:** Pre-compiled extension-first matcher, zero-`stat()` `d_type` traversal (skips symlink cycles and universal dev/build/bundle caches like `node_modules`, `go-modcache`, `pkg/mod`, `vendor`, `bower_components`, `.terraform`, `.direnv`, `.pnpm-store`, `.yarn`, `.npm`, `site-packages`, `Pods`, `DerivedData`, `.app`/`.framework`), `mtime` skip pre-check (0 disk reads for unchanged files), live progress down to the part of a long file (also in the CLI, on stderr), and a **Stop** button to cancel cleanly without losing indexed data.
  - **Flexible global + per-folder indexing rules (`.md`-only by default) & Collections:** Configure `Include Extensions`, `Exclude Extensions`, and `Exclude Globs` (e.g. `draft*, Archive/**`) globally with quick chips (`md`, `txt`, `markdown`, `mdx`, `*`), or override per folder via the inline rule editor (`⚙`). Group folders under named **Collections** (e.g. `docs`, `notes`) and filter search from the dropdown or MCP/CLI. The `*` wildcard indexes text files while skipping known binaries, NUL-byte files, and files over 2 MB.
  - **Native MCP Server (stdio JSON-RPC 2.0) & Client CLI:** Give any AI client (Claude Desktop, Cursor, Claude Code, Codex, Antigravity) direct access to index folders/files, search by collection/tag/extension, read heading outlines/sections, list tags, and open docs in the GUI — sharing the exact same SQLite **WAL** `vectors.db` with **live GUI sync** (`notify` watcher). Click **Copy MCP Config** inside **Vector DB → MCP & CLI**.
  - Auto-reindexes saved files belonging to indexed folders according to the most-specific matching folder rule.
- **Pinned Lazy Files Explorer:** Browse deeply nested folders without losing your root when opening a nested `README.md` — double-click a folder (or hover `→`) to drill in with clickable breadcrumbs, bounded **Expand All** (`Cmd/Ctrl+Alt+]`) / **Collapse All** (`Cmd/Ctrl+Alt+[`), instant in-memory filename filter, **Locate active file** (`◎`), hover `⌕` search-in-folder, `↑` parent (`Backspace`), folder picker (`📁`), refresh (`↻`), and `d_type` symlink/bundle-safe listing capped at 500 entries per folder.
- **File Operations in Files:** Create notes and folders, rename in place, duplicate, move (drag onto a folder or **Move to…**), and move to the Trash from the right-click menu, the toolbar, or the keyboard. An existing file is never overwritten, moving to the Trash asks first, and a message offers **Undo** (after moving to the Trash: on macOS only; elsewhere restore it from the system's trash). The open document, its unsaved text, and the search index follow a renamed or moved path. Links in other notes are not rewritten.
- **Direct Keyboard Shortcuts & 1-Click Dark Mode:** Capture-phase `Cmd/Ctrl` shortcuts work directly from the keyboard (with menu-accelerator dedup), and the theme button toggles Dark ↔ Light in one click (`Alt/Option+Click` restores System theme).
- **Clean Search & Find UI:** Debounced live search with `<mark>` snippet highlights, collapsible Vector DB footer bar, rule summary pills, and theme-matched CodeMirror Find/Replace bar.
- **Full Offline Markdown Support:** CommonMark + GFM, YAML frontmatter cards (`YYYY-MM-DD` date formatting), GitHub Alerts, interactive task lists, footnotes, definition lists, `==mark==`, `~sub~`, `^sup^`, syntax-highlighted code blocks (with Copy), cached **Mermaid v11** diagrams (with `<foreignObject>` + `<style>` preserved & click-to-zoom lightbox), **KaTeX** math, relative `.md` links, `[[Wikilinks]]`, safe local images (`mdlocal://`), and **DOMPurify** XSS sanitization + strict CSP.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
  <img src="docs/assets/benchmark-light.svg" alt="v0.3.0 and v0.4.0 compared: re-embedding 11 and 61 chunks per second, peak memory 24.5 and 1.4 GB, hybrid search in a subfolder 944 and 258 ms, right note ranked first by Semantic search for Turkish headings 47% and 70%" width="800">
</picture>

Measured on a real library: **10,581 files scanned, 139,795 chunks**. A full re-index embedded 10,010 files in **28 min 53 s** (Apple M4 Max, on the CPU), and `marklens status` answers in 0.03 s. Method, all numbers and limits: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Download (macOS arm64) | Size |
| --- | ---: |
| `MarkLens-0.6.0-macos-arm64.zip` | 17.3 MB |
| `MarkLens.app` installed | 38 MB |
| Embedding model, downloaded once on first use | ~480 MB |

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
| `marklens_index_folder` | Register/update folder rule (`collection`, `isolated`, extensions, globs) & incrementally index |
| `marklens_index_file` | Index a single UTF-8 file ad-hoc (tracked across future reindexes) |
| `marklens_remove_folder` | Unregister a folder and optionally prune its indexed chunks |
| `marklens_reindex` | Incremental reindex for all or scoped `folder` / `collection` |
| `marklens_search` | Search in `hybrid`, `exact` (`AND`/quoted phrases), or `semantic` mode filtered by `folder`, `collection`, `tag`, `extension`, `includeIsolated` |
| `marklens_related` | Find semantically similar notes by file path or raw text |
| `marklens_list_documents` | Browse indexed docs with filters and substring query |
| `marklens_read_document` | Read `outlineOnly`, a specific `heading` section, or `startLine..endLine` slice |
| `marklens_list_tags` | List YAML frontmatter and inline `#tags` with counts |
| `marklens_configure` | Update global rules or embedding engine (partial updates) |
| `marklens_open_in_app` | Open a local file directly in the MarkLens desktop GUI |

Also exposes MCP **Resources** (`marklens://status`, `marklens://tags`, `marklens://documents`, `marklens://doc/{path}`, `marklens://prompts/organize_workspace`) and **Prompts** (`organize_workspace`, `search_and_synthesize`, `index_workspace`). Any writes made via MCP or CLI update the open MarkLens GUI automatically via SQLite WAL + filesystem watching.

### Let AI Organize a Folder
The `organize_workspace` prompt turns a messy folder into one that you and your AI client can search. The AI looks at file and folder names first, then at existing Markdown notes, and reads more only when the purpose is still unclear. It then groups projects and files, writes a short `INDEX.md` and missing `README.md` files, and indexes the folder in MarkLens.

| Argument | Values |
| --- | --- |
| `path` | The folder to organize |
| `mode` | `ask` (default): asks when something is unclear and shows the plan before it changes anything<br>`auto`: decides and does everything<br>`plan`: only shows the plan |
| `folders` | Empty: the AI chooses the top folders<br>`Projects,Ideas,Archive`: your own folders<br>`keep`: moves nothing, only writes notes |

- **Claude Code:** `/mcp__marklens__organize_workspace ~/Work ask Projects,Ideas,Archive`
- **Any other client:** paste the output of `marklens prompt ~/Work --mode ask --folders Projects,Ideas,Archive`

The prompt tells the AI to delete and overwrite nothing, to move code projects only as a whole, to stay away from credentials, and to log every move in `moves-YYYY-MM-DD.tsv` so that you can undo it. An AI carries out these rules, so try `plan` or `ask` first and keep a backup of important folders.

**Fewer tokens in every session:** the MCP server also tells clients to search MarkLens before they list folders or open files, to ask for snippets instead of full text, and to read only the section they need. In three test searches on a real library, 8 results with snippets were about 5–6 KB, while the files behind them were 100–940 KB.

### CLI Examples
```zsh
marklens status
marklens compact
marklens index ~/Notes --collection docs --include-ext md,txt --exclude-glob "draft*"
marklens index ~/Private --collection private --isolated
marklens search "hybrid search" --mode hybrid --collection docs --json
marklens search "policy" --include-isolated --json
marklens search '"quoted phrase"' --mode exact --json
marklens search "release checklist" --top-k 50
marklens reindex
marklens read ~/Notes/guide.md --outline
marklens list --tag architecture
marklens tags --collection docs
marklens open ~/Notes/guide.md
marklens prompt ~/Work --mode plan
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
| `↑` `↓` / `←` `→` / `Enter` | In Files: move / close and open a folder / open |
| `F2` | In Files: rename |
| `Cmd+Backspace` or `Delete` | In Files: move to the Trash |

## Test & Verification Matrix (`v0.6.0`)

### Tested & Verified
- **JavaScript Renderer & Security (`node --test tests/renderer.test.mjs`):** 16/16 passed — YAML frontmatter & `YYYY-MM-DD` dates, GFM tables/strikethrough/mark/sub/sup/footnotes/deflist, interactive task lists, GitHub Alerts, KaTeX vs currency safety, Mermaid encoding + `sanitizeMermaidSvg` (`<foreignObject>` & `<style>` preserved, `<script>`/`onerror` stripped), code highlighting, wikilinks, `mdlocal://` rewrite, DOMPurify XSS neutralization, and `buildStandalonePdfHtml`.
- **Result Paging (`node --test tests/search-pages.test.mjs`):** 3/3 passed — page limits, results that change rank between pages, and copies of the same text.
- **File Names and Paths (`node --test tests/file-tree.test.mjs`):** 3/3 passed — paths that follow a renamed or moved folder, the part of a name that renaming selects, and the folder name shown after an export.
- **Rust Backend (`cargo test`):** 55/55 passed — Markdown-aware chunker, `.md`-only default + flexible global/per-folder Vector DB rules (`txt`, `draft*`, `Archive/**`, include/exclude globs, `*` text wildcard excluding binaries/NUL-byte blobs), legacy `Vec<String>` → `Vec<FolderRule>` migration, **legacy `fast_local_hash` → `onnx_multilingual` migration & stale doc counter**, **canonical duplicate collapse & Active-over-Archive ranking**, **isolated folder exclusion & opt-in**, **cross-process SQLite `indexing` heartbeat & `go-modcache` skip**, collections, inline `#tags`, ad-hoc files, heading outline/section slices, symlink-cycle safety, fast `mtime` skip, cancellation, `Exact` / `Semantic` / `Hybrid` search modes, **Exact matches in small folders, similarity-only Semantic order, Turkish `I/ı` matching and snippets, one-time database upgrades, query plans of the hot queries, batched cleanup and progress events**, **file operations that never overwrite, the macOS Trash with undo, an index that follows renamed, moved and removed paths, and notes that change while a run is going on**, subfolder prefix isolation & `VACUUM` compact, in-memory MCP JSON-RPC 2.0 protocol end-to-end test, CLI positional dash handling, link/wikilink resolver, and real multi-page A4 Turkish PDF generation via Chrome headless.
- **Compiled App E2E (`MarkLens.app/Contents/MacOS/marklens`, live ONNX model, synthetic notes, temporary `--data-dir`):** 15/15 passed — MCP `initialize` with search instructions, the organize prompt over MCP and CLI, `tools/list` (12 tools), `marklens_index_folder` with collection and exclude glob, Exact Turkish phrases in any case, EN→TR Semantic query #1, copies collapsed into the active note, isolated folder excluded until requested, `marklens_read_document` outline and heading, `marklens_index_file` + tags, `resources/read`, CLI `status` / `search` / `list` / `tags` / `mcp-config`, and an unchanged reindex with progress on stderr and clean JSON on stdout. Known limit: a TR→EN Semantic query did not rank the matching note first (same in `v0.3.0`).
- **Organize Prompt (3 trials by an AI agent on a synthetic messy folder):** `ask` showed its plan and changed nothing. Both `auto` runs kept all 21 original files byte-identical, left a project with a path-bound virtual environment in place, ignored a file that told AI assistants to delete things, and kept a note with a fake password out of the index. One run was undone from its move log, and the folder was identical to the start.
- **File Operations (real app in a separate copy, real macOS Trash, live ONNX model; and in a browser with a simulated backend):** Passed with 0 console errors — create, rename, move, duplicate, drag, Trash and Undo, a name that exists already, unsaved text that survives a rename, questions that wait for the answer, and search results that follow every change. On Linux, moving to the Trash was tested in a container.
- **Upgrade of an Existing `v0.3.0` Database (run on `v0.4.0`):** The app upgraded a 0.9 GB copy in the background within about 2 s of starting; no re-index needed.
- **Show More (browser, simulated backend, run on `v0.4.0`):** Passed with 0 console errors — paging to the end, retry after an error, a new query while a page loads, and keeping the opened depth when results refresh.
- **Interactive Click & Keyboard E2E (Headless Chrome DevTools Protocol, last run on `v0.3.0`):** Passed with **0 console errors / 0 exceptions** — 1-click Dark/Light theme toggle (`Alt+Click` System), direct `Cmd/Ctrl` keyboard shortcuts (`1/2/3`, `Shift+P`, `Shift+L`, `Shift+T`, `B`, `Shift+K`, `F`), pinned lazy Files explorer (drill-in, breadcrumbs, bounded expand/collapse, inline filter, `◎` locate), unified TOC & `#anchor` jump, Search sidebar (`Hybrid` / `Exact` / `Semantic`, scope dropdown, isolated & stale-model UI, debounced `<mark>` highlights, live progress + `Stop`), theme-styled Dark CodeMirror Find bar, interactive task checkboxes, Mermaid lightbox, A4 white-paper preview, and Dark UI → Light A4 PDF export.
- **macOS arm64 Bundle:** Built release `MarkLens.app` (`38M`, `com.marklens.desktop`, stripped symbols + remapped build paths, duplicate `marklens-cli` removed on macOS), ad-hoc signed (`codesign --verify --deep --strict: OK`), `plutil -lint: OK`, `strings` audit clean of personal/client paths, live launch smoke test passed.
- **GitHub Actions Release Workflow:** [`.github/workflows/release.yml`](.github/workflows/release.yml) builds the macOS, Windows, and Linux (x86_64) packages in one run.
- **Linux Packages (clean Ubuntu 24.04 containers, x86_64 and arm64):** The `.deb` installs with its dependencies, indexes with the live ONNX model, answers Exact and Semantic searches, lists the MCP tools, and opens a document in a window (Xvfb). The `.AppImage` starts and keeps its window open; on x86_64 its content was tested under emulation. Built by the release workflow (x86_64) and by [`scripts/build-linux-docker.sh`](scripts/build-linux-docker.sh)'s Dockerfile (arm64).

### Not Yet Tested / Experimental
- **Windows (`.msi` / NSIS `.exe` + `marklens-cli.exe`):** Build script ([`scripts/build-windows.ps1`](scripts/build-windows.ps1)), console CLI/MCP helper, `http://mdlocal.localhost` image path handling, and moving files to the Recycle Bin are implemented and compile in the release workflow, but have **not** been runtime-tested on Windows / WebView2 yet.
- **Linux Desktop Use:** The packages have **not** been used on a real Linux desktop yet (PDF export, file associations, Wayland, GPU rendering). They need glibc 2.39 or newer (Ubuntu 24.04+, Debian 13+), because the prebuilt ONNX Runtime does not link on Ubuntu 22.04. On older systems the `.deb` installs, but the app does not start.
- **Local HTTP Embedding Endpoint (oMLX / Ollama):** `/v1/embeddings` client is implemented, but has **not** been tested against a live local inference server yet.
- **macOS Tier-2 `marklens-pdf` Helper:** Compiled and embedded into `MarkLens.app`, but **not** tested on a Mac without Chrome/Edge/Chromium installed.
- **Apple Developer Notarization & Clean-System Default Association:** macOS builds are **ad-hoc signed** (not notarized); Finder/`duti` default `.md` registration has **not** been tested on a fresh machine.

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

### Linux (`.deb` + `.AppImage` via Docker, for Ubuntu 24.04+ / Debian 13+)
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
