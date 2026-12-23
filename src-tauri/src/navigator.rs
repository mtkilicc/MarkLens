use percent_encoding::percent_decode_str;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

pub const MARKDOWN_EXTS: &[&str] = &["md", "markdown", "mdx", "mkd", "mdown"];
const MAX_SINGLE_DIR_ENTRIES: usize = 500;
const MAX_RAW_READDIR_SCAN: usize = 20_000;
pub const DEFAULT_EXPAND_MAX_DEPTH: usize = 4;
pub const DEFAULT_EXPAND_MAX_FOLDERS: usize = 120;
pub const DEFAULT_EXPAND_MAX_NODES: usize = 450;
const EXPAND_TIME_BUDGET_MS: u64 = 400;
const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "build",
    "dist",
    "target",
    ".next",
    ".obsidian",
    ".gradle",
    ".cache",
    ".ruff_cache",
    "site-packages",
    "Pods",
    "DerivedData",
    ".cargo",
    ".rustup",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".nuxt",
    ".svelte-kit",
    "go-modcache",
    "vendor",
    "bower_components",
    ".terraform",
    ".direnv",
    ".pnpm-store",
    ".yarn",
    ".npm",
];

pub fn is_markdown_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| MARKDOWN_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_readable_note_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            let lower = e.to_ascii_lowercase();
            MARKDOWN_EXTS.contains(&lower.as_str()) || lower == "txt"
        })
        .unwrap_or(false)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DirEntryNode {
    pub name: String,
    pub path: String,
    pub is_directory: bool,
    pub extension: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DirListing {
    pub entries: Vec<DirEntryNode>,
    pub total_count: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoundedExpandResult {
    pub root: String,
    pub dirs: HashMap<String, Vec<DirEntryNode>>,
    pub expanded_paths: Vec<String>,
    pub folders_visited: usize,
    pub total_nodes: usize,
    pub truncated: bool,
}

pub fn list_directory_listing(dir: &Path) -> DirListing {
    let base = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let Ok(rd) = std::fs::read_dir(&base) else {
        return DirListing {
            entries: Vec::new(),
            total_count: 0,
            truncated: false,
        };
    };
    let mut folders = Vec::new();
    let mut files = Vec::new();
    let mut raw_scanned = 0usize;
    let mut truncated = false;

    for entry in rd.flatten() {
        raw_scanned += 1;
        if raw_scanned > MAX_RAW_READDIR_SCAN {
            truncated = true;
            break;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if ft.is_dir() {
            if should_skip_dir(name) {
                continue;
            }
            let child_path = base.join(name);
            folders.push(DirEntryNode {
                name: name.to_string(),
                path: child_path.to_string_lossy().to_string(),
                is_directory: true,
                extension: String::new(),
            });
        } else if ft.is_file() {
            let child_path = base.join(name);
            if is_readable_note_path(&child_path) {
                let ext = child_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                files.push(DirEntryNode {
                    name: name.to_string(),
                    path: child_path.to_string_lossy().to_string(),
                    is_directory: false,
                    extension: ext,
                });
            }
        }
    }

    folders.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    files.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    folders.extend(files);

    let total_count = folders.len();
    if folders.len() > MAX_SINGLE_DIR_ENTRIES {
        folders.truncate(MAX_SINGLE_DIR_ENTRIES);
        truncated = true;
    }

    DirListing {
        entries: folders,
        total_count,
        truncated,
    }
}

pub fn list_directory_entries(dir: &Path) -> Vec<DirEntryNode> {
    list_directory_listing(dir).entries
}

pub fn expand_folder_bounded(
    root: &Path,
    max_depth: usize,
    max_folders: usize,
    max_nodes: usize,
) -> BoundedExpandResult {
    let base = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_key = base.to_string_lossy().to_string();
    let started = Instant::now();

    let mut dirs: HashMap<String, Vec<DirEntryNode>> = HashMap::new();
    let mut expanded_paths: Vec<String> = Vec::new();
    let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    queue.push_back((base.clone(), 0));
    seen.insert(base);

    let mut folders_visited = 0usize;
    let mut total_nodes = 0usize;
    let mut truncated = false;

    while let Some((dir, depth)) = queue.pop_front() {
        if folders_visited >= max_folders
            || total_nodes >= max_nodes
            || started.elapsed().as_millis() as u64 >= EXPAND_TIME_BUDGET_MS
        {
            truncated = true;
            break;
        }

        let listing = list_directory_listing(&dir);
        if listing.truncated {
            truncated = true;
        }

        let dir_key = dir.to_string_lossy().to_string();
        let remaining = max_nodes.saturating_sub(total_nodes);
        let mut entries = listing.entries;
        if entries.len() > remaining {
            entries.truncate(remaining);
            truncated = true;
        }

        folders_visited += 1;
        total_nodes += entries.len();
        if depth > 0 {
            expanded_paths.push(dir_key.clone());
        }

        for e in &entries {
            if e.is_directory {
                if depth + 1 < max_depth {
                    let cp = PathBuf::from(&e.path);
                    if seen.insert(cp.clone()) {
                        queue.push_back((cp, depth + 1));
                    }
                } else {
                    truncated = true;
                }
            }
        }

        dirs.insert(dir_key, entries);
    }

    if !queue.is_empty() {
        truncated = true;
    }

    BoundedExpandResult {
        root: root_key,
        dirs,
        expanded_paths,
        folders_visited,
        total_nodes,
        truncated,
    }
}

pub fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || SKIPPED_DIRS.contains(&name)
        || name.ends_with(".app")
        || name.ends_with(".framework")
        || name.ends_with(".xcarchive")
        || name.ends_with(".xcodeproj")
        || name.ends_with(".xcworkspace")
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum LinkResolution {
    OpenMarkdown { path: String },
    OpenExternal { target: String },
    RevealInFileManager { path: String },
    NotFound { label: String },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FolderTreeNode {
    pub name: String,
    pub path: String,
    pub is_directory: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub children: Option<Vec<FolderTreeNode>>,
}

pub fn resolve_link(href: &str, base_dir: Option<&Path>) -> LinkResolution {
    let trimmed = href.trim();
    if trimmed.is_empty() {
        return LinkResolution::NotFound {
            label: href.to_string(),
        };
    }

    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:")
    {
        return LinkResolution::OpenExternal {
            target: trimmed.to_string(),
        };
    }

    if lower.starts_with("file://") {
        if let Ok(parsed) = url::Url::parse(trimmed) {
            if let Ok(fp) = parsed.to_file_path() {
                return classify_local_path(&fp);
            }
        }
    }

    // Strip fragment & query
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);
    let decoded = percent_decode_str(no_query).decode_utf8_lossy().to_string();

    let candidate = if Path::new(&decoded).is_absolute() {
        PathBuf::from(&decoded)
    } else if let Some(base) = base_dir {
        base.join(&decoded)
    } else {
        return LinkResolution::NotFound { label: decoded };
    };

    classify_local_path(&candidate)
}

pub fn classify_local_path(path: &Path) -> LinkResolution {
    if let Some(existing) = existing_normalized(path) {
        if existing.is_dir() {
            for idx in ["INDEX.md", "index.md", "README.md", "readme.md"] {
                let c = existing.join(idx);
                if c.is_file() {
                    return LinkResolution::OpenMarkdown {
                        path: canonical_or_plain(&c),
                    };
                }
            }
            return LinkResolution::RevealInFileManager {
                path: canonical_or_plain(&existing),
            };
        }
        if is_markdown_path(&existing) {
            return LinkResolution::OpenMarkdown {
                path: canonical_or_plain(&existing),
            };
        }
        return LinkResolution::OpenExternal {
            target: canonical_or_plain(&existing),
        };
    }

    if path.extension().is_none() {
        let with_md = path.with_extension("md");
        if let Some(existing) = existing_normalized(&with_md) {
            return LinkResolution::OpenMarkdown {
                path: canonical_or_plain(&existing),
            };
        }
    }

    LinkResolution::NotFound {
        label: path.to_string_lossy().to_string(),
    }
}

pub fn resolve_wikilink(target: &str, base_dir: Option<&Path>) -> LinkResolution {
    let clean = target.trim();
    if clean.is_empty() {
        return LinkResolution::NotFound {
            label: target.to_string(),
        };
    }
    let Some(start_dir) = base_dir else {
        return LinkResolution::NotFound {
            label: clean.to_string(),
        };
    };

    let filename = if clean.to_ascii_lowercase().ends_with(".md") {
        clean.to_string()
    } else {
        format!("{clean}.md")
    };
    let lower_name = nfc_lower(&filename);

    // 1. Direct match in current directory
    if let Some(hit) = existing_normalized(&start_dir.join(&filename)) {
        return LinkResolution::OpenMarkdown {
            path: canonical_or_plain(&hit),
        };
    }

    // 2. Walk up parents checking direct & common knowledge-base directories
    let mut current = start_dir.to_path_buf();
    let mut root_candidate = current.clone();
    for _ in 0..5 {
        if let Some(hit) = existing_normalized(&current.join(&filename)) {
            return LinkResolution::OpenMarkdown {
                path: canonical_or_plain(&hit),
            };
        }
        for kb_name in ["Home", "Atlas", "docs", "notes"] {
            let kb_dir = current.join(kb_name);
            if kb_dir.is_dir() {
                root_candidate = current.clone();
                if let Some(hit) = find_in_dir(&kb_dir, &lower_name) {
                    return LinkResolution::OpenMarkdown {
                        path: canonical_or_plain(&hit),
                    };
                }
                if let Ok(entries) = std::fs::read_dir(&kb_dir) {
                    for entry in entries.flatten() {
                        let sub = entry.path();
                        if sub.is_dir() {
                            if let Some(hit) = find_in_dir(&sub, &lower_name) {
                                return LinkResolution::OpenMarkdown {
                                    path: canonical_or_plain(&hit),
                                };
                            }
                        }
                    }
                }
            }
        }
        let Some(parent) = current.parent() else {
            break;
        };
        if parent == current {
            break;
        }
        root_candidate = parent.to_path_buf();
        current = parent.to_path_buf();
    }

    // 3. Bounded BFS
    for root in [start_dir.to_path_buf(), root_candidate] {
        if let Some(hit) = bfs_find(&root, &lower_name, 300) {
            return LinkResolution::OpenMarkdown {
                path: canonical_or_plain(&hit),
            };
        }
    }

    LinkResolution::NotFound {
        label: clean.to_string(),
    }
}

pub fn scan_folder_tree(root: &Path, max_depth: usize, max_entries: usize) -> FolderTreeNode {
    let mut remaining = max_entries;
    let children = scan_dir(root, 0, max_depth, &mut remaining);
    FolderTreeNode {
        name: root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Folder")
            .to_string(),
        path: canonical_or_plain(root),
        is_directory: true,
        children: Some(children),
    }
}

fn scan_dir(dir: &Path, depth: usize, max_depth: usize, remaining: &mut usize) -> Vec<FolderTreeNode> {
    if depth > max_depth || *remaining == 0 {
        return Vec::new();
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort_by(|a, b| {
        let an = a.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        let bn = b.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        an.cmp(&bn)
    });

    let mut folders = Vec::new();
    let mut files = Vec::new();

    for p in entries {
        if *remaining == 0 {
            break;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            if SKIPPED_DIRS.contains(&name) {
                continue;
            }
            if depth < max_depth {
                let sub = scan_dir(&p, depth + 1, max_depth, remaining);
                if !sub.is_empty() {
                    *remaining = remaining.saturating_sub(1);
                    folders.push(FolderTreeNode {
                        name: name.to_string(),
                        path: canonical_or_plain(&p),
                        is_directory: true,
                        children: Some(sub),
                    });
                }
            }
        } else if is_markdown_path(&p) {
            *remaining = remaining.saturating_sub(1);
            files.push(FolderTreeNode {
                name: name.to_string(),
                path: canonical_or_plain(&p),
                is_directory: false,
                children: None,
            });
        }
    }
    folders.extend(files);
    folders
}

pub fn reveal_in_file_manager(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(format!("/select,{}", path.to_string_lossy()))
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        std::process::Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[allow(unreachable_code)]
    Err("Unsupported platform".to_string())
}

fn existing_normalized(path: &Path) -> Option<PathBuf> {
    if path.exists() {
        return Some(path.to_path_buf());
    }
    let s = path.to_string_lossy();
    let nfc: String = s.nfc().collect();
    let p_nfc = PathBuf::from(&nfc);
    if p_nfc.exists() {
        return Some(p_nfc);
    }
    let nfd: String = s.nfd().collect();
    let p_nfd = PathBuf::from(&nfd);
    if p_nfd.exists() {
        return Some(p_nfd);
    }
    None
}

fn nfc_lower(s: &str) -> String {
    s.nfc().collect::<String>().to_lowercase()
}

fn canonical_or_plain(p: &Path) -> String {
    std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .to_string()
}

fn find_in_dir(dir: &Path, lower_name: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if nfc_lower(name) == lower_name {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn bfs_find(root: &Path, lower_name: &str, max_visited: usize) -> Option<PathBuf> {
    let mut queue = VecDeque::new();
    let mut seen = HashSet::new();
    queue.push_back((root.to_path_buf(), 0usize));
    seen.insert(root.to_path_buf());
    let mut visited = 0usize;

    while let Some((dir, depth)) = queue.pop_front() {
        if visited >= max_visited {
            break;
        }
        visited += 1;
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if p.is_dir() {
                if depth < 3 && !should_skip_dir(name) && seen.insert(p.clone()) {
                    queue.push_back((p, depth + 1));
                }
            } else if nfc_lower(name) == lower_name {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_external_and_nested_wikilink() {
        match resolve_link("https://example.com", None) {
            LinkResolution::OpenExternal { target } => assert_eq!(target, "https://example.com"),
            other => panic!("unexpected: {other:?}"),
        }
        let tmp = std::env::temp_dir().join("marklens-nav-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("notes/topics")).unwrap();
        let target = tmp.join("notes/topics/Architecture.md");
        std::fs::write(&target, "# Architecture\n").unwrap();

        match resolve_wikilink("Architecture", Some(&tmp.join("notes"))) {
            LinkResolution::OpenMarkdown { path } => assert!(path.ends_with("Architecture.md")),
            other => panic!("expected Architecture.md, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_directory_skips_bundles_hidden_and_symlinks() {
        let tmp = std::env::temp_dir().join("marklens-nav-filter-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("guides")).unwrap();
        std::fs::create_dir_all(tmp.join("App.app/Contents")).unwrap();
        std::fs::create_dir_all(tmp.join("node_modules/pkg")).unwrap();
        std::fs::write(tmp.join(".hidden.md"), "# hidden").unwrap();
        std::fs::write(tmp.join("readme.md"), "# readme").unwrap();
        std::fs::write(tmp.join("notes.txt"), "plain").unwrap();
        std::fs::write(tmp.join("image.png"), [0u8, 1, 2]).unwrap();

        #[cfg(unix)]
        {
            let _ = std::os::unix::fs::symlink(tmp.join("guides"), tmp.join("link_guides"));
        }

        let listing = list_directory_listing(&tmp);
        let names: Vec<&str> = listing.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["guides", "notes.txt", "readme.md"]);
        assert_eq!(listing.total_count, 3);
        assert!(!listing.truncated);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn expand_folder_bounded_respects_caps_and_keeps_boundary_collapsed() {
        let tmp = std::env::temp_dir().join("marklens-nav-expand-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        for i in 0..6 {
            let sub = tmp.join(format!("dir_{i}"));
            let deep = sub.join("nested");
            std::fs::create_dir_all(&deep).unwrap();
            for j in 0..3 {
                std::fs::write(sub.join(format!("f_{j}.md")), "# note").unwrap();
            }
            std::fs::write(deep.join("leaf.md"), "# leaf").unwrap();
        }

        let res = expand_folder_bounded(&tmp, 2, 3, 10);
        assert!(res.truncated);
        assert!(res.folders_visited <= 3);
        assert!(res.total_nodes <= 10);
        for p in &res.expanded_paths {
            assert!(res.dirs.contains_key(p), "expanded path missing from dirs: {p}");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
