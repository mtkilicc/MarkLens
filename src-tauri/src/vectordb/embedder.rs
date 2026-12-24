use fastembed::{
    InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel,
};
use serde::{Deserialize, Deserializer, Serialize};
#[cfg(test)]
use std::hash::{Hash, Hasher};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

pub const ONNX_MODEL_ID: &str = "onnx-multilingual-e5-small-384";
pub const MAX_INDEX_FILE_BYTES: u64 = 2 * 1024 * 1024; // 2 MB
const MAX_ONNX_DOC_CHARS: usize = 1200;
const MAX_ONNX_QUERY_CHARS: usize = 512;
/// Attention memory grows with batch size x (longest text)^2, so batches stay small.
const ONNX_BATCH_SIZE: usize = 4;
/// Upper bound for ONNX Runtime threads; the default would use every core.
const ONNX_MAX_THREADS: usize = 4;
/// The model (~470 MB on disk) is dropped after this much inactivity.
const ONNX_IDLE_UNLOAD: Duration = Duration::from_secs(120);
const ONNX_IDLE_CHECK: Duration = Duration::from_secs(15);

fn onnx_thread_count() -> usize {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    (cores / 2).clamp(1, ONNX_MAX_THREADS)
}

/// Group text indices of similar length so padding to the longest text wastes little work.
fn length_sorted_batches(texts: &[String], batch_size: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..texts.len()).collect();
    order.sort_by_key(|&i| texts[i].len());
    order.chunks(batch_size.max(1)).map(|c| c.to_vec()).collect()
}

/// Empty `slot` when it has not been used for `idle`. Returns true when nothing is loaded any more.
fn unload_if_idle<T>(slot: &Mutex<Option<T>>, last_used: &Mutex<Instant>, idle: Duration) -> bool {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let elapsed = last_used.lock().unwrap_or_else(|e| e.into_inner()).elapsed();
    if guard.is_some() && elapsed >= idle {
        *guard = None;
    }
    guard.is_none()
}

const BINARY_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "avif", "tiff", "tif", "heic",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "odp",
    "zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar", "zst",
    "exe", "dll", "so", "dylib", "bin", "wasm", "class", "jar", "pyc", "o", "a",
    "mp3", "wav", "flac", "aac", "ogg", "m4a", "mp4", "mov", "avi", "mkv", "webm",
    "ttf", "otf", "woff", "woff2", "eot",
    "sqlite", "db", "db-wal", "db-shm", "onnx", "safetensors", "pt", "pth", "gguf",
    "dmg", "pkg", "iso", "msi", "deb", "appimage", "ds_store",
];

#[derive(Debug, Clone, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmbedderProvider {
    #[default]
    OnnxMultilingual,
    LocalHttp,
}

impl<'de> Deserialize<'de> for EmbedderProvider {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        match raw.trim().to_ascii_lowercase().as_str() {
            // Auto-migrate legacy hash configs cleanly to multilingual ONNX
            "onnx_multilingual" | "onnx" | "fast_local_hash" | "local" | "hash" => {
                Ok(Self::OnnxMultilingual)
            }
            "local_http" | "http" => Ok(Self::LocalHttp),
            other => Err(serde::de::Error::custom(format!(
                "Unknown embedding provider: {other}"
            ))),
        }
    }
}

pub fn default_shared_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("MARKLENS_MODELS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::data_dir()
        .map(|d| d.join("com.marklens.desktop").join("models"))
        .unwrap_or_else(|| std::env::temp_dir().join("marklens-models"))
}

fn default_indexed_extensions() -> Vec<String> {
    vec!["md".to_string()]
}

fn default_exclude_patterns() -> Vec<String> {
    vec![
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        "target",
        "dist",
        "build",
        ".obsidian",
        ".next",
        "go-modcache",
        "pkg/mod",
        "vendor",
        ".terraform",
        "bower_components",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct FolderRule {
    pub path: String,
    #[serde(default)]
    pub collection: String,
    #[serde(default)]
    pub include_extensions: Vec<String>,
    #[serde(default)]
    pub exclude_extensions: Vec<String>,
    #[serde(default)]
    pub include_patterns: Vec<String>,
    #[serde(default)]
    pub exclude_patterns: Vec<String>,
    #[serde(default)]
    pub isolated: bool,
}

impl FolderRule {
    pub fn new(path: String) -> Self {
        Self {
            path,
            collection: String::new(),
            include_extensions: Vec::new(),
            exclude_extensions: Vec::new(),
            include_patterns: Vec::new(),
            exclude_patterns: Vec::new(),
            isolated: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbedderConfig {
    pub provider: EmbedderProvider,
    pub endpoint_url: String,
    pub model_name: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_indexed_extensions")]
    pub indexed_extensions: Vec<String>,
    #[serde(default)]
    pub exclude_extensions: Vec<String>,
    #[serde(default = "default_exclude_patterns")]
    pub exclude_patterns: Vec<String>,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            provider: EmbedderProvider::OnnxMultilingual,
            endpoint_url: "http://127.0.0.1:8000/v1/embeddings".to_string(),
            model_name: String::new(),
            api_key: String::new(),
            indexed_extensions: default_indexed_extensions(),
            exclude_extensions: Vec::new(),
            exclude_patterns: default_exclude_patterns(),
        }
    }
}

pub fn normalize_ext(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('.').to_ascii_lowercase();
    if trimmed == "*" {
        "*".to_string()
    } else {
        trimmed
    }
}

pub fn normalize_ext_list(list: &[String]) -> Vec<String> {
    list.iter()
        .map(|s| normalize_ext(s))
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn normalize_pattern_list(list: &[String]) -> Vec<String> {
    list.iter()
        .map(|s| s.trim().replace('\\', "/"))
        .filter(|s| !s.is_empty())
        .collect()
}

/// Case-insensitive glob matcher supporting `*`, `?`, and `**`.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let (plen, tlen) = (p.len(), t.len());
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    // Normalize ** as matching across `/` while single * does not cross `/`.
    let mut tokens: Vec<char> = Vec::with_capacity(plen);
    let mut i = 0;
    while i < plen {
        if p[i] == '*' && i + 1 < plen && p[i + 1] == '*' {
            // Represent `**` with sentinel '\u{0001}'
            tokens.push('\u{0001}');
            i += 2;
            while i < plen && p[i] == '*' {
                i += 1;
            }
        } else {
            tokens.push(p[i]);
            i += 1;
        }
    }

    let tok_len = tokens.len();
    let mut dstar_pi: Option<usize> = None;
    let mut dstar_ti: usize = 0;

    while ti < tlen {
        if pi < tok_len && tokens[pi] == '\u{0001}' {
            // Prefer consuming zero or more chars including `/`
            // Special case: `**/` can match empty prefix at start or after `/`
            if pi + 1 < tok_len && tokens[pi + 1] == '/' {
                dstar_pi = Some(pi);
                dstar_ti = ti;
                star_pi = None;
                pi += 2;
                continue;
            }
            dstar_pi = Some(pi);
            dstar_ti = ti;
            star_pi = None;
            pi += 1;
        } else if pi < tok_len && tokens[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if pi < tok_len && (tokens[pi] == '?' && t[ti] != '/' || tokens[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            if t[star_ti] == '/' {
                // Single `*` cannot cross `/`; fall back to `**` if active.
                star_pi = None;
                if let Some(dsp) = dstar_pi {
                    dstar_ti += 1;
                    ti = dstar_ti;
                    pi = dsp + 1;
                } else {
                    return false;
                }
            } else {
                star_ti += 1;
                ti = star_ti;
                pi = sp + 1;
            }
        } else if let Some(dsp) = dstar_pi {
            dstar_ti += 1;
            ti = dstar_ti;
            pi = dsp + 1;
        } else {
            return false;
        }
    }

    while pi < tok_len {
        if pi + 1 < tok_len && tokens[pi] == '\u{0001}' && tokens[pi + 1] == '/' {
            pi += 2;
        } else if tokens[pi] == '*' || tokens[pi] == '\u{0001}' {
            pi += 1;
        } else {
            break;
        }
    }
    pi == tok_len
}

pub fn pattern_matches_rel_path(pattern: &str, rel_path: &str, file_name: &str) -> bool {
    let pat = pattern.trim().replace('\\', "/");
    if pat.is_empty() {
        return false;
    }
    let clean_pat = pat.trim_start_matches("./").trim_end_matches('/');
    if clean_pat.is_empty() {
        return false;
    }
    let rel = rel_path.replace('\\', "/");

    if clean_pat.contains('/') {
        let stripped = clean_pat.trim_start_matches('/');
        if glob_match(stripped, &rel) {
            return true;
        }
        // Treat `dir/**` as also matching `dir` itself when checking dirs
        if let Some(prefix) = stripped.strip_suffix("/**") {
            if glob_match(prefix, &rel) {
                return true;
            }
        }
        false
    } else {
        // Bare pattern like `node_modules`, `draft*`, `*.log` matches file name or any path segment
        if glob_match(clean_pat, file_name) {
            return true;
        }
        rel.split('/').any(|seg| !seg.is_empty() && glob_match(clean_pat, seg))
    }
}

pub fn is_known_binary_extension(ext_lower: &str) -> bool {
    BINARY_EXTENSIONS.contains(&ext_lower)
}

pub fn has_nul_byte(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return true;
    };
    let mut buf = [0u8; 1024];
    let Ok(n) = f.read(&mut buf) else {
        return true;
    };
    buf[..n].contains(&0)
}

/// Pre-compiled indexing rule for zero-allocation extension-first matching across huge directory trees.
#[derive(Debug, Clone)]
pub struct CompiledRule {
    pub include_exts: Vec<String>,
    pub exclude_exts: Vec<String>,
    pub wildcard: bool,
    pub exact_excludes: HashSet<String>,
    pub glob_excludes: Vec<String>,
    pub include_patterns: Vec<String>,
}

impl CompiledRule {
    #[inline]
    pub fn is_dir_excluded(&self, dir_name: &str, rel_path: &str) -> bool {
        if !self.exact_excludes.is_empty() {
            let lower = dir_name.to_ascii_lowercase();
            if self.exact_excludes.contains(&lower) {
                return true;
            }
            if !dir_name.is_ascii() && self.exact_excludes.contains(&dir_name.to_lowercase()) {
                return true;
            }
        }
        if !self.glob_excludes.is_empty() {
            return self
                .glob_excludes
                .iter()
                .any(|pat| pattern_matches_rel_path(pat, rel_path, dir_name));
        }
        false
    }

    #[inline]
    pub fn matches_file_fast(&self, path: &Path, root: &Path, file_name: &str) -> bool {
        // Step A: ZERO heap allocation extension check (eliminates 99.5%+ of files immediately).
        let ext_opt = file_name
            .rsplit_once('.')
            .and_then(|(stem, ext)| if stem.is_empty() || ext.is_empty() { None } else { Some(ext) });

        if let Some(ext) = ext_opt {
            if self.exclude_exts.iter().any(|e| ext.eq_ignore_ascii_case(e)) {
                return false;
            }
            if self.wildcard {
                if BINARY_EXTENSIONS.iter().any(|b| ext.eq_ignore_ascii_case(b)) {
                    return false;
                }
            } else if !self.include_exts.iter().any(|e| ext.eq_ignore_ascii_case(e)) {
                return false;
            }
        } else if !self.wildcard {
            return false;
        }

        // Step B: Pattern checks ONLY run for files whose extension already matched.
        if !self.exact_excludes.is_empty()
            || !self.glob_excludes.is_empty()
            || !self.include_patterns.is_empty()
        {
            let rel_owned = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");

            if !self.exact_excludes.is_empty() {
                let fname_low = file_name.to_lowercase();
                if self.exact_excludes.contains(&fname_low) {
                    return false;
                }
                if rel_owned
                    .split('/')
                    .any(|seg| !seg.is_empty() && self.exact_excludes.contains(&seg.to_lowercase()))
                {
                    return false;
                }
            }

            if !self.glob_excludes.is_empty()
                && self
                    .glob_excludes
                    .iter()
                    .any(|pat| pattern_matches_rel_path(pat, &rel_owned, file_name))
            {
                return false;
            }

            if !self.include_patterns.is_empty()
                && !self
                    .include_patterns
                    .iter()
                    .any(|pat| pattern_matches_rel_path(pat, &rel_owned, file_name))
            {
                return false;
            }
        }

        // Step C: Size limit & basic binary guard (only hit disk for matching files).
        if let Ok(meta) = std::fs::metadata(path) {
            if !meta.is_file() || meta.len() > MAX_INDEX_FILE_BYTES {
                return false;
            }
        }
        if self.wildcard && path.exists() && has_nul_byte(path) {
            return false;
        }

        true
    }
}

impl EmbedderConfig {
    pub fn compile_rule(&self, folder_rule: Option<&FolderRule>) -> CompiledRule {
        let folder_inc_exts = folder_rule
            .map(|r| normalize_ext_list(&r.include_extensions))
            .unwrap_or_default();
        let include_exts = if !folder_inc_exts.is_empty() {
            folder_inc_exts
        } else {
            let global_inc = normalize_ext_list(&self.indexed_extensions);
            if global_inc.is_empty() {
                vec!["md".to_string()]
            } else {
                global_inc
            }
        };
        let mut exclude_exts = normalize_ext_list(&self.exclude_extensions);
        if let Some(rule) = folder_rule {
            exclude_exts.extend(normalize_ext_list(&rule.exclude_extensions));
        }
        let wildcard = include_exts.iter().any(|e| e == "*");

        let mut exact_excludes = HashSet::new();
        let mut glob_excludes = Vec::new();
        let push_pat = |raw: &str, exact: &mut HashSet<String>, globs: &mut Vec<String>| {
            let pat = raw.trim().replace('\\', "/");
            if pat.is_empty() {
                return;
            }
            if !pat.contains('/') && !pat.contains('*') && !pat.contains('?') {
                exact.insert(pat.to_lowercase());
            } else {
                globs.push(pat);
            }
        };
        for pat in &self.exclude_patterns {
            push_pat(pat, &mut exact_excludes, &mut glob_excludes);
        }
        if let Some(rule) = folder_rule {
            for pat in &rule.exclude_patterns {
                push_pat(pat, &mut exact_excludes, &mut glob_excludes);
            }
        }
        let include_patterns = folder_rule
            .map(|r| normalize_pattern_list(&r.include_patterns))
            .unwrap_or_default();

        CompiledRule {
            include_exts,
            exclude_exts,
            wildcard,
            exact_excludes,
            glob_excludes,
            include_patterns,
        }
    }

    pub fn matches_extension(&self, path: &Path) -> bool {
        let ext_lower = path
            .extension()
            .and_then(|e| e.to_str())
            .map(normalize_ext)
            .unwrap_or_default();
        if ext_lower.is_empty() {
            return false;
        }
        let includes = {
            let v = normalize_ext_list(&self.indexed_extensions);
            if v.is_empty() {
                vec!["md".to_string()]
            } else {
                v
            }
        };
        let excludes = normalize_ext_list(&self.exclude_extensions);
        if excludes.iter().any(|e| e == &ext_lower) {
            return false;
        }
        if includes.iter().any(|e| e == "*") {
            return !is_known_binary_extension(&ext_lower);
        }
        includes.iter().any(|e| e == &ext_lower)
    }

    pub fn is_dir_excluded(&self, rel_path: &str, dir_name: &str, folder_rule: Option<&FolderRule>) -> bool {
        self.compile_rule(folder_rule).is_dir_excluded(dir_name, rel_path)
    }

    pub fn should_index_file(
        &self,
        path: &Path,
        root: &Path,
        folder_rule: Option<&FolderRule>,
    ) -> bool {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        self.compile_rule(folder_rule)
            .matches_file_fast(path, root, file_name)
    }

    pub fn model_id(&self) -> String {
        match self.provider {
            EmbedderProvider::OnnxMultilingual => ONNX_MODEL_ID.to_string(),
            EmbedderProvider::LocalHttp => {
                format!("http:{}:{}", self.endpoint_url.trim(), self.model_name.trim())
            }
        }
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[derive(Clone)]
pub struct Embedder {
    onnx_cache_dir: PathBuf,
    onnx_model: Arc<Mutex<Option<TextEmbedding>>>,
    onnx_last_used: Arc<Mutex<Instant>>,
    #[cfg(test)]
    use_mock: bool,
}

impl Embedder {
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            onnx_cache_dir: models_dir,
            onnx_model: Arc::new(Mutex::new(None)),
            onnx_last_used: Arc::new(Mutex::new(Instant::now())),
            #[cfg(test)]
            use_mock: false,
        }
    }

    #[cfg(test)]
    pub fn new_mock_for_tests(models_dir: PathBuf) -> Self {
        Self {
            onnx_cache_dir: models_dir,
            onnx_model: Arc::new(Mutex::new(None)),
            onnx_last_used: Arc::new(Mutex::new(Instant::now())),
            use_mock: true,
        }
    }

    pub fn is_onnx_loaded(&self) -> bool {
        #[cfg(test)]
        if self.use_mock {
            return true;
        }
        // Never wait here: the lock is held while a batch is being embedded.
        match self.onnx_model.try_lock() {
            Ok(g) => g.is_some(),
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Poisoned(_)) => false,
        }
    }

    pub fn init_onnx(&self) -> Result<(), String> {
        #[cfg(test)]
        if self.use_mock {
            return Ok(());
        }
        if self
            .onnx_model
            .lock()
            .map_err(|_| "ONNX lock poisoned".to_string())?
            .is_some()
        {
            return Ok(());
        }
        let dir = self.onnx_cache_dir.join("intfloat-multilingual-e5-small");
        let model_path = dir.join("model.onnx");
        let tok_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("config.json");
        let spec_path = dir.join("special_tokens_map.json");
        let tcfg_path = dir.join("tokenizer_config.json");
        if !model_path.is_file()
            || !tok_path.is_file()
            || !cfg_path.is_file()
            || !spec_path.is_file()
            || !tcfg_path.is_file()
        {
            return Err("MultilingualE5Small ONNX files not yet downloaded.".to_string());
        }
        let mut guard = self
            .onnx_model
            .lock()
            .map_err(|_| "ONNX lock poisoned".to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        let onnx_file = super::onnx_mapped::read_with_mapped_tables(&model_path)
            .map_err(|e| format!("Failed reading {}: {e}", model_path.display()))?;
        let tokenizer_files = TokenizerFiles {
            tokenizer_file: std::fs::read(&tok_path)
                .map_err(|e| format!("Failed reading tokenizer.json: {e}"))?,
            config_file: std::fs::read(&cfg_path)
                .map_err(|e| format!("Failed reading config.json: {e}"))?,
            special_tokens_map_file: std::fs::read(&spec_path)
                .map_err(|e| format!("Failed reading special_tokens_map.json: {e}"))?,
            tokenizer_config_file: std::fs::read(&tcfg_path)
                .map_err(|e| format!("Failed reading tokenizer_config.json: {e}"))?,
        };
        let mut user_model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files);
        user_model.pooling = Some(Pooling::Mean);
        // Without the arena, memory goes back to the system instead of staying at the peak.
        let opts = InitOptionsUserDefined::default()
            .with_intra_threads(onnx_thread_count())
            // On macOS ort adds CoreML by default, whatever providers are listed. It converts the
            // model while loading, which took over 3.7 GB and left hundreds of MB in the temp folder.
            .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
            // Where the table references made by `onnx_mapped` are resolved.
            .with_session_config(
                "session.model_external_initializers_file_folder_path",
                dir.to_string_lossy(),
            )
            .with_execution_providers(vec![ort::ep::CPU::default().with_arena_allocator(false).build()]);
        let model = TextEmbedding::try_new_from_user_defined(user_model, opts).map_err(|e| {
            use std::error::Error as _;
            let cause = e.source().map(|s| format!(": {s}")).unwrap_or_default();
            format!("Failed to initialize MultilingualE5Small ONNX model: {e}{cause}")
        })?;
        *guard = Some(model);
        self.touch_onnx();
        drop(guard);

        // One watcher per loaded model; it ends when the model is unloaded or the engine is gone.
        let slot = Arc::downgrade(&self.onnx_model);
        let last_used = Arc::clone(&self.onnx_last_used);
        std::thread::spawn(move || loop {
            std::thread::sleep(ONNX_IDLE_CHECK);
            let Some(slot) = slot.upgrade() else { return };
            if unload_if_idle(&slot, &last_used, ONNX_IDLE_UNLOAD) {
                return;
            }
        });
        Ok(())
    }

    pub async fn ensure_onnx_ready(&self) -> Result<(), String> {
        #[cfg(test)]
        if self.use_mock {
            return Ok(());
        }
        if self.is_onnx_loaded() {
            return Ok(());
        }
        self.download_onnx_files_if_missing().await?;
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.init_onnx())
            .await
            .map_err(|e| format!("ONNX init task failed: {e}"))?
    }

    /// Download public MultilingualE5Small ONNX files directly via unauthenticated HTTPS
    /// (avoids 401 failures caused by stale/expired `~/.cache/huggingface/token` files).
    async fn download_onnx_files_if_missing(&self) -> Result<(), String> {
        use tokio::io::AsyncWriteExt;

        let dir = self.onnx_cache_dir.join("intfloat-multilingual-e5-small");
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|e| format!("Failed creating ONNX models dir: {e}"))?;

        const BASE_URL: &str =
            "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main";
        const FILES: &[(&str, &str)] = &[
            ("onnx/model.onnx", "model.onnx"),
            ("onnx/tokenizer.json", "tokenizer.json"),
            ("onnx/config.json", "config.json"),
            ("onnx/special_tokens_map.json", "special_tokens_map.json"),
            ("onnx/tokenizer_config.json", "tokenizer_config.json"),
        ];

        let missing: Vec<(&str, &str)> = FILES
            .iter()
            .copied()
            .filter(|(_, local)| {
                let p = dir.join(local);
                !p.is_file() || std::fs::metadata(&p).map(|m| m.len() == 0).unwrap_or(true)
            })
            .collect();

        if missing.is_empty() {
            return Ok(());
        }

        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .timeout(std::time::Duration::from_secs(600))
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;

        for (remote, local) in missing {
            let url = format!("{BASE_URL}/{remote}");
            let dest = dir.join(local);
            let part = dir.join(format!("{local}.part"));

            let mut resp = client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("Failed downloading {local} from HuggingFace: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!(
                    "Failed downloading {local}: HTTP {}",
                    resp.status()
                ));
            }
            let mut file = tokio::fs::File::create(&part)
                .await
                .map_err(|e| format!("Failed creating {}: {e}", part.display()))?;
            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| format!("Stream error downloading {local}: {e}"))?
            {
                file.write_all(&chunk)
                    .await
                    .map_err(|e| format!("Write error for {local}: {e}"))?;
            }
            file.flush()
                .await
                .map_err(|e| format!("Flush error for {local}: {e}"))?;
            drop(file);
            tokio::fs::rename(&part, &dest)
                .await
                .map_err(|e| format!("Failed finalizing {}: {e}", dest.display()))?;
        }
        Ok(())
    }

    pub fn models_dir(&self) -> &Path {
        &self.onnx_cache_dir
    }

    pub async fn embed_documents(
        &self,
        cfg: &EmbedderConfig,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        match cfg.provider {
            EmbedderProvider::OnnxMultilingual => {
                #[cfg(test)]
                if self.use_mock {
                    return Ok(texts
                        .iter()
                        .map(|t| l2_normalize(test_hash_embed(t)))
                        .collect());
                }
                self.ensure_onnx_ready().await?;
                let prefixed: Vec<String> = texts
                    .iter()
                    .map(|t| format!("passage: {}", truncate_chars(t, MAX_ONNX_DOC_CHARS)))
                    .collect();
                let this = self.clone();
                tokio::task::spawn_blocking(move || this.embed_with_onnx(prefixed))
                    .await
                    .map_err(|e| format!("ONNX worker failed: {e}"))?
            }
            EmbedderProvider::LocalHttp => self.embed_with_http(cfg, texts).await,
        }
    }

    pub async fn embed_query(
        &self,
        cfg: &EmbedderConfig,
        query: &str,
    ) -> Result<Vec<f32>, String> {
        let out = match cfg.provider {
            EmbedderProvider::OnnxMultilingual => {
                #[cfg(test)]
                if self.use_mock {
                    return Ok(l2_normalize(test_hash_embed(query)));
                }
                self.ensure_onnx_ready().await?;
                let q = format!("query: {}", truncate_chars(query, MAX_ONNX_QUERY_CHARS));
                let this = self.clone();
                let vecs = tokio::task::spawn_blocking(move || this.embed_with_onnx(vec![q]))
                    .await
                    .map_err(|e| format!("ONNX worker failed: {e}"))??;
                vecs.into_iter()
                    .next()
                    .ok_or_else(|| "Empty ONNX embedding".to_string())?
            }
            EmbedderProvider::LocalHttp => {
                let vecs = self
                    .embed_with_http(cfg, &[query.to_string()])
                    .await?;
                vecs.into_iter()
                    .next()
                    .ok_or_else(|| "Empty HTTP embedding".to_string())?
            }
        };
        Ok(out)
    }

    fn touch_onnx(&self) {
        *self.onnx_last_used.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }

    fn embed_with_onnx(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
        for batch in length_sorted_batches(&texts, ONNX_BATCH_SIZE) {
            self.init_onnx()?;
            // Locked per batch, so searches can run between the batches of a long indexing job.
            let mut guard = self
                .onnx_model
                .lock()
                .map_err(|_| "ONNX lock poisoned".to_string())?;
            let model = guard
                .as_mut()
                .ok_or_else(|| "ONNX model not initialized".to_string())?;
            let refs: Vec<&str> = batch.iter().map(|&i| texts[i].as_str()).collect();
            let vecs = model
                .embed(refs, Some(ONNX_BATCH_SIZE))
                .map_err(|e| format!("ONNX embed failed: {e}"))?;
            if vecs.len() != batch.len() {
                return Err("ONNX returned an unexpected number of embeddings".to_string());
            }
            for (&i, v) in batch.iter().zip(vecs) {
                out[i] = l2_normalize(v);
            }
            self.touch_onnx();
        }
        Ok(out)
    }

    async fn embed_with_http(
        &self,
        cfg: &EmbedderConfig,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, String> {
        let url = cfg.endpoint_url.trim();
        if url.is_empty() {
            return Err("Local embedding endpoint URL is empty.".to_string());
        }
        if cfg.model_name.trim().is_empty() {
            return Err("Model name is required for Local Endpoint provider.".to_string());
        }
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|e| e.to_string())?;

        #[derive(Serialize)]
        struct Req<'a> {
            model: &'a str,
            input: &'a [String],
        }
        #[derive(Deserialize)]
        struct Item {
            embedding: Vec<f32>,
            #[serde(default)]
            index: usize,
        }
        #[derive(Deserialize)]
        struct Resp {
            data: Vec<Item>,
        }

        let mut req = client.post(url).json(&Req {
            model: cfg.model_name.trim(),
            input: texts,
        });
        if !cfg.api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.api_key.trim());
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("Embedding endpoint error ({url}): {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("Embedding endpoint returned {status}: {body}"));
        }
        let mut parsed: Resp = resp
            .json()
            .await
            .map_err(|e| format!("Invalid embedding response JSON: {e}"))?;
        parsed.data.sort_by_key(|d| d.index);
        Ok(parsed
            .data
            .into_iter()
            .map(|d| l2_normalize(d.embedding))
            .collect())
    }
}

/// Deterministic test-only vector helper (compiled strictly in unit tests, never in production).
#[cfg(test)]
pub fn test_hash_embed(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; 384];
    let lower = text.to_lowercase();
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_string())
        .collect();

    for (i, tok) in tokens.iter().enumerate() {
        add_test_feature(&mut vec, tok, 2.2);
        if i + 1 < tokens.len() {
            let bg = format!("{}_{}", tok, tokens[i + 1]);
            add_test_feature(&mut vec, &bg, 1.1);
        }
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            let padded = format!("<{tok}>");
            let pchars: Vec<char> = padded.chars().collect();
            for win in pchars.windows(3) {
                let tri: String = win.iter().collect();
                add_test_feature(&mut vec, &tri, 0.55);
            }
        }
    }
    vec
}

#[cfg(test)]
fn add_test_feature(vec: &mut [f32], feat: &str, weight: f32) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    feat.hash(&mut h);
    let raw = h.finish();
    let idx = (raw as usize) % vec.len();
    let sign = if ((raw >> 32) & 1) == 0 { 1.0f32 } else { -1.0f32 };
    vec[idx] += sign * weight;
}

pub fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

#[inline]
pub fn cosine_similarity_bytes(query: &[f32], blob: &[u8]) -> f32 {
    if blob.len() != query.len() * 4 || query.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (q, chunk) in query.iter().zip(blob.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += q * v;
    }
    sum
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn floats_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn bytes_to_floats(b: &[u8]) -> Vec<f32> {
    let n = b.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let arr = [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]];
        out.push(f32::from_le_bytes(arr));
    }
    out
}

#[cfg(test)]
mod resource_tests {
    use super::*;

    #[test]
    fn batches_are_small_length_sorted_and_cover_every_text() {
        let texts: Vec<String> = [900, 10, 500, 20, 700, 30, 40, 800, 50]
            .iter()
            .map(|n| "x".repeat(*n))
            .collect();
        let batches = length_sorted_batches(&texts, ONNX_BATCH_SIZE);
        assert!(batches.iter().all(|b| b.len() <= ONNX_BATCH_SIZE));
        let flat: Vec<usize> = batches.concat();
        assert!(flat.windows(2).all(|w| texts[w[0]].len() <= texts[w[1]].len()));
        let mut seen = flat;
        seen.sort_unstable();
        assert_eq!(seen, (0..texts.len()).collect::<Vec<_>>());
        assert!(length_sorted_batches(&[], ONNX_BATCH_SIZE).is_empty());
    }

    #[test]
    fn idle_model_is_unloaded_and_recent_one_is_kept() {
        let slot = Mutex::new(Some(1u8));
        let last_used = Mutex::new(Instant::now());
        assert!(!unload_if_idle(&slot, &last_used, Duration::from_secs(60)));
        assert!(slot.lock().unwrap().is_some());
        assert!(unload_if_idle(&slot, &last_used, Duration::ZERO));
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn thread_count_stays_within_the_cap() {
        assert!((1..=ONNX_MAX_THREADS).contains(&onnx_thread_count()));
    }
}
