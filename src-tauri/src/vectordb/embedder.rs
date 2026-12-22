use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const LOCAL_HASH_DIM: usize = 384;
pub const MAX_INDEX_FILE_BYTES: u64 = 2 * 1024 * 1024; // 2 MB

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EmbedderProvider {
    FastLocalHash,
    OnnxMultilingual,
    LocalHttp,
}

impl Default for EmbedderProvider {
    fn default() -> Self {
        // Instant zero-download startup; user can enable/download ONNX or point to oMLX/Ollama anytime.
        Self::FastLocalHash
    }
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
            provider: EmbedderProvider::FastLocalHash,
            endpoint_url: "http://127.0.0.1:8000/v1/embeddings".to_string(),
            model_name: "text-embedding-3-small".to_string(),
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
            EmbedderProvider::FastLocalHash => format!("fast-local-hash-{LOCAL_HASH_DIM}"),
            EmbedderProvider::OnnxMultilingual => "onnx-multilingual-e5-small-384".to_string(),
            EmbedderProvider::LocalHttp => {
                format!("http:{}:{}", self.endpoint_url.trim(), self.model_name.trim())
            }
        }
    }
}

#[derive(Clone)]
pub struct Embedder {
    onnx_cache_dir: PathBuf,
    onnx_model: Arc<Mutex<Option<TextEmbedding>>>,
}

impl Embedder {
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            onnx_cache_dir: models_dir,
            onnx_model: Arc::new(Mutex::new(None)),
        }
    }

    pub fn is_onnx_loaded(&self) -> bool {
        self.onnx_model
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    pub fn init_onnx(&self) -> Result<(), String> {
        std::fs::create_dir_all(&self.onnx_cache_dir).map_err(|e| e.to_string())?;
        let mut guard = self
            .onnx_model
            .lock()
            .map_err(|_| "ONNX lock poisoned".to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        let opts = TextInitOptions::new(EmbeddingModel::MultilingualE5Small)
            .with_cache_dir(self.onnx_cache_dir.clone())
            .with_show_download_progress(false);
        let model = TextEmbedding::try_new(opts)
            .map_err(|e| format!("Failed to initialize MultilingualE5Small ONNX model: {e}"))?;
        *guard = Some(model);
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
            EmbedderProvider::FastLocalHash => Ok(texts
                .iter()
                .map(|t| l2_normalize(fast_local_hash_embed(t)))
                .collect()),
            EmbedderProvider::OnnxMultilingual => {
                let prefixed: Vec<String> =
                    texts.iter().map(|t| format!("passage: {t}")).collect();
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
            EmbedderProvider::FastLocalHash => l2_normalize(fast_local_hash_embed(query)),
            EmbedderProvider::OnnxMultilingual => {
                let q = format!("query: {query}");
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

    fn embed_with_onnx(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        if !self.is_onnx_loaded() {
            self.init_onnx()?;
        }
        let mut guard = self
            .onnx_model
            .lock()
            .map_err(|_| "ONNX lock poisoned".to_string())?;
        let model = guard
            .as_mut()
            .ok_or_else(|| "ONNX model not initialized".to_string())?;
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let vecs = model
            .embed(refs, None)
            .map_err(|e| format!("ONNX embed failed: {e}"))?;
        Ok(vecs.into_iter().map(l2_normalize).collect())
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

/// Zero-download deterministic multilingual feature-hashing embedder (Unicode words + char trigrams).
pub fn fast_local_hash_embed(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; LOCAL_HASH_DIM];
    let lower = text.to_lowercase();
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_string())
        .collect();

    for (i, tok) in tokens.iter().enumerate() {
        // Word unigram (strong weight)
        add_feature(&mut vec, tok, 2.2);
        // Word bigram
        if i + 1 < tokens.len() {
            let bg = format!("{}_{}", tok, tokens[i + 1]);
            add_feature(&mut vec, &bg, 1.1);
        }
        // Character 3-grams for Turkish morphology / suffix tolerance
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            let padded = format!("<{tok}>");
            let pchars: Vec<char> = padded.chars().collect();
            for win in pchars.windows(3) {
                let tri: String = win.iter().collect();
                add_feature(&mut vec, &tri, 0.55);
            }
        }
    }
    vec
}

fn add_feature(vec: &mut [f32], feat: &str, weight: f32) {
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
