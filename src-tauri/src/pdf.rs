use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PdfExportResult {
    pub ok: bool,
    pub path: Option<String>,
    pub engine: Option<String>,
    pub bytes: Option<u64>,
    pub fallback_print: bool,
    pub message: Option<String>,
}

/// Export standalone light-theme A4 HTML into a real multi-page vector PDF.
///
/// Tier 1 (macOS / Windows / Linux): Headless Chrome / Edge / Chromium / Brave.
/// Tier 2 (macOS only): Bundled `marklens-pdf` WKWebView+NSPrintOperation helper.
/// Tier 3: Returns `fallback_print = true` so the UI invokes native print dialog.
pub fn export_html_to_pdf(html: &str, output_path: &Path) -> PdfExportResult {
    export_html_to_pdf_with_fonts(html, output_path, None)
}

pub fn export_html_to_pdf_with_fonts(
    html: &str,
    output_path: &Path,
    fonts_dir: Option<&Path>,
) -> PdfExportResult {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let prepared_html = if let Some(fd) = fonts_dir.filter(|p| p.is_dir()) {
        if let Ok(font_base_url) = url::Url::from_directory_path(fd) {
            let base = font_base_url.as_str().trim_end_matches('/');
            html.replace("url(./fonts/", &format!("url({base}/"))
                .replace("url(\"./fonts/", &format!("url(\"{base}/"))
                .replace("url('./fonts/", &format!("url('{base}/"))
        } else {
            html.to_string()
        }
    } else {
        html.to_string()
    };

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_html = std::env::temp_dir().join(format!("marklens-pdf-{nonce}.html"));
    if let Err(e) = std::fs::write(&tmp_html, prepared_html.as_bytes()) {
        return PdfExportResult {
            ok: false,
            path: None,
            engine: None,
            bytes: None,
            fallback_print: false,
            message: Some(format!("Failed to write temporary HTML: {e}")),
        };
    }

    // Tier 1: Headless Chromium-family browser (best pagination, Mermaid SVG & KaTeX quality)
    if let Some(browser) = find_chromium_binary() {
        let engine_name = browser
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chromium")
            .to_string();
        if let Ok(file_url) = url::Url::from_file_path(&tmp_html) {
            let out_str = output_path.to_string_lossy().to_string();
            for headless_flag in ["--headless=new", "--headless"] {
                let status = Command::new(&browser)
                    .arg(headless_flag)
                    .arg("--disable-gpu")
                    .arg("--no-pdf-header-footer")
                    .arg("--allow-file-access-from-files")
                    .arg("--disable-extensions")
                    .arg("--disable-background-networking")
                    .arg(format!("--print-to-pdf={out_str}"))
                    .arg(file_url.as_str())
                    .output();

                if let Ok(out) = status {
                    if out.status.success() && verify_pdf_file(output_path) {
                        let bytes = std::fs::metadata(output_path).map(|m| m.len()).ok();
                        let _ = std::fs::remove_file(&tmp_html);
                        return PdfExportResult {
                            ok: true,
                            path: Some(out_str),
                            engine: Some(engine_name),
                            bytes,
                            fallback_print: false,
                            message: None,
                        };
                    }
                }
            }
        }
    }

    // Tier 2: macOS bundled native WKWebView PDF helper (works with zero browsers installed)
    #[cfg(target_os = "macos")]
    if let Some(helper) = find_macos_pdf_helper() {
        let out_str = output_path.to_string_lossy().to_string();
        let res = Command::new(&helper)
            .arg(&tmp_html)
            .arg(output_path)
            .output();
        if let Ok(out) = res {
            if out.status.success() && verify_pdf_file(output_path) {
                let bytes = std::fs::metadata(output_path).map(|m| m.len()).ok();
                let _ = std::fs::remove_file(&tmp_html);
                return PdfExportResult {
                    ok: true,
                    path: Some(out_str),
                    engine: Some("wkwebview-native".to_string()),
                    bytes,
                    fallback_print: false,
                    message: None,
                };
            }
        }
    }

    let _ = std::fs::remove_file(&tmp_html);
    PdfExportResult {
        ok: false,
        path: None,
        engine: None,
        bytes: None,
        fallback_print: true,
        message: Some(
            "No headless PDF engine (Chrome/Edge/Chromium) found. Opening print dialog instead."
                .to_string(),
        ),
    }
}

pub fn verify_pdf_file(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    bytes.len() > 100 && bytes.starts_with(b"%PDF-")
}

fn find_chromium_binary() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ];
        for c in candidates {
            let p = PathBuf::from(c);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let mut candidates = Vec::new();
        for env_key in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
            if let Ok(base) = std::env::var(env_key) {
                candidates.push(PathBuf::from(&base).join(r"Microsoft\Edge\Application\msedge.exe"));
                candidates.push(PathBuf::from(&base).join(r"Google\Chrome\Application\chrome.exe"));
                candidates.push(
                    PathBuf::from(&base).join(r"BraveSoftware\Brave-Browser\Application\brave.exe"),
                );
            }
        }
        for p in candidates {
            if p.is_file() {
                return Some(p);
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for bin in [
            "google-chrome",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "brave-browser",
        ] {
            if let Ok(out) = Command::new("which").arg(bin).output() {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !s.is_empty() && Path::new(&s).is_file() {
                        return Some(PathBuf::from(s));
                    }
                }
            }
        }
    }

    None
}

#[cfg(target_os = "macos")]
fn find_macos_pdf_helper() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("marklens-pdf");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_real_multipage_a4_pdf() {
        let html = r##"<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page { size: A4; margin: 16mm; }
body { font-family: -apple-system, sans-serif; color: #1f2328; background: #fff; }
h1 { border-bottom: 1px solid #d8dee4; }
.page-break { page-break-before: always; }
</style></head><body>
<h1>MarkLens PDF Test</h1>
<p>Türkçe karakter testi: ğüşıöç ĞÜŞİÖÇ</p>
<svg width="220" height="50" viewBox="0 0 220 50"><rect x="2" y="2" width="216" height="46" rx="6" fill="#f6f8fa" stroke="#0969da"/><text x="110" y="30" text-anchor="middle" fill="#1f2328" font-size="14">Mermaid Vector OK</text></svg>
<div class="page-break"></div>
<h2>Sayfa 2</h2>
<p>Second page content verified.</p>
</body></html>"##;

        let fonts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../web/dist/fonts");
        let out = std::env::temp_dir().join("marklens-unit-test-export.pdf");
        let _ = std::fs::remove_file(&out);
        let res = export_html_to_pdf_with_fonts(html, &out, if fonts_dir.is_dir() { Some(&fonts_dir) } else { None });
        assert!(res.ok, "PDF export failed: {:?}", res);
        assert!(verify_pdf_file(&out), "Output is not a valid PDF");
        let size = std::fs::metadata(&out).unwrap().len();
        assert!(size > 10_000, "PDF unexpectedly small: {size} bytes");
        let _ = std::fs::remove_file(&out);
    }
}
