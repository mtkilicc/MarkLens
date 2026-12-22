import esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, 'dist');
const fontsDir = path.join(distDir, 'fonts');
const nmDir = path.join(__dirname, 'node_modules');

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(fontsDir, { recursive: true });

// 1. Bundle JS (CodeMirror 6 + markdown-it + KaTeX + highlight.js + DOMPurify + js-yaml)
await esbuild.build({
  entryPoints: [path.join(__dirname, 'src/main.js')],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['safari17'],
  outfile: path.join(distDir, 'app.js'),
  logLevel: 'warning',
});

// 2. Scope highlight.js light & dark themes cleanly
function scopeCss(css, selector) {
  // Wrap declarations in @layer/nesting-friendly CSS supported by Safari 17+
  return `${selector} {\n${css}\n}\n`;
}

const katexCss = fs.readFileSync(path.join(nmDir, 'katex/dist/katex.min.css'), 'utf8')
  .replace(/url\(fonts\//g, 'url(./fonts/');
const hljsLight = fs.readFileSync(path.join(nmDir, 'highlight.js/styles/github.min.css'), 'utf8');
const hljsDark = fs.readFileSync(path.join(nmDir, 'highlight.js/styles/github-dark.min.css'), 'utf8');
const appStyles = fs.readFileSync(path.join(__dirname, 'src/styles.css'), 'utf8');

const combinedCss = [
  '/* KaTeX */\n', katexCss,
  '\n/* highlight.js light (also forced in A4 preview & exported PDF) */\n',
  scopeCss(hljsLight, 'html[data-theme="light"] .markdown-body, .app.a4-mode .markdown-body, .markdown-body.pdf-document'),
  '\n/* highlight.js dark */\n',
  scopeCss(hljsDark, 'html[data-theme="dark"] .app:not(.a4-mode) .markdown-body'),
  '\n/* MarkLens styles */\n', appStyles,
].join('\n');

fs.writeFileSync(path.join(distDir, 'app.css'), combinedCss, 'utf8');

// 3. Copy KaTeX woff2 fonts only (Safari 17+ needs only woff2, keeps bundle lean)
const katexFontsSrc = path.join(nmDir, 'katex/dist/fonts');
for (const file of fs.readdirSync(katexFontsSrc)) {
  if (file.endsWith('.woff2')) {
    fs.copyFileSync(path.join(katexFontsSrc, file), path.join(fontsDir, file));
  }
}

// 4. Copy Mermaid standalone offline bundle
fs.copyFileSync(
  path.join(nmDir, 'mermaid/dist/mermaid.min.js'),
  path.join(distDir, 'mermaid.min.js'),
);

// 5. Copy index.html
fs.copyFileSync(path.join(__dirname, 'src/index.html'), path.join(distDir, 'index.html'));

// Report sizes
let total = 0;
function walk(d) {
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    const fp = path.join(d, e.name);
    if (e.isDirectory()) walk(fp);
    else total += fs.statSync(fp).size;
  }
}
walk(distDir);
console.log(`Built web/dist (${(total / 1024 / 1024).toFixed(2)} MB total)`);
