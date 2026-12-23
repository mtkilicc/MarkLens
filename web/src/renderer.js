import MarkdownIt from 'markdown-it';
import footnote from 'markdown-it-footnote';
import deflist from 'markdown-it-deflist';
import mark from 'markdown-it-mark';
import sub from 'markdown-it-sub';
import sup from 'markdown-it-sup';
import abbr from 'markdown-it-abbr';
import katex from 'katex';
import yaml from 'js-yaml';
import hljs from 'highlight.js/lib/core';

// Register common languages to keep bundle lean and fast
import bash from 'highlight.js/lib/languages/bash';
import c from 'highlight.js/lib/languages/c';
import cpp from 'highlight.js/lib/languages/cpp';
import csharp from 'highlight.js/lib/languages/csharp';
import css from 'highlight.js/lib/languages/css';
import diff from 'highlight.js/lib/languages/diff';
import dockerfile from 'highlight.js/lib/languages/dockerfile';
import go from 'highlight.js/lib/languages/go';
import graphql from 'highlight.js/lib/languages/graphql';
import http from 'highlight.js/lib/languages/http';
import ini from 'highlight.js/lib/languages/ini';
import java from 'highlight.js/lib/languages/java';
import javascript from 'highlight.js/lib/languages/javascript';
import json from 'highlight.js/lib/languages/json';
import kotlin from 'highlight.js/lib/languages/kotlin';
import lua from 'highlight.js/lib/languages/lua';
import makefile from 'highlight.js/lib/languages/makefile';
import markdown from 'highlight.js/lib/languages/markdown';
import objectivec from 'highlight.js/lib/languages/objectivec';
import perl from 'highlight.js/lib/languages/perl';
import php from 'highlight.js/lib/languages/php';
import plaintext from 'highlight.js/lib/languages/plaintext';
import powershell from 'highlight.js/lib/languages/powershell';
import python from 'highlight.js/lib/languages/python';
import ruby from 'highlight.js/lib/languages/ruby';
import rust from 'highlight.js/lib/languages/rust';
import sql from 'highlight.js/lib/languages/sql';
import swift from 'highlight.js/lib/languages/swift';
import typescript from 'highlight.js/lib/languages/typescript';
import xml from 'highlight.js/lib/languages/xml';
import yamlLang from 'highlight.js/lib/languages/yaml';

const LANGS = {
  bash, sh: bash, zsh: bash, shell: bash,
  c, h: c,
  cpp, cc: cpp, cxx: cpp, hpp: cpp,
  csharp, cs: csharp,
  css, scss: css,
  diff, patch: diff,
  dockerfile, docker: dockerfile,
  go, golang: go,
  graphql, gql: graphql,
  http,
  ini, toml: ini, conf: ini,
  java,
  javascript, js: javascript, jsx: javascript, mjs: javascript, cjs: javascript,
  json, jsonc: json,
  kotlin, kt: kotlin,
  lua,
  makefile, make: makefile,
  markdown, md: markdown,
  objectivec, objc: objectivec,
  perl, pl: perl,
  php,
  plaintext, text: plaintext, txt: plaintext,
  powershell, ps1: powershell,
  python, py: python,
  ruby, rb: ruby,
  rust, rs: rust,
  sql,
  swift,
  typescript, ts: typescript, tsx: typescript,
  xml, html: xml, svg: xml,
  yaml: yamlLang, yml: yamlLang,
};

for (const [name, mod] of Object.entries(LANGS)) {
  hljs.registerLanguage(name, mod);
}

// ---------- Helpers ----------

export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function fnv1aHash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export function encodeBase64Utf8(str) {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(str, 'utf8').toString('base64');
  }
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

export function decodeBase64Utf8(b64) {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(b64, 'base64').toString('utf8');
  }
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

export function slugify(text) {
  return String(text)
    .toLowerCase()
    .trim()
    .replace(/[^\p{L}\p{N}\s-]/gu, '')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-') || 'section';
}

// ---------- Frontmatter ----------

export function extractFrontmatter(raw) {
  const normalized = String(raw || '').replace(/\r\n/g, '\n');
  if (!normalized.startsWith('---\n')) {
    return { frontmatter: null, body: normalized, bodyStartLine: 0 };
  }
  const endIdx = normalized.indexOf('\n---\n', 3);
  const endIdxEof = endIdx === -1 && normalized.endsWith('\n---') ? normalized.length - 4 : -1;
  const closePos = endIdx !== -1 ? endIdx : endIdxEof;
  if (closePos === -1) {
    return { frontmatter: null, body: normalized, bodyStartLine: 0 };
  }
  const yamlText = normalized.slice(4, closePos);
  try {
    const parsed = yaml.load(yamlText);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const afterClose = endIdx !== -1 ? closePos + 5 : normalized.length;
      const body = normalized.slice(afterClose);
      const bodyStartLine = normalized.slice(0, afterClose).split('\n').length - 1;
      return { frontmatter: parsed, body, bodyStartLine };
    }
  } catch {
    // Invalid YAML: render as normal markdown
  }
  return { frontmatter: null, body: normalized, bodyStartLine: 0 };
}

function formatFrontmatterValue(v) {
  if (v instanceof Date && !Number.isNaN(v.getTime())) {
    const iso = v.toISOString();
    return iso.endsWith('T00:00:00.000Z') ? iso.slice(0, 10) : iso.slice(0, 16).replace('T', ' ');
  }
  return String(v);
}

function renderFrontmatterCard(fm) {
  if (!fm || Object.keys(fm).length === 0) return '';
  const tags = Array.isArray(fm.tags) ? fm.tags : (typeof fm.tags === 'string' ? [fm.tags] : []);
  const status = fm.status != null ? formatFrontmatterValue(fm.status) : null;
  const updated = fm.updated != null ? formatFrontmatterValue(fm.updated) : null;

  const summaryParts = [];
  if (status) {
    summaryParts.push(`<span class="fm-badge fm-status-${escapeHtml(status.toLowerCase())}">${escapeHtml(status)}</span>`);
  }
  if (updated) {
    summaryParts.push(`<span class="fm-meta">${escapeHtml(updated)}</span>`);
  }
  if (tags.length > 0) {
    summaryParts.push(
      tags.slice(0, 8).map((t) => `<span class="fm-tag">#${escapeHtml(formatFrontmatterValue(t))}</span>`).join('')
    );
  }

  const rows = Object.entries(fm).map(([k, v]) => {
    let valHtml;
    if (Array.isArray(v)) {
      valHtml = v.map((x) => `<span class="fm-chip">${escapeHtml(typeof x === 'object' && !(x instanceof Date) ? JSON.stringify(x) : formatFrontmatterValue(x))}</span>`).join(' ');
    } else if (v && typeof v === 'object' && !(v instanceof Date)) {
      valHtml = `<code>${escapeHtml(JSON.stringify(v))}</code>`;
    } else {
      valHtml = escapeHtml(formatFrontmatterValue(v));
    }
    return `<tr><th>${escapeHtml(k)}</th><td>${valHtml}</td></tr>`;
  }).join('');

  return `<details class="frontmatter-card" data-line="0">
  <summary><span class="fm-label">Metadata</span>${summaryParts.join('')}</summary>
  <table class="fm-table">${rows}</table>
</details>\n`;
}

// ---------- Custom markdown-it plugins ----------

function isValidMathDelim(state, pos) {
  const src = state.src;
  const max = state.posMax;
  const prevChar = pos > 0 ? src.charCodeAt(pos - 1) : -1;
  const nextChar = pos + 1 < max ? src.charCodeAt(pos + 1) : -1;
  const canOpen = nextChar !== 0x20 && nextChar !== 0x09 && nextChar !== 0x0a && nextChar !== 0x24 && nextChar !== -1;
  const canClose = prevChar !== 0x20 && prevChar !== 0x09 && prevChar !== 0x0a && prevChar !== 0x24 && prevChar !== -1 &&
    !(nextChar >= 0x30 && nextChar <= 0x39); // avoid matching closing $ before digit ($100)
  return { canOpen, canClose };
}

function katexInlineRule(state, silent) {
  if (state.src[state.pos] !== '$') return false;
  if (state.src[state.pos + 1] === '$') {
    const start = state.pos + 2;
    let match = start;
    while ((match = state.src.indexOf('$$', match)) !== -1) {
      let backslashes = 0;
      let b = match - 1;
      while (b >= 0 && state.src[b] === '\\') { backslashes++; b--; }
      if (backslashes % 2 === 1) { match += 2; continue; }
      const content = state.src.slice(start, match).trim();
      if (!content || content.includes('\n\n')) return false;
      if (!silent) {
        const token = state.push('math_inline', 'math', 0);
        token.markup = '$$';
        token.content = content;
      }
      state.pos = match + 2;
      return true;
    }
    return false;
  }
  const openCheck = isValidMathDelim(state, state.pos);
  if (!openCheck.canOpen) return false;

  const start = state.pos + 1;
  let match = start;
  while ((match = state.src.indexOf('$', match)) !== -1) {
    // Skip escaped \$
    let backslashes = 0;
    let b = match - 1;
    while (b >= 0 && state.src[b] === '\\') { backslashes++; b--; }
    if (backslashes % 2 === 1) { match++; continue; }

    // Reject multiline inline math with blank lines
    const content = state.src.slice(start, match);
    if (content.includes('\n\n')) return false;

    const closeCheck = isValidMathDelim(state, match);
    if (!closeCheck.canClose) { match++; continue; }

    // Avoid currency/shell pairs like "$100 and $200" (both start with digits and have spaces)
    if (/^\d/.test(content) && /\s/.test(content)) { match++; continue; }

    if (!silent && content.length > 0) {
      const token = state.push('math_inline', 'math', 0);
      token.markup = '$';
      token.content = content;
    }
    state.pos = match + 1;
    return true;
  }
  return false;
}

function katexBlockRule(state, startLine, endLine, silent) {
  let pos = state.bMarks[startLine] + state.tShift[startLine];
  let max = state.eMarks[startLine];
  if (pos + 2 > max) return false;
  if (state.src.slice(pos, pos + 2) !== '$$') return false;

  pos += 2;
  let firstLine = state.src.slice(pos, max);
  let nextLine = startLine;
  let found = false;
  let lastLine = '';

  if (silent) return true;

  if (firstLine.trim().endsWith('$$') && firstLine.trim().length >= 2) {
    firstLine = firstLine.trim().slice(0, -2);
    found = true;
  } else {
    while (!found && ++nextLine < endLine) {
      pos = state.bMarks[nextLine] + state.tShift[nextLine];
      max = state.eMarks[nextLine];
      if (pos < max && state.tShift[nextLine] < state.blkIndent) break;
      const line = state.src.slice(pos, max);
      if (line.trim().endsWith('$$')) {
        const idx = line.lastIndexOf('$$');
        lastLine = line.slice(0, idx);
        found = true;
      }
    }
  }

  state.line = nextLine + (found ? 1 : 0);
  const token = state.push('math_block', 'math', 0);
  token.block = true;
  token.content = (
    (firstLine && firstLine.trim() ? firstLine + '\n' : '') +
    (nextLine > startLine + 1 ? state.getLines(startLine + 1, nextLine, state.tShift[startLine], true) : '') +
    (lastLine && lastLine.trim() ? lastLine : '')
  ).trim();
  token.map = [startLine, state.line];
  token.markup = '$$';
  return true;
}

function katexPlugin(md) {
  md.inline.ruler.after('escape', 'math_inline', katexInlineRule);
  md.block.ruler.after('blockquote', 'math_block', katexBlockRule, { alt: ['paragraph', 'reference', 'blockquote', 'list'] });

  md.renderer.rules.math_inline = (tokens, idx) => {
    const tex = tokens[idx].content;
    try {
      return katex.renderToString(tex, { displayMode: false, throwOnError: false, strict: false, trust: false });
    } catch {
      return `<code class="katex-error">${escapeHtml(tex)}</code>`;
    }
  };
  md.renderer.rules.math_block = (tokens, idx) => {
    const tex = tokens[idx].content;
    const lineAttr = tokens[idx].attrGet('data-line');
    const dl = lineAttr != null ? ` data-line="${escapeHtml(lineAttr)}"` : '';
    try {
      const rendered = katex.renderToString(tex, { displayMode: true, throwOnError: false, strict: false, trust: false });
      return `<div class="katex-block"${dl}>${rendered}</div>\n`;
    } catch {
      return `<pre class="katex-error"${dl}>${escapeHtml(tex)}</pre>\n`;
    }
  };
}

function wikilinkRule(state, silent) {
  if (state.src.charCodeAt(state.pos) !== 0x5b || state.src.charCodeAt(state.pos + 1) !== 0x5b) {
    return false;
  }
  const end = state.src.indexOf(']]', state.pos + 2);
  if (end === -1) return false;
  const inner = state.src.slice(state.pos + 2, end).trim();
  if (!inner || inner.includes('\n') || inner.includes('[')) return false;

  if (!silent) {
    const pipeIdx = inner.indexOf('|');
    const target = (pipeIdx !== -1 ? inner.slice(0, pipeIdx) : inner).trim();
    const label = (pipeIdx !== -1 ? inner.slice(pipeIdx + 1) : target).trim();
    const tok = state.push('wikilink', 'a', 0);
    tok.content = label;
    tok.meta = { target };
  }
  state.pos = end + 2;
  return true;
}

function wikilinkPlugin(md) {
  md.inline.ruler.before('link', 'wikilink', wikilinkRule);
  md.renderer.rules.wikilink = (tokens, idx) => {
    const target = tokens[idx].meta?.target || '';
    const label = tokens[idx].content || target;
    return `<a href="#" class="wikilink" data-wikilink="${escapeHtml(target)}">${escapeHtml(label)}</a>`;
  };
}

const ALERT_TYPES = new Set(['NOTE', 'TIP', 'IMPORTANT', 'WARNING', 'CAUTION']);
const ALERT_TITLES = {
  NOTE: 'Note',
  TIP: 'Tip',
  IMPORTANT: 'Important',
  WARNING: 'Warning',
  CAUTION: 'Caution',
};

function githubAlertsPlugin(md) {
  md.core.ruler.after('block', 'github_alerts', (state) => {
    const tokens = state.tokens;
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i].type !== 'blockquote_open') continue;
      // Find immediate first inline token inside this blockquote
      const openTok = tokens[i];
      if (i + 2 < tokens.length && tokens[i + 1].type === 'paragraph_open' && tokens[i + 2].type === 'inline') {
        const inlineTok = tokens[i + 2];
        const m = inlineTok.content.match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*(\n|$)/i);
        if (m) {
          const kind = m[1].toUpperCase();
          if (ALERT_TYPES.has(kind)) {
            openTok.type = 'alert_open';
            openTok.tag = 'div';
            openTok.meta = { kind };
            // Strip marker from inline content and first child
            inlineTok.content = inlineTok.content.slice(m[0].length);
            if (inlineTok.children && inlineTok.children.length > 0) {
              inlineTok.children[0].content = inlineTok.children[0].content.replace(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*/i, '');
              // Remove leading softbreak if marker was on its own line
              if (inlineTok.children[0].content === '' && inlineTok.children[1]?.type === 'softbreak') {
                inlineTok.children.splice(0, 2);
              }
            }
            // Find matching blockquote_close
            let depth = 1;
            for (let j = i + 1; j < tokens.length; j++) {
              if (tokens[j].type === 'blockquote_open') depth++;
              else if (tokens[j].type === 'blockquote_close') {
                depth--;
                if (depth === 0) {
                  tokens[j].type = 'alert_close';
                  tokens[j].tag = 'div';
                  break;
                }
              }
            }
          }
        }
      }
    }
  });

  md.renderer.rules.alert_open = (tokens, idx) => {
    const kind = tokens[idx].meta?.kind || 'NOTE';
    const lineAttr = tokens[idx].attrGet('data-line');
    const dl = lineAttr != null ? ` data-line="${escapeHtml(lineAttr)}"` : '';
    return `<div class="markdown-alert markdown-alert-${kind.toLowerCase()}"${dl}>\n<p class="markdown-alert-title">${ALERT_TITLES[kind]}</p>\n`;
  };
  md.renderer.rules.alert_close = () => '</div>\n';
}

function taskListPlugin(md, getOffset) {
  md.core.ruler.after('inline', 'task_list', (state) => {
    const tokens = state.tokens;
    for (let i = 2; i < tokens.length; i++) {
      if (
        tokens[i].type === 'inline' &&
        tokens[i - 1].type === 'paragraph_open' &&
        tokens[i - 2].type === 'list_item_open'
      ) {
        const inlineTok = tokens[i];
        const m = inlineTok.content.match(/^\[([ xX])\][ \t]+/);
        if (!m) continue;
        const checked = m[1].toLowerCase() === 'x';
        const lineNum = (tokens[i - 2].map ? tokens[i - 2].map[0] : 0) + getOffset();

        // Mark list item and parent list
        tokens[i - 2].attrJoin('class', 'task-list-item');
        for (let k = i - 3; k >= 0; k--) {
          if (tokens[k].type === 'bullet_list_open' || tokens[k].type === 'ordered_list_open') {
            tokens[k].attrJoin('class', 'task-list');
            break;
          }
        }

        // Remove "[ ] " or "[x] " from content and insert checkbox token
        inlineTok.content = inlineTok.content.slice(m[0].length);
        if (inlineTok.children && inlineTok.children.length > 0) {
          const first = inlineTok.children[0];
          if (first.type === 'text') {
            first.content = first.content.replace(/^\[([ xX])\][ \t]+/, '');
          }
          const cbTok = new state.Token('task_checkbox', 'input', 0);
          cbTok.meta = { checked, line: lineNum };
          inlineTok.children.unshift(cbTok);
        }
      }
    }
  });

  md.renderer.rules.task_checkbox = (tokens, idx) => {
    const { checked, line } = tokens[idx].meta;
    return `<input type="checkbox" class="task-list-item-checkbox" data-task-line="${line}"${checked ? ' checked' : ''}>`;
  };
}

// ---------- MarkdownIt Factory ----------

function createMarkdownRenderer() {
  let lineOffset = 0;
  let headings = [];
  let slugCounts = new Map();
  let mermaidBlocks = [];

  const md = new MarkdownIt({
    html: true,
    linkify: true,
    typographer: false,
    breaks: false,
  });

  md.use(footnote);
  md.use(deflist);
  md.use(mark);
  md.use(sub);
  md.use(sup);
  md.use(abbr);
  md.use(katexPlugin);
  md.use(wikilinkPlugin);
  md.use(githubAlertsPlugin);
  md.use(taskListPlugin, () => lineOffset);

  // Inject data-line on block tokens and collect headings
  md.core.ruler.push('line_numbers_and_toc', (state) => {
    headings = [];
    slugCounts = new Map();
    const tokens = state.tokens;
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.map && (tok.nesting === 1 || tok.type === 'fence' || tok.type === 'code_block' || tok.type === 'hr' || tok.type === 'math_block' || tok.type === 'html_block')) {
        const line = tok.map[0] + lineOffset;
        tok.attrSet('data-line', String(line));
      }
      if (tok.type === 'heading_open') {
        const level = Number(tok.tag.slice(1));
        const inlineTok = tokens[i + 1];
        const plainText = inlineTok?.children?.length
          ? inlineTok.children
              .filter((c) => c.type === 'text' || c.type === 'code_inline' || c.type === 'math_inline')
              .map((c) => c.content)
              .join('')
              .trim()
          : '';
        const text = plainText || (inlineTok ? inlineTok.content : '');
        const base = slugify(text);
        const count = slugCounts.get(base) || 0;
        slugCounts.set(base, count + 1);
        const id = count === 0 ? base : `${base}-${count}`;
        tok.attrSet('id', id);
        const line = (tok.map ? tok.map[0] : 0) + lineOffset;
        headings.push({ level, text, id, line });
      }
    }
  });

  // Override fenced code blocks (Mermaid + highlight.js + copy button)
  const defaultFence = md.renderer.rules.fence;
  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const tok = tokens[idx];
    const info = tok.info ? tok.info.trim() : '';
    const lang = info.split(/\s+/)[0].toLowerCase();
    const lineAttr = tok.attrGet('data-line');
    const dl = lineAttr != null ? ` data-line="${escapeHtml(lineAttr)}"` : '';
    const rawCode = tok.content;

    if (lang === 'mermaid') {
      const hash = fnv1aHash(rawCode.trim());
      const b64 = encodeBase64Utf8(rawCode.trim());
      mermaidBlocks.push({ hash, source: rawCode.trim() });
      return `<div class="mermaid-block"${dl} data-mermaid-hash="${hash}" data-mermaid-src="${b64}">
  <div class="mermaid-placeholder">Rendering diagram…</div>
</div>\n`;
    }

    let highlighted;
    let displayLang = lang || 'text';
    if (lang && hljs.getLanguage(lang)) {
      try {
        highlighted = hljs.highlight(rawCode, { language: lang, ignoreIllegals: true }).value;
      } catch {
        highlighted = escapeHtml(rawCode);
      }
    } else if (!lang && rawCode.trim().length > 0) {
      try {
        const auto = hljs.highlightAuto(rawCode.slice(0, 4000));
        highlighted = auto.value;
        displayLang = auto.language || 'text';
      } catch {
        highlighted = escapeHtml(rawCode);
      }
    } else {
      highlighted = escapeHtml(rawCode);
    }

    const codeB64 = encodeBase64Utf8(rawCode);
    return `<div class="code-block-wrapper"${dl}>
  <div class="code-block-header">
    <span class="code-lang">${escapeHtml(displayLang)}</span>
    <button type="button" class="copy-code-btn" data-code-b64="${codeB64}" title="Copy code">Copy</button>
  </div>
  <pre><code class="hljs language-${escapeHtml(displayLang)}">${highlighted}</code></pre>
</div>\n`;
  };

  // Override image renderer to rewrite local paths via mdlocal:// (or mdlocal.localhost on Windows)
  const isWin = typeof navigator !== 'undefined' && /Win/i.test(navigator.userAgent);
  const localPrefix = isWin ? 'http://mdlocal.localhost/file?path=' : 'mdlocal://file?path=';
  const defaultImage = md.renderer.rules.image || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
  md.renderer.rules.image = (tokens, idx, options, env, self) => {
    const tok = tokens[idx];
    const src = tok.attrGet('src') || '';
    if (src && !/^(https?:|data:|mdlocal:)/i.test(src)) {
      tok.attrSet('data-orig-src', src);
      tok.attrSet('src', `${localPrefix}${encodeURIComponent(src)}`);
    }
    return defaultImage(tokens, idx, options, env, self);
  };

  return {
    render(body, offset) {
      lineOffset = offset;
      mermaidBlocks = [];
      const html = md.render(body);
      return { html, headings: [...headings], mermaidBlocks: [...mermaidBlocks] };
    },
  };
}

const sharedMd = createMarkdownRenderer();

// ---------- DOMPurify configuration ----------

function configureSanitizer(purify) {
  if (purify.__marklensConfigured) return purify;

  purify.addHook('uponSanitizeElement', (node) => {
    if (node.tagName === 'INPUT') {
      const type = (node.getAttribute('type') || '').toLowerCase();
      if (type !== 'checkbox') {
        node.remove();
      }
    }
  });

  purify.addHook('afterSanitizeAttributes', (node) => {
    // Disallow dangerous URI schemes in href/src
    for (const attr of ['href', 'src']) {
      if (node.hasAttribute(attr)) {
        const val = (node.getAttribute(attr) || '').trim();
        if (/^(javascript|vbscript):/i.test(val)) {
          node.removeAttribute(attr);
        }
        if (attr === 'src' && node.tagName === 'IMG' && val && !/^(https?:|data:image\/|mdlocal:\/\/file\?)/i.test(val)) {
          node.setAttribute('data-orig-src', val);
          node.setAttribute('src', `mdlocal://file?path=${encodeURIComponent(val)}`);
        }
      }
    }
    // Strip untrusted styles on raw HTML? Keep KaTeX inline styles (math positioning needs them)
    if (node.tagName === 'INPUT') {
      node.setAttribute('type', 'checkbox');
    }
  });

  purify.__marklensConfigured = true;
  return purify;
}

const PURIFY_CONFIG = {
  USE_PROFILES: { html: true, svg: true, mathMl: true },
  FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form', 'textarea', 'select', 'style', 'link', 'meta', 'base'],
  FORBID_ATTR: ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onblur', 'onsubmit', 'onanimationstart', 'formaction'],
  ADD_TAGS: ['input', 'details', 'summary', 'mark', 'sub', 'sup', 'abbr', 'dl', 'dt', 'dd'],
  ADD_ATTR: [
    'data-line', 'data-task-line', 'data-wikilink', 'data-mermaid-hash', 'data-mermaid-src',
    'data-code-b64', 'data-orig-src', 'checked', 'type', 'open', 'id', 'class', 'target', 'rel', 'title',
  ],
  ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto|file|mdlocal):|[^a-z]|[a-z+.-]+(?:[^a-z+.\-:]|$))/i,
};

// ---------- Public API ----------

const MERMAID_PURIFY_CONFIG = {
  USE_PROFILES: { svg: true, svgFilters: true, html: true },
  ADD_TAGS: ['foreignObject', 'style'],
  HTML_INTEGRATION_POINTS: { foreignobject: true },
  FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form'],
  FORBID_ATTR: ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onblur', 'onsubmit', 'onanimationstart'],
  ADD_ATTR: [
    'xmlns', 'style', 'class', 'transform', 'viewBox', 'preserveAspectRatio',
    'marker-end', 'marker-start', 'dominant-baseline', 'text-anchor', 'dx', 'dy',
    'data-look', 'aria-roledescription', 'role',
  ],
};

/**
 * Sanitize Mermaid v11 rendered SVG while preserving <foreignObject> labels and <style> rules.
 */
export function sanitizeMermaidSvg(svg, purify) {
  if (!purify) return String(svg || '');
  const clean = purify.sanitize(String(svg || ''), MERMAID_PURIFY_CONFIG);
  // Ensure clean responsive scaling inside container
  return clean.replace(/<svg\b([^>]*)>/i, (full, attrs) => {
    if (/style\s*=/i.test(attrs)) {
      return `<svg${attrs.replace(/style\s*=\s*"([^"]*)"/i, (_, s) => `style="${s}; max-width: 100%; height: auto;"`)}>`;
    }
    return `<svg${attrs} style="max-width: 100%; height: auto;">`;
  });
}

export function renderMarkdown(raw, options = {}) {
  const { DOMPurify: injectedPurify } = options;
  const purify = injectedPurify ? configureSanitizer(injectedPurify) : null;

  const { frontmatter, body, bodyStartLine } = extractFrontmatter(raw);
  const { html: rawBodyHtml, headings, mermaidBlocks } = sharedMd.render(body, bodyStartLine);
  const fmHtml = frontmatter ? renderFrontmatterCard(frontmatter) : '';
  const combined = fmHtml + rawBodyHtml;

  const html = purify ? purify.sanitize(combined, PURIFY_CONFIG) : combined;
  return { html, frontmatter, headings, mermaidBlocks, bodyStartLine };
}

function toFileUrl(absPath) {
  let normalized = String(absPath).replace(/\\/g, '/');
  if (/^[A-Za-z]:\//.test(normalized)) {
    return `file:///${normalized.split('/').map((s, i) => (i === 0 ? s : encodeURIComponent(s))).join('/')}`;
  }
  return `file://${normalized.split('/').map((s) => encodeURIComponent(s)).join('/')}`;
}

function joinPosix(baseDir, relPath) {
  const baseParts = String(baseDir).replace(/\\/g, '/').replace(/\/+$/, '').split('/');
  const relParts = String(relPath).replace(/\\/g, '/').split('/');
  for (const seg of relParts) {
    if (!seg || seg === '.') continue;
    if (seg === '..') {
      if (baseParts.length > 1) baseParts.pop();
    } else {
      baseParts.push(seg);
    }
  }
  return baseParts.join('/');
}

/**
 * Build a self-contained, forced-light A4 HTML document suitable for headless PDF printing.
 * Strips editor/toolbar/copy buttons and rewrites mdlocal:// images & KaTeX font paths to file:// URLs.
 */
export function buildStandalonePdfHtml({
  title = 'MarkLens Document',
  renderedHtml = '',
  stylesCss = '',
  docBaseDir = '',
  katexFontBaseUrl = '',
} = {}) {
  // 1. Rewrite mdlocal:// and http://mdlocal.localhost image srcs to real file:// URLs
  let bodyHtml = String(renderedHtml).replace(
    /<img\b([^>]*)>/gi,
    (full, attrs) => {
      const origMatch = attrs.match(/data-orig-src\s*=\s*"([^"]*)"/i);
      const srcMatch = attrs.match(/src\s*=\s*"([^"]*)"/i);
      let resolvedPath = null;
      if (origMatch) {
        resolvedPath = origMatch[1].replace(/&amp;/g, '&');
      } else if (srcMatch) {
        const s = srcMatch[1];
        const m = s.match(/^(?:mdlocal:\/\/|http:\/\/mdlocal\.localhost\/)file\?path=([^"&]+)/i);
        if (m) resolvedPath = decodeURIComponent(m[1]);
      }
      if (!resolvedPath) return full;
      if (/^(https?:|data:|file:)/i.test(resolvedPath)) return full;
      const abs = (resolvedPath.startsWith('/') || /^[A-Za-z]:[\\/]/.test(resolvedPath))
        ? resolvedPath
        : (docBaseDir ? joinPosix(docBaseDir, resolvedPath) : resolvedPath);
      const fileUrl = toFileUrl(abs);
      if (srcMatch) {
        return `<img${attrs.replace(/src\s*=\s*"[^"]*"/i, `src="${fileUrl}"`)}>`;
      }
      return full;
    }
  );

  // 2. Strip interactive copy buttons from code blocks
  bodyHtml = bodyHtml.replace(/<button[^>]*class="[^"]*copy-code-btn[^"]*"[^>]*>[\s\S]*?<\/button>/gi, '');

  // 3. Open frontmatter card neatly or keep collapsed? Keep clean summary visible
  // 4. Rewrite KaTeX relative font URLs if provided
  let css = String(stylesCss || '');
  if (katexFontBaseUrl) {
    css = css.replace(/url\((['"]?)\.?\/fonts\//g, `url($1${katexFontBaseUrl.replace(/\/+$/, '')}/`);
  }

  const pdfCss = `
@page {
  size: A4;
  margin: 16mm 16mm 18mm 16mm;
}
html, body {
  background: #ffffff !important;
  color: #1f2328 !important;
  height: auto !important;
  width: auto !important;
  overflow: visible !important;
  margin: 0 !important;
  padding: 0 !important;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", "Helvetica Neue", sans-serif;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.markdown-body.pdf-document {
  max-width: none !important;
  padding: 0 !important;
  margin: 0 !important;
  font-size: 10.5pt !important;
  line-height: 1.6 !important;
  color: #1f2328 !important;
  background: #ffffff !important;
}
.markdown-body.pdf-document h1,
.markdown-body.pdf-document h2,
.markdown-body.pdf-document h3,
.markdown-body.pdf-document h4 {
  break-after: avoid;
  page-break-after: avoid;
}
.markdown-body.pdf-document pre,
.markdown-body.pdf-document .code-block-wrapper,
.markdown-body.pdf-document .mermaid-block,
.markdown-body.pdf-document .markdown-alert,
.markdown-body.pdf-document .frontmatter-card,
.markdown-body.pdf-document .katex-block,
.markdown-body.pdf-document table {
  break-inside: avoid;
  page-break-inside: avoid;
}
.markdown-body.pdf-document table {
  display: table !important;
  width: 100% !important;
}
.markdown-body.pdf-document .copy-code-btn {
  display: none !important;
}
.markdown-body.pdf-document .mermaid-block svg {
  max-width: 100% !important;
  height: auto !important;
}
.page-break {
  page-break-before: always;
  break-before: page;
}
`;

  return `<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <title>${escapeHtml(title)}</title>
  <style>${css}\n${pdfCss}</style>
</head>
<body>
  <article class="markdown-body pdf-document">${bodyHtml}</article>
</body>
</html>`;
}
