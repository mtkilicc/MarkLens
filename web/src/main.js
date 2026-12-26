import DOMPurify from 'dompurify';
import { renderMarkdown, decodeBase64Utf8, buildStandalonePdfHtml, sanitizeMermaidSvg } from './renderer.js';
import { createEditor } from './editor.js';
import { SEARCH_PAGE_SIZE, takeNewResults } from './search-pages.js';
import { editName, enableRowDrag, folderName, openContextMenu, remapPath, renameSelectionEnd } from './file-tree.js';
import {
  isTauri,
  invoke,
  listen,
  openFileDialog,
  openFolderDialog,
  saveFileDialog,
  openPathWithOS,
} from './bridge.js';

// ---------- State ----------
const state = {
  mode: 'split',            // 'edit' | 'split' | 'view'
  a4Mode: false,
  themePref: 'system',      // 'system' | 'light' | 'dark'
  effectiveTheme: 'light',
  sidebarOpen: false,
  sidebarTab: 'toc',
  scrollSync: true,
  scrollOwner: null,
  scrollOwnerTimer: null,
  suppressEditScrollUntil: 0,
  suppressViewScrollUntil: 0,
  zoom: 1.0,
  filePath: '',
  baseDir: '',
  title: 'Untitled.md',
  dirty: false,
  lastRenderTimer: null,
  isSyncingScroll: false,
  mermaidCache: new Map(),  // `${hash}:${theme}` -> svg string
  mermaidSeq: 0,
  lbScale: 1.0,
  headings: [],
  pendingExternalContent: null,
  historyBack: [],
  historyForward: [],
  homeDir: '',
  vecStatus: null,
  vecSettingsUserToggled: false,
  vecExpandedRulePath: '',
  vecScope: '',
  vecCustomFolder: '',
  vecSearchMode: 'hybrid',
  vecIndexing: false,
  vecLastSignature: '',
  vecSyncedSignature: '', // state of the index the open results were last matched against
  vecSearchSeq: 0,
  vecRuleDirty: false,
  explorerRoot: '',
  explorerFilter: '',
  explorerNotice: '',
  explorerRenderSeq: 0,
  explorerSelected: '',     // path of the row that has the keyboard focus
  expandedFolders: new Set(),
  dirCache: new Map(),
  dirTruncated: new Set(),
};

// ---------- DOM refs ----------
const appEl = document.getElementById('app');
const paneEdit = document.getElementById('pane-edit');
const paneView = document.getElementById('pane-view');
const previewEl = document.getElementById('preview');
const dividerEl = document.getElementById('divider');
const docTitleEl = document.getElementById('doc-title');
const dirtyDotEl = document.getElementById('dirty-dot');
const statusPathEl = document.getElementById('status-path');
const statusVecEl = document.getElementById('status-vec');
const statusStatsEl = document.getElementById('status-stats');
const statusZoomEl = document.getElementById('status-zoom');
const statusThemeEl = document.getElementById('status-theme');
const sidebarTocEl = document.getElementById('sidebar-toc');
const sidebarFilesEl = document.getElementById('sidebar-files');
const sidebarSearchEl = document.getElementById('sidebar-search');
const sidebarRelatedEl = document.getElementById('sidebar-related');
const externalBannerEl = document.getElementById('external-banner');
const toastEl = document.getElementById('toast');
const toastMsgEl = document.getElementById('toast-msg');
const toastActionsEl = document.getElementById('toast-actions');
const lightboxEl = document.getElementById('lightbox');
const lightboxContentEl = document.getElementById('lightbox-content');
const btnBack = document.getElementById('btn-back');
const btnForward = document.getElementById('btn-forward');
const btnSync = document.getElementById('btn-sync');
const btnA4 = document.getElementById('btn-a4');
const btnTheme = document.getElementById('btn-theme');

// Explorer DOM refs
const explorerBreadcrumbsEl = document.getElementById('explorer-breadcrumbs');
const explorerFilterEl = document.getElementById('explorer-filter');
const btnExplorerFilterClear = document.getElementById('btn-explorer-filter-clear');
const explorerNoticeEl = document.getElementById('explorer-notice');
const explorerTreeEl = document.getElementById('explorer-tree');
const btnExplorerUp = document.getElementById('btn-explorer-up');
const btnExplorerExpandAll = document.getElementById('btn-explorer-expand-all');
const btnExplorerCollapseAll = document.getElementById('btn-explorer-collapse-all');
const btnExplorerLocate = document.getElementById('btn-explorer-locate');
const btnExplorerPick = document.getElementById('btn-explorer-pick');
const btnExplorerRefresh = document.getElementById('btn-explorer-refresh');
const btnExplorerNewNote = document.getElementById('btn-explorer-new-note');
const btnExplorerNewFolder = document.getElementById('btn-explorer-new-folder');

// Vector DB DOM refs
const vecQueryEl = document.getElementById('vec-query');
const vecScopeEl = document.getElementById('vec-scope');
const btnVecScopePick = document.getElementById('btn-vec-scope-pick');
const btnVecScopeClear = document.getElementById('btn-vec-scope-clear');
const vecDbSizeEl = document.getElementById('vec-db-size');
const btnVecCompact = document.getElementById('btn-vec-compact');
const vecStaleBannerEl = document.getElementById('vec-stale-banner');
const btnVecReindex = document.getElementById('btn-vec-reindex');
const btnVecClear = document.getElementById('btn-vec-clear');
const vecResultsMetaEl = document.getElementById('vec-results-meta');
const vecResultsEl = document.getElementById('vec-results');
const vecSettingsEl = document.getElementById('vec-settings');
const vecCountBadgeEl = document.getElementById('vec-count-badge');
const vecFoldersEl = document.getElementById('vec-folders');
const vecProgressEl = document.getElementById('vec-progress');
const vecProgressBarEl = document.getElementById('vec-progress-bar');
const vecProgressTextEl = document.getElementById('vec-progress-text');
const vecProviderEl = document.getElementById('vec-provider');
const vecExtensionsEl = document.getElementById('vec-extensions');
const vecExcludeExtsEl = document.getElementById('vec-exclude-exts');
const vecExcludePatternsEl = document.getElementById('vec-exclude-patterns');
const vecOnnxBoxEl = document.getElementById('vec-onnx-box');
const vecHttpBoxEl = document.getElementById('vec-http-box');
const vecEndpointEl = document.getElementById('vec-endpoint');
const vecModelEl = document.getElementById('vec-model');
const vecApiKeyEl = document.getElementById('vec-apikey');
const vecRelatedListEl = document.getElementById('vec-related-list');

// ---------- Theme ----------
const mediaDark = window.matchMedia('(prefers-color-scheme: dark)');

function computeEffectiveTheme() {
  if (state.themePref === 'light' || state.themePref === 'dark') return state.themePref;
  return mediaDark.matches ? 'dark' : 'light';
}

function applyTheme() {
  const next = computeEffectiveTheme();
  const changed = next !== state.effectiveTheme;
  state.effectiveTheme = next;
  document.documentElement.setAttribute('data-theme', next);
  editor.setTheme(next);
  statusThemeEl.textContent = state.themePref === 'system' ? `System (${next === 'dark' ? 'Dark' : 'Light'})` : (state.themePref === 'dark' ? 'Dark' : 'Light');
  if (btnTheme) {
    btnTheme.textContent = next === 'dark' ? '☀' : '☾';
    btnTheme.title = next === 'dark'
      ? 'Switch to Light Mode (⇧⌘T · ⌥Click: System)'
      : 'Switch to Dark Mode (⇧⌘T · ⌥Click: System)';
  }
  if (changed && window.mermaid) renderMermaidBlocks();
}

mediaDark.addEventListener('change', () => {
  if (state.themePref === 'system') applyTheme();
});

// ---------- Toast ----------
let toastTimer = null;
/** `actions` are the buttons, as `[label, run]`. `title` is what the message shows on hover. */
function showToast(msg, actions = [], title = '') {
  toastMsgEl.textContent = msg;
  toastMsgEl.title = title;
  toastActionsEl.replaceChildren(...actions.map(([label, run]) => {
    const button = document.createElement('button');
    button.className = 'toast-action';
    button.textContent = label;
    button.onclick = () => {
      toastEl.classList.add('hidden');
      run();
    };
    return button;
  }));
  toastEl.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add('hidden'), actions.length ? 5000 : 1900);
}

// ---------- Editor ----------
const editor = createEditor(paneEdit, {
  theme: computeEffectiveTheme(),
  onChange(text) {
    state.dirty = true;
    updateDirtyUI();
    updateStats(text);
    scheduleRender(text);
  },
  onScroll() {
    scheduleTocActiveSync();
    if (!state.scrollSync || state.mode !== 'split') return;
    syncViewToEditor();
  },
});

function updateDirtyUI() {
  dirtyDotEl.classList.toggle('hidden', !state.dirty);
  document.title = `${state.dirty ? '● ' : ''}${state.title} — MarkLens`;
}

function updateHistoryUI() {
  btnBack.disabled = state.historyBack.length === 0;
  btnForward.disabled = state.historyForward.length === 0;
}

function updateStats(text) {
  const trimmed = text.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  const lines = text ? text.split('\n').length : 1;
  statusStatsEl.textContent = `${words} words · ${lines} lines`;
}

function renderEmptyMessage(container, message) {
  if (!container) return;
  const el = document.createElement('div');
  el.className = 'vec-empty';
  el.textContent = String(message ?? '');
  container.replaceChildren(el);
}

/** Asks a yes/no question. In the desktop app `window.confirm` is replaced by one that returns a promise. */
async function ask(question) {
  return (await window.confirm(question)) === true;
}

async function confirmDiscardIfDirty(actionLabel = 'leave this document') {
  if (!state.dirty) return true;
  return ask(`You have unsaved changes in "${state.title || 'Untitled.md'}". Discard changes and ${actionLabel}?`);
}

// ---------- Document Load / Save / Navigate ----------
async function openDocumentPath(path, { pushHistory = true, jumpToLine = null, force = false } = {}) {
  if (!isTauri()) return;
  if (!force && !(await confirmDiscardIfDirty('open another file'))) return;
  try {
    const res = await invoke('read_markdown_file', { path });
    if (pushHistory && state.filePath && state.filePath !== res.path) {
      state.historyBack.push(state.filePath);
      state.historyForward = [];
    }
    state.filePath = res.path;
    state.baseDir = res.baseDir;
    state.title = res.name;
    state.dirty = false;
    state.pendingExternalContent = null;
    externalBannerEl.classList.add('hidden');
    docTitleEl.textContent = res.name;
    statusPathEl.textContent = res.path;
    updateDirtyUI();
    updateHistoryUI();
    editor.setContent(res.content, { preserveView: false });
    updateStats(res.content);
    doRender(res.content);

    // Reset preview scroll position cleanly when loading a new document
    const resetUntil = performance.now() + 180;
    state.suppressViewScrollUntil = resetUntil;
    state.suppressEditScrollUntil = resetUntil;
    paneView.scrollTop = 0;

    // Keep explorerRoot pinned when opening files inside it; expand ancestors cleanly
    if (!state.explorerRoot || !isPathInside(res.path, state.explorerRoot)) {
      if (!state.explorerRoot) {
        state.explorerRoot = res.baseDir;
      }
    }
    expandAncestorsForFile(res.path, state.explorerRoot);

    if (jumpToLine && jumpToLine > 0) {
      setTimeout(() => {
        jumpToHeading({ line: jumpToLine - 1 });
      }, 80);
    }

    if (state.sidebarOpen && state.sidebarTab === 'files') refreshFolderTree();
    if (state.sidebarOpen && state.sidebarTab === 'related') refreshRelated();
    syncScopeSelect(getFolderRulesFromStatus(state.vecStatus));
  } catch (err) {
    showToast(`Open failed: ${err}`);
  }
}

async function newBlankDocument({ force = false } = {}) {
  if (!force && !(await confirmDiscardIfDirty('create a new document'))) return;
  state.filePath = '';
  state.baseDir = '';
  state.title = 'Untitled.md';
  state.dirty = false;
  externalBannerEl.classList.add('hidden');
  docTitleEl.textContent = state.title;
  statusPathEl.textContent = 'Unsaved document';
  updateDirtyUI();
  editor.setContent('# Untitled\n\n', { preserveView: false });
  updateStats('# Untitled\n\n');
  doRender('# Untitled\n\n');
  const resetUntil = performance.now() + 180;
  state.suppressViewScrollUntil = resetUntil;
  state.suppressEditScrollUntil = resetUntil;
  paneView.scrollTop = 0;
}

async function promptOpenFile() {
  if (!(await confirmDiscardIfDirty('open another file'))) return;
  const path = await openFileDialog();
  if (path) await openDocumentPath(path, { force: true });
}

async function saveDocument(forceSaveAs = false) {
  let targetPath = forceSaveAs ? '' : state.filePath;
  if (!targetPath) {
    const defaultName = state.title || 'Untitled.md';
    const picked = await saveFileDialog({
      defaultPath: state.baseDir ? `${state.baseDir}/${defaultName}` : defaultName,
      filters: [{ name: 'Markdown', extensions: ['md', 'markdown', 'mdx'] }],
    });
    if (!picked) return;
    targetPath = picked;
  }
  try {
    const res = await invoke('save_markdown_file', {
      path: targetPath,
      content: editor.getContent(),
    });
    state.filePath = res.path;
    state.baseDir = res.baseDir;
    state.title = res.name;
    state.dirty = false;
    docTitleEl.textContent = res.name;
    statusPathEl.textContent = res.path;
    updateDirtyUI();
    showToast('Saved');
  } catch (err) {
    showToast(`Save failed: ${err}`);
  }
}

async function goBack() {
  if (!state.historyBack.length) return;
  if (!(await confirmDiscardIfDirty('go back')) || !state.historyBack.length) return;
  const prev = state.historyBack.pop();
  if (state.filePath) state.historyForward.push(state.filePath);
  await openDocumentPath(prev, { pushHistory: false, force: true });
}

async function goForward() {
  if (!state.historyForward.length) return;
  if (!(await confirmDiscardIfDirty('go forward')) || !state.historyForward.length) return;
  const next = state.historyForward.pop();
  if (state.filePath) state.historyBack.push(state.filePath);
  await openDocumentPath(next, { pushHistory: false, force: true });
}

// ---------- Real Multi-Page A4 PDF & HTML Export ----------
function collectStylesCss() {
  return Array.from(document.styleSheets)
    .map((s) => {
      try {
        return Array.from(s.cssRules).map((r) => r.cssText).join('\n');
      } catch {
        return '';
      }
    })
    .join('\n');
}

function defaultPdfPathForCurrent() {
  if (!state.filePath) return null;
  return state.filePath.replace(/\.(md|markdown|mdx|mkd|mdown|txt)$/i, '') + '.pdf';
}

async function renderPreviewHtmlForPrint() {
  // Always ensure light-theme Mermaid SVGs are embedded on white A4 paper
  const clone = previewEl.cloneNode(true);
  const blocks = clone.querySelectorAll('.mermaid-block');
  if (blocks.length > 0 && window.mermaid) {
    const lightVars = mermaidThemeVars(false);
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: 'base',
      themeVariables: lightVars,
      htmlLabels: true,
      flowchart: { htmlLabels: true, useMaxWidth: true, curve: 'basis', padding: 14 },
      fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif',
    });
    for (const block of blocks) {
      const hash = block.getAttribute('data-mermaid-hash') || '';
      const b64 = block.getAttribute('data-mermaid-src') || '';
      const cacheKey = `${hash}:light`;
      if (state.mermaidCache.has(cacheKey)) {
        block.innerHTML = state.mermaidCache.get(cacheKey);
        continue;
      }
      try {
        const src = decodeBase64Utf8(b64);
        const id = `ml-mermaid-print-${++state.mermaidSeq}`;
        const { svg } = await window.mermaid.render(id, src);
        const safeSvg = sanitizeMermaidSvg(svg, DOMPurify);
        state.mermaidCache.set(cacheKey, safeSvg);
        block.innerHTML = safeSvg;
      } catch {}
    }
  }
  return clone.innerHTML;
}

async function exportPdf({ quick = false } = {}) {
  let destPath = quick ? defaultPdfPathForCurrent() : null;
  if (!destPath) {
    const fallbackName = (state.title || 'document.md').replace(/\.(md|markdown|mdx|mkd|mdown|txt)$/i, '') + '.pdf';
    const picked = await saveFileDialog({
      defaultPath: state.baseDir ? `${state.baseDir}/${fallbackName}` : fallbackName,
      filters: [{ name: 'PDF Document', extensions: ['pdf'] }],
    });
    if (!picked) return;
    destPath = picked;
  }

  const printHtml = await renderPreviewHtmlForPrint();
  const html = buildStandalonePdfHtml({
    title: state.title.replace(/\.[^.]+$/, ''),
    renderedHtml: printHtml,
    stylesCss: collectStylesCss(),
    docBaseDir: state.baseDir,
  });

  showToast('Generating A4 PDF…');
  try {
    const res = await invoke('export_pdf_file', { html, outputPath: destPath });
    if (res.ok && res.path) {
      const size = res.bytes ? ` (${Math.round(res.bytes / 1024)} KB)` : '';
      showToast(`PDF saved in ${folderName(res.path)}${size}`, [
        ['Open PDF', () => openPathWithOS(res.path)],
        [REVEAL_LABEL, () => revealPath(res.path)],
      ], res.path);
    } else if (res.fallbackPrint) {
      showToast(res.message || 'Opening print dialog…');
      window.print();
    } else {
      showToast(`PDF failed: ${res.message || 'unknown error'}`);
    }
  } catch (err) {
    showToast(`PDF error: ${err}`);
  }
}

async function exportHtml() {
  const fallbackName = (state.title || 'document.md').replace(/\.(md|markdown|mdx|mkd|mdown|txt)$/i, '') + '.html';
  const picked = await saveFileDialog({
    defaultPath: state.baseDir ? `${state.baseDir}/${fallbackName}` : fallbackName,
    filters: [{ name: 'HTML Document', extensions: ['html'] }],
  });
  if (!picked) return;
  const printHtml = await renderPreviewHtmlForPrint();
  const html = buildStandalonePdfHtml({
    title: state.title,
    renderedHtml: printHtml,
    stylesCss: collectStylesCss(),
    docBaseDir: state.baseDir,
  });
  try {
    await invoke('save_html_file', { html, outputPath: picked });
    showToast('HTML saved', [['Open', () => openPathWithOS(picked)]]);
  } catch (err) {
    showToast(`HTML export failed: ${err}`);
  }
}

// ---------- Live Rendering & Mermaid ----------
function scheduleRender(text) {
  clearTimeout(state.lastRenderTimer);
  state.lastRenderTimer = setTimeout(() => doRender(text), 40);
}

function doRender(text) {
  const { html, headings } = renderMarkdown(text, { DOMPurify, theme: state.effectiveTheme });
  previewEl.innerHTML = html;
  state.headings = headings;
  renderTOC(headings);
  renderMermaidBlocks();
}

function mermaidThemeVars(isDark) {
  return isDark
    ? {
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif',
        fontSize: '13px',
        background: '#0d1117',
        primaryColor: '#161b22',
        primaryTextColor: '#e6edf3',
        primaryBorderColor: '#58a6ff',
        secondaryColor: '#1f2631',
        secondaryTextColor: '#e6edf3',
        secondaryBorderColor: '#3d444d',
        tertiaryColor: '#1c2128',
        tertiaryTextColor: '#e6edf3',
        tertiaryBorderColor: '#30363d',
        lineColor: '#8b949e',
        textColor: '#e6edf3',
        clusterBkg: '#161b22',
        clusterBorder: '#30363d',
        edgeLabelBackground: '#0d1117',
        nodeTextColor: '#e6edf3',
        titleColor: '#e6edf3',
      }
    : {
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif',
        fontSize: '13px',
        background: '#ffffff',
        primaryColor: '#f6f8fa',
        primaryTextColor: '#1f2328',
        primaryBorderColor: '#0969da',
        secondaryColor: '#eef2f7',
        secondaryTextColor: '#1f2328',
        secondaryBorderColor: '#8c959f',
        tertiaryColor: '#f0f4f8',
        tertiaryTextColor: '#1f2328',
        tertiaryBorderColor: '#d0d7de',
        lineColor: '#57606a',
        textColor: '#1f2328',
        clusterBkg: '#f6f8fa',
        clusterBorder: '#d0d7de',
        edgeLabelBackground: '#ffffff',
        nodeTextColor: '#1f2328',
        titleColor: '#1f2328',
      };
}

async function renderMermaidBlocks() {
  const blocks = previewEl.querySelectorAll('.mermaid-block');
  if (blocks.length === 0) return;
  if (!window.mermaid) return;

  const isDark = !state.a4Mode && state.effectiveTheme === 'dark';
  const mTheme = isDark ? 'dark' : 'light';
  const themeVariables = mermaidThemeVars(isDark);

  window.mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'base',
    themeVariables,
    htmlLabels: true,
    flowchart: { htmlLabels: true, useMaxWidth: true, curve: 'basis', padding: 14 },
    fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif',
  });

  for (const block of blocks) {
    const hash = block.getAttribute('data-mermaid-hash') || '';
    const b64 = block.getAttribute('data-mermaid-src') || '';
    const cacheKey = `${hash}:${mTheme}`;
    if (state.mermaidCache.has(cacheKey)) {
      block.innerHTML = state.mermaidCache.get(cacheKey);
      continue;
    }
    try {
      const src = decodeBase64Utf8(b64);
      const id = `ml-mermaid-${++state.mermaidSeq}`;
      const { svg } = await window.mermaid.render(id, src);
      const safeSvg = sanitizeMermaidSvg(svg, DOMPurify);
      state.mermaidCache.set(cacheKey, safeSvg);
      if (block.isConnected) block.innerHTML = safeSvg;
    } catch (err) {
      const msg = err?.message || String(err);
      if (block.isConnected) {
        block.innerHTML = `<div class="mermaid-error">Mermaid error: ${msg.replace(/</g, '&lt;')}</div>`;
      }
      document.querySelectorAll('body > [id^="dml-mermaid-"]').forEach((el) => el.remove());
    }
  }
}

// ---------- Scroll Sync (Monotonic Fractional Bidirectional) ----------
function claimScrollOwner(pane) {
  state.scrollOwner = pane;
  clearTimeout(state.scrollOwnerTimer);
  state.scrollOwnerTimer = setTimeout(() => {
    state.scrollOwner = null;
  }, 220);
}

for (const ev of ['pointerenter', 'wheel', 'touchstart', 'mousedown']) {
  paneEdit.addEventListener(ev, () => claimScrollOwner('edit'), { passive: true });
  paneView.addEventListener(ev, () => claimScrollOwner('view'), { passive: true });
}

function getViewLineAnchors() {
  const paneRect = paneView.getBoundingClientRect();
  const scrollTop = paneView.scrollTop;
  const maxViewScroll = Math.max(0, paneView.scrollHeight - paneView.clientHeight);
  const maxLine = Math.max(1, editor.getTotalLines() - 1);

  const nodes = previewEl.querySelectorAll('[data-line]');
  const raw = [];
  for (const node of nodes) {
    const line = Number(node.getAttribute('data-line'));
    if (Number.isFinite(line) && line >= 0) {
      const top = node.getBoundingClientRect().top - paneRect.top + scrollTop;
      raw.push({ line, top: Math.max(0, top) });
    }
  }
  raw.sort((a, b) => a.line - b.line);

  // Deduplicate identical lines and enforce strictly monotonic non-decreasing top
  const anchors = [{ line: 0, top: 0 }];
  for (const item of raw) {
    const prev = anchors[anchors.length - 1];
    if (item.line === prev.line) continue;
    anchors.push({ line: item.line, top: Math.max(prev.top, item.top) });
  }
  const last = anchors[anchors.length - 1];
  if (last.line < maxLine) {
    anchors.push({ line: maxLine, top: Math.max(last.top, maxViewScroll) });
  } else if (last.top < maxViewScroll) {
    last.top = maxViewScroll;
  }
  return anchors;
}

function syncViewToEditor() {
  if (!state.scrollSync || state.mode !== 'split') return;
  if (performance.now() < state.suppressEditScrollUntil) return;
  if (state.scrollOwner === 'view') return;

  const editTop = editor.getScrollTop();
  const editMax = editor.getMaxScrollTop();
  const viewMax = Math.max(0, paneView.scrollHeight - paneView.clientHeight);

  let targetTop = 0;
  if (editTop <= 2) {
    targetTop = 0;
  } else if (editMax > 0 && editTop >= editMax - 2) {
    targetTop = viewMax;
  } else {
    const anchors = getViewLineAnchors();
    const line = editor.getTopVisibleLineFloat();
    targetTop = anchors[anchors.length - 1].top;
    for (let i = 0; i < anchors.length - 1; i++) {
      const a = anchors[i];
      const b = anchors[i + 1];
      if (line >= a.line && line <= b.line) {
        const span = Math.max(0.0001, b.line - a.line);
        targetTop = a.top + ((line - a.line) / span) * (b.top - a.top);
        break;
      }
    }
  }

  const clamped = Math.max(0, Math.min(viewMax, targetTop));
  if (Math.abs(paneView.scrollTop - clamped) < 1.5) return;
  state.suppressViewScrollUntil = performance.now() + 140;
  paneView.scrollTop = clamped;
}

function syncEditorToView() {
  if (!state.scrollSync || state.mode !== 'split') return;
  if (performance.now() < state.suppressViewScrollUntil) return;
  if (state.scrollOwner === 'edit') return;

  const viewTop = paneView.scrollTop;
  const viewMax = Math.max(0, paneView.scrollHeight - paneView.clientHeight);
  const editMax = editor.getMaxScrollTop();

  if (viewTop <= 2) {
    if (editor.getScrollTop() < 1.5) return;
    state.suppressEditScrollUntil = performance.now() + 140;
    editor.setScrollTop(0);
    return;
  }
  if (viewMax > 0 && viewTop >= viewMax - 2) {
    if (Math.abs(editor.getScrollTop() - editMax) < 1.5) return;
    state.suppressEditScrollUntil = performance.now() + 140;
    editor.setScrollTop(editMax);
    return;
  }

  const anchors = getViewLineAnchors();
  let lineFloat = anchors[anchors.length - 1].line;
  for (let i = 0; i < anchors.length - 1; i++) {
    const a = anchors[i];
    const b = anchors[i + 1];
    if (viewTop >= a.top && viewTop <= b.top) {
      const span = b.top - a.top;
      lineFloat = span > 0.5
        ? a.line + ((viewTop - a.top) / span) * (b.line - a.line)
        : a.line;
      break;
    }
  }
  state.suppressEditScrollUntil = performance.now() + 140;
  editor.scrollToLineFloat(lineFloat);
}

paneView.addEventListener('scroll', () => {
  scheduleTocActiveSync();
  if (!state.scrollSync || state.mode !== 'split') return;
  syncEditorToView();
});

// ---------- Preview Interactions ----------
previewEl.addEventListener('click', async (e) => {
  const copyBtn = e.target.closest('.copy-code-btn');
  if (copyBtn) {
    try {
      const code = decodeBase64Utf8(copyBtn.getAttribute('data-code-b64') || '');
      let copied = false;
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(code);
          copied = true;
        } catch {}
      }
      if (!copied) {
        const ta = document.createElement('textarea');
        ta.value = code;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand('copy');
        ta.remove();
      }
      if (copied) {
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
        showToast('Code copied');
      } else {
        showToast('Copy failed');
      }
    } catch {
      showToast('Copy failed');
    }
    return;
  }

  const cb = e.target.closest('input.task-list-item-checkbox');
  if (cb) {
    const line = Number(cb.getAttribute('data-task-line'));
    if (Number.isFinite(line)) editor.toggleTaskAtLine(line);
    return;
  }

  const wl = e.target.closest('a[data-wikilink]');
  if (wl) {
    e.preventDefault();
    const target = wl.getAttribute('data-wikilink') || '';
    if (target && isTauri()) {
      const res = await invoke('resolve_md_wikilink', { target, baseDir: state.baseDir || null });
      handleResolution(res);
    }
    return;
  }

  const link = e.target.closest('a[href]');
  if (link) {
    const href = link.getAttribute('href') || '';
    if (!href) return;
    if (href.startsWith('#')) {
      e.preventDefault();
      let targetId = href.slice(1);
      try { targetId = decodeURIComponent(targetId); } catch {}
      jumpToHeading({ id: targetId });
      return;
    }
    e.preventDefault();
    if (isTauri()) {
      const res = await invoke('resolve_md_link', { href, baseDir: state.baseDir || null });
      handleResolution(res);
    }
    return;
  }

  const mb = e.target.closest('.mermaid-block');
  if (mb && mb.querySelector('svg')) {
    openLightbox(mb.querySelector('svg').outerHTML);
  }
});

async function handleResolution(res) {
  if (!res) return;
  if (res.kind === 'openMarkdown') {
    await openDocumentPath(res.path);
  } else if (res.kind === 'openExternal') {
    await openPathWithOS(res.target);
  } else if (res.kind === 'revealInFileManager') {
    await invoke('reveal_path', { path: res.path });
  } else if (res.kind === 'notFound') {
    showToast(`Not found: ${res.label}`);
  }
}

// ---------- Lightbox ----------
function openLightbox(svgHtml) {
  state.lbScale = 1.0;
  lightboxContentEl.innerHTML = `<div class="lb-stage${state.a4Mode ? ' light-paper' : ''}" id="lb-stage">${svgHtml}</div>`;
  lightboxEl.classList.remove('hidden');
}
function updateLightboxScale() {
  const stage = document.getElementById('lb-stage');
  if (stage) stage.style.transform = `scale(${state.lbScale})`;
  document.getElementById('lb-zoom-reset').textContent = `${Math.round(state.lbScale * 100)}%`;
}
document.getElementById('lb-zoom-in').addEventListener('click', () => { state.lbScale = Math.min(3.5, state.lbScale + 0.25); updateLightboxScale(); });
document.getElementById('lb-zoom-out').addEventListener('click', () => { state.lbScale = Math.max(0.4, state.lbScale - 0.25); updateLightboxScale(); });
document.getElementById('lb-zoom-reset').addEventListener('click', () => { state.lbScale = 1.0; updateLightboxScale(); });
document.getElementById('lb-close').addEventListener('click', () => lightboxEl.classList.add('hidden'));
lightboxEl.addEventListener('click', (e) => { if (e.target === lightboxEl || e.target === lightboxContentEl) lightboxEl.classList.add('hidden'); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !lightboxEl.classList.contains('hidden')) lightboxEl.classList.add('hidden'); });

// ---------- Sidebar: TOC & Pinned Lazy Files Explorer ----------
function normalizePathSep(p) {
  return String(p || '').replace(/\\/g, '/').replace(/\/+$/, '');
}

function baseName(p) {
  const n = normalizePathSep(p);
  const idx = n.lastIndexOf('/');
  return idx >= 0 ? n.slice(idx + 1) || n : n;
}

function shortFolderLabel(p) {
  const n = normalizePathSep(p);
  const parts = n.split('/').filter(Boolean);
  if (parts.length <= 2) return parts.join('/') || n;
  return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
}

function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  const kb = n / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

function getFolderRulesFromStatus(st) {
  if (!st?.stats) return [];
  if (Array.isArray(st.stats.folderRules) && st.stats.folderRules.length) {
    return st.stats.folderRules;
  }
  return (st.stats.folders || []).map((p) => ({
    path: p,
    collection: '',
    includeExtensions: [],
    excludeExtensions: [],
    includePatterns: [],
    excludePatterns: [],
  }));
}

function isPathInside(childPath, rootPath) {
  const c = normalizePathSep(childPath);
  const r = normalizePathSep(rootPath);
  if (!c || !r) return false;
  return c === r || c.startsWith(`${r}/`);
}

function expandAncestorsForFile(filePath, rootPath) {
  if (!isPathInside(filePath, rootPath)) return;
  const normRoot = normalizePathSep(rootPath);
  const normFile = normalizePathSep(filePath);
  const rel = normFile.slice(normRoot.length).replace(/^\/+/, '');
  const parts = rel.split('/');
  if (parts.length <= 1) return;
  let cur = normRoot;
  for (let i = 0; i < parts.length - 1; i++) {
    cur = `${cur}/${parts[i]}`;
    state.expandedFolders.add(cur);
  }
}

function findPreviewHeading(id, line) {
  if (id) {
    const targets = previewEl.querySelectorAll('[id]');
    for (const el of targets) {
      if (el.id === id) return el;
    }
  }
  if (Number.isFinite(line)) {
    const ln = Math.round(line);
    return previewEl.querySelector(
      `h1[data-line="${ln}"], h2[data-line="${ln}"], h3[data-line="${ln}"], h4[data-line="${ln}"], h5[data-line="${ln}"], h6[data-line="${ln}"], [data-line="${ln}"]`
    );
  }
  return null;
}

function setActiveTocHeading(id) {
  if (!sidebarTocEl) return;
  let activeEl = null;
  sidebarTocEl.querySelectorAll('.toc-item').forEach((item) => {
    const match = Boolean(id) && item.getAttribute('data-heading-id') === id;
    item.classList.toggle('active', match);
    if (match) activeEl = item;
  });
  if (activeEl && sidebarTocEl.clientHeight > 0) {
    const top = activeEl.offsetTop;
    const bottom = top + activeEl.offsetHeight;
    const viewTop = sidebarTocEl.scrollTop;
    const viewBottom = viewTop + sidebarTocEl.clientHeight;
    if (top < viewTop) {
      sidebarTocEl.scrollTop = Math.max(0, top - 8);
    } else if (bottom > viewBottom) {
      sidebarTocEl.scrollTop = bottom - sidebarTocEl.clientHeight + 8;
    }
  }
}

let tocSyncRaf = null;
function scheduleTocActiveSync() {
  if (tocSyncRaf != null) return;
  tocSyncRaf = requestAnimationFrame(() => {
    tocSyncRaf = null;
    if (!state.headings || state.headings.length === 0) return;
    if (performance.now() < state.suppressViewScrollUntil) return;

    let active = state.headings[0];
    if (state.mode === 'view' || state.scrollOwner === 'view') {
      const paneRect = paneView.getBoundingClientRect();
      const hs = previewEl.querySelectorAll('h1[id], h2[id], h3[id], h4[id], h5[id], h6[id]');
      for (const el of hs) {
        if (el.getBoundingClientRect().top - paneRect.top <= 48) {
          const match = state.headings.find((h) => h.id === el.id);
          if (match) active = match;
        }
      }
    } else {
      const topLine = Math.floor(editor.getTopVisibleLineFloat() + 0.15);
      for (const h of state.headings) {
        if (h.line <= topLine) active = h;
        else break;
      }
    }
    if (active?.id) setActiveTocHeading(active.id);
  });
}

function jumpToHeading({ id = '', line = null } = {}) {
  let resolvedId = id || '';
  let resolvedLine = Number.isFinite(line) ? line : null;

  if (resolvedId && resolvedLine == null) {
    const h = state.headings.find((item) => item.id === resolvedId);
    if (h) resolvedLine = h.line;
  }
  const el = findPreviewHeading(resolvedId, resolvedLine);
  if (resolvedLine == null && el) {
    const lineNode = el.hasAttribute('data-line') ? el : el.closest('[data-line]');
    const attrLine = lineNode ? Number(lineNode.getAttribute('data-line')) : NaN;
    if (Number.isFinite(attrLine)) resolvedLine = attrLine;
  }
  if (!resolvedId && Number.isFinite(resolvedLine)) {
    const h = state.headings.find((item) => item.line === Math.round(resolvedLine));
    if (h) resolvedId = h.id;
  }

  // Clear scroll ownership and suppress bidirectional echo during programmatic jump
  state.scrollOwner = null;
  clearTimeout(state.scrollOwnerTimer);
  const until = performance.now() + 400;
  state.suppressEditScrollUntil = until;
  state.suppressViewScrollUntil = until;

  // Scroll preview pane deterministically (no smooth-scroll race or outer container shift)
  if (state.mode !== 'edit') {
    const maxView = Math.max(0, paneView.scrollHeight - paneView.clientHeight);
    if (el) {
      const paneRect = paneView.getBoundingClientRect();
      const elRect = el.getBoundingClientRect();
      const targetTop = Math.max(0, Math.min(maxView, elRect.top - paneRect.top + paneView.scrollTop - 16));
      paneView.scrollTop = targetTop;
    } else if (Number.isFinite(resolvedLine)) {
      const anchors = getViewLineAnchors();
      let targetTop = anchors[anchors.length - 1].top;
      for (let i = 0; i < anchors.length - 1; i++) {
        const a = anchors[i];
        const b = anchors[i + 1];
        if (resolvedLine >= a.line && resolvedLine <= b.line) {
          const span = Math.max(0.0001, b.line - a.line);
          targetTop = a.top + ((resolvedLine - a.line) / span) * (b.top - a.top);
          break;
        }
      }
      paneView.scrollTop = Math.max(0, Math.min(maxView, targetTop));
    }
  }

  // Scroll editor using CodeMirror's scrollIntoView effect + post-measure settle
  if (Number.isFinite(resolvedLine)) {
    editor.scrollToLine(resolvedLine, { select: true });
  }

  if (resolvedId) {
    setActiveTocHeading(resolvedId);
  }
}

function renderTOC(headings) {
  if (!headings || headings.length === 0) {
    sidebarTocEl.innerHTML = '<div class="vec-empty">No headings</div>';
    return;
  }
  sidebarTocEl.innerHTML = '';
  for (const h of headings) {
    const a = document.createElement('a');
    a.className = `toc-item toc-level-${Math.min(6, h.level)}`;
    a.textContent = h.text;
    a.setAttribute('data-heading-id', h.id);
    a.setAttribute('data-heading-line', String(h.line));
    a.addEventListener('click', (e) => {
      e.preventDefault();
      jumpToHeading({ id: h.id, line: h.line });
    });
    sidebarTocEl.appendChild(a);
  }
  scheduleTocActiveSync();
}

function isRootPath(p) {
  const norm = normalizePathSep(p);
  return !norm || norm === '/' || /^[A-Za-z]:\/?$/.test(norm);
}

function setExplorerNotice(msg) {
  state.explorerNotice = msg || '';
  if (!explorerNoticeEl) return;
  if (state.explorerNotice) {
    explorerNoticeEl.textContent = state.explorerNotice;
    explorerNoticeEl.classList.remove('hidden');
  } else {
    explorerNoticeEl.textContent = '';
    explorerNoticeEl.classList.add('hidden');
  }
}

function buildBreadcrumbSegments(rootPath) {
  const norm = normalizePathSep(rootPath);
  if (!norm) return [];
  const winDrive = norm.match(/^([A-Za-z]:)(?:\/(.*))?$/);
  if (winDrive) {
    const drive = winDrive[1];
    const parts = (winDrive[2] || '').split('/').filter(Boolean);
    const segs = [{ label: drive, path: `${drive}/` }];
    let cur = drive;
    for (const part of parts) {
      cur = `${cur}/${part}`;
      segs.push({ label: part, path: cur });
    }
    return segs;
  }
  const parts = norm.split('/').filter(Boolean);
  const segs = [];
  if (norm.startsWith('/')) {
    segs.push({ label: '/', path: '/' });
  }
  let cur = '';
  for (const part of parts) {
    cur = `${cur}/${part}`;
    segs.push({ label: part, path: norm.startsWith('/') ? cur : cur.slice(1) });
  }
  return segs;
}

function renderExplorerBreadcrumbs(rootPath) {
  if (!explorerBreadcrumbsEl) return;
  explorerBreadcrumbsEl.textContent = '';
  if (!rootPath) {
    const span = document.createElement('span');
    span.className = 'explorer-crumb current';
    span.textContent = 'No folder';
    explorerBreadcrumbsEl.appendChild(span);
    return;
  }

  const all = buildBreadcrumbSegments(rootPath);
  let shown = all;
  let ellipsisTarget = null;
  if (all.length > 3) {
    ellipsisTarget = all[all.length - 4].path;
    shown = all.slice(-3);
  }

  const frag = document.createDocumentFragment();
  if (ellipsisTarget) {
    const ell = document.createElement('button');
    ell.type = 'button';
    ell.className = 'explorer-crumb explorer-crumb-ellipsis';
    ell.textContent = '…';
    ell.title = ellipsisTarget;
    ell.addEventListener('click', () => drillIntoFolder(ellipsisTarget));
    frag.appendChild(ell);

    const sep = document.createElement('span');
    sep.className = 'explorer-crumb-sep';
    sep.textContent = '›';
    frag.appendChild(sep);
  }

  shown.forEach((seg, idx) => {
    if (idx > 0) {
      const sep = document.createElement('span');
      sep.className = 'explorer-crumb-sep';
      sep.textContent = '›';
      frag.appendChild(sep);
    }
    const isLast = idx === shown.length - 1;
    if (isLast) {
      const cur = document.createElement('span');
      cur.className = 'explorer-crumb current';
      cur.textContent = seg.label;
      cur.title = seg.path;
      frag.appendChild(cur);
    } else {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'explorer-crumb';
      btn.textContent = seg.label;
      btn.title = `Open ${seg.path}`;
      btn.addEventListener('click', () => drillIntoFolder(seg.path));
      frag.appendChild(btn);
    }
  });

  explorerBreadcrumbsEl.appendChild(frag);
}

function clearExplorerFilter() {
  state.explorerFilter = '';
  if (explorerFilterEl) explorerFilterEl.value = '';
  btnExplorerFilterClear?.classList.add('hidden');
}

async function drillIntoFolder(targetPath) {
  if (!targetPath) return;
  state.explorerRoot = targetPath;
  clearExplorerFilter();
  setExplorerNotice('');
  await refreshFolderTree();
}

async function fetchDirEntries(dirPath, { force = false } = {}) {
  const key = normalizePathSep(dirPath);
  if (!force && state.dirCache.has(key)) return state.dirCache.get(key);
  const res = await invoke('list_dir_entries', { path: dirPath });
  const list = Array.isArray(res) ? res : (Array.isArray(res?.entries) ? res.entries : []);
  if (!Array.isArray(res) && res?.truncated) {
    state.dirTruncated.add(key);
  } else {
    state.dirTruncated.delete(key);
  }
  state.dirCache.set(key, list);
  return list;
}

function collectFilteredEntries(dirPath, query) {
  const key = normalizePathSep(dirPath);
  const entries = state.dirCache.get(key) || [];
  const results = [];
  for (const entry of entries) {
    const nameMatch = entry.name.toLowerCase().includes(query);
    if (entry.isDirectory) {
      const subMatches = collectFilteredEntries(entry.path, query);
      if (nameMatch || subMatches.length > 0) {
        results.push({ entry, subMatches, hasChildMatch: subMatches.length > 0 });
      }
    } else if (nameMatch) {
      results.push({ entry, subMatches: null, hasChildMatch: false });
    }
  }
  return results;
}

function buildFileRow(entry) {
  const item = document.createElement('div');
  const isCurrent = Boolean(state.filePath) && normalizePathSep(state.filePath) === normalizePathSep(entry.path);
  item.className = `tree-file${isCurrent ? ' current' : ''}`;
  item.title = entry.path;

  const dot = document.createElement('span');
  dot.className = 'tree-file-dot';
  dot.setAttribute('aria-hidden', 'true');

  const nameSpan = document.createElement('span');
  nameSpan.className = 'tree-file-name';
  nameSpan.textContent = entry.name;
  item.append(dot, nameSpan);

  if (entry.extension && entry.extension !== 'md') {
    const extBadge = document.createElement('span');
    extBadge.className = 'tree-file-ext';
    extBadge.textContent = entry.extension;
    item.appendChild(extBadge);
  }

  prepareTreeRow(item, entry);
  item.addEventListener('click', () => openDocumentPath(entry.path));
  return item;
}

function buildFolderRow(entry, { isExpanded, chev, onToggle }) {
  const lbl = document.createElement('div');
  lbl.className = 'tree-folder-label';
  lbl.title = `${entry.path} (double-click to open as root)`;

  chev.className = 'tree-chev';
  chev.textContent = isExpanded ? '▾' : '▸';

  const icon = document.createElement('span');
  icon.className = 'tree-folder-icon';
  icon.textContent = '📁';
  icon.setAttribute('aria-hidden', 'true');

  const nameSpan = document.createElement('span');
  nameSpan.className = 'tree-folder-name';
  nameSpan.textContent = entry.name;

  const actions = document.createElement('span');
  actions.className = 'tree-folder-actions';

  const enterBtn = document.createElement('button');
  enterBtn.type = 'button';
  enterBtn.className = 'tree-folder-enter';
  enterBtn.textContent = '→';
  enterBtn.title = `Open ${entry.name} as root (double-click)`;
  enterBtn.setAttribute('aria-label', `Open ${entry.name} as root`);
  enterBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    drillIntoFolder(entry.path);
  });

  const searchBtn = document.createElement('button');
  searchBtn.type = 'button';
  searchBtn.className = 'tree-folder-search';
  searchBtn.textContent = '⌕';
  searchBtn.title = `Search only in ${entry.name}`;
  searchBtn.setAttribute('aria-label', `Search only in ${entry.name}`);
  searchBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    searchInFolder(entry.path);
  });

  actions.append(enterBtn, searchBtn);
  lbl.append(chev, icon, nameSpan, actions);
  prepareTreeRow(lbl, entry);
  lbl.addEventListener('click', onToggle);
  lbl.addEventListener('dblclick', (e) => {
    e.stopPropagation();
    drillIntoFolder(entry.path);
  });
  return lbl;
}

function renderFilteredNodes(items, container, query) {
  const seqSnapshot = state.explorerRenderSeq;
  const frag = document.createDocumentFragment();
  if (!items.length) {
    const empty = document.createElement('div');
    empty.className = 'vec-empty';
    empty.style.padding = '8px';
    empty.textContent = 'No matching files in loaded folders';
    frag.appendChild(empty);
    container.replaceChildren(frag);
    return;
  }

  for (const { entry, subMatches, hasChildMatch } of items) {
    if (entry.isDirectory) {
      const wrap = document.createElement('div');
      const chev = document.createElement('span');
      const children = document.createElement('div');
      const expanded = hasChildMatch;
      children.className = `tree-children${expanded ? '' : ' collapsed'}`;
      let loaded = expanded;
      if (expanded && subMatches) {
        renderFilteredNodes(subMatches, children, query);
      }
      const lbl = buildFolderRow(entry, {
        isExpanded: expanded,
        chev,
        onToggle: async () => {
          const nowCollapsed = children.classList.toggle('collapsed');
          const nextExp = !nowCollapsed;
          chev.textContent = nextExp ? '▾' : '▸';
          if (nextExp) {
            state.expandedFolders.add(normalizePathSep(entry.path));
            if (!loaded) {
              loaded = true;
              try {
                await fetchDirEntries(entry.path);
                if (state.explorerRenderSeq !== seqSnapshot) return;
                const sub = collectFilteredEntries(entry.path, query);
                if (sub.length) {
                  renderFilteredNodes(sub, children, query);
                } else {
                  renderEmptyMessage(children, 'No matching files in this folder');
                }
              } catch (err) {
                renderEmptyMessage(children, `Folder unavailable: ${err}`);
              }
            }
          } else {
            state.expandedFolders.delete(normalizePathSep(entry.path));
          }
        },
      });
      wrap.append(lbl, children);
      frag.appendChild(wrap);
    } else {
      frag.appendChild(buildFileRow(entry));
    }
  }
  container.replaceChildren(frag);
}

async function renderDirChildren(dirPath, container, { force = false, seq = state.explorerRenderSeq, filter = '' } = {}) {
  if (filter) {
    await fetchDirEntries(dirPath, { force });
    if (seq !== state.explorerRenderSeq) return;
    const filtered = collectFilteredEntries(dirPath, filter);
    renderFilteredNodes(filtered, container, filter);
    return;
  }

  const entries = await fetchDirEntries(dirPath, { force });
  if (seq !== state.explorerRenderSeq) return;

  const frag = document.createDocumentFragment();
  if (!entries.length) {
    const empty = document.createElement('div');
    empty.className = 'vec-empty';
    empty.style.padding = '6px 8px';
    empty.textContent = 'Empty folder';
    frag.appendChild(empty);
    container.replaceChildren(frag);
    return;
  }

  const pendingSubRenders = [];
  for (const entry of entries) {
    if (entry.isDirectory) {
      const key = normalizePathSep(entry.path);
      const isExpanded = state.expandedFolders.has(key);
      const wrap = document.createElement('div');
      const chev = document.createElement('span');
      const children = document.createElement('div');
      children.className = `tree-children${isExpanded ? '' : ' collapsed'}`;
      let loaded = isExpanded;

      const lbl = buildFolderRow(entry, {
        isExpanded,
        chev,
        onToggle: async () => {
          const nowCollapsed = children.classList.toggle('collapsed');
          const expanded = !nowCollapsed;
          chev.textContent = expanded ? '▾' : '▸';
          if (expanded) {
            state.expandedFolders.add(key);
            if (!loaded) {
              loaded = true;
              try {
                await renderDirChildren(entry.path, children, { seq: state.explorerRenderSeq });
              } catch (err) {
                renderEmptyMessage(children, `Folder unavailable: ${err}`);
              }
            }
          } else {
            state.expandedFolders.delete(key);
          }
        },
      });

      if (isExpanded) {
        pendingSubRenders.push({ path: entry.path, el: children });
      }

      wrap.append(lbl, children);
      frag.appendChild(wrap);
    } else {
      frag.appendChild(buildFileRow(entry));
    }
  }

  if (state.dirTruncated.has(normalizePathSep(dirPath))) {
    const hint = document.createElement('div');
    hint.className = 'tree-truncated-hint';
    hint.textContent = 'Showing first 500 items — use Search for full results';
    frag.appendChild(hint);
  }

  container.replaceChildren(frag);

  for (const sub of pendingSubRenders) {
    if (seq !== state.explorerRenderSeq) return;
    try {
      await renderDirChildren(sub.path, sub.el, { force, seq });
    } catch (err) {
      renderEmptyMessage(sub.el, `Folder unavailable: ${err}`);
    }
  }
}

async function refreshFolderTree({ force = false } = {}) {
  const seq = ++state.explorerRenderSeq;
  const hadFocus = explorerTreeEl.contains(document.activeElement);
  const canCreate = isTauri() && Boolean(state.explorerRoot || state.baseDir);
  btnExplorerNewNote.disabled = !canCreate;
  btnExplorerNewFolder.disabled = !canCreate;
  if (!isTauri()) {
    renderExplorerBreadcrumbs('');
    if (btnExplorerUp) btnExplorerUp.disabled = true;
    if (btnExplorerLocate) btnExplorerLocate.disabled = true;
    if (btnExplorerExpandAll) btnExplorerExpandAll.disabled = true;
    if (btnExplorerCollapseAll) btnExplorerCollapseAll.disabled = true;
    explorerTreeEl.innerHTML = '<div class="vec-empty">Desktop app required to browse files.</div>';
    return;
  }
  if (!state.explorerRoot && state.baseDir) {
    state.explorerRoot = state.baseDir;
  }
  if (!state.explorerRoot) {
    renderExplorerBreadcrumbs('');
    setExplorerNotice('');
    if (btnExplorerUp) btnExplorerUp.disabled = true;
    if (btnExplorerLocate) btnExplorerLocate.disabled = !state.filePath;
    if (btnExplorerExpandAll) btnExplorerExpandAll.disabled = true;
    if (btnExplorerCollapseAll) btnExplorerCollapseAll.disabled = true;
    explorerTreeEl.innerHTML = '<div class="vec-empty">Open a file or pick a folder above.</div>';
    return;
  }

  renderExplorerBreadcrumbs(state.explorerRoot);
  if (btnExplorerUp) btnExplorerUp.disabled = isRootPath(state.explorerRoot);
  if (btnExplorerLocate) btnExplorerLocate.disabled = !state.filePath;
  if (btnExplorerExpandAll) btnExplorerExpandAll.disabled = false;
  if (btnExplorerCollapseAll) btnExplorerCollapseAll.disabled = false;

  if (force) {
    state.dirCache.clear();
    state.dirTruncated.clear();
    setExplorerNotice('');
  }
  const filter = (state.explorerFilter || '').trim().toLowerCase();
  try {
    await renderDirChildren(state.explorerRoot, explorerTreeEl, { force, seq, filter });
    if (seq !== state.explorerRenderSeq) return;
    if (!state.explorerNotice && state.dirTruncated.has(normalizePathSep(state.explorerRoot))) {
      setExplorerNotice('Showing first 500 items — double-click a subfolder or use Search');
    }
    if (!filter) {
      const current = explorerTreeEl.querySelector('.tree-file.current');
      if (current) current.scrollIntoView({ block: 'nearest' });
    }
    // Rendering replaced the focused row.
    if (hadFocus) (treeRowOf(state.explorerSelected) || explorerTreeEl).focus({ preventScroll: true });
  } catch (err) {
    if (seq !== state.explorerRenderSeq) return;
    renderEmptyMessage(explorerTreeEl, `Error: ${err}`);
  }
}

async function expandAllFolders() {
  if (!state.sidebarOpen) toggleSidebar(true);
  if (state.sidebarTab !== 'files') setSidebarTab('files');
  if (!isTauri() || !state.explorerRoot) {
    showToast('Open a folder first');
    return;
  }
  if (btnExplorerExpandAll) btnExplorerExpandAll.disabled = true;
  try {
    const res = await invoke('expand_folder_bounded', { path: state.explorerRoot });
    if (res?.dirs && typeof res.dirs === 'object') {
      for (const [k, entries] of Object.entries(res.dirs)) {
        state.dirCache.set(normalizePathSep(k), Array.isArray(entries) ? entries : []);
      }
    }
    const rootNorm = normalizePathSep(state.explorerRoot);
    for (const key of Array.from(state.expandedFolders)) {
      if (isPathInside(key, rootNorm) && key !== rootNorm) {
        state.expandedFolders.delete(key);
      }
    }
    for (const p of res?.expandedPaths || []) {
      state.expandedFolders.add(normalizePathSep(p));
    }
    if (res?.truncated) {
      setExplorerNotice(
        `Expanded ${res.foldersVisited} folders (${res.totalNodes} items) — double-click a subfolder to drill deeper`
      );
      showToast(`Expanded ${res.foldersVisited} folders (limit reached)`);
    } else {
      setExplorerNotice('');
      showToast(`Expanded ${res?.foldersVisited || 0} folders`);
    }
    await refreshFolderTree();
  } catch (err) {
    showToast(`Expand failed: ${err}`);
  } finally {
    if (btnExplorerExpandAll) btnExplorerExpandAll.disabled = !state.explorerRoot;
  }
}

async function collapseAllFolders() {
  state.expandedFolders.clear();
  setExplorerNotice('');
  await refreshFolderTree();
  showToast('Collapsed all folders');
}

async function locateActiveFile() {
  if (!state.filePath || !state.baseDir) {
    showToast('No saved file open');
    return;
  }
  if (!state.sidebarOpen) toggleSidebar(true);
  if (state.sidebarTab !== 'files') setSidebarTab('files');
  if (!state.explorerRoot || !isPathInside(state.filePath, state.explorerRoot)) {
    state.explorerRoot = state.baseDir;
  }
  clearExplorerFilter();
  setExplorerNotice('');
  expandAncestorsForFile(state.filePath, state.explorerRoot);
  await refreshFolderTree();
  const current = explorerTreeEl.querySelector('.tree-file.current');
  if (current) current.scrollIntoView({ block: 'center' });
}

btnExplorerUp.addEventListener('click', async () => {
  if (!isTauri() || !state.explorerRoot || isRootPath(state.explorerRoot)) return;
  try {
    const parent = await invoke('get_parent_dir', { path: state.explorerRoot });
    if (parent) {
      state.expandedFolders.add(normalizePathSep(state.explorerRoot));
      clearExplorerFilter();
      setExplorerNotice('');
      state.explorerRoot = parent;
      await refreshFolderTree();
    }
  } catch {}
});
btnExplorerExpandAll?.addEventListener('click', expandAllFolders);
btnExplorerCollapseAll?.addEventListener('click', collapseAllFolders);
btnExplorerLocate?.addEventListener('click', locateActiveFile);
btnExplorerPick.addEventListener('click', async () => {
  const dir = await openFolderDialog();
  if (dir) {
    state.explorerRoot = dir;
    state.dirCache.clear();
    state.dirTruncated.clear();
    clearExplorerFilter();
    setExplorerNotice('');
    await refreshFolderTree({ force: true });
  }
});
btnExplorerRefresh.addEventListener('click', () => refreshFolderTree({ force: true }));

let explorerFilterTimer = null;
explorerFilterEl?.addEventListener('input', () => {
  state.explorerFilter = explorerFilterEl.value;
  btnExplorerFilterClear?.classList.toggle('hidden', state.explorerFilter.trim().length === 0);
  clearTimeout(explorerFilterTimer);
  explorerFilterTimer = setTimeout(() => refreshFolderTree({ force: false }), 80);
});
explorerFilterEl?.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && explorerFilterEl.value) {
    e.preventDefault();
    e.stopPropagation();
    clearExplorerFilter();
    refreshFolderTree({ force: false });
  }
});
btnExplorerFilterClear?.addEventListener('click', () => {
  clearExplorerFilter();
  explorerFilterEl?.focus();
  refreshFolderTree({ force: false });
});

// ---------- File Operations (menu, keys, drag, inline names) ----------
const TREE_ROW = '.tree-file, .tree-folder-label';
const isMac = /Mac/i.test(navigator.userAgent);
const TRASH_NAME = /Win/i.test(navigator.userAgent) ? 'Recycle Bin' : 'Trash';
const REVEAL_LABEL = isMac ? 'Reveal in Finder' : 'Show in file manager';

function revealPath(path) {
  return invoke('reveal_path', { path }).catch((err) => showToast(String(err)));
}

function prepareTreeRow(row, entry) {
  row.tabIndex = -1;
  row.dataset.path = entry.path;
  row.dataset.name = entry.name;
  row.dataset.folder = entry.isDirectory ? '1' : '';
  row.addEventListener('focus', () => { state.explorerSelected = entry.path; });
}

function treeRowOf(path) {
  const want = normalizePathSep(path);
  if (!want) return null;
  return [...explorerTreeEl.querySelectorAll(TREE_ROW)].find((r) => normalizePathSep(r.dataset.path) === want) || null;
}

function parentPath(path) {
  return String(path).replace(/[\\/]+$/, '').replace(/[\\/][^\\/]*$/, '') || '/';
}

/** The folder that new items go into: the selected folder, the folder of the selected file, or the root. */
function targetFolder() {
  const row = treeRowOf(state.explorerSelected);
  if (!row) return state.explorerRoot;
  return row.dataset.folder ? row.dataset.path : parentPath(row.dataset.path);
}

/** Shows `path` in the tree, selected, after something changed on disk. */
async function revealInTree(path, { focus = true } = {}) {
  if (path) {
    state.explorerSelected = path;
    expandAncestorsForFile(path, state.explorerRoot);
  }
  await refreshFolderTree({ force: true });
  const row = treeRowOf(path);
  if (!row) return;
  row.scrollIntoView({ block: 'nearest' });
  if (focus) row.focus({ preventScroll: true });
}

/** Points everything that remembers a path to its new place. Unsaved text in the editor stays. */
function followMovedPath(from, to) {
  const move = (p) => remapPath(p, from, to);
  state.historyBack = state.historyBack.map(move);
  state.historyForward = state.historyForward.map(move);
  state.expandedFolders = new Set([...state.expandedFolders].map((p) => normalizePathSep(move(p))));
  state.explorerSelected = move(state.explorerSelected);
  if (state.vecCustomFolder) state.vecCustomFolder = move(state.vecCustomFolder);
  if (state.vecScope.startsWith('dir:')) state.vecScope = `dir:${move(state.vecScope.slice(4))}`;
  const next = move(state.filePath);
  if (!state.filePath || next === state.filePath) return;
  state.filePath = next;
  state.baseDir = parentPath(next);
  state.title = baseName(next);
  docTitleEl.textContent = state.title;
  statusPathEl.textContent = next;
  updateDirtyUI();
  doRender(editor.getContent()); // relative images and links start from the new folder
}

async function putBack(from, to) {
  try {
    const path = await invoke('file_put_back', { from, to });
    followMovedPath(from, path);
    await revealInTree(path);
  } catch (err) {
    showToast(`Undo failed: ${err}`);
  }
}

async function startCreate(folder, dir = targetFolder()) {
  if (!dir) {
    showToast('Open a folder first');
    return;
  }
  clearExplorerFilter();
  const isRoot = normalizePathSep(dir) === normalizePathSep(state.explorerRoot);
  if (!isRoot) {
    expandAncestorsForFile(dir, state.explorerRoot);
    state.expandedFolders.add(normalizePathSep(dir));
  }
  await refreshFolderTree();
  const container = isRoot ? explorerTreeEl : treeRowOf(dir)?.nextElementSibling;
  if (!container) return;
  container.querySelector(':scope > .vec-empty')?.remove();
  const holder = document.createElement('div');
  holder.className = 'tree-name-editor';
  container.prepend(holder);
  editName(holder, {
    placeholder: folder ? 'Folder name' : 'Note name',
    submit: (name) => invoke('file_create', { dir, name, folder }),
    done: async (path, left) => {
      holder.remove();
      if (path?.error) showToast(path.error);
      const created = typeof path === 'string' ? path : '';
      await revealInTree(created, { focus: !left });
      if (created && !folder) await openDocumentPath(created);
    },
  });
}

function startRename(row) {
  const { path, name, folder } = row.dataset;
  const holder = document.createElement('div');
  holder.className = 'tree-name-editor';
  row.replaceWith(holder);
  editName(holder, {
    value: name,
    selectionEnd: renameSelectionEnd(name, Boolean(folder)),
    submit: (next) => invoke('file_rename', { path, name: next }),
    done: async (next, left) => {
      holder.replaceWith(row);
      if (next?.error) showToast(next.error);
      if (typeof next !== 'string') {
        if (!left) row.focus({ preventScroll: true });
        return;
      }
      followMovedPath(path, next);
      await revealInTree(next, { focus: !left });
      if (next !== path) showToast(`Renamed to ${baseName(next)}`, [['Undo', () => putBack(next, path)]]);
    },
  });
}

async function moveEntry(path, dir) {
  try {
    const next = await invoke('file_move', { path, dir });
    if (next === path) return;
    followMovedPath(path, next);
    await revealInTree(next);
    showToast(`Moved ${baseName(next)} to ${baseName(dir)}`, [['Undo', () => putBack(next, path)]]);
  } catch (err) {
    showToast(String(err));
  }
}

async function duplicateEntry(path) {
  try {
    await revealInTree(await invoke('file_duplicate', { path }));
  } catch (err) {
    showToast(String(err));
  }
}

async function trashEntry({ path, name, folder }) {
  let question = `Move “${name}” to the ${TRASH_NAME}?`;
  if (folder) {
    const n = await invoke('file_count', { path });
    question += `\n\nThe folder contains ${n >= 1000 ? 'at least 1000 files' : n === 1 ? '1 file' : `${n} files`}, including files that Files does not show.`;
  }
  if (isPathInside(state.filePath, path) && state.dirty) question += `\n\nYour unsaved changes in “${state.title}” will be lost.`;
  if (!(await ask(question))) return;
  try {
    const place = await invoke('file_trash', { path });
    const gone = (p) => isPathInside(p, path);
    state.historyBack = state.historyBack.filter((p) => !gone(p));
    state.historyForward = state.historyForward.filter((p) => !gone(p));
    if (gone(state.filePath)) await newBlankDocument({ force: true });
    updateHistoryUI();
    state.explorerSelected = '';
    await revealInTree('');
    explorerTreeEl.focus({ preventScroll: true });
    if (place) showToast(`Moved ${name} to the ${TRASH_NAME}`, [['Undo', () => putBack(place, path)]]);
    else showToast(`Moved ${name} to the ${TRASH_NAME}`);
  } catch (err) {
    showToast(String(err));
  }
}

async function copyPath(path) {
  try {
    await navigator.clipboard.writeText(path);
    showToast('Path copied');
  } catch (err) {
    showToast(`Copy failed: ${err}`);
  }
}

async function pickFolderAndMove(path) {
  const dir = await openFolderDialog();
  if (dir) await moveEntry(path, dir);
}

function showTreeMenu(row, x, y) {
  const create = (dir) => [
    { label: 'New note', run: () => startCreate(false, dir) },
    { label: 'New folder', run: () => startCreate(true, dir) },
  ];
  if (!row) {
    if (!state.explorerRoot) return;
    openContextMenu([...create(state.explorerRoot), null, { label: 'Refresh', run: () => refreshFolderTree({ force: true }) }], x, y);
    return;
  }
  const { path, folder } = row.dataset;
  const entry = { ...row.dataset };
  row.focus({ preventScroll: true });
  openContextMenu([
    ...(folder
      ? [...create(path), null,
        { label: 'Open as root', run: () => drillIntoFolder(path) },
        { label: 'Search in this folder', run: () => searchInFolder(path) }]
      : [{ label: 'Open', hint: 'Enter', run: () => openDocumentPath(path) }, ...create(parentPath(path))]),
    null,
    { label: 'Rename', hint: 'F2', run: () => { const r = treeRowOf(path); if (r) startRename(r); } },
    ...(folder ? [] : [{ label: 'Duplicate', run: () => duplicateEntry(path) }]),
    { label: 'Move to…', run: () => pickFolderAndMove(path) },
    null,
    { label: REVEAL_LABEL, run: () => revealPath(path) },
    { label: 'Copy path', run: () => copyPath(path) },
    null,
    { label: `Move to ${TRASH_NAME}`, hint: isMac ? '⌘⌫' : 'Del', danger: true, run: () => trashEntry(entry) },
  ], x, y);
}

btnExplorerNewNote.addEventListener('click', () => startCreate(false));
btnExplorerNewFolder.addEventListener('click', () => startCreate(true));

explorerTreeEl.addEventListener('contextmenu', (e) => {
  if (e.target.closest('input')) return;
  e.preventDefault();
  const row = e.target.closest(TREE_ROW);
  // The menu key reports no pointer position.
  const box = (row || explorerTreeEl).getBoundingClientRect();
  const byKey = !e.clientX && !e.clientY;
  showTreeMenu(row, byKey ? box.left + 24 : e.clientX, byKey ? box.top + 20 : e.clientY);
});

explorerTreeEl.addEventListener('keydown', (e) => {
  const row = e.target.closest(TREE_ROW);
  const mod = e.metaKey || e.ctrlKey;
  const isTrashKey = e.key === 'Delete' || (e.key === 'Backspace' && mod);
  if (e.key === 'Backspace' && !mod) btnExplorerUp.click();
  else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    const rows = [...explorerTreeEl.querySelectorAll(TREE_ROW)].filter((r) => r.offsetParent);
    const at = rows.indexOf(row);
    const next = rows[at < 0 ? 0 : at + (e.key === 'ArrowDown' ? 1 : -1)];
    next?.focus();
  } else if (row && !mod && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
    const open = row.dataset.folder && !row.nextElementSibling.classList.contains('collapsed');
    if (row.dataset.folder && open === (e.key === 'ArrowLeft')) row.click();
    else if (e.key === 'ArrowLeft') treeRowOf(parentPath(row.dataset.path))?.focus();
  } else if (row && !mod && e.key === 'Enter' && !e.target.closest('button')) row.click();
  else if (row && e.key === 'F2') startRename(row);
  else if (row && isTrashKey) trashEntry({ ...row.dataset });
  else return;
  e.preventDefault();
  e.stopPropagation();
});

enableRowDrag(explorerTreeEl, {
  rowSelector: TREE_ROW,
  targetOf: (el) => {
    const row = el.closest(TREE_ROW);
    if (row?.dataset.folder) return { el: row, path: row.dataset.path };
    const dir = row ? parentPath(row.dataset.path) : state.explorerRoot;
    return { el: treeRowOf(dir) || explorerTreeEl, path: dir };
  },
  canDrop: (path, dir) => !isPathInside(dir, path) && normalizePathSep(parentPath(path)) !== normalizePathSep(dir),
  drop: moveEntry,
});

// ---------- Vector DB UI & Dynamic Rules ----------
function parseCsvList(raw, { isExt = false } = {}) {
  return String(raw || '')
    .split(',')
    .map((s) => (isExt ? s.trim().replace(/^\./, '').toLowerCase() : s.trim()))
    .filter(Boolean);
}

function syncExtChips() {
  const active = new Set(parseCsvList(vecExtensionsEl?.value || 'md', { isExt: true }));
  document.querySelectorAll('#vec-ext-chips .ext-chip').forEach((chip) => {
    const ext = chip.getAttribute('data-ext');
    chip.classList.toggle('active', active.has(ext));
  });
}

function syncProviderBoxes() {
  const p = vecProviderEl.value;
  vecOnnxBoxEl.classList.toggle('hidden', p !== 'onnx_multilingual');
  vecHttpBoxEl.classList.toggle('hidden', p !== 'local_http');
}

function buildRulePills(rule) {
  const pills = [];
  if (rule.isolated) {
    pills.push({ text: 'isolated', cls: 'pill-isolated' });
  }
  if (rule.collection?.trim()) {
    pills.push({ text: `@${rule.collection.trim()}`, cls: 'col' });
  }
  if (rule.includeExtensions?.length) {
    pills.push({ text: `ext: ${rule.includeExtensions.join(',')}`, cls: 'inc' });
  }
  if (rule.excludeExtensions?.length) {
    pills.push({ text: `−${rule.excludeExtensions.join(',')}`, cls: 'exc' });
  }
  if (rule.includePatterns?.length) {
    pills.push({ text: `+${rule.includePatterns.length} incl`, cls: 'inc' });
  }
  if (rule.excludePatterns?.length) {
    pills.push({ text: `−${rule.excludePatterns.length} glob${rule.excludePatterns.length > 1 ? 's' : ''}`, cls: 'exc' });
  }
  if (pills.length === 0) {
    pills.push({ text: 'global', cls: '' });
  }
  return pills;
}

function searchInFolder(dirPath) {
  const clean = normalizePathSep(dirPath);
  if (!clean) return;
  state.vecCustomFolder = dirPath;
  state.vecScope = `dir:${dirPath}`;
  syncScopeSelect(getFolderRulesFromStatus(state.vecStatus));
  toggleSidebar(true);
  setSidebarTab('search');
  setTimeout(() => vecQueryEl?.focus(), 20);
  if (vecQueryEl.value.trim()) runVectorSearch();
}

function syncScopeSelect(rules) {
  if (!vecScopeEl) return;
  const collections = Array.from(
    new Set(rules.map((r) => (r.collection || '').trim()).filter(Boolean))
  ).sort((a, b) => a.localeCompare(b));
  const prev = state.vecScope;
  vecScopeEl.innerHTML = '';

  const allOpt = document.createElement('option');
  allOpt.value = '';
  allOpt.textContent = rules.length > 0 ? `All indexed (${rules.length})` : 'All indexed';
  vecScopeEl.appendChild(allOpt);

  const addedDirs = new Set();
  if (state.vecCustomFolder) {
    const val = `dir:${state.vecCustomFolder}`;
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = `Only: ${shortFolderLabel(state.vecCustomFolder)}`;
    vecScopeEl.appendChild(opt);
    addedDirs.add(normalizePathSep(state.vecCustomFolder));
  }
  if (state.baseDir && !addedDirs.has(normalizePathSep(state.baseDir)) && !rules.some((r) => normalizePathSep(r.path) === normalizePathSep(state.baseDir))) {
    const opt = document.createElement('option');
    opt.value = `dir:${state.baseDir}`;
    opt.textContent = `Current: ${baseName(state.baseDir)}`;
    vecScopeEl.appendChild(opt);
    addedDirs.add(normalizePathSep(state.baseDir));
  }
  for (const col of collections) {
    const opt = document.createElement('option');
    opt.value = `col:${col}`;
    opt.textContent = `Collection: ${col}`;
    vecScopeEl.appendChild(opt);
  }
  for (const r of rules) {
    if (addedDirs.has(normalizePathSep(r.path))) continue;
    const opt = document.createElement('option');
    opt.value = `dir:${r.path}`;
    opt.textContent = `Folder: ${baseName(r.path)}`;
    vecScopeEl.appendChild(opt);
  }

  if (Array.from(vecScopeEl.options).some((o) => o.value === prev)) {
    vecScopeEl.value = prev;
  } else {
    state.vecScope = '';
    vecScopeEl.value = '';
  }
  vecScopeEl.title = state.vecScope.startsWith('dir:')
    ? `Searching inside: ${state.vecScope.slice(4)}`
    : 'Limit search to a folder or collection';
  if (btnVecScopeClear) {
    btnVecScopeClear.classList.toggle('hidden', !state.vecScope);
  }
}

function renderVecStatus(st, { preserveEditor = false } = {}) {
  if (!st) return;
  state.vecStatus = st;
  const docs = st.stats.documentCount;
  const uniqueDocs = Number.isFinite(st.stats.uniqueDocumentCount) ? st.stats.uniqueDocumentCount : docs;
  const staleDocs = Number(st.stats.staleDocumentCount || 0);
  const chunks = st.stats.chunkCount;
  const sizeStr = formatBytes(st.stats.dbSizeBytes || 0);
  vecCountBadgeEl.textContent = uniqueDocs < docs ? `${uniqueDocs}/${docs} docs · ${sizeStr}` : `${docs} docs · ${sizeStr}`;
  vecCountBadgeEl.title = `${docs} docs (${uniqueDocs} unique) · ${chunks} chunks · ${sizeStr}`;
  statusVecEl.textContent = `Vec: ${uniqueDocs < docs ? `${uniqueDocs}/${docs}` : docs} · ${sizeStr}`;
  if (vecDbSizeEl) {
    vecDbSizeEl.textContent = `${sizeStr} · ${chunks} chunks`;
    vecDbSizeEl.title = st.stats.dbPath || '';
  }
  if (vecStaleBannerEl) {
    if (staleDocs > 0) {
      vecStaleBannerEl.textContent = `${staleDocs} doc${staleDocs === 1 ? '' : 's'} use an older embedding model — click Re-index in Vector DB to upgrade.`;
      vecStaleBannerEl.classList.remove('hidden');
    } else {
      vecStaleBannerEl.classList.add('hidden');
      vecStaleBannerEl.textContent = '';
    }
  }
  scheduleBackgroundIndexPoll(st);
  if (!state.vecIndexing && vecProgressEl) {
    if (st.indexing) {
      vecProgressEl.classList.remove('hidden');
      vecProgressBarEl.classList.add('scanning');
      const prog = st.indexingProgress;
      if (prog && prog.total > 0) {
        const pct = Math.min(100, Math.round(((prog.indexed + prog.skipped) / prog.total) * 100));
        vecProgressBarEl.style.width = `${Math.max(12, pct)}%`;
        vecProgressTextEl.textContent = `Indexing in background (${prog.phase}: ${prog.indexed + prog.skipped}/${prog.total})`;
      } else {
        vecProgressBarEl.style.width = '35%';
        vecProgressTextEl.textContent = 'Indexing in background…';
      }
    } else if (vecProgressTextEl?.textContent.startsWith('Indexing in background')) {
      vecProgressBarEl.classList.remove('scanning');
      vecProgressEl.classList.add('hidden');
    }
  }

  const cfg = st.stats.config || {};
  vecProviderEl.value = cfg.provider || 'onnx_multilingual';
  const exts = Array.isArray(cfg.indexedExtensions) && cfg.indexedExtensions.length > 0
    ? cfg.indexedExtensions
    : ['md'];
  if (vecExtensionsEl) vecExtensionsEl.value = exts.join(', ');
  if (vecExcludeExtsEl) vecExcludeExtsEl.value = (cfg.excludeExtensions || []).join(', ');
  if (vecExcludePatternsEl) vecExcludePatternsEl.value = (cfg.excludePatterns || []).join(', ');
  syncExtChips();

  vecEndpointEl.value = cfg.endpointUrl || '';
  vecModelEl.value = cfg.modelName || '';
  vecApiKeyEl.value = cfg.apiKey || '';
  syncProviderBoxes();

  const rules = Array.isArray(st.stats.folderRules) && st.stats.folderRules.length
    ? st.stats.folderRules
    : (st.stats.folders || []).map((p) => ({
        path: p,
        collection: '',
        includeExtensions: [],
        excludeExtensions: [],
        includePatterns: [],
        excludePatterns: [],
      }));

  syncScopeSelect(rules);
  state.vecLastSignature = `${docs}:${chunks}:${rules.map((r) => `${r.path}|${r.collection || ''}`).join(',')}`;

  // Auto-collapse Vector DB settings once folders are configured (unless user toggled it)
  if (vecSettingsEl && !state.vecSettingsUserToggled) {
    vecSettingsEl.open = rules.length === 0;
  }

  if (preserveEditor && state.vecExpandedRulePath) {
    return;
  }

  vecFoldersEl.innerHTML = '';
  for (const rule of rules) {
    const card = document.createElement('div');
    card.className = 'vec-folder-card';

    const row = document.createElement('div');
    row.className = 'vec-folder-row';

    const info = document.createElement('div');
    info.className = 'vec-folder-info';

    const label = document.createElement('span');
    label.className = 'vec-folder-path';
    label.textContent = baseName(rule.path);
    label.title = rule.path;

    const pillWrap = document.createElement('div');
    pillWrap.className = 'vec-rule-pills';
    for (const pill of buildRulePills(rule)) {
      const span = document.createElement('span');
      span.className = `rule-pill ${pill.cls}`.trim();
      span.textContent = pill.text;
      pillWrap.appendChild(span);
    }
    info.append(label, pillWrap);

    const btns = document.createElement('div');
    btns.className = 'vec-folder-btns';

    const isEditing = state.vecExpandedRulePath === rule.path;
    const gear = document.createElement('button');
    gear.className = `vec-folder-gear${isEditing ? ' active' : ''}`;
    gear.textContent = '⚙';
    gear.title = 'Folder rules';
    gear.addEventListener('click', () => {
      state.vecExpandedRulePath = isEditing ? '' : rule.path;
      state.vecRuleDirty = false;
      renderVecStatus(state.vecStatus);
    });

    const del = document.createElement('button');
    del.className = 'vec-folder-del';
    del.textContent = '×';
    del.title = 'Remove folder';
    del.addEventListener('click', async () => {
      if (state.vecExpandedRulePath === rule.path) {
        state.vecExpandedRulePath = '';
        state.vecRuleDirty = false;
      }
      renderVecStatus(await invoke('vector_remove_folder', { folder: rule.path }));
    });
    btns.append(gear, del);
    row.append(info, btns);
    card.appendChild(row);

    if (isEditing) {
      const editorBox = document.createElement('div');
      editorBox.className = 'vec-folder-editor';

      const makeField = (labelText, value, placeholder) => {
        const lbl = document.createElement('label');
        lbl.className = 'vec-label';
        lbl.textContent = labelText;
        const inp = document.createElement('input');
        inp.type = 'text';
        inp.className = 'vec-input';
        inp.value = (value || []).join(', ');
        inp.placeholder = placeholder;
        inp.addEventListener('input', () => { state.vecRuleDirty = true; });
        editorBox.append(lbl, inp);
        return inp;
      };

      const colInp = makeField('Collection (optional)', rule.collection ? [rule.collection] : [], 'e.g. docs, notes');
      const incExtInp = makeField('Include ext (blank = global)', rule.includeExtensions, 'e.g. md, txt or *');
      const excExtInp = makeField('Exclude ext', rule.excludeExtensions, 'e.g. log, tmp');
      const excGlobInp = makeField('Exclude globs', rule.excludePatterns, 'draft*, Archive/**');
      const incGlobInp = makeField('Include globs (optional)', rule.includePatterns, 'notes/**');

      const isoLabel = document.createElement('label');
      isoLabel.className = 'vec-checkbox-row';
      const isoCb = document.createElement('input');
      isoCb.type = 'checkbox';
      isoCb.checked = Boolean(rule.isolated);
      isoCb.addEventListener('change', () => { state.vecRuleDirty = true; });
      const isoSpan = document.createElement('span');
      isoSpan.textContent = 'Isolate from unfiltered search (opt-in only)';
      isoLabel.append(isoCb, isoSpan);
      editorBox.appendChild(isoLabel);

      const actions = document.createElement('div');
      actions.className = 'vec-folder-editor-actions';

      const resetBtn = document.createElement('button');
      resetBtn.className = 'small-btn';
      resetBtn.textContent = 'Reset';
      resetBtn.addEventListener('click', async () => {
        const updated = {
          path: rule.path,
          collection: '',
          includeExtensions: [],
          excludeExtensions: [],
          includePatterns: [],
          excludePatterns: [],
          isolated: false,
        };
        try {
          const next = await invoke('vector_update_folder_rule', { rule: updated });
          state.vecExpandedRulePath = '';
          state.vecRuleDirty = false;
          renderVecStatus(next);
          showToast('Folder rules reset');
        } catch (err) {
          showToast(`Rule error: ${err}`);
        }
      });

      const saveBtn = document.createElement('button');
      saveBtn.className = 'small-btn primary';
      saveBtn.textContent = 'Save';
      saveBtn.addEventListener('click', async () => {
        const updated = {
          path: rule.path,
          collection: colInp.value.trim(),
          includeExtensions: parseCsvList(incExtInp.value, { isExt: true }),
          excludeExtensions: parseCsvList(excExtInp.value, { isExt: true }),
          excludePatterns: parseCsvList(excGlobInp.value),
          includePatterns: parseCsvList(incGlobInp.value),
          isolated: Boolean(isoCb.checked),
        };
        try {
          const next = await invoke('vector_update_folder_rule', { rule: updated });
          state.vecExpandedRulePath = '';
          state.vecRuleDirty = false;
          renderVecStatus(next);
          showToast('Folder rules saved');
        } catch (err) {
          showToast(`Rule error: ${err}`);
        }
      });

      actions.append(resetBtn, saveBtn);
      editorBox.appendChild(actions);
      card.appendChild(editorBox);
    }

    vecFoldersEl.appendChild(card);
  }
}

// Another process (CLI, MCP) is indexing: look again every few seconds until it is done.
let backgroundIndexTimer = null;
function scheduleBackgroundIndexPoll(st) {
  clearTimeout(backgroundIndexTimer);
  backgroundIndexTimer = null;
  if (!st.indexing || state.vecIndexing) return;
  backgroundIndexTimer = setTimeout(() => {
    backgroundIndexTimer = null;
    refreshVecStatus({ syncResults: true });
  }, 2500);
}

let vecStatusInFlight = false;
async function refreshVecStatus({ syncResults = false } = {}) {
  if (!isTauri() || vecStatusInFlight) return;
  vecStatusInFlight = true;
  try {
    const st = await invoke('vector_get_status');
    renderVecStatus(st, { preserveEditor: true });
    // While indexing, the counts change all the time; the open results are refreshed once at the end.
    if (st.indexing) return;
    const changed = state.vecSyncedSignature && state.vecSyncedSignature !== state.vecLastSignature;
    if (syncResults || !state.vecSyncedSignature) state.vecSyncedSignature = state.vecLastSignature;
    if (syncResults && changed) {
      if (state.sidebarOpen && state.sidebarTab === 'search' && vecQueryEl.value.trim()) {
        runVectorSearch({ keepLimit: true });
      } else if (state.sidebarOpen && state.sidebarTab === 'related') {
        refreshRelated();
      }
    }
  } catch {
  } finally {
    vecStatusInFlight = false;
  }
}

function extractHighlightTerms(query) {
  const raw = String(query || '');
  const terms = [];
  const rest = raw.replace(/"([^"]+)"/g, (_, phrase) => {
    const clean = phrase.trim();
    if (clean.length >= 2) terms.push(clean);
    return ' ';
  });
  for (const part of rest.split(/\s+/)) {
    const clean = part.replace(/^["']+|["']+$/g, '').trim();
    if (clean.length >= 2) terms.push(clean);
  }
  return Array.from(new Set(terms)).sort((a, b) => b.length - a.length);
}

function appendHighlightedText(container, text, query) {
  const src = String(text || '');
  const terms = extractHighlightTerms(query);

  if (!terms.length || !src) {
    container.textContent = src;
    return;
  }

  // Build Turkish-aware case-insensitive pattern (i/İ/I/ı fold cleanly at exact offsets)
  const escaped = terms.map((t) =>
    t
      .replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      .replace(/[iİIı]/g, '[iİIı]')
  );
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  let lastIdx = 0;
  let match;
  while ((match = re.exec(src)) !== null) {
    if (match.index > lastIdx) {
      container.appendChild(document.createTextNode(src.slice(lastIdx, match.index)));
    }
    const mk = document.createElement('mark');
    mk.textContent = match[0];
    container.appendChild(mk);
    lastIdx = re.lastIndex;
    if (match[0].length === 0) break;
  }
  if (lastIdx < src.length) {
    container.appendChild(document.createTextNode(src.slice(lastIdx)));
  }
}

let vecDebounceTimer = null;
let vecShownKeys = new Set();
let vecResultLimit = SEARCH_PAGE_SIZE;

function queryVectorSearch(query, topK) {
  const params = { query, topK, mode: state.vecSearchMode };
  if (state.vecScope.startsWith('col:')) {
    params.collection = state.vecScope.slice(4);
  } else if (state.vecScope.startsWith('dir:')) {
    params.folder = state.vecScope.slice(4);
  }
  return invoke('vector_search', params);
}

function createResultCard(h, q) {
  const card = document.createElement('div');
  card.className = 'vec-result-item';
  const pct = h.semanticScore > 0 ? `${Math.round(h.semanticScore * 100)}%` : h.score.toFixed(3);
  card.innerHTML = `
    <div class="vec-result-top">
      <span class="vec-result-title"></span>
      <span class="vec-result-score">${pct}</span>
    </div>
    <div class="vec-result-meta"></div>
    <div class="vec-result-snippet"></div>`;
  card.querySelector('.vec-result-title').textContent = h.title || h.fileName;
  const dupTag = h.duplicateCount > 0 ? ` · +${h.duplicateCount} cop${h.duplicateCount === 1 ? 'y' : 'ies'}` : '';
  card.querySelector('.vec-result-meta').textContent = `${h.fileName} · ${h.heading} (L${h.startLine})${dupTag}`;
  appendHighlightedText(card.querySelector('.vec-result-snippet'), h.snippet, q);
  card.addEventListener('click', () => openDocumentPath(h.path, { jumpToLine: h.startLine }));
  return card;
}

function renderResultCount(hasMore) {
  const n = vecShownKeys.size;
  vecResultsMetaEl.textContent = hasMore ? `First ${n} results` : `${n} result${n === 1 ? '' : 's'}`;
  vecResultsMetaEl.classList.remove('hidden');
}

function createShowMoreButton(q, seq) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'small-btn vec-more-btn';
  btn.textContent = 'Show more';
  btn.addEventListener('click', async () => {
    btn.disabled = true;
    btn.textContent = 'Loading…';
    const limit = vecResultLimit + SEARCH_PAGE_SIZE;
    try {
      const hits = await queryVectorSearch(q, limit + 1);
      if (seq !== state.vecSearchSeq) return;
      vecResultLimit = limit;
      const { fresh, hasMore } = takeNewResults(vecShownKeys, hits, limit);
      for (const h of fresh) btn.before(createResultCard(h, q));
      renderResultCount(hasMore);
      if (!hasMore) btn.remove();
    } catch (err) {
      if (seq === state.vecSearchSeq) showToast(`Search error: ${err}`);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Show more';
    }
  });
  return btn;
}

/** `keepLimit` repeats the search on screen as far down as the user has already opened it. */
async function runVectorSearch({ keepLimit = false } = {}) {
  const seq = ++state.vecSearchSeq;
  const q = vecQueryEl.value.trim();
  btnVecClear.classList.toggle('hidden', q.length === 0);
  if (!q) {
    vecResultsMetaEl.classList.add('hidden');
    renderEmptyMessage(vecResultsEl, 'Type to search across your indexed notes.');
    return;
  }
  if (!isTauri()) return;
  if (!keepLimit) vecResultLimit = SEARCH_PAGE_SIZE;
  const limit = vecResultLimit;
  renderEmptyMessage(vecResultsEl, 'Searching…');
  try {
    const hits = await queryVectorSearch(q, limit + 1);
    if (seq !== state.vecSearchSeq) return;
    if (!hits.length) {
      vecResultsMetaEl.classList.add('hidden');
      renderEmptyMessage(vecResultsEl, 'No matching notes found.');
      return;
    }
    vecShownKeys = new Set();
    const { fresh, hasMore } = takeNewResults(vecShownKeys, hits, limit);
    vecResultsEl.replaceChildren(...fresh.map((h) => createResultCard(h, q)));
    if (hasMore) vecResultsEl.appendChild(createShowMoreButton(q, seq));
    vecResultsEl.scrollTop = 0;
    renderResultCount(hasMore);
  } catch (err) {
    if (seq !== state.vecSearchSeq) return;
    vecResultsMetaEl.classList.add('hidden');
    renderEmptyMessage(vecResultsEl, `Search error: ${err}`);
  }
}

async function refreshRelated() {
  if (!isTauri()) return;
  renderEmptyMessage(vecRelatedListEl, 'Finding similar notes…');
  try {
    const docs = await invoke('vector_related', {
      path: state.filePath || '',
      contentPreview: editor.getContent().slice(0, 1200),
      topK: 10,
    });
    if (!docs.length) {
      renderEmptyMessage(vecRelatedListEl, 'No related notes yet. Index folders in Search tab.');
      return;
    }
    vecRelatedListEl.innerHTML = '';
    for (const d of docs) {
      const card = document.createElement('div');
      card.className = 'vec-result-item';
      card.innerHTML = `
        <div class="vec-result-top">
          <span class="vec-result-title"></span>
          <span class="vec-result-score">${Math.round(d.score * 100)}%</span>
        </div>
        <div class="vec-result-meta"></div>`;
      card.querySelector('.vec-result-title').textContent = d.title || d.fileName;
      card.querySelector('.vec-result-meta').textContent = `${d.fileName} · ${d.heading}`;
      card.addEventListener('click', () => openDocumentPath(d.path));
      vecRelatedListEl.appendChild(card);
    }
  } catch (err) {
    renderEmptyMessage(vecRelatedListEl, `Error: ${err}`);
  }
}

async function saveVecConfig() {
  const rawExts = parseCsvList(vecExtensionsEl?.value || 'md', { isExt: true });
  const cfg = {
    provider: vecProviderEl.value,
    endpointUrl: vecEndpointEl.value.trim(),
    modelName: vecModelEl.value.trim(),
    apiKey: vecApiKeyEl.value,
    indexedExtensions: rawExts.length > 0 ? rawExts : ['md'],
    excludeExtensions: parseCsvList(vecExcludeExtsEl?.value || '', { isExt: true }),
    excludePatterns: parseCsvList(vecExcludePatternsEl?.value || ''),
  };
  try {
    renderVecStatus(await invoke('vector_update_config', { config: cfg }));
    showToast('Vector DB settings saved');
  } catch (err) {
    showToast(`Config error: ${err}`);
  }
}

// Vector DB controls wiring
if (vecSettingsEl) {
  vecSettingsEl.querySelector('summary')?.addEventListener('click', () => {
    state.vecSettingsUserToggled = true;
  });
}
if (vecExtensionsEl) {
  vecExtensionsEl.addEventListener('change', () => {
    syncExtChips();
    saveVecConfig();
  });
}
if (vecExcludeExtsEl) vecExcludeExtsEl.addEventListener('change', saveVecConfig);
if (vecExcludePatternsEl) vecExcludePatternsEl.addEventListener('change', saveVecConfig);
document.querySelectorAll('#vec-ext-chips .ext-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    const ext = chip.getAttribute('data-ext');
    const current = parseCsvList(vecExtensionsEl?.value || 'md', { isExt: true });
    let next;
    if (ext === '*') {
      next = current.includes('*') ? ['md'] : ['*'];
    } else {
      const base = current.filter((x) => x !== '*');
      next = base.includes(ext) ? base.filter((x) => x !== ext) : [...base, ext];
      if (!next.length) next = ['md'];
    }
    if (vecExtensionsEl) vecExtensionsEl.value = next.join(', ');
    syncExtChips();
    saveVecConfig();
  });
});

vecQueryEl.addEventListener('input', () => {
  btnVecClear.classList.toggle('hidden', vecQueryEl.value.trim().length === 0);
  clearTimeout(vecDebounceTimer);
  vecDebounceTimer = setTimeout(() => runVectorSearch(), 220);
});
vecQueryEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    clearTimeout(vecDebounceTimer);
    runVectorSearch();
  }
});
btnVecClear.addEventListener('click', () => {
  state.vecSearchSeq++;
  clearTimeout(vecDebounceTimer);
  vecQueryEl.value = '';
  btnVecClear.classList.add('hidden');
  vecResultsMetaEl.classList.add('hidden');
  renderEmptyMessage(vecResultsEl, 'Type to search across your indexed notes.');
  vecQueryEl.focus();
});
if (vecScopeEl) {
  vecScopeEl.addEventListener('change', () => {
    state.vecScope = vecScopeEl.value;
    if (btnVecScopeClear) btnVecScopeClear.classList.toggle('hidden', !state.vecScope);
    vecScopeEl.title = state.vecScope.startsWith('dir:')
      ? `Searching inside: ${state.vecScope.slice(4)}`
      : 'Limit search to a folder or collection';
    if (vecQueryEl.value.trim()) runVectorSearch();
  });
}
if (btnVecScopePick) {
  btnVecScopePick.addEventListener('click', async () => {
    const dir = await openFolderDialog();
    if (dir) searchInFolder(dir);
  });
}
if (btnVecScopeClear) {
  btnVecScopeClear.addEventListener('click', () => {
    state.vecScope = '';
    state.vecCustomFolder = '';
    syncScopeSelect(getFolderRulesFromStatus(state.vecStatus));
    if (vecQueryEl.value.trim()) runVectorSearch();
  });
}
if (btnVecCompact) {
  btnVecCompact.addEventListener('click', async () => {
    const prev = btnVecCompact.textContent;
    btnVecCompact.disabled = true;
    btnVecCompact.textContent = 'Compacting…';
    try {
      const st = await invoke('vector_compact');
      renderVecStatus(st);
      showToast(`DB compacted (${formatBytes(st.stats.dbSizeBytes || 0)})`);
    } catch (err) {
      showToast(`Compact error: ${err}`);
    } finally {
      btnVecCompact.disabled = false;
      btnVecCompact.textContent = prev;
    }
  });
}
document.querySelectorAll('.vec-mode-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.getAttribute('data-search-mode') || 'hybrid';
    state.vecSearchMode = mode;
    document.querySelectorAll('.vec-mode-btn').forEach((b) => {
      b.classList.toggle('active', b.getAttribute('data-search-mode') === mode);
    });
    syncProviderBoxes();
    if (vecQueryEl.value.trim()) runVectorSearch();
  });
});
const btnCopyMcp = document.getElementById('btn-copy-mcp');
if (btnCopyMcp) {
  btnCopyMcp.addEventListener('click', async () => {
    try {
      const cfg = await invoke('vector_get_mcp_config');
      const text = cfg?.mcpJson || JSON.stringify(cfg, null, 2);
      let copied = false;
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(text);
          copied = true;
        } catch {}
      }
      if (!copied) {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand('copy');
        ta.remove();
      }
      showToast(copied ? 'MCP config copied' : 'Copy failed');
    } catch (err) {
      showToast(`MCP config error: ${err}`);
    }
  });
}
vecProviderEl.addEventListener('change', async () => {
  syncProviderBoxes();
  await saveVecConfig();
});
document.getElementById('btn-vec-save-cfg').addEventListener('click', saveVecConfig);
document.getElementById('btn-vec-add-folder').addEventListener('click', async () => {
  const dir = await openFolderDialog();
  if (dir) {
    renderVecStatus(await invoke('vector_add_folder', { folder: dir }));
    showToast('Folder added');
  }
});
document.getElementById('btn-vec-add-docs').addEventListener('click', async () => {
  if (!state.homeDir) state.homeDir = await invoke('get_home_dir');
  if (state.homeDir) {
    try {
      renderVecStatus(await invoke('vector_add_folder', { folder: `${state.homeDir}/Documents` }));
      showToast('Added ~/Documents');
    } catch (err) {
      showToast(`${err}`);
    }
  }
});
if (btnVecReindex) {
  btnVecReindex.addEventListener('click', async () => {
    if (state.vecIndexing) {
      vecProgressTextEl.textContent = 'Stopping…';
      await invoke('vector_cancel_reindex').catch(() => {});
      return;
    }
    state.vecIndexing = true;
    btnVecReindex.textContent = 'Stop';
    btnVecReindex.classList.remove('primary');
    btnVecReindex.classList.add('danger');
    vecProgressEl.classList.remove('hidden');
    vecProgressBarEl.classList.add('scanning');
    vecProgressBarEl.style.width = '25%';
    vecProgressTextEl.textContent = 'Scanning folders…';
    try {
      const st = await invoke('vector_reindex');
      renderVecStatus(st);
      if (vecProgressTextEl.textContent.startsWith('Indexing stopped')) {
        showToast('Indexing stopped');
      } else {
        showToast(`Indexed ${st.stats.documentCount} docs`);
      }
    } catch (err) {
      vecProgressBarEl.classList.remove('scanning');
      vecProgressEl.classList.add('hidden');
      showToast(`Index error: ${err}`);
    } finally {
      state.vecIndexing = false;
      btnVecReindex.textContent = 'Re-index';
      btnVecReindex.classList.remove('danger');
      btnVecReindex.classList.add('primary');
      vecProgressBarEl.classList.remove('scanning');
    }
  });
}
document.getElementById('btn-vec-init-onnx').addEventListener('click', async () => {
  showToast('Downloading/loading MultilingualE5Small ONNX…');
  try {
    renderVecStatus(await invoke('vector_init_onnx'));
    showToast('ONNX model ready offline!');
  } catch (err) {
    showToast(`ONNX error: ${err}`);
  }
});
document.getElementById('btn-related-refresh').addEventListener('click', refreshRelated);

// ---------- Mode, A4, Sidebar, Divider ----------
function setMode(mode) {
  if (!['edit', 'split', 'view'].includes(mode)) return;
  const prevMode = state.mode;
  state.mode = mode;
  appEl.classList.remove('mode-edit', 'mode-split', 'mode-view');
  appEl.classList.add(`mode-${mode}`);
  document.querySelectorAll('.segmented button').forEach((b) => {
    b.classList.toggle('active', b.getAttribute('data-mode') === mode);
  });
  if (mode === 'split' && prevMode !== 'split' && state.scrollSync) {
    requestAnimationFrame(() => {
      if (state.mode !== 'split') return;
      state.scrollOwner = prevMode === 'view' ? 'view' : 'edit';
      state.suppressEditScrollUntil = 0;
      state.suppressViewScrollUntil = 0;
      if (prevMode === 'view') syncEditorToView();
      else syncViewToEditor();
      scheduleTocActiveSync();
    });
  } else {
    scheduleTocActiveSync();
  }
}

function toggleA4() {
  state.a4Mode = !state.a4Mode;
  appEl.classList.toggle('a4-mode', state.a4Mode);
  btnA4.classList.toggle('active', state.a4Mode);
  localStorage.setItem('marklens-a4', state.a4Mode ? '1' : '0');
  renderMermaidBlocks();
  showToast(state.a4Mode ? 'A4 Page Preview ON' : 'Continuous View');
}

function toggleSidebar(force) {
  state.sidebarOpen = typeof force === 'boolean' ? force : !state.sidebarOpen;
  appEl.classList.toggle('sidebar-closed', !state.sidebarOpen);
  document.getElementById('btn-sidebar').classList.toggle('active', state.sidebarOpen);
  if (state.sidebarOpen) {
    if (state.sidebarTab === 'files') refreshFolderTree();
    if (state.sidebarTab === 'related') refreshRelated();
    if (state.sidebarTab === 'search') refreshVecStatus();
  }
}

function setSidebarTab(tab) {
  state.sidebarTab = tab;
  document.querySelectorAll('.sidebar-tab').forEach((t) => {
    t.classList.toggle('active', t.getAttribute('data-tab') === tab);
  });
  sidebarTocEl.classList.toggle('hidden', tab !== 'toc');
  sidebarFilesEl.classList.toggle('hidden', tab !== 'files');
  sidebarSearchEl.classList.toggle('hidden', tab !== 'search');
  sidebarRelatedEl.classList.toggle('hidden', tab !== 'related');
  if (tab === 'files') refreshFolderTree();
  if (tab === 'search') { refreshVecStatus(); vecQueryEl.focus(); }
  if (tab === 'related') refreshRelated();
}

function toggleScrollSync() {
  state.scrollSync = !state.scrollSync;
  btnSync.classList.toggle('active', state.scrollSync);
  if (state.scrollSync && state.mode === 'split') {
    state.scrollOwner = 'edit';
    state.suppressEditScrollUntil = 0;
    syncViewToEditor();
  }
  showToast(state.scrollSync ? 'Scroll sync ON' : 'Scroll sync OFF');
}

function toggleTheme(forceSystem = false) {
  if (forceSystem) {
    state.themePref = 'system';
    localStorage.setItem('marklens-theme', 'system');
    applyTheme();
    showToast(`Theme: System (${state.effectiveTheme})`);
    return;
  }
  state.themePref = state.effectiveTheme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('marklens-theme', state.themePref);
  applyTheme();
}

function cycleTheme() {
  toggleTheme(false);
}

function adjustZoom(delta) {
  state.zoom = delta === 0 ? 1.0 : Math.min(2.0, Math.max(0.65, Number((state.zoom + delta).toFixed(2))));
  document.documentElement.style.setProperty('--preview-zoom', String(state.zoom));
  statusZoomEl.textContent = `${Math.round(state.zoom * 100)}%`;
}

// Drag divider
let dragging = false;
dividerEl.addEventListener('mousedown', (e) => {
  e.preventDefault();
  dragging = true;
  dividerEl.classList.add('dragging');
  document.body.style.cursor = 'col-resize';
});
window.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  const rect = document.getElementById('panes').getBoundingClientRect();
  const ratio = Math.min(0.8, Math.max(0.2, (e.clientX - rect.left) / rect.width));
  document.documentElement.style.setProperty('--split-ratio', String(ratio));
  localStorage.setItem('marklens-split', String(ratio));
});
window.addEventListener('mouseup', () => {
  if (!dragging) return;
  dragging = false;
  dividerEl.classList.remove('dragging');
  document.body.style.cursor = '';
});
dividerEl.addEventListener('dblclick', () => {
  document.documentElement.style.setProperty('--split-ratio', '0.5');
  localStorage.setItem('marklens-split', '0.5');
});

// Toolbar wiring
document.getElementById('btn-sidebar').addEventListener('click', () => toggleSidebar());
btnBack.addEventListener('click', goBack);
btnForward.addEventListener('click', goForward);
document.querySelectorAll('.segmented button').forEach((b) => {
  b.addEventListener('click', () => setMode(b.getAttribute('data-mode')));
});
document.querySelectorAll('.sidebar-tab').forEach((t) => {
  t.addEventListener('click', () => setSidebarTab(t.getAttribute('data-tab')));
});
btnA4.addEventListener('click', toggleA4);
document.getElementById('btn-search-vec').addEventListener('click', () => {
  toggleSidebar(true);
  setSidebarTab('search');
});
btnSync.addEventListener('click', toggleScrollSync);
document.getElementById('btn-find').addEventListener('click', () => { if (state.mode === 'view') setMode('split'); editor.openSearch(); });
document.getElementById('btn-theme').addEventListener('click', (e) => toggleTheme(e.altKey));
document.getElementById('btn-export-pdf').addEventListener('click', () => exportPdf({ quick: true }));

// ---------- Direct Keyboard Shortcuts (with dedup guard against menu accelerators) ----------
const lastActionAt = new Map();
function runAction(action) {
  const now = Date.now();
  const prev = lastActionAt.get(action) || 0;
  if (now - prev < 35) return;
  lastActionAt.set(action, now);

  switch (action) {
    case 'new': newBlankDocument(); break;
    case 'open': promptOpenFile(); break;
    case 'save': saveDocument(false); break;
    case 'save-as': saveDocument(true); break;
    case 'export-pdf-quick': exportPdf({ quick: true }); break;
    case 'export-pdf': exportPdf({ quick: false }); break;
    case 'export-html': exportHtml(); break;
    case 'print': window.print(); break;
    case 'find':
      if (state.mode === 'view') setMode('split');
      editor.openSearch();
      break;
    case 'vector-search':
      toggleSidebar(true);
      setSidebarTab('search');
      setTimeout(() => vecQueryEl?.focus(), 20);
      break;
    case 'mode-edit': setMode('edit'); break;
    case 'mode-split': setMode('split'); break;
    case 'mode-view': setMode('view'); break;
    case 'toggle-a4': toggleA4(); break;
    case 'toggle-sidebar': toggleSidebar(); break;
    case 'toggle-sync': toggleScrollSync(); break;
    case 'cycle-theme': toggleTheme(false); break;
    case 'zoom-in': adjustZoom(0.1); break;
    case 'zoom-out': adjustZoom(-0.1); break;
    case 'zoom-reset': adjustZoom(0); break;
    case 'nav-back': goBack(); break;
    case 'nav-forward': goForward(); break;
    case 'explorer-expand-all': expandAllFolders(); break;
    case 'explorer-collapse-all': collapseAllFolders(); break;
    case 'reveal-finder': if (state.filePath) invoke('reveal_path', { path: state.filePath }); break;
  }
}

window.addEventListener('keydown', (e) => {
  const mod = e.metaKey || e.ctrlKey;
  if (!mod) return;

  const key = (e.key || '').toLowerCase();
  const code = e.code || '';

  // Never intercept standard editing shortcuts
  if (!e.shiftKey && !e.altKey && ['c', 'v', 'x', 'a', 'z'].includes(key)) return;
  if (e.shiftKey && !e.altKey && key === 'z') return;

  let action = null;
  if (e.altKey && !e.shiftKey) {
    if (code === 'KeyE' || key === 'e') action = 'export-pdf-quick';
    else if (code === 'BracketRight' || key === ']') action = 'explorer-expand-all';
    else if (code === 'BracketLeft' || key === '[') action = 'explorer-collapse-all';
  } else if (e.shiftKey && !e.altKey) {
    if (code === 'KeyK' || key === 'k') action = 'vector-search';
    else if (code === 'KeyP' || key === 'p') action = 'toggle-a4';
    else if (code === 'KeyE' || key === 'e') action = 'export-pdf';
    else if (code === 'KeyL' || key === 'l') action = 'toggle-sync';
    else if (code === 'KeyT' || key === 't') action = 'cycle-theme';
    else if (code === 'KeyS' || key === 's') action = 'save-as';
    else if (key === '+') action = 'zoom-in';
  } else if (!e.altKey && !e.shiftKey) {
    if (key === '1' || code === 'Digit1') action = 'mode-edit';
    else if (key === '2' || code === 'Digit2') action = 'mode-split';
    else if (key === '3' || code === 'Digit3') action = 'mode-view';
    else if (key === 'b' || code === 'KeyB') action = 'toggle-sidebar';
    else if (key === 's' || code === 'KeyS') action = 'save';
    else if (key === 'o' || code === 'KeyO') action = 'open';
    else if (key === 'n' || code === 'KeyN') action = 'new';
    else if (key === 'f' || code === 'KeyF') action = 'find';
    else if ((key === '[' || code === 'BracketLeft') && !e.target?.closest?.('.cm-editor')) action = 'nav-back';
    else if ((key === ']' || code === 'BracketRight') && !e.target?.closest?.('.cm-editor')) action = 'nav-forward';
    else if (key === '=' || key === '+' || code === 'Equal') action = 'zoom-in';
    else if (key === '-' || code === 'Minus') action = 'zoom-out';
    else if (key === '0' || code === 'Digit0') action = 'zoom-reset';
  }

  if (action) {
    e.preventDefault();
    e.stopPropagation();
    runAction(action);
  }
}, { capture: true });

document.getElementById('btn-reload-disk').addEventListener('click', () => {
  if (state.pendingExternalContent != null) {
    const content = state.pendingExternalContent;
    state.pendingExternalContent = null;
    externalBannerEl.classList.add('hidden');
    editor.setContent(content, { preserveView: true });
    state.dirty = false;
    updateDirtyUI();
    updateStats(content);
    doRender(content);
    showToast('Reloaded from disk');
  }
});
document.getElementById('btn-keep-local').addEventListener('click', () => {
  state.pendingExternalContent = null;
  externalBannerEl.classList.add('hidden');
});

// Restore preferences
const savedTheme = localStorage.getItem('marklens-theme');
if (['system', 'light', 'dark'].includes(savedTheme)) state.themePref = savedTheme;
const savedSplit = parseFloat(localStorage.getItem('marklens-split') || '');
if (Number.isFinite(savedSplit) && savedSplit >= 0.2 && savedSplit <= 0.8) {
  document.documentElement.style.setProperty('--split-ratio', String(savedSplit));
}
if (localStorage.getItem('marklens-a4') === '1') {
  state.a4Mode = true;
  appEl.classList.add('a4-mode');
  btnA4.classList.add('active');
}
applyTheme();

// ---------- Tauri Events & Startup ----------
async function bootstrap() {
  if (!isTauri()) {
    doRender('# MarkLens\n\nRunning in browser preview mode.');
    return;
  }

  state.homeDir = await invoke('get_home_dir').catch(() => '');
  refreshVecStatus();

  await listen('menu-action', (event) => {
    runAction(event.payload);
  });

  await listen('open-files', (event) => {
    const list = event.payload;
    if (Array.isArray(list) && list.length > 0) {
      openDocumentPath(list[0]);
    }
  });

  await listen('file-changed', (event) => {
    const { path, content } = event.payload || {};
    if (!path || path !== state.filePath) return;
    if (!state.dirty) {
      editor.setContent(content, { preserveView: true });
      updateStats(content);
      doRender(content);
      showToast('Reloaded from disk');
    } else {
      state.pendingExternalContent = content;
      externalBannerEl.classList.remove('hidden');
    }
  });

  await listen('vector-progress', (event) => {
    const p = event.payload;
    if (!p) return;
    if (p.error) {
      vecProgressBarEl.classList.remove('scanning');
      vecProgressTextEl.textContent = `Error: ${p.error}`;
      return;
    }
    if (p.phase === 'preparing' || p.phase === 'compacting') {
      vecProgressEl.classList.remove('hidden');
      vecProgressBarEl.classList.add('scanning');
      vecProgressTextEl.textContent = p.phase === 'preparing' ? 'Preparing database…' : 'Compacting database…';
      return;
    }
    if (p.phase === 'cleaning') {
      vecProgressBarEl.classList.add('scanning');
      vecProgressBarEl.style.width = '100%';
      vecProgressTextEl.textContent = `Removing old entries… ${p.partDone}/${p.partTotal}`;
      return;
    }
    if (p.phase === 'scanning') {
      vecProgressEl.classList.remove('hidden');
      vecProgressBarEl.classList.add('scanning');
      vecProgressBarEl.style.width = '35%';
      vecProgressTextEl.textContent = `Scanning… ${p.total} files found (${p.currentFile})`;
      return;
    }
    if (p.phase === 'loading_model') {
      vecProgressEl.classList.remove('hidden');
      vecProgressBarEl.classList.add('scanning');
      vecProgressBarEl.style.width = '45%';
      vecProgressTextEl.textContent = 'Downloading / loading Multilingual E5 ONNX model…';
      return;
    }
    if (p.phase === 'cancelled') {
      vecProgressBarEl.classList.remove('scanning');
      vecProgressBarEl.style.width = '100%';
      vecProgressTextEl.textContent = `Indexing stopped (${p.indexed} updated)`;
      setTimeout(() => vecProgressEl.classList.add('hidden'), 2200);
      return;
    }
    vecProgressBarEl.classList.remove('scanning');
    const done = p.indexed + p.skipped;
    const pct = p.total > 0 ? Math.min(100, Math.round((done / p.total) * 100)) : 100;
    vecProgressBarEl.style.width = `${pct}%`;
    vecProgressTextEl.textContent = p.done
      ? `Done: ${p.indexed} indexed, ${p.skipped} unchanged`
      : `${done}/${p.total} — ${p.currentFile}${p.partTotal > 0 ? ` (part ${p.partDone}/${p.partTotal})` : ''}`;
    if (p.done) setTimeout(() => vecProgressEl.classList.add('hidden'), 2200);
  });

  await listen('vector-db-updated', () => {
    // Our own run reports through vector-progress; for others the poll timer is already set.
    if (state.vecIndexing || backgroundIndexTimer) return;
    refreshVecStatus({ syncResults: true });
  });

  let lastFocusSync = 0;
  window.addEventListener('focus', () => {
    const now = Date.now();
    if (now - lastFocusSync < 1500) return;
    lastFocusSync = now;
    refreshVecStatus({ syncResults: true });
  });

  // Load file passed via CLI or Finder double-click
  const pending = await invoke('consume_pending_files').catch(() => []);
  if (Array.isArray(pending) && pending.length > 0) {
    await openDocumentPath(pending[0], { force: true });
  } else {
    newBlankDocument({ force: true });
  }
}

bootstrap();
