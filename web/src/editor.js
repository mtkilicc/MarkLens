import { EditorState, Compartment } from '@codemirror/state';
import { EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter, drawSelection } from '@codemirror/view';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { search, searchKeymap, openSearchPanel } from '@codemirror/search';
import { markdown, markdownLanguage } from '@codemirror/lang-markdown';
import { yamlFrontmatter } from '@codemirror/lang-yaml';
import { languages } from '@codemirror/language-data';
import { syntaxHighlighting, defaultHighlightStyle, bracketMatching, HighlightStyle } from '@codemirror/language';
import { oneDark } from '@codemirror/theme-one-dark';
import { tags } from '@lezer/highlight';

const lightHighlight = HighlightStyle.define([
  { tag: tags.heading, color: '#0b4f8a', fontWeight: '700' },
  { tag: tags.strong, fontWeight: '700', color: '#1f2328' },
  { tag: tags.emphasis, fontStyle: 'italic' },
  { tag: tags.strikethrough, textDecoration: 'line-through', color: '#656d76' },
  { tag: tags.link, color: '#0969da', textDecoration: 'underline' },
  { tag: tags.url, color: '#0969da' },
  { tag: tags.monospace, color: '#8250df', fontFamily: '"SF Mono", ui-monospace, Menlo, monospace' },
  { tag: tags.quote, color: '#57606a', fontStyle: 'italic' },
  { tag: tags.meta, color: '#6e7781' },
  { tag: tags.comment, color: '#6e7781' },
  { tag: tags.keyword, color: '#cf222e' },
  { tag: tags.string, color: '#0a3069' },
  { tag: tags.number, color: '#0550ae' },
  { tag: tags.propertyName, color: '#116329' },
]);

const lightTheme = EditorView.theme({
  '&': {
    backgroundColor: '#ffffff',
    color: '#1f2328',
    height: '100%',
    fontSize: '14px',
  },
  '.cm-content': {
    fontFamily: '"SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace',
    lineHeight: '1.65',
    padding: '20px 24px 120px 16px',
    caretColor: '#0969da',
  },
  '.cm-gutters': {
    backgroundColor: '#f8f9fb',
    color: '#8c959f',
    borderRight: '1px solid #eaeef2',
    fontFamily: '"SF Mono", ui-monospace, Menlo, monospace',
    fontSize: '12px',
  },
  '.cm-activeLine': { backgroundColor: '#f3f6fb' },
  '.cm-activeLineGutter': { backgroundColor: '#e9eff8', color: '#24292f' },
  '.cm-selectionBackground, ::selection': { backgroundColor: '#cce2ff !important' },
  '.cm-scroller': { overflow: 'auto' },
}, { dark: false });

const darkBaseTheme = EditorView.theme({
  '&': {
    backgroundColor: '#0d1117',
    color: '#e6edf3',
    height: '100%',
    fontSize: '14px',
  },
  '.cm-content': {
    fontFamily: '"SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace',
    lineHeight: '1.65',
    padding: '20px 24px 120px 16px',
  },
  '.cm-gutters': {
    backgroundColor: '#0d1117',
    color: '#6e7681',
    borderRight: '1px solid #21262d',
    fontFamily: '"SF Mono", ui-monospace, Menlo, monospace',
    fontSize: '12px',
  },
  '.cm-activeLine': { backgroundColor: '#161b22' },
  '.cm-activeLineGutter': { backgroundColor: '#161b22', color: '#c9d1d9' },
  '.cm-scroller': { overflow: 'auto' },
}, { dark: true });

export function createEditor(parent, { onChange, onScroll, theme = 'light' }) {
  const themeComp = new Compartment();
  const readOnlyComp = new Compartment();
  let suppressChange = false;

  const themeExtension = (t) => (t === 'dark'
    ? [oneDark, darkBaseTheme]
    : [lightTheme, syntaxHighlighting(lightHighlight), syntaxHighlighting(defaultHighlightStyle, { fallback: true })]);

  const state = EditorState.create({
    doc: '',
    extensions: [
      lineNumbers(),
      highlightActiveLine(),
      highlightActiveLineGutter(),
      drawSelection(),
      bracketMatching(),
      history(),
      search({ top: true }),
      EditorView.lineWrapping,
      yamlFrontmatter({
        content: markdown({ base: markdownLanguage, codeLanguages: languages }),
      }),
      themeComp.of(themeExtension(theme)),
      readOnlyComp.of(EditorState.readOnly.of(false)),
      keymap.of([
        ...defaultKeymap,
        ...historyKeymap,
        ...searchKeymap,
        indentWithTab,
      ]),
      EditorView.updateListener.of((update) => {
        if (update.docChanged && !suppressChange) {
          onChange(update.state.doc.toString());
        }
      }),
      EditorView.domEventHandlers({
        scroll() {
          if (onScroll) onScroll();
        },
      }),
    ],
  });

  const view = new EditorView({ state, parent });

  return {
    view,
    getContent() {
      return view.state.doc.toString();
    },
    setContent(text, { preserveView = false } = {}) {
      const safe = String(text ?? '').replace(/\r\n/g, '\n');
      const prevScroll = preserveView ? view.scrollDOM.scrollTop : 0;
      suppressChange = true;
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: safe },
        selection: preserveView ? undefined : { anchor: 0 },
      });
      suppressChange = false;
      view.scrollDOM.scrollTop = prevScroll;
    },
    setTheme(t) {
      view.dispatch({ effects: themeComp.reconfigure(themeExtension(t)) });
    },
    toggleTaskAtLine(zeroBasedLine) {
      const lineNum = zeroBasedLine + 1;
      if (lineNum < 1 || lineNum > view.state.doc.lines) return false;
      const line = view.state.doc.line(lineNum);
      const m = line.text.match(/^((?:\s*>\s*)*\s*(?:[-*+]|\d+\.)\s+\[)([ xX])(\])/);
      if (!m) return false;
      const replacement = m[2].toLowerCase() === 'x' ? ' ' : 'x';
      const from = line.from + m[1].length;
      view.dispatch({
        changes: { from, to: from + 1, insert: replacement },
      });
      return true;
    },
    getTotalLines() {
      return view.state.doc.lines;
    },
    getScrollTop() {
      return view.scrollDOM.scrollTop;
    },
    getMaxScrollTop() {
      const el = view.scrollDOM;
      return Math.max(0, el.scrollHeight - el.clientHeight);
    },
    setScrollTop(px) {
      const el = view.scrollDOM;
      const max = Math.max(0, el.scrollHeight - el.clientHeight);
      const target = Math.max(0, Math.min(max, px));
      if (Math.abs(el.scrollTop - target) >= 1) {
        el.scrollTop = target;
      }
    },
    getTopVisibleLine() {
      const scrollTop = view.scrollDOM.scrollTop;
      const block = view.lineBlockAtHeight(scrollTop);
      return view.state.doc.lineAt(block.from).number - 1;
    },
    getTopVisibleLineFloat() {
      const scrollTop = view.scrollDOM.scrollTop;
      if (scrollTop <= 0) return 0;
      const block = view.lineBlockAtHeight(scrollTop);
      const lineIdx = view.state.doc.lineAt(block.from).number - 1;
      const frac = block.height > 0 ? Math.min(1, Math.max(0, (scrollTop - block.top) / block.height)) : 0;
      return lineIdx + frac;
    },
    scrollToLine(zeroBasedLine, { select = false } = {}) {
      const lineNum = Math.max(1, Math.min(view.state.doc.lines, Math.round(zeroBasedLine) + 1));
      const line = view.state.doc.line(lineNum);
      const spec = {
        effects: EditorView.scrollIntoView(line.from, { y: 'start', yMargin: 16 }),
      };
      if (select) {
        spec.selection = { anchor: line.from };
      }
      view.dispatch(spec);
      // Settle once after CodeMirror measures wrapped lines in the new viewport
      requestAnimationFrame(() => {
        if (!view.dom.isConnected) return;
        const scroller = view.scrollDOM;
        if (scroller.clientHeight <= 0) return;
        const freshLine = view.state.doc.line(Math.min(lineNum, view.state.doc.lines));
        const block = view.lineBlockAt(freshLine.from);
        const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
        const desired = Math.max(0, Math.min(maxScroll, block.top - 16));
        if (Math.abs(scroller.scrollTop - desired) > 4) {
          scroller.scrollTop = desired;
        }
      });
    },
    getActiveLine() {
      return view.state.doc.lineAt(view.state.selection.main.head).number - 1;
    },
    scrollToLineFloat(zeroBasedLineFloat) {
      const el = view.scrollDOM;
      const maxLine = Math.max(0, view.state.doc.lines - 1);
      const clamped = Math.max(0, Math.min(maxLine, zeroBasedLineFloat));
      const baseIdx = Math.floor(clamped);
      const frac = clamped - baseIdx;
      const line = view.state.doc.line(baseIdx + 1);
      const block = view.lineBlockAt(line.from);
      const maxScroll = Math.max(0, el.scrollHeight - el.clientHeight);
      const target = Math.max(0, Math.min(maxScroll, block.top + frac * block.height));
      if (Math.abs(el.scrollTop - target) >= 1) {
        el.scrollTop = target;
      }
    },
    getScrollRatio() {
      const el = view.scrollDOM;
      const max = Math.max(1, el.scrollHeight - el.clientHeight);
      return el.scrollTop / max;
    },
    openSearch() {
      openSearchPanel(view);
      view.focus();
    },
    focus() {
      view.focus();
    },
  };
}
