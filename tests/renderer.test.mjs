import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { JSDOM } from '../web/node_modules/jsdom/lib/api.js';
import createDOMPurify from '../web/node_modules/dompurify/dist/purify.es.mjs';
import { renderMarkdown, extractFrontmatter, buildStandalonePdfHtml, sanitizeMermaidSvg } from '../web/src/renderer.js';

const { window } = new JSDOM('<!doctype html><html><body></body></html>');
const DOMPurify = createDOMPurify(window);

function render(md) {
  return renderMarkdown(md, { DOMPurify });
}

test('YAML frontmatter extraction & line offset', () => {
  const input = `---
id: demo
status: active
tags: [security, llm]
updated: 2026-12-22
---
# Hello World
`;
  const { frontmatter, bodyStartLine } = extractFrontmatter(input);
  assert.equal(frontmatter.id, 'demo');
  assert.equal(frontmatter.status, 'active');
  assert.deepEqual(frontmatter.tags, ['security', 'llm']);
  assert.equal(bodyStartLine, 6);

  const out = render(input);
  assert.match(out.html, /frontmatter-card/);
  assert.match(out.html, /#security/);
  assert.match(out.html, /data-line="6"/);
});

test('GFM table, strikethrough, mark, sub, sup, footnote, deflist', () => {
  const input = `| A | B |
| - | - |
| 1 | 2 |

~~gone~~ ==highlight== H~2~O x^2^

Footnote ref[^1]

Term
: Definition

[^1]: Footnote body
`;
  const out = render(input);
  assert.match(out.html, /<table[\s>]/);
  assert.match(out.html, /<s>gone<\/s>/);
  assert.match(out.html, /<mark>highlight<\/mark>/);
  assert.match(out.html, /<sub>2<\/sub>/);
  assert.match(out.html, /<sup>2<\/sup>/);
  assert.match(out.html, /footnote-ref/);
  assert.match(out.html, /<dl[\s>]/);
});

test('Interactive task list preserves checkbox and line number', () => {
  const input = `# Tasks
- [ ] First
- [x] Second
`;
  const out = render(input);
  assert.match(out.html, /type="checkbox"/);
  assert.match(out.html, /data-task-line="1"/);
  assert.match(out.html, /data-task-line="2"/);
  assert.match(out.html, /checked/);
});

test('GitHub Alerts render properly', () => {
  const input = `> [!NOTE]
> Helpful info

> [!WARNING]
> Be careful
`;
  const out = render(input);
  assert.match(out.html, /markdown-alert-note/);
  assert.match(out.html, /markdown-alert-warning/);
  assert.match(out.html, /Helpful info/);
  assert.match(out.html, /Be careful/);
});

test('KaTeX inline & display math vs currency safety', () => {
  const input = `Inline $E = mc^2$ and currency \\$100 plus $100 and $200.

$$
\\sum_{i=1}^n i = \\frac{n(n+1)}{2}
$$
`;
  const out = render(input);
  assert.match(out.html, /class="katex"/);
  assert.match(out.html, /katex-block/);
  // Currency $100 and $200 should NOT become math
  assert.match(out.html, /\$100 and \$200/);
});

test('Mermaid fenced block is encoded safely with hash', () => {
  const input = `\`\`\`mermaid
flowchart LR
  A["Start"] --> B["Done"]
\`\`\`
`;
  const out = render(input);
  assert.equal(out.mermaidBlocks.length, 1);
  assert.match(out.html, /class="mermaid-block"/);
  assert.match(out.html, /data-mermaid-hash="[0-9a-f]{8}"/);
  assert.match(out.html, /data-mermaid-src="/);
});

test('Syntax highlighted code block with copy button', () => {
  const input = `\`\`\`python
def hello():
    return 42
\`\`\`
`;
  const out = render(input);
  assert.match(out.html, /language-python/);
  assert.match(out.html, /copy-code-btn/);
  assert.match(out.html, /hljs-keyword/);
});

test('Wikilinks work in prose and NOT inside code spans', () => {
  const input = 'See [[Architecture|Architecture Hub]] and `[[NotALink]]`.';
  const out = render(input);
  assert.match(out.html, /data-wikilink="Architecture"/);
  assert.match(out.html, />Architecture Hub</);
  assert.doesNotMatch(out.html, /data-wikilink="NotALink"/);
});

test('Local images rewritten to mdlocal:// scheme', () => {
  const input = '![pic](./assets/shot.png) ![web](https://example.com/a.png)';
  const out = render(input);
  assert.match(out.html, /mdlocal:\/\/file\?path=\.%2Fassets%2Fshot\.png/);
  assert.match(out.html, /src="https:\/\/example\.com\/a\.png"/);
});

test('XSS payloads are neutralized by DOMPurify', () => {
  const input = `
<script>alert(1)</script>
<img src=x onerror="alert(2)">
<iframe src="https://evil.test"></iframe>
<input type="text" value="phish">
[Click](javascript:alert(3))
<a href="javascript:alert(4)">bad</a>
<svg onload="alert(5)"><circle r="1"/></svg>
`;
  const out = render(input);
  assert.doesNotMatch(out.html, /<script/i);
  assert.doesNotMatch(out.html, /<iframe/i);
  assert.doesNotMatch(out.html, /onerror/i);
  assert.doesNotMatch(out.html, /onload/i);
  assert.doesNotMatch(out.html, /href\s*=\s*["']?javascript:/i);
  assert.doesNotMatch(out.html, /src\s*=\s*["']?javascript:/i);
  assert.doesNotMatch(out.html, /type="text"/i);
});

test('Repository Markdown files render without throwing', () => {
  const files = [
    new URL('./sample-showcase.md', import.meta.url),
    new URL('../README.md', import.meta.url),
  ];
  for (const fp of files) {
    const raw = fs.readFileSync(fp, 'utf8');
    const out = render(raw);
    assert.ok(out.html.length > 100, `Expected non-empty render for ${fp}`);
  }
});

test('buildStandalonePdfHtml outputs clean light A4 print HTML with rewritten images', () => {
  const rendered = render('![shot](./img/diagram.png)\n\n```python\nprint(1)\n```');
  const html = buildStandalonePdfHtml({
    title: 'Report',
    renderedHtml: rendered.html,
    stylesCss: '.markdown-body { color: black; }',
    docBaseDir: '/tmp/sample-workspace/notes',
    katexFontBaseUrl: 'file:///app/fonts',
  });
  assert.match(html, /data-theme="light"/);
  assert.match(html, /@page\s*\{[\s\S]*size:\s*A4/);
  assert.match(html, /file:\/\/\/tmp\/sample-workspace\/notes\/img\/diagram\.png/);
  assert.doesNotMatch(html, /<button[^>]*copy-code-btn/);
  assert.doesNotMatch(html, /class="toolbar"/);
  assert.doesNotMatch(html, /class="pane-edit"/);
});

test('YAML Date updated field renders cleanly as YYYY-MM-DD', () => {
  const input = `---
id: graph-test
status: active
updated: 2026-12-22
---
# Graph
`;
  const out = render(input);
  assert.match(out.html, /2026-12-22/);
  assert.doesNotMatch(out.html, /GMT\+/);
  assert.doesNotMatch(out.html, /Standard Time/);
});

test('sanitizeMermaidSvg keeps foreignObject labels and style while stripping XSS', () => {
  const rawSvg = `<svg viewBox="0 0 100 50"><style>.node{fill:#161b22}</style><g><foreignObject width="80" height="20"><div xmlns="http://www.w3.org/1999/xhtml"><span>Service Gateway (API)</span></div></foreignObject></g><script>alert(1)</script><circle onerror="alert(2)" r="3"/></svg>`;
  const clean = sanitizeMermaidSvg(rawSvg, DOMPurify);
  assert.match(clean, /<foreignObject/i);
  assert.match(clean, /Service Gateway \(API\)/);
  assert.match(clean, /<style>/i);
  assert.doesNotMatch(clean, /<script/i);
  assert.doesNotMatch(clean, /onerror/i);
});

test('Headings extract clean text, unique slugs, Unicode IDs, and frontmatter line offsets', () => {
  const input = `---
title: TOC Test
updated: 2026-12-23
---
# Main Title

## **Bold** \`code\`

## Section

## Section

## Güvenlik Bulguları
`;
  const out = render(input);
  assert.equal(out.bodyStartLine, 4);
  assert.equal(out.headings.length, 5);
  assert.equal(out.headings[0].text, 'Main Title');
  assert.equal(out.headings[0].line, 4);
  assert.match(out.html, /<h1[^>]*id="main-title"[^>]*data-line="4"|<h1[^>]*data-line="4"[^>]*id="main-title"/);
  assert.equal(out.headings[1].text, 'Bold code');
  assert.equal(out.headings[2].id, 'section');
  assert.equal(out.headings[3].id, 'section-1');
  assert.ok(out.headings[4].id.includes('güvenlik') && out.headings[4].id.includes('bulguları'), `Unexpected slug: ${out.headings[4].id}`);
  assert.match(out.html, new RegExp(`id="${out.headings[4].id}"`));
});

test('Mid-paragraph inline $$...$$ and TOC inline math text render cleanly', () => {
  const input = `## Formula $E = mc^2$ and \`code\`

Single-line inline $$a+b$$ inside text.
`;
  const out = render(input);
  assert.equal(out.headings[0].text, 'Formula E = mc^2 and code');
  assert.match(out.html, /class="katex"/);
  assert.doesNotMatch(out.html, /\$\$|\$a\+b/);
});
