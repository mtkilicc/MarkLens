---
id: marklens-showcase
type: showcase
status: active
tags: [markdown, mermaid, katex, gfm]
updated: 2026-12-22
---

# MarkLens — Feature Showcase

A fast, zero-bloat native macOS Markdown **Edit + View** app.

> [!TIP]
> Switch modes anytime: `⌘1` Edit · `⌘2` Split · `⌘3` View · `⌘B` Sidebar · `⇧⌘L` Scroll Sync · `⇧⌘T` Theme · `⇧⌘E` PDF Export.

## Checklist (Click to Toggle!)
- [x] CommonMark + GFM tables, strikethrough, autolinks
- [x] Live split view with CodeMirror 6 + `markdown-it`
- [ ] Click this checkbox in the View pane to update the Markdown source!

## Mermaid Diagram (Click to Zoom)
```mermaid
flowchart LR
  Edit["CodeMirror 6<br/>(Edit)"] --> MD["markdown-it<br/>+ DOMPurify"]
  MD --> View["WKWebView<br/>(Live View)"]
  MD --> Mermaid["Mermaid + KaTeX<br/>(Cached Offline)"]
```

## Math (KaTeX)
Inline math $E = mc^2$, currency stays safe (\$100 and \$200), and display blocks:

$$
\int_{0}^{\infty} e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}
$$

## Table & Typography
| Feature | Support | Shortcut |
| --- | --- | --- |
| ==Highlight== & ~~strike~~ | Full | — |
| Chemistry & Power | H~2~O, x^2^ | — |
| Footnotes | Yes[^1] | — |
| Wikilinks | [[MASTER-MAP]] | `⌘+Click` new window |

## Code Block (With Copy Button)
```python
def verify_security(payload: str) -> bool:
    """DOMPurify strips scripts, event handlers, and javascript: URIs."""
    return "<script" not in payload.lower()
```

> [!WARNING]
> External disk edits automatically reload cleanly, or show a non-destructive conflict banner if you have unsaved edits.

[^1]: Footnotes render cleanly at the bottom of the preview.
