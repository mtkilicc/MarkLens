use serde::{Deserialize, Serialize};

const TARGET_CHARS: usize = 900;
const OVERLAP_CHARS: usize = 120;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocChunk {
    pub chunk_index: usize,
    pub heading: String,
    pub start_line: usize, // 1-based
    pub end_line: usize,   // 1-based
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadingOutline {
    pub level: usize,
    pub heading: String,
    pub start_line: usize, // 1-based
    pub end_line: usize,   // 1-based
}

#[derive(Debug, Clone)]
pub struct ParsedDoc {
    pub title: String,
    pub tags: Vec<String>,
    pub chunks: Vec<DocChunk>,
}

/// Extract document heading outline with 1-based inclusive line ranges.
pub fn extract_outline(raw: &str) -> Vec<HeadingOutline> {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    let (_, _, body_start_idx) = extract_frontmatter_meta(&lines);

    let mut headings: Vec<(usize, String, usize)> = Vec::new();
    let mut in_fence = false;
    for (idx, line) in lines.iter().enumerate().skip(body_start_idx) {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && is_heading_line_any(trimmed) {
            let level = trimmed.chars().take_while(|c| *c == '#').count();
            let text = trimmed[level..].trim().to_string();
            headings.push((level, text, idx + 1));
        }
    }

    let total_lines = lines.len().max(1);
    let mut out = Vec::with_capacity(headings.len());
    for (i, (level, heading, start_line)) in headings.iter().enumerate() {
        let mut end_line = total_lines;
        for (next_level, _, next_start) in headings.iter().skip(i + 1) {
            if *next_level <= *level {
                end_line = next_start.saturating_sub(1).max(*start_line);
                break;
            }
        }
        out.push(HeadingOutline {
            level: *level,
            heading: heading.clone(),
            start_line: *start_line,
            end_line,
        });
    }
    out
}

/// Extract a single Markdown section matching `heading_query` (case-insensitive exact, then substring).
pub fn extract_section(raw: &str, heading_query: &str) -> Option<(usize, usize, String)> {
    let q = heading_query.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    let outline = extract_outline(raw);
    let matched = outline
        .iter()
        .find(|h| h.heading.to_lowercase() == q)
        .or_else(|| outline.iter().find(|h| h.heading.to_lowercase().contains(&q)))?;

    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    let s = matched.start_line.saturating_sub(1).min(lines.len());
    let e = matched.end_line.min(lines.len()).max(s);
    Some((matched.start_line, matched.end_line, lines[s..e].join("\n")))
}

/// Markdown-aware chunker preserving YAML metadata context and exact 1-based line ranges.
pub fn chunk_markdown(raw: &str, fallback_title: &str) -> ParsedDoc {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();

    let (title_fm, mut tags, body_start_idx) = extract_frontmatter_meta(&lines);
    let inline_tags = extract_inline_tags(&lines, body_start_idx);
    for t in inline_tags {
        if !tags.iter().any(|existing| existing.eq_ignore_ascii_case(&t)) {
            tags.push(t);
        }
    }
    let mut title = title_fm.unwrap_or_default();
    let mut sections: Vec<(String, usize, usize, String)> = Vec::new();

    let mut cur_heading = if !title.is_empty() {
        title.clone()
    } else {
        fallback_title.to_string()
    };
    let mut cur_start = body_start_idx + 1;
    let mut cur_lines: Vec<String> = Vec::new();
    let mut in_fence = false;

    for (idx, line) in lines.iter().enumerate().skip(body_start_idx) {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }

        if !in_fence && is_heading_line(trimmed) {
            let level_stripped = trimmed.trim_start_matches('#').trim();
            if title.is_empty() && trimmed.starts_with("# ") {
                title = level_stripped.to_string();
            }
            if !cur_lines.is_empty() {
                let text = cur_lines.join("\n").trim().to_string();
                if !text.is_empty() {
                    sections.push((cur_heading.clone(), cur_start, idx, text));
                }
                cur_lines.clear();
            }
            cur_heading = level_stripped.to_string();
            cur_start = idx + 1;
        }

        cur_lines.push((*line).to_string());
    }

    if !cur_lines.is_empty() {
        let text = cur_lines.join("\n").trim().to_string();
        if !text.is_empty() {
            sections.push((cur_heading.clone(), cur_start, lines.len(), text));
        }
    }

    if title.is_empty() {
        title = fallback_title.to_string();
    }

    let meta_prefix = if !tags.is_empty() {
        format!("[{}] {}\n", title, tags.join(" "))
    } else {
        format!("[{}]\n", title)
    };

    let mut chunks = Vec::new();
    for (heading, sec_start, sec_end, sec_text) in sections {
        if sec_text.chars().count() <= TARGET_CHARS + OVERLAP_CHARS {
            chunks.push(DocChunk {
                chunk_index: chunks.len(),
                heading,
                start_line: sec_start.max(1),
                end_line: sec_end.max(sec_start.max(1)),
                text: format!("{meta_prefix}{sec_text}"),
            });
            continue;
        }

        // Split oversized sections on paragraph/line boundaries with overlap
        let sec_lines: Vec<&str> = sec_text.split('\n').collect();
        let mut cursor = 0usize;
        while cursor < sec_lines.len() {
            let mut acc_chars = 0usize;
            let mut end = cursor;
            while end < sec_lines.len() {
                let l_len = sec_lines[end].chars().count() + 1;
                if end > cursor && acc_chars + l_len > TARGET_CHARS {
                    break;
                }
                acc_chars += l_len;
                end += 1;
            }
            let slice_text = sec_lines[cursor..end].join("\n").trim().to_string();
            if !slice_text.is_empty() {
                chunks.push(DocChunk {
                    chunk_index: chunks.len(),
                    heading: heading.clone(),
                    start_line: (sec_start + cursor).max(1),
                    end_line: (sec_start + end.saturating_sub(1)).max(sec_start.max(1)),
                    text: format!("{meta_prefix}{slice_text}"),
                });
            }
            if end >= sec_lines.len() {
                break;
            }
            // Step back slightly for overlap
            let mut overlap = 0usize;
            let mut next_cursor = end;
            while next_cursor > cursor + 1 && overlap < OVERLAP_CHARS {
                next_cursor -= 1;
                overlap += sec_lines[next_cursor].chars().count() + 1;
            }
            cursor = next_cursor.max(cursor + 1);
        }
    }

    ParsedDoc {
        title,
        tags,
        chunks,
    }
}

fn is_heading_line(trimmed: &str) -> bool {
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    (1..=4).contains(&hashes) && trimmed.chars().nth(hashes) == Some(' ')
}

fn is_heading_line_any(trimmed: &str) -> bool {
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    (1..=6).contains(&hashes) && trimmed.chars().nth(hashes) == Some(' ')
}

fn extract_inline_tags(lines: &[&str], body_start_idx: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in lines.iter().skip(body_start_idx) {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || is_heading_line_any(trimmed) {
            continue;
        }
        // Skip inline code spans when scanning for #tags
        let mut in_code = false;
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '`' {
                in_code = !in_code;
                i += 1;
                continue;
            }
            if !in_code && chars[i] == '#' {
                let prev_ok = i == 0 || chars[i - 1].is_whitespace() || matches!(chars[i - 1], '(' | '[' | ',' | ';');
                if prev_ok && i + 1 < chars.len() && chars[i + 1].is_alphabetic() {
                    let start = i + 1;
                    let mut end = start;
                    while end < chars.len()
                        && (chars[end].is_alphanumeric()
                            || matches!(chars[end], '_' | '-' | '/'))
                    {
                        end += 1;
                    }
                    let len = end - start;
                    if (2..=40).contains(&len) {
                        let tag: String = chars[start..end].iter().collect();
                        let trimmed_tag = tag.trim_end_matches(['-', '_', '/']);
                        if trimmed_tag.chars().count() >= 2
                            && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(trimmed_tag))
                        {
                            out.push(trimmed_tag.to_string());
                        }
                    }
                    i = end;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

fn extract_frontmatter_meta(lines: &[&str]) -> (Option<String>, Vec<String>, usize) {
    if lines.first().copied() != Some("---") {
        return (None, Vec::new(), 0);
    }
    let Some(end_idx) = lines.iter().skip(1).position(|l| l.trim() == "---") else {
        return (None, Vec::new(), 0);
    };
    let close_line = end_idx + 1;
    let mut title = None;
    let mut tags = Vec::new();
    let mut in_tags_list = false;

    for line in &lines[1..close_line] {
        let t = line.trim();
        if in_tags_list {
            if let Some(rest) = t.strip_prefix("- ") {
                let v = rest.trim().trim_matches('"').trim_matches('\'');
                if !v.is_empty() {
                    tags.push(v.to_string());
                }
                continue;
            } else if !t.is_empty() {
                in_tags_list = false;
            }
        }
        if let Some(rest) = t.strip_prefix("title:") {
            let v = rest.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                title = Some(v.to_string());
            }
        } else if let Some(rest) = t.strip_prefix("id:") {
            if title.is_none() {
                let v = rest.trim().trim_matches('"').trim_matches('\'');
                if !v.is_empty() {
                    title = Some(v.to_string());
                }
            }
        } else if let Some(rest) = t.strip_prefix("tags:") {
            let val = rest.trim();
            if val.starts_with('[') && val.ends_with(']') {
                for item in val[1..val.len() - 1].split(',') {
                    let v = item.trim().trim_matches('"').trim_matches('\'');
                    if !v.is_empty() {
                        tags.push(v.to_string());
                    }
                }
            } else if val.is_empty() {
                in_tags_list = true;
            }
        }
    }

    (title, tags, close_line + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_with_frontmatter_and_line_ranges() {
        let md = "---\ntitle: Proje Rehberi\ntags: [docs, architecture, cache]\n---\n# Giriş\nMimari ve önbellek notları.\n\n## Detaylar\nTürkçe arama desteği eklendi.\n";
        let parsed = chunk_markdown(md, "fallback");
        assert_eq!(parsed.title, "Proje Rehberi");
        assert_eq!(parsed.tags, vec!["docs", "architecture", "cache"]);
        assert_eq!(parsed.chunks.len(), 2);
        assert_eq!(parsed.chunks[0].heading, "Giriş");
        assert_eq!(parsed.chunks[0].start_line, 5);
        assert_eq!(parsed.chunks[1].heading, "Detaylar");
        assert!(parsed.chunks[1].text.contains("Türkçe arama"));
    }
}
