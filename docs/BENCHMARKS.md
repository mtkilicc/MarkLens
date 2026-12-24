# Benchmarks: v0.3.0 and v0.4.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg">
  <img src="assets/benchmark-light.svg" alt="Before and after: re-embedding 11 and 61 chunks per second, peak memory 24.5 and 1.4 GB, hybrid search in a subfolder 944 and 258 ms, right note ranked first by Semantic search for Turkish headings 47% and 70%" width="800">
</picture>

The numbers come from a real personal library of Turkish and English Markdown notes. Only totals are published here: no file names, folder names or queries that would identify its contents.

## The library

| | |
| --- | ---: |
| Files scanned | 10,581 |
| Documents indexed | 10,566 (6,991 with unique content) |
| Chunks | 139,795 |
| Text | 94 million characters |
| Embedding model | `multilingual-e5-small`, 384 dimensions, on the CPU |
| Machine | Apple M4 Max, 36 GB memory, macOS 26 |

## One full re-index with the v0.4.0 indexer

The library had to be embedded again after a model change.

| | |
| --- | ---: |
| Files embedded | 10,010 (571 were already up to date) |
| Chunks written | 132,104 |
| Time for these files | 28 min 53 s |
| Average | 5.8 files or 76 chunks per second |
| Old entries removed at the end | 14,678 documents no longer in scope |
| Database size | 1.59 GB before, 881 MB after |

Identical copies of a file reuse the first copy's vectors, so the average is a little higher than the pure embedding speed.

## Indexing and status

Both versions started from identical copies of the same database, in which every chunk needed a new vector.

| | v0.3.0 | v0.4.0 |
| --- | ---: | ---: |
| Embedding speed, chunks per second | 11.0 | 60.7 |
| Peak memory (resident) | 24.5 GB | 1.4 GB |
| `marklens status` on the finished index | over 60 s (stopped) | 0.03 s |

- Speed was measured over 90 s for v0.3.0 and over 45 s and 30 s for v0.4.0 (64.6 and 54.8), after scanning and model loading. The files in the windows differ.
- v0.3.0 read the whole full-text table each time it replaced a document, so its speed falls as the database grows. On a small library the difference is smaller.
- The desktop app ran the same status query on its UI thread, which could freeze the window.

## Search response time

Median of 5 queries, 15 results, model already loaded.

| Scope | Mode | v0.3.0 | v0.4.0 |
| --- | --- | ---: | ---: |
| Everything | Exact | 30 ms | 12 ms |
| | Hybrid | 305 ms | 192 ms |
| | Semantic | 283 ms | 179 ms |
| Small collection (2,300 chunks) | Exact | 29 ms | 36 ms |
| | Hybrid | 246 ms | 183 ms |
| | Semantic | 225 ms | 149 ms |
| One subfolder | Exact | 30 ms | 71 ms |
| | Hybrid | 944 ms | 258 ms |
| | Semantic | 924 ms | 187 ms |

Exact search in a small scope became slower because it now finds the matches (see below).

## Search correctness

| Check | v0.3.0 | v0.4.0 |
| --- | ---: | ---: |
| Searches that crashed (40 common Turkish queries in 3 modes) | 7 of 120 | 0 of 120 |
| Exact, small collection: 7 common words, 15 results asked | 3 results in total | 95 (every match, up to 15 per word) |
| Semantic: queries whose closest note is ranked first | 10 of 15 | 15 of 15 |
| Exact: "SIZMA" finds the same notes as "sızma" | no | yes |

**Finding a known note.** 120 section headings that occur in one note only, 60 Turkish and 60 English, were used as queries. The table shows how often the right note was in the first 15 results, and how often it was first.

| Mode | Language | v0.3.0: top 15 / first | v0.4.0: top 15 / first |
| --- | --- | ---: | ---: |
| Hybrid | Turkish | 100% / 86% | 97% / 87% |
| | English | 95% / 73% | 93% / 73% |
| Exact | Turkish | 100% / 97% | 100% / 97% |
| | English | 98% / 92% | 98% / 92% |
| Semantic | Turkish | 75% / 47% | 83% / 70% |
| | English | 67% / 32% | 73% / 40% |

One Turkish query crashed v0.3.0 and is left out of its column. With 60 queries per row, one query is 1.7 points, so the Hybrid and Exact rows did not change in a meaningful way.

**Show more.** Paging through a scoped Exact search to the end returned all 406 distinct texts among 451 matching chunks, each once.

## Limits

- One machine and one library. Expect other absolute numbers on yours.
- Searching for headings favors Exact mode by design. It says little about paraphrased questions.
- `multilingual-e5-small` is a small model. In a separate test with a handful of notes, a Turkish question in Semantic mode did not rank the matching English note first, in either version. Hybrid is the default for good reason.
- Windows and Linux were not measured.
