# Synthetic eval data

Everything here is **synthetic**: written for Qumind's evals, not taken from any client or
third-party document. Never add real client documents (`isolation-and-security.md`).

## Layout

```
<language>/documents/<name>.{md,txt,pdf}   # parsed with qumind.core.ingestion.parsers
```

Every suite loads every language in `evals.corpus.REQUIRED_LANGUAGES` (`en`, `id`); a missing
language fails the run. Indonesian is the first required language (spec §6.9).

## Documents

| File | Language | Shape it exercises |
| --- | --- | --- |
| `en/documents/volcanoes.md` | English | 5 top-level headings with h2 subsections; small sections (< 300 tokens), one long multi-paragraph section, one single paragraph > 800 tokens (forces an intra-block split), a list, a table |
| `en/documents/coffee_processing.txt` | English | Plain text, no headings, blank-line paragraphs |
| `id/documents/gunung_api.md` | Indonesian | Same structure as `volcanoes.md`, written in Indonesian (not a literal translation) |
| `id/documents/pengolahan_kopi.txt` | Indonesian | Same structure as `coffee_processing.txt`, written in Indonesian |

Provenance: authored 2026-11-16 for the chunking smoke suite (pulled forward from plan P1-47
for P1-24). "Mount Seralin" / "Gunung Seralin" is fictional. General science content is
paraphrased common knowledge, not copied from any source.

Changing these files changes the baseline: re-run
`uv run python -m evals.run --suite smoke --save-baseline` in the same change and report the
before/after numbers.
