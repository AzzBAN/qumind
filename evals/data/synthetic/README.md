# Synthetic eval data

Everything here is **synthetic**: written for Qumind's evals, not taken from any client or
third-party document. Never add real client documents (`isolation-and-security.md`).

## Layout

```
<language>/documents/<name>.{md,txt,pdf}   # chunking corpus, parsed with qumind.core.ingestion.parsers
<language>/retrieval/collection.json       # golden retrieval collection: documents + gold concepts
<language>/retrieval/<name>.md             # documents only the retrieval collection uses
<language>/grounding/collection.json       # golden grounding collection: documents + concepts + passages
<language>/grounding/claims.json           # supported, unsupported, insufficient, and hostile claims
<language>/grounding/citations.json        # citation screening cases + grounded_generation tasks
<language>/grounding/similarity_pairs.json # near-duplicate and distinct text pairs
<language>/grounding/<name>.md             # documents only the grounding collection uses
<language>/grounding/README.md             # per-language grounding fixture provenance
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

| `en/retrieval/monsoon.md` | English | 4 short h2 sections under one h1 (one chunk); shares the lahar and sun-drying concepts with the volcano and coffee documents |
| `en/retrieval/mangroves.md` | English | 4 short h2 sections under one h1 (one chunk); concepts found nowhere else |
| `id/retrieval/muson.md` | Indonesian | Same role as `monsoon.md`, written in Indonesian (not a literal translation) |
| `id/retrieval/bakau.md` | Indonesian | Same role as `mangroves.md`, written in Indonesian |

Provenance: authored 2026-11-16 for the chunking smoke suite (pulled forward from plan P1-47
for P1-24). "Mount Seralin" / "Gunung Seralin" is fictional. General science content is
paraphrased common knowledge, not copied from any source.

The `retrieval/` documents were authored 2026-11-17 for the retrieval suite (plan P1-47), in
the same way: synthetic, paraphrased general knowledge.

## Golden retrieval collections (`retrieval/collection.json`)

One collection per language. `documents` places files (paths relative to `<language>/`) into
top-level path groups (`group`, `group_order`): `geology`, `agriculture`, `weather`, `coast`
in English and `geologi`, `pertanian`, `cuaca`, `pesisir` in Indonesian. Group sizes are
deliberately uneven (the volcano document is about two thirds of the tokens), so coverage has
to spread a budget that a reading-order prefix would spend on one group.

`concepts` are the gold labels, with the same 20 IDs in both languages. Each has label
variants and a description (only the fake `topic_extractor` uses them) and **evidence**:
short passages copied exactly from the documents (compared case- and punctuation-
insensitively). A chunk carries a concept when it contains one of its evidence phrases.
Two concepts (`lahars`, `sun_drying`) span two documents in different groups, so topic merge
across documents is exercised. Loading fails if a phrase is in no document, or if a document
carries fewer than 3 concepts (topic extraction needs at least 3 topics per document).

Changing these files changes the baseline: re-run
`uv run python -m evals.run --suite smoke --save-baseline` in the same change and report the
before/after numbers.

## Grounding & Similarity Fixtures (`grounding/`)

Authored 2026-11-20 for P2B-12 (`evals/grounding_fixtures.py`): three synthetic markdown
documents per language (`coral_reefs.md`, `geothermal_energy.md`, `water_treatment.md` in `en`;
`terumbu_karang.md`, `energi_panas_bumi.md`, `pengolahan_air.md` in `id`) sharing 9 concept IDs,
plus 9 anchored passages, 12 claim verification fixtures (including 2 hostile-claim fixtures per
language per spec D39), 6 citation screening cases, 3 `grounded_generation` tasks, and 8
similarity pairs (`near_duplicate` and `distinct`) per language. All content is synthetic,
product-neutral general science/engineering knowledge; see each language's `grounding/README.md`.
