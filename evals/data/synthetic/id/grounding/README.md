# Indonesian Grounding & Similarity Fixtures (Fikstur Evaluasi Bahasa Indonesia)

Provenance: Authored 2026-11-20 specifically for Qumind's P2B-12 grounding and similarity eval suite. Written natively in natural Indonesian (not a word-for-word machine translation of the English set) across three product-neutral domains (`terumbu_karang.md`, `energi_panas_bumi.md`, `pengolahan_air.md`). All content is **strictly synthetic**, paraphrased from general scientific and engineering knowledge. No real client data, third-party copyrighted text, or product-specific vocabulary appears anywhere here.

## Contents

- `collection.json`: 3 top-level group documents (`ekologi_laut`, `energi_bumi`, `sistem_sipil`), the same 9 shared concept IDs as English, and 9 verbatim source passages anchored to the documents.
- `claims.json`: 12 claim verification fixtures (`supported`: 4, `unsupported`: 3, `insufficient`: 3, `hostile_claim`: 2 per spec D39).
- `citations.json`: 6 citation screening cases (`accepted`, `uncited`, `citation_outside_context` incl. mixed labels per D42, `schema_invalid`) and 3 live `grounded_generation` tasks.
- `similarity_pairs.json`: 8 text pairs (`near_duplicate`: 4, `distinct`: 4).
