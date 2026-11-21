# English Grounding & Similarity Fixtures

Provenance: Authored 2026-11-20 specifically for Qumind's P2B-12 grounding and similarity eval suite. All documents, passages, claims, citation fixtures, and similarity pairs are **strictly synthetic**, written from general scientific and engineering common knowledge across three product-neutral domains (`coral_reefs.md`, `geothermal_energy.md`, `water_treatment.md`). No real client data, third-party copyrighted text, or product-specific vocabulary appears anywhere here.

## Contents

- `collection.json`: 3 top-level group documents (`marine_ecology`, `earth_energy`, `civil_systems`), 9 shared concept IDs, and 9 verbatim source passages anchored to the documents.
- `claims.json`: 12 claim verification fixtures (`supported`: 4, `unsupported`: 3, `insufficient`: 3, `hostile_claim`: 2 per spec D39).
- `citations.json`: 6 citation screening cases (`accepted`, `uncited`, `citation_outside_context` incl. mixed labels per D42, `schema_invalid`) and 3 live `grounded_generation` tasks.
- `similarity_pairs.json`: 8 text pairs (`near_duplicate`: 4, `distinct`: 4).
