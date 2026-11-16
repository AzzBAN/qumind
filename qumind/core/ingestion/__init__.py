"""Ingestion (spec §6.5): turn stored document content into structured text for indexing.

``parsers`` resolves a media type to a ``DocumentParser`` (markdown, plain text, PDF) that
returns a ``ParsedDocument``: a heading tree of text blocks, with page numbers for PDFs.
"""
