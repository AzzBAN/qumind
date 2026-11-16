"""Content hashes (spec §6.3). SHA-256 over the exact UTF-8 bytes; no normalization."""

import hashlib


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_text(content: str) -> str:
    return hash_bytes(content.encode("utf-8"))
