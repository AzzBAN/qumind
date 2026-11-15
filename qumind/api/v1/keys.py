"""Shared client-supplied external key type (namespace now; collection/document later)."""

from typing import Annotated

from fastapi import Path

EXTERNAL_KEY_MAX_LENGTH = 255
EXTERNAL_KEY_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:~-]{0,254}$"

ExternalKey = Annotated[
    str,
    Path(
        min_length=1,
        max_length=EXTERNAL_KEY_MAX_LENGTH,
        pattern=EXTERNAL_KEY_PATTERN,
        description=(
            "Your own identifier (unique within its parent), 1 to 255 characters. Allowed: "
            "ASCII letters, digits and `. _ : ~ -`; it must start with a letter or digit. "
            "Keys are case-sensitive (`Org` and `org` are different keys)."
        ),
        examples=["org-42"],
    ),
]
