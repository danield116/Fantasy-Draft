from __future__ import annotations

import unicodedata

_SUFFIXES = (" jr", " jr.", " sr", " sr.", " iii", " ii", " iv", " v")


def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace(".", " ").replace("'", "").replace("-", " ")
    text = " ".join(text.split())
    for suf in _SUFFIXES:
        if text.endswith(suf):
            text = text[: -len(suf)].rstrip()
    return "".join(ch for ch in text if ch.isalnum())
