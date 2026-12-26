"""Historical normalization used only to check sample overlap."""

import re
import unicodedata


def flatten(text):
    s = unicodedata.normalize("NFKC", text)
    s = re.sub("[\u200b\u200c\u200d\ufeff]", "", s)
    v = " ".join(s.split())
    if not v:
        raise ValueError("empty after normalization")
    return v
