"""Indian ID-number checks and PII masking (applied before any text leaves for an LLM API)."""
import re

_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]

AADHAAR_RE = re.compile(r"\b([2-9]\d{3})\s?(\d{4})\s?(\d{4})\b")
PAN_RE = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b")
LONGNUM_RE = re.compile(r"\b\d{9,18}\b")


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def has_valid_aadhaar(text: str) -> bool:
    """12-digit number that passes the Verhoeff checksum Aadhaar uses."""
    return any(verhoeff_valid("".join(m.groups())) for m in AADHAAR_RE.finditer(text))


def mask_pii(text: str) -> str:
    """Replace ID numbers with type tokens: keeps the classification signal, drops the PII."""
    def aad(m):
        return "[AADHAAR_NO]" if verhoeff_valid("".join(m.groups())) else m.group(0)
    text = AADHAAR_RE.sub(aad, text)
    text = PAN_RE.sub("[PAN_NO]", text)
    text = LONGNUM_RE.sub("[ACCOUNT_NO]", text)
    return text
