"""Conservative text normalization preserving tables, headings, symbols, and numbers."""

from __future__ import annotations

import re
import unicodedata

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_INLINE_SPACES_RE = re.compile(r" {2,}")
_TABLE_PIPE_RE = re.compile(r"\|.+\|")
_MULTI_COL_GAP_RE = re.compile(r"\S+ {2,}\S+ {2,}\S+")
_HEADING_NUMBERED_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)]?\s+[A-Z]")


def detect_table_like_content(text: str) -> bool:
    """Heuristically identify pages containing aligned columns or pipe-delimited tables."""
    table_lines = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _TABLE_PIPE_RE.search(stripped) or "\t" in line or _MULTI_COL_GAP_RE.search(line):
            table_lines += 1
            if table_lines >= 2:
                return True
    return False


def _is_table_like_line(line: str) -> bool:
    return bool(
        _TABLE_PIPE_RE.search(line) or "\t" in line or _MULTI_COL_GAP_RE.search(line)
    )


def normalize_page_text(raw_text: str) -> str:
    """Normalize extracted PDF text without destroying table rows, symbols, or numbers."""
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL_RE.sub("", text)
    text = _TRAILING_WS_RE.sub("\n", text)
    # Rejoin simple end-of-line word hyphenation (preserve numeric ranges like 2024-\n2025).
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    normalized_lines: list[str] = []
    for line in text.split("\n"):
        if _is_table_like_line(line):
            # Preserve column alignment on table-like lines.
            normalized_lines.append(line.rstrip())
        else:
            collapsed = _INLINE_SPACES_RE.sub(" ", line).strip()
            normalized_lines.append(collapsed)

    joined = "\n".join(normalized_lines)
    joined = _MULTI_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def extract_headings(text: str, *, max_headings: int = 12) -> list[str]:
    """Identify concise likely section headings from a normalized page."""
    headings: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > 100 or len(stripped) < 3:
            continue
        if stripped.endswith((".", ",", ";")) and not _HEADING_NUMBERED_RE.match(stripped):
            continue
        is_numbered = bool(_HEADING_NUMBERED_RE.match(stripped))
        letters = [ch for ch in stripped if ch.isalpha()]
        is_all_caps = len(letters) >= 4 and all(ch.isupper() for ch in letters)
        is_markdown = stripped.startswith("#")
        if is_numbered or is_all_caps or is_markdown:
            cleaned = stripped.lstrip("#").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                headings.append(cleaned)
                if len(headings) >= max_headings:
                    break
    return headings
