"""Configurable chunking that preserves page provenance, headings, and table rows."""

from __future__ import annotations

from collections.abc import Sequence

from rag_assistant.domain.models import ChunkRecord, DocumentRecord, ExtractedPage
from rag_assistant.indexing.tokenization import estimate_token_count
from rag_assistant.ingestion.normalization import detect_table_like_content


def _split_into_blocks(text: str) -> list[str]:
    """Split a page into paragraphs while keeping consecutive table rows together."""
    raw_lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line.rstrip())
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a single block larger than ``max_chars`` along line then sentence/word boundaries."""
    lines = block.splitlines()
    if len(lines) > 1:
        parts: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for line in lines:
            add_len = len(line) + (1 if buf else 0)
            if buf and buf_len + add_len > max_chars:
                parts.append("\n".join(buf))
                buf = [line]
                buf_len = len(line)
            else:
                buf.append(line)
                buf_len += add_len
        if buf:
            parts.append("\n".join(buf))
        # Recursively split any single line still exceeding max_chars.
        final_parts: list[str] = []
        for part in parts:
            if len(part) > max_chars:
                final_parts.extend(_split_long_line(part, max_chars))
            else:
                final_parts.append(part)
        return final_parts
    return _split_long_line(block, max_chars)


def _split_long_line(line: str, max_chars: int) -> list[str]:
    words = line.split()
    if not words:
        return []
    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for word in words:
        if len(word) > max_chars:
            if buf:
                parts.append(" ".join(buf))
                buf = []
                buf_len = 0
            for start in range(0, len(word), max_chars):
                parts.append(word[start : start + max_chars])
            continue
        add_len = len(word) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            parts.append(" ".join(buf))
            buf = [word]
            buf_len = len(word)
        else:
            buf.append(word)
            buf_len += add_len
    if buf:
        parts.append(" ".join(buf))
    return parts


class Chunker:
    """Deterministic page-scoped chunker with configurable token budget and overlap."""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 512,
        chunk_overlap_tokens: int = 64,
        approx_chars_per_token: int = 4,
    ) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")
        self._chunk_size_tokens = chunk_size_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens
        self._approx_chars_per_token = approx_chars_per_token
        self._max_chars = chunk_size_tokens * approx_chars_per_token
        self._overlap_chars = chunk_overlap_tokens * approx_chars_per_token

    def chunk_document(
        self,
        document: DocumentRecord,
        pages: Sequence[ExtractedPage],
    ) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        chunk_index = 0
        for page in pages:
            text = page.text.strip()
            if not text:
                continue
            page_chunks = self._chunk_page_text(text)
            for chunk_text in page_chunks:
                cleaned = chunk_text.strip()
                if not cleaned:
                    continue
                chunk_id = f"{document.document_id}:p{page.page_number}:c{chunk_index}"
                token_count = estimate_token_count(
                    cleaned, approx_chars_per_token=self._approx_chars_per_token
                )
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=cleaned,
                        token_count=max(1, token_count),
                        metadata={
                            "display_name": document.display_name,
                            "content_hash": document.content_hash,
                            "headings": list(page.headings),
                            "has_table_like_content": detect_table_like_content(cleaned),
                        },
                    )
                )
                chunk_index += 1
        return chunks

    def _chunk_page_text(self, text: str) -> list[str]:
        raw_blocks = _split_into_blocks(text)
        units: list[str] = []
        for block in raw_blocks:
            if len(block) > self._max_chars:
                units.extend(_split_oversized_block(block, self._max_chars))
            else:
                units.append(block)

        if not units:
            return []

        chunks: list[str] = []
        current_units: list[str] = []
        current_len = 0

        for unit in units:
            sep_len = 2 if current_units else 0
            if current_units and current_len + sep_len + len(unit) > self._max_chars:
                chunks.append("\n\n".join(current_units))
                # Build bounded overlap from trailing characters of the emitted chunk.
                overlap_text = self._trailing_overlap(chunks[-1])
                if overlap_text and len(overlap_text) + 2 + len(unit) <= self._max_chars:
                    current_units = [overlap_text, unit]
                    current_len = len(overlap_text) + 2 + len(unit)
                else:
                    current_units = [unit]
                    current_len = len(unit)
            else:
                current_units.append(unit)
                current_len += sep_len + len(unit)

        if current_units:
            chunks.append("\n\n".join(current_units))
        return chunks

    def _trailing_overlap(self, previous_chunk: str) -> str:
        if self._overlap_chars <= 0:
            return ""
        if len(previous_chunk) <= self._overlap_chars:
            return previous_chunk
        tail = previous_chunk[-self._overlap_chars :]
        # Prefer starting overlap on a newline or word boundary for clean reading.
        nl_idx = tail.find("\n")
        if 0 <= nl_idx < len(tail) - 1:
            return tail[nl_idx + 1 :].strip()
        sp_idx = tail.find(" ")
        if 0 <= sp_idx < len(tail) - 1:
            return tail[sp_idx + 1 :].strip()
        return tail.strip()
