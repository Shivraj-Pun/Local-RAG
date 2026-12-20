"""Upload validation and filesystem safety controls."""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from rag_assistant.domain.errors import (
    FileLimitExceededError,
    UnsupportedFileError,
    ValidationError,
)

PDF_MAGIC_HEADER = b"%PDF-"
SUPPORTED_PDF_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_PDF_MIMES = frozenset({"application/pdf", "application/x-pdf"})

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def sanitize_display_filename(raw_name: str, *, fallback: str = "document.pdf") -> str:
    """Return a display-safe filename stripped of path separators and control chars."""
    if not raw_name or "\x00" in raw_name:
        return fallback
    # Normalize any Windows or POSIX path segments down to basename only.
    base = raw_name.replace("\\", "/").split("/")[-1].strip()
    if base in {"", ".", ".."}:
        return fallback
    cleaned = "".join(ch for ch in base if ch.isprintable())
    cleaned = _SAFE_NAME_RE.sub("_", cleaned).strip(" .")
    if not cleaned:
        return fallback
    return cleaned[:200]


def validate_pdf_bytes(
    data: bytes,
    filename: str,
    *,
    max_upload_bytes: int,
    declared_mime: str | None = None,
) -> tuple[str, str]:
    """Validate uploaded PDF bytes, extension, MIME hint, magic header, and size limit.

    Returns ``(safe_display_name, verified_mime_type)``.
    """
    if not data:
        raise ValidationError(
            "Uploaded file is empty.",
            safe_message="The uploaded file is empty.",
        )
    if len(data) > max_upload_bytes:
        limit_mb = max_upload_bytes / (1024 * 1024)
        raise FileLimitExceededError(
            f"Upload size {len(data)} bytes exceeds limit {max_upload_bytes} bytes.",
            safe_message=f"File exceeds the maximum allowed size of {limit_mb:.1f} MB.",
            details={"size_bytes": len(data), "max_bytes": max_upload_bytes},
        )

    safe_name = sanitize_display_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_PDF_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported extension: {ext!r}",
            safe_message="Only PDF (.pdf) files are supported.",
            details={"extension": ext},
        )

    if declared_mime is not None:
        normalized_mime = declared_mime.split(";", 1)[0].strip().lower()
        if normalized_mime and normalized_mime not in SUPPORTED_PDF_MIMES:
            raise UnsupportedFileError(
                f"Unsupported MIME type: {normalized_mime!r}",
                safe_message="Uploaded file does not have a supported PDF MIME type.",
                details={"mime_type": normalized_mime},
            )

    # Check magic header (allow leading whitespace/BOM within first 1024 bytes per PDF spec).
    header_window = data[:1024]
    if PDF_MAGIC_HEADER not in header_window:
        raise UnsupportedFileError(
            "File content does not contain a valid PDF magic header.",
            safe_message="The file content is not a valid PDF document.",
        )

    guessed_mime, _ = mimetypes.guess_type(safe_name)
    mime_type = guessed_mime if guessed_mime in SUPPORTED_PDF_MIMES else "application/pdf"
    return safe_name, mime_type


def safe_resolve_under(base_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` strictly inside ``base_dir``, blocking traversal and symlinks."""
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
    ):
        raise ValidationError(
            f"Rejected unsafe storage key: {filename!r}",
            safe_message="Invalid internal file reference.",
        )
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / filename).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ValidationError(
            f"Path escapes storage directory: {candidate}",
            safe_message="Invalid internal file path.",
        ) from exc
    if candidate.is_symlink():
        raise ValidationError(
            f"Symlink target rejected: {candidate}",
            safe_message="Symlinks are not permitted in document storage.",
        )
    return candidate
