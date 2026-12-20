"""Document ingestion service with hashing, duplicate detection, and safe local storage."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.domain.errors import FileLimitExceededError, IngestionError
from rag_assistant.domain.models import DocumentRecord, ExtractedPage, IngestionStatus
from rag_assistant.domain.protocols import DocumentExtractor
from rag_assistant.ingestion.validation import safe_resolve_under, validate_pdf_bytes

logger = logging.getLogger("rag_assistant.ingestion")


@dataclass(frozen=True)
class IngestionOutcome:
    """Result returned after attempting to ingest one document."""

    record: DocumentRecord
    pages: list[ExtractedPage]
    is_duplicate: bool = False


class IngestionService:
    """Validates, stores safely, deduplicates, and extracts uploaded documents."""

    REGISTRY_FILENAME = "documents_registry.json"

    def __init__(
        self,
        *,
        uploads_dir: Path,
        extractor: DocumentExtractor,
        max_upload_bytes: int = 25 * 1024 * 1024,
    ) -> None:
        self._uploads_dir = uploads_dir
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._extractor = extractor
        self._max_upload_bytes = max_upload_bytes
        self._registry_path = self._uploads_dir / self.REGISTRY_FILENAME
        self._records: dict[str, DocumentRecord] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        if not self._registry_path.exists():
            return
        try:
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IngestionError(
                f"Corrupt document registry: {exc}",
                safe_message="Document registry could not be read.",
            ) from exc
        if not isinstance(raw, list):
            raise IngestionError(
                "Document registry has invalid format.",
                safe_message="Document registry has invalid format.",
            )
        self._records = {}
        for item in raw:
            record = DocumentRecord.model_validate(item)
            self._records[record.document_id] = record

    def _save_registry(self) -> None:
        payload = json.dumps(
            [rec.model_dump(mode="json") for rec in self._records.values()],
            indent=2,
            sort_keys=True,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=self._uploads_dir, prefix=".registry_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self._registry_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @staticmethod
    def compute_sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def find_by_hash(self, content_hash: str) -> DocumentRecord | None:
        for record in self._records.values():
            if (
                record.content_hash == content_hash
                and record.ingestion_status != IngestionStatus.FAILED
            ):
                return record
        return None

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(self._records.values(), key=lambda rec: rec.created_at)

    def get_document(self, document_id: str) -> DocumentRecord | None:
        return self._records.get(document_id)

    def get_document_path(self, document_id: str) -> Path | None:
        record = self._records.get(document_id)
        if record is None or not record.storage_key:
            return None
        path = safe_resolve_under(self._uploads_dir, record.storage_key)
        return path if path.exists() else None

    def update_status(
        self,
        document_id: str,
        status: IngestionStatus,
        *,
        error_message: str | None = None,
        scanned_pages: list[int] | None = None,
        blank_pages: list[int] | None = None,
        warnings: list[str] | None = None,
    ) -> DocumentRecord:
        record = self._records.get(document_id)
        if record is None:
            raise IngestionError(
                f"Unknown document_id: {document_id}",
                safe_message="Document was not found.",
            )
        updates: dict[str, object] = {
            "ingestion_status": status,
            "error_message": error_message,
        }
        if scanned_pages is not None:
            updates["scanned_pages"] = list(scanned_pages)
        if blank_pages is not None:
            updates["blank_pages"] = list(blank_pages)
        if warnings is not None:
            updates["warnings"] = list(warnings)
        updated = record.model_copy(update=updates)
        self._records[document_id] = updated
        self._save_registry()
        return updated

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        declared_mime: str | None = None,
    ) -> IngestionOutcome:
        safe_name, mime_type = validate_pdf_bytes(
            data,
            filename,
            max_upload_bytes=self._max_upload_bytes,
            declared_mime=declared_mime,
        )
        content_hash = self.compute_sha256(data)
        existing = self.find_by_hash(content_hash)
        if existing is not None:
            dup_record = existing.model_copy(update={"ingestion_status": IngestionStatus.DUPLICATE})
            return IngestionOutcome(record=dup_record, pages=[], is_duplicate=True)

        document_id = f"doc-{content_hash[:12]}-{uuid.uuid4().hex[:6]}"
        storage_key = f"{document_id}.pdf"
        target_path = safe_resolve_under(self._uploads_dir, storage_key)

        fd, tmp_name = tempfile.mkstemp(dir=self._uploads_dir, prefix=".upload_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        try:
            pages = self._extractor.extract(target_path)
        except Exception as exc:
            # Remove unextracted file so failed uploads do not accumulate on disk.
            if target_path.exists():
                target_path.unlink()
            raise exc

        scanned_pages = [
            p.page_number
            for p in pages
            if p.diagnostics.is_scanned_candidate and not p.diagnostics.ocr_applied
        ]
        blank_pages = [p.page_number for p in pages if p.diagnostics.is_blank]
        warnings: list[str] = []
        if scanned_pages:
            warnings.append(f"OCR required for pages: {scanned_pages}")
        if blank_pages:
            warnings.append(f"Blank pages detected: {blank_pages}")

        status = (
            IngestionStatus.PARTIAL_OCR_NEEDED if scanned_pages else IngestionStatus.EXTRACTED
        )
        record = DocumentRecord(
            document_id=document_id,
            display_name=safe_name,
            content_hash=content_hash,
            mime_type=mime_type,
            page_count=len(pages),
            ingestion_status=status,
            storage_key=storage_key,
            size_bytes=len(data),
            scanned_pages=scanned_pages,
            blank_pages=blank_pages,
            warnings=warnings,
        )
        self._records[document_id] = record
        self._save_registry()
        return IngestionOutcome(record=record, pages=pages, is_duplicate=False)

    def ingest_path(self, file_path: Path) -> IngestionOutcome:
        if not file_path.exists() or not file_path.is_file():
            raise IngestionError(
                f"File not found: {file_path}",
                safe_message="The specified file does not exist.",
            )
        size = file_path.stat().st_size
        if size > self._max_upload_bytes:
            limit_mb = self._max_upload_bytes / (1024 * 1024)
            raise FileLimitExceededError(
                f"Upload size {size} bytes exceeds limit {self._max_upload_bytes} bytes.",
                safe_message=f"File exceeds the maximum allowed size of {limit_mb:.1f} MB.",
                details={"size_bytes": size, "max_bytes": self._max_upload_bytes},
            )
        return self.ingest_bytes(file_path.read_bytes(), file_path.name)

    def delete_document(self, document_id: str) -> bool:
        record = self._records.pop(document_id, None)
        if record is None:
            return False
        if record.storage_key:
            try:
                path = safe_resolve_under(self._uploads_dir, record.storage_key)
                if path.exists():
                    path.unlink()
            except OSError as exc:
                logger.warning(
                    "Failed to remove stored file for document_id=%s: %s", document_id, exc
                )
        self._save_registry()
        return True
