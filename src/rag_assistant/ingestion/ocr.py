"""Optional Tesseract OCR adapter for scanned/image-only PDF pages."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

from rag_assistant.domain.errors import ProviderUnavailableError

_COMMON_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def find_tesseract_executable() -> Path | None:
    """Locate the Tesseract OCR binary on PATH or standard Windows install locations."""
    found = shutil.which("tesseract")
    if found:
        return Path(found)
    for candidate in _COMMON_TESSERACT_PATHS:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


class TesseractOCRProvider:
    """Renders individual PDF pages via PyMuPDF and extracts text with Tesseract OCR."""

    def __init__(
        self,
        *,
        tesseract_cmd: Path | None = None,
        language: str = "eng",
        dpi: int = 200,
        timeout_seconds: int = 30,
    ) -> None:
        self._tesseract_cmd = tesseract_cmd or find_tesseract_executable()
        self._language = language
        self._dpi = max(72, min(400, dpi))
        self._timeout_seconds = max(5, timeout_seconds)

    def is_available(self) -> bool:
        if self._tesseract_cmd is None or not self._tesseract_cmd.exists():
            return False
        try:
            import pytesseract  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            return False
        return True

    def extract_page_text(self, pdf_path: Path, page_number: int) -> str:
        if not self.is_available():
            raise ProviderUnavailableError(
                "Tesseract OCR is not available.",
                safe_message=(
                    "OCR engine Tesseract or pytesseract/Pillow is not installed."
                ),
                retryable=False,
            )
        import pymupdf
        import pytesseract
        from PIL import Image

        assert self._tesseract_cmd is not None
        pytesseract.pytesseract.tesseract_cmd = str(self._tesseract_cmd)

        raw_bytes = pdf_path.read_bytes()
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")  # type: ignore[no-untyped-call]
        try:
            idx = page_number - 1
            if idx < 0 or idx >= int(doc.page_count):
                return ""
            page = doc.load_page(idx)  # type: ignore[no-untyped-call]
            pix = page.get_pixmap(dpi=self._dpi, colorspace=pymupdf.csRGB)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text: str = pytesseract.image_to_string(
                img,
                lang=self._language,
                timeout=self._timeout_seconds,
            )
            return text
        finally:
            doc.close()  # type: ignore[no-untyped-call]
