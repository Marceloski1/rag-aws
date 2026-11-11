from __future__ import annotations

import io
import os
from typing import Any

from rag.core.errors import RagError

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".log"}
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".md",
    ".txt",
    ".csv",
    ".json",
    ".html",
    ".htm",
    ".log",
    ".xlsx",
    ".pptx",
}

_MARKITDOWN_CLIENT: Any = None


def _get_markitdown():
    global _MARKITDOWN_CLIENT
    if _MARKITDOWN_CLIENT is None:
        try:
            from markitdown import MarkItDown

            _MARKITDOWN_CLIENT = MarkItDown()
        except ImportError:
            _MARKITDOWN_CLIENT = False
    return _MARKITDOWN_CLIENT if _MARKITDOWN_CLIENT is not False else None


def extract_text(key: str, data: bytes) -> str:
    ext = os.path.splitext(key)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise RagError(f"Extensión no soportada: {ext or '(sin extensión)'}")

    # Intentar usar Microsoft MarkItDown si está disponible
    md = _get_markitdown()
    if md is not None:
        try:
            res = md.convert_stream(io.BytesIO(data), file_extension=ext)
            if res and res.text_content:
                return res.text_content
        except Exception:
            # Fallback a extractores nativos si MarkItDown falla en un archivo específico
            pass

    # Extractores nativos (fallback)
    if ext in TEXT_EXT:
        return data.decode("utf-8", errors="replace")

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RagError("Para PDFs instala 'pypdf' o 'markitdown'") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)

    if ext in {".docx", ".doc"}:
        try:
            import docx
        except ImportError as exc:
            raise RagError("Para documentos Word instala 'python-docx' o 'markitdown'") from exc
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)

    raise RagError(f"No se pudo extraer texto para el archivo con extensión: {ext}")
