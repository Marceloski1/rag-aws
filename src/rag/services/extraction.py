from __future__ import annotations

import io
import os

from rag.core.errors import RagError

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".log"}


def extract_text(key: str, data: bytes) -> str:
    ext = os.path.splitext(key)[1].lower()
    if ext in TEXT_EXT:
        return data.decode("utf-8", errors="replace")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RagError("Para PDFs instala 'pypdf' en el paquete de la Lambda") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        try:
            import docx
        except ImportError as exc:
            raise RagError("Para .docx instala 'python-docx'") from exc
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    raise RagError(f"Extensión no soportada: {ext or '(sin extensión)'}")
