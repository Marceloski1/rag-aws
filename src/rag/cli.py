from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rag.core.container import build_container
from rag.services.extraction import SUPPORTED_EXTENSIONS
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag.cli")

DEFAULT_EXTENSIONS = {".pdf", ".docx", ".doc", ".md", ".txt"}


def _ingest_file(c, svc, file_path: Path) -> dict:
    key = f"{c.settings.docs_prefix}{file_path.name}"
    c.objects.put(key, file_path.read_bytes())
    return svc.ingest_key(key)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="Indexa un archivo o una carpeta completa")
    ing.add_argument("path", help="Ruta al archivo o carpeta a indexar")
    ing.add_argument(
        "--ext",
        nargs="*",
        default=None,
        help="Extensiones permitidas (ej: .pdf .docx .md .txt). Por defecto filtra por formatos comunes.",
    )

    ask = sub.add_parser("ask", help="Realiza una pregunta al sistema RAG")
    ask.add_argument("question", help="Texto de la pregunta")
    ask.add_argument("--top-k", type=int, default=None, help="Número de fragmentos a recuperar")

    args = p.parse_args()
    c = build_container()

    if args.cmd == "ingest":
        target = Path(args.path)
        if not target.exists():
            print(json.dumps({"error": f"La ruta no existe: {args.path}"}, indent=2, ensure_ascii=False))
            return 1

        svc = IngestionService(c)
        allowed_exts = set(e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext) if args.ext else DEFAULT_EXTENSIONS

        if target.is_file():
            if target.suffix.lower() not in allowed_exts:
                print(json.dumps({"error": f"Extensión no permitida: {target.suffix}. Permitidas: {sorted(allowed_exts)}"}, indent=2, ensure_ascii=False))
                return 1
            res = _ingest_file(c, svc, target)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0

        # Ingesta de carpeta completa
        files = sorted(f for f in target.rglob("*") if f.is_file() and f.suffix.lower() in allowed_exts)
        if not files:
            print(json.dumps({
                "mensaje": f"No se encontraron archivos con las extensiones seleccionadas en {target}",
                "extensiones_buscadas": sorted(allowed_exts),
                "total_archivos": 0
            }, indent=2, ensure_ascii=False))
            return 0

        print(f"Indexando {len(files)} archivo(s) desde '{target}'...")
        processed = []
        errors = []
        total_chunks = 0

        for f in files:
            try:
                res = _ingest_file(c, svc, f)
                total_chunks += res.get("chunks", 0)
                processed.append({"archivo": str(f), "chunks": res.get("chunks", 0), "doc_id": res.get("doc_id")})
                print(f" -> OK: {f.name} ({res.get('chunks', 0)} chunks)")
            except Exception as exc:
                errors.append({"archivo": str(f), "error": str(exc)})
                print(f" -> ERROR en {f.name}: {exc}")

        summary = {
            "carpeta": str(target),
            "total_archivos": len(files),
            "archivos_exitosos": len(processed),
            "total_chunks": total_chunks,
            "detalles": processed,
            "errores": errors,
        }
        print("\nResumen final de ingesta:")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if not errors else 1

    else:
        print(json.dumps(QueryService(c).ask(args.question, top_k=args.top_k), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
