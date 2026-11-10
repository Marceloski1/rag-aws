from __future__ import annotations

import argparse
import json
import logging
import sys

from rag.core.container import build_container
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService

logging.basicConfig(level=logging.INFO)


def main() -> int:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("path")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    args = p.parse_args()

    c = build_container()
    if args.cmd == "ingest":
        key = f"{c.settings.docs_prefix}{args.path.split('/')[-1]}"
        with open(args.path, "rb") as fh:
            c.objects.put(key, fh.read())
        print(json.dumps(IngestionService(c).ingest_key(key), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(QueryService(c).ask(args.question), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
