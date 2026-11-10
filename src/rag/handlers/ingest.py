from __future__ import annotations

import logging
import urllib.parse

from rag.core.container import get_container
from rag.services.ingestion import IngestionService

logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger(__name__)


def handler(event, context):
    svc = IngestionService(get_container())
    results = []
    for rec in event.get("Records", []):
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        name = rec["eventName"]
        if name.startswith("ObjectRemoved"):
            results.append(svc.remove_key(key))
        else:
            results.append(svc.ingest_key(key))
    return {"results": results}
