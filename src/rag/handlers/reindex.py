from __future__ import annotations

import logging

from rag.core.container import get_container
from rag.services.reindex import ReindexService

logging.getLogger().setLevel(logging.INFO)


def handler(event, context):
    """Evento: {"start_after": "", "limit": 200}. Invoca repetidamente con 'next' hasta que sea null."""
    svc = ReindexService(get_container())
    return svc.run(
        start_after=event.get("start_after", ""),
        limit=int(event.get("limit", 200)),
        time_left_ms=context.get_remaining_time_in_millis,
    )
