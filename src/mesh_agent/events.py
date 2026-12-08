from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Protocol, TextIO


class EventSink(Protocol):
    async def emit(self, event: dict[str, Any]) -> None: ...


class EventEmitter:
    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream
        self._lock = asyncio.Lock()

    async def emit(self, event: dict[str, Any]) -> None:
        target = self._stream if self._stream is not None else sys.stdout
        line = json.dumps(event, ensure_ascii=False) + "\n"
        async with self._lock:
            target.write(line)
            target.flush()
