"""Local AI-Memory-Book note retrieval. See the README for the pinned checkout."""

import sys
from typing import Any, Dict, List, Optional

from .base import BaseAdapter


class AIMemoryBookAdapter(BaseAdapter):
    """Delegate to the provider's disposable, user-only NoteMemory policy."""

    def __init__(self, adapter_config: Optional[dict] = None):
        if adapter_config:
            raise ValueError("ai-memory-book accepts no configuration or archive path")
        if sys.version_info < (3, 10):
            raise ValueError("ai-memory-book needs Python 3.10 or newer")

        # The policy is part of the source checkout, outside the SDK wheel.
        # Import it only when this adapter has been explicitly selected.
        try:
            from benchmarks.benchd_adapter import NoteMemory
        except ModuleNotFoundError as exc:
            if exc.name not in {"benchmarks", "benchmarks.benchd_adapter", "memory_book"}:
                raise
            raise ValueError(
                "ai-memory-book needs the AI-Memory-Book checkout and its src "
                "directory on PYTHONPATH. See the optional adapter in the README."
            ) from exc
        self._notes = NoteMemory()

    @property
    def name(self) -> str:
        return self._notes.name

    @property
    def version(self) -> str:
        return self._notes.version

    def setup(self) -> None:
        self._notes.setup()

    def reset(self) -> None:
        self._notes.reset()

    def teardown(self) -> None:
        self._notes.teardown()

    def ingest(self, turns: List[Dict[str, Any]]) -> None:
        self._notes.ingest(turns)

    def recall(self, query: str) -> str:
        return self._notes.recall(query)
