"""Tiny SQLite LLM cache for development (enabled with LLM_CACHE=1).

langchain-core has no SQLite cache and langchain-community is a large dependency, so this is
the minimal BaseCache: (prompt, llm_string) -> serialised generations.
"""
import json
import sqlite3
import threading
from pathlib import Path

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads


class SQLiteCache(BaseCache):
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (prompt TEXT, llm TEXT, value TEXT, PRIMARY KEY (prompt, llm))")
        self._db.commit()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM llm_cache WHERE prompt = ? AND llm = ?", (prompt, llm_string)).fetchone()
        if row is None:
            return None
        try:
            return [loads(g, allowed_objects="core") for g in json.loads(row[0])]
        except Exception:  # noqa: BLE001 - a corrupt entry is a miss
            return None

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        value = json.dumps([dumps(g) for g in return_val])
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?)", (prompt, llm_string, value))
            self._db.commit()

    def clear(self, **_) -> None:
        with self._lock:
            self._db.execute("DELETE FROM llm_cache")
            self._db.commit()
