"""Persistencia atómica de escenarios ya completados, sin rutas de usuario."""
import json
import os
from pathlib import Path
import tempfile
import uuid

from .config import CACHE_DIR

DIRECTORY = CACHE_DIR / "simulations"


def save_simulation(result: dict) -> str:
    ident = uuid.uuid4().hex
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = DIRECTORY / f"{ident}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=DIRECTORY, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"id": ident, **result}, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return ident


def get_simulation(ident: str) -> dict:
    if len(ident) != 32 or any(c not in "0123456789abcdef" for c in ident):
        raise ValueError("Identificador inválido")
    return json.loads((DIRECTORY / f"{ident}.json").read_text(encoding="utf-8"))


def list_simulations() -> list[dict]:
    if not DIRECTORY.exists():
        return []
    records = []
    for path in sorted(DIRECTORY.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
        try:
            record = get_simulation(path.stem)
            records.append({key: record.get(key) for key in ("id", "created_at", "mode", "engine")})
        except (ValueError, OSError):
            continue
    return records
