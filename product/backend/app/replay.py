"""Local-only playback bundles; no weights, secrets, or official data archives."""
import hashlib
import json
from pathlib import Path

from .config import CACHE_DIR

DIRECTORY = CACHE_DIR / 'replays'


def save_replay(comparison, directory: Path = DIRECTORY):
    body = json.dumps({'schema': 'simulator-comparison-v1', 'comparison': comparison},
                      ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    identifier = hashlib.sha256(body).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
        staged = Path(file.name)
        file.write(body)
    try:
        staged.replace(directory / f'{identifier}.json')
    finally:
        staged.unlink(missing_ok=True)
    return identifier


def replay_path(identifier, directory: Path = DIRECTORY):
    if len(identifier) != 64 or any(c not in '0123456789abcdef' for c in identifier):
        raise ValueError('Identificador inválido.')
    path = directory / f'{identifier}.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != identifier:
        raise ValueError('El archivo de reproducción no coincide con su firma.')
    return path
