from pathlib import Path
import os


def path_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).resolve()


DATA_DIR = path_env("DATA_DIR", "/app/data")
MODEL_DIR = path_env("MODEL_DIR", "/app/models")
CACHE_DIR = path_env("CACHE_DIR", "/app/cache")
GP_CACHE_PATH = path_env("GP_CACHE_PATH", str(CACHE_DIR / "model" / "gp_cache_tau60_lam05.npz"))
APP_ENV = os.environ.get("APP_ENV", "development")
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "")
CODE_DIR = path_env("CODE_DIR", "/workspace" if Path("/workspace").is_dir() else str(Path(__file__).resolve().parents[3]))
MODEL_SHA256 = os.environ.get("MODEL_SHA256", "").lower()
