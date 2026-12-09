"""Prepare/resume the official v19 GP with train/static only; never opens test.

Uses GP_WORK_DIR outside the product cache. A partial cache without a receipt
is never adopted, particularly not the mathematically incompatible v17 cache.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import CODE_DIR, DATA_DIR
from app.weather import _verified_sha
from modelo.v19 import ParteA


def main():
    root = Path(os.environ["GP_WORK_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "gp_cache_tau60_lam05.npz"
    receipt = root / "gp_work_receipt.json"
    identity = {"train": _verified_sha(DATA_DIR / "train.npz"), "static": _verified_sha(DATA_DIR / "static.npz"),
                "code": _verified_sha(CODE_DIR / "modelo" / "v19.py")}
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            raise SystemExit("Los datos o el código cambiaron: no se reanuda la caché.")
    else:
        if cache.exists():
            raise SystemExit("Caché parcial sin recibo: usar una ruta nueva; no se adopta v17.")
        receipt.write_text(json.dumps({"identity": identity, "adopted_partial": False,
                                       "model": "v19, GP tau=60, lambda×0.5"}, indent=2), encoding="utf-8")
    with np.load(DATA_DIR / "train.npz", allow_pickle=False) as d:
        train = {key: d[key] for key in ("X", "Y", "times")}
    with np.load(DATA_DIR / "static.npz", allow_pickle=False) as d:
        static = {key: d[key] for key in d.files}
    if len(train["times"]) < 2:
        raise SystemExit("Se necesitan al menos dos horas de entrenamiento para preparar el GP.")
    gp = ParteA(train, static, cache=cache, dev="cpu")
    gp._preparar(train["X"][-2:], np.asarray(train["times"][-2:]).astype(str))
    gp.gp(gp.N + np.arange(2))
    print("GP terminado; registrar por separado con register_v19_gp.py", flush=True)


if __name__ == "__main__":
    main()
