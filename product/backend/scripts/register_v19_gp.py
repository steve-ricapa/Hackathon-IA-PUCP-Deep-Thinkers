"""Register a completed v19 GP cache; uses only train/static and never test.npz."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import CACHE_DIR, CODE_DIR, DATA_DIR, GP_CACHE_PATH
from app.weather import _verified_sha


def main() -> None:
    source = Path(sys.argv[1])
    if not source.is_file():
        raise SystemExit("Falta caché GP generada; no se registra una parcial.")
    receipt_path = source.parent / "gp_work_receipt.json"
    if not receipt_path.is_file():
        raise SystemExit("La caché no tiene recibo de preparación; no se registra.")
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    identity = {"train": _verified_sha(DATA_DIR / "train.npz"), "static": _verified_sha(DATA_DIR / "static.npz"),
                "code": _verified_sha(CODE_DIR / "modelo" / "v19.py")}
    if receipt.get("identity") != identity:
        raise SystemExit("Datos o código no coinciden con la preparación GP.")
    expected = {f"r{r}v{v}_{suffix}" for r in range(1, 4) for v in range(4) for suffix in ("alpha", "da")}
    with np.load(source, allow_pickle=False) as data:
        if not expected.issubset(data.files):
            raise SystemExit("Caché GP incompleta; no se registra.")
        for key in expected:
            array = data[key]
            if array.ndim != 2 or not np.isfinite(array).all():
                raise SystemExit(f"Caché GP inválida: {key}")
    GP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if GP_CACHE_PATH.exists():
        raise SystemExit("Ya existe caché de destino; no se sobrescribe.")
    fd, temporary = tempfile.mkstemp(dir=GP_CACHE_PATH.parent, suffix='.npz')
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, GP_CACHE_PATH)
    finally:
        Path(temporary).unlink(missing_ok=True)
    record = {"train": _verified_sha(DATA_DIR / "train.npz"), "static": _verified_sha(DATA_DIR / "static.npz"),
              "code": _verified_sha(CODE_DIR / "modelo" / "v19.py"), "gp": _verified_sha(GP_CACHE_PATH),
              "source_commit": "8caa2fa28304e1129852062b7defbd04d863ca79", "test_opened": False,
              "adopted_partial": bool(receipt.get("adopted_partial"))}
    (CACHE_DIR / "model" / "gp-manifest-v19.json").write_text(json.dumps(record, indent=2), encoding='utf-8')
    print("Caché GP v19 y procedencia local registradas.")


if __name__ == '__main__':
    main()
