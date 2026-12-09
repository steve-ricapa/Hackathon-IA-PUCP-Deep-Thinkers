"""Prepare a local NINA installation. Never reads test.npz or runs inference."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import CACHE_DIR, CODE_DIR, DATA_DIR, GP_CACHE_PATH, MODEL_DIR
from app.territory import cached_tile
from app.weather import _verified_sha, load_static, model_missing
from download_v19_weights import prepare_weights

SCRIPTS = Path(__file__).resolve().parent
GEOID_URL = 'https://cdn.proj.org/us_nga_egm08_25.tif'
GEOID_SHA = '4191d471eefebf24091b56dbc604353cb3b8cf8cc70e448bb9ae56a272bef17a'


def stage(name, operation):
    print(f'[{name}] inicio', flush=True)
    start = time.monotonic()
    operation()
    print(f'[{name}] listo en {time.monotonic() - start:.1f} s', flush=True)


def run(script, *args, **kwargs):
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True, **kwargs)


def check_data():
    if any(not (DATA_DIR / name).is_file() for name in ('train.npz', 'static.npz')):
        raise ValueError('Faltan train.npz y/o static.npz. Acepta las reglas en Kaggle, descarga los dos '
                         'archivos oficiales y colócalos en data/ o en DATA_SOURCE_DIR. Ver README.md.')
    load_static()


def prepare_gp():
    identity = {key: _verified_sha(path) for key, path in (
        ('train', DATA_DIR / 'train.npz'), ('static', DATA_DIR / 'static.npz'),
        ('code', CODE_DIR / 'modelo' / 'v19.py'))}
    manifest = CACHE_DIR / 'model' / 'gp-manifest-v19.json'
    if GP_CACHE_PATH.exists() or manifest.exists():
        if GP_CACHE_PATH.is_file() and manifest.is_file():
            record = json.loads(manifest.read_text(encoding='utf-8'))
            if all(record.get(k) == v for k, v in identity.items()) and record.get('gp') == _verified_sha(GP_CACHE_PATH):
                print('GP v19 registrado: caché compatible y SHA-256 válido.', flush=True)
                return
        raise ValueError('GP instalado incompleto o incompatible. Conserva una copia de model/ y '
                         'aparta solo gp_cache_tau60_lam05.npz y gp-manifest-v19.json antes de reintentar.')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    work = CACHE_DIR / 'gp-work' / key
    run('prepare_v19_gp.py', env={**os.environ, 'GP_WORK_DIR': str(work)})
    run('register_v19_gp.py', work / 'gp_cache_tau60_lam05.npz')


def prepare_terrain():
    dem = cached_tile('copernicus')
    worldcover = cached_tile('worldcover')
    root = CACHE_DIR / 'terrain-tiles'
    receipt = CACHE_DIR / 'terrain-integrity.json'
    identity = {'dem': _verified_sha(dem), 'worldcover': _verified_sha(worldcover), 'geoid': GEOID_SHA,
                'generator': _verified_sha(SCRIPTS / 'build_local_terrain.py')}
    if root.exists():
        if receipt.is_file() and json.loads(receipt.read_text(encoding='utf-8')) == terrain_record(root, identity):
            print('Terreno 3D: teselas y procedencia verificadas.', flush=True)
            return
        raise ValueError('Terreno local sin recibo compatible o con archivos corruptos. Conserva una copia de '
                         'terrain-tiles/ y muévelo fuera de esa ruta antes de volver a preparar.')
    geoid = CACHE_DIR / 'territory' / 'egm2008.tif'
    if not geoid.exists():
        print('Descargando la rejilla pública NGA EGM2008…', flush=True)
        with tempfile.TemporaryDirectory(dir=geoid.parent) as folder:
            staged = Path(folder) / geoid.name
            with requests.get(GEOID_URL, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with staged.open('wb') as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if _verified_sha(staged) != GEOID_SHA:
                raise ValueError('La rejilla EGM2008 de PROJ no coincide con el SHA-256 esperado.')
            staged.replace(geoid)
    if _verified_sha(geoid) != GEOID_SHA:
        raise ValueError('La rejilla EGM2008 local no coincide con el SHA-256 esperado; apártala y reintenta.')
    run('build_local_terrain.py', '--dem', dem, '--geoid', geoid, '--geoid-source', GEOID_URL, '--output', root)
    staged = receipt.with_suffix('.tmp')
    staged.write_text(json.dumps(terrain_record(root, identity)), encoding='utf-8')
    staged.replace(receipt)


def terrain_record(root, identity):
    return {'inputs': identity, 'files': {str(p.relative_to(root)): _verified_sha(p)
                                          for p in sorted(root.rglob('*')) if p.is_file()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=('weights', 'terrain'), help='Preparar un recurso por separado.')
    args = parser.parse_args()
    start = time.monotonic()
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with (CACHE_DIR / '.nina-prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.only:
                stage('1/5 Datos oficiales', check_data)
            if args.only != 'terrain':
                stage('2/5 Checkpoints v19', lambda: prepare_weights(MODEL_DIR))
            if not args.only:
                stage('3/5 GP v19 en CPU', prepare_gp)
            if args.only != 'weights':
                stage('4/5 Copernicus, WorldCover y EGM2008', prepare_terrain)
            if not args.only:
                stage('5/5 Disponibilidad', verify)
    except BlockingIOError:
        parser.exit(1, 'NINA: ya hay una preparación en curso en este volumen.\n')
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'NINA no pudo preparar los recursos: {exc}\nCorrige el error y repite el mismo comando.\n')
    print(f'NINA: preparación completada en {time.monotonic() - start:.1f} s.', flush=True)


def verify():
    missing = model_missing()
    if missing:
        raise ValueError('; '.join(missing))


if __name__ == '__main__':
    main()
