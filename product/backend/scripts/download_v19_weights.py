"""Download the five v19 checkpoints from the team's documented Drive links."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

import requests

FILES = {
    'ensemble.pt': '11rokysP9XEdEVPf0e_gxb3Akk-v5JhLF',
    'recencia_unet_sin.pt': '1V7ikzS5A1KRgnCPAyOPF0RB4W3qUga-3',
    'recencia_unet_tau45.pt': '1mI7zlT6uOnw7DYg1zgZmV7gmtaaI2Y9Y',
    'recencia_unet_sin_s1000.pt': '1BKm1VB9gJ4IP2ez1Xh-5ej2w9reM5D9e',
    'recencia_unet_tau45_s1000.pt': '1fSCHqmkuON_hJRrXTfyi96MrfIbisy9N',
}

# Fingerprints of the five documented v19 artifacts used in the verified run.
EXPECTED = {
    'ensemble.pt': (394434013, '8be759169d7d8336cd2ca1016ef11adaae82b35b141b886215fd1b53570f4931'),
    'recencia_unet_sin.pt': (165816651, '8a2ef7f2b6b09edf517920caf999d7de058633897591c492832b16bd42757acf'),
    'recencia_unet_tau45.pt': (165817755, '1e450ab7d055a8902ac1e5e1ad01c93d79175a8010cca6d10ce6b1074c959709'),
    'recencia_unet_sin_s1000.pt': (165820027, '3840e679b07ae8b130ddcaa5b5a88c5b31c190a81b68d1b1b7fd77d1beeb34aa'),
    'recencia_unet_tau45_s1000.pt': (165821131, 'f09bcb5057f9e46226281e1b265bb1148880d9e0f7642d58b1280e3b7bdfb3bb'),
}


def prepare_weights(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifest.json'
    record = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {'artifacts': []}
    entries = {x['name']: x for x in record['artifacts']}
    for name, file_id in FILES.items():
        expected_size, expected_sha = EXPECTED[name]
        path = root / name
        if path.exists():
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if (path.stat().st_size, actual) != (expected_size, expected_sha):
                raise ValueError(f'{name} no coincide con v19. Aparta ese archivo y vuelve a preparar; no se sobrescribió.')
            print(f'{name}: caché SHA-256 válida', flush=True)
        else:
            print(f'{name}: descargando {expected_size / 1e6:.0f} MB de Drive', flush=True)
            try:
                download(path, file_id, expected_size, expected_sha)
            except (requests.RequestException, ValueError) as exc:
                raise RuntimeError(f'{name}: verifica acceso/cuota en https://drive.google.com/file/d/{file_id}/view; '
                                   f'puedes colocar el archivo exacto en MODEL_SOURCE_DIR y reintentar ({exc}).') from exc
        entry = entries.get(name, {})
        if entry.get('bytes') == expected_size and entry.get('sha256') == expected_sha:
            continue
        entries[name] = {'name': name, 'bytes': expected_size, 'sha256': expected_sha,
                         'url': f'https://drive.google.com/file/d/{file_id}/view',
                         'source_commit': '8caa2fa28304e1129852062b7defbd04d863ca79', 'downloaded_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         'independently_verified': False}
        record['artifacts'] = list(entries.values())
        temporary_manifest = manifest.with_suffix('.json.tmp')
        temporary_manifest.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary_manifest.replace(manifest)
        print(f'{name}: verificado y registrado', flush=True)


def download(path, file_id, expected_size, expected_sha):
    digest, size, next_report = hashlib.sha256(), 0, 0
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with requests.get('https://drive.usercontent.google.com/download',
                          params={'id': file_id, 'export': 'download', 'confirm': 't'},
                          stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            if 'text/html' in response.headers.get('content-type', ''):
                raise ValueError('Drive devolvió HTML en lugar del checkpoint')
            with temporary.open('wb') as output:
                for block in response.iter_content(1024 * 1024):
                    size += len(block)
                    if size > expected_size:
                        raise ValueError('descarga más grande de lo esperado')
                    output.write(block)
                    digest.update(block)
                    if time.monotonic() >= next_report:
                        print(f'{path.name}: {size / expected_size:.0%}', flush=True)
                        next_report = time.monotonic() + 10
        if (size, digest.hexdigest()) != (expected_size, expected_sha) or not zipfile.is_zipfile(temporary):
            raise ValueError('tamaño, SHA-256 o formato incompatibles con v19')
        temporary.replace(path)


if __name__ == '__main__':
    prepare_weights(Path(sys.argv[1]))
