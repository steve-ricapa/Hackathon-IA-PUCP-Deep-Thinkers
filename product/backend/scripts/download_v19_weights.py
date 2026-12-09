"""Download the five v19 checkpoints from the team's documented Drive links."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import requests

FILES = {
    'ensemble.pt': '11rokysP9XEdEVPf0e_gxb3Akk-v5JhLF',
    'recencia_unet_sin.pt': '1V7ikzS5A1KRgnCPAyOPF0RB4W3qUga-3',
    'recencia_unet_tau45.pt': '1mI7zlT6uOnw7DYg1zgZmV7gmtaaI2Y9Y',
    'recencia_unet_sin_s1000.pt': '1BKm1VB9gJ4IP2ez1Xh-5ej2w9reM5D9e',
    'recencia_unet_tau45_s1000.pt': '1fSCHqmkuON_hJRrXTfyi96MrfIbisy9N',
}


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifest.json'
    record = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {'artifacts': []}
    entries = {x['name']: x for x in record['artifacts']}
    for name, file_id in FILES.items():
        path = root / name
        if path.exists():
            entry = entries.get(name, {})
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if entry.get('bytes') == path.stat().st_size and entry.get('sha256') == actual:
                continue
            raise SystemExit(f'No se sobrescribe {path}; no coincide con el manifiesto existente.')
        temporary = path.with_suffix('.pt.part')
        digest, size = hashlib.sha256(), 0
        with requests.get('https://drive.usercontent.google.com/download', params={'id': file_id, 'export': 'download', 'confirm': 't'}, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            if 'text/html' in response.headers.get('content-type', ''):
                raise RuntimeError(f'{name}: Drive devolvió HTML')
            with temporary.open('xb') as output:
                for block in response.iter_content(1024 * 1024):
                    if block:
                        output.write(block); digest.update(block); size += len(block)
        if not zipfile.is_zipfile(temporary):
            raise RuntimeError(f'{name}: no es un ZIP de PyTorch; se conserva el archivo parcial.')
        with zipfile.ZipFile(temporary) as archive:
            if not any(item.endswith('/data.pkl') for item in archive.namelist()):
                raise RuntimeError(f'{name}: falta data.pkl de PyTorch.')
        temporary.replace(path)
        entries[name] = {'name': name, 'bytes': size, 'sha256': digest.hexdigest(),
                         'url': f'https://drive.google.com/file/d/{file_id}/view',
                         'source_commit': '8caa2fa28304e1129852062b7defbd04d863ca79', 'downloaded_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         'independently_verified': False}
        record['artifacts'] = list(entries.values())
        temporary_manifest = manifest.with_suffix('.json.tmp')
        temporary_manifest.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary_manifest.replace(manifest)
        print(name, size, digest.hexdigest(), flush=True)


if __name__ == '__main__':
    main()
