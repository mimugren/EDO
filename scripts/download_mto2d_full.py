"""Download only public MTO-2D data, pinned to one revision; verify LFS hashes."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/mto2d_full_20261109'
API = 'https://huggingface.co/api/datasets/IDEALLab/MTO-2D'
REPO = 'https://huggingface.co/datasets/IDEALLab/MTO-2D'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'EDO-dataset-review/1.0'}), timeout=60)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with request(API) as r:
        revision = json.load(r)['sha']
    with request(f'{API}/tree/{revision}') as r:
        tree = json.load(r)
    records = []
    for entry in tree:
        name = entry['path']
        if entry['type'] != 'file' or '/' in name or name not in {
            'README.md', '.gitattributes', 'gamma_5666_half.npy', 'index_5666.npy',
            'inp_paras_5666.npy', 'meanT_5666.npy', 'dissP_5666.npy'
        }:
            continue
        path = DEST / name
        expected = entry.get('lfs', {}).get('oid')
        size = entry['size']
        valid = path.exists() and path.stat().st_size == size and (not expected or digest(path) == expected)
        if not valid:
            partial = path.with_name(path.name + '.part')
            with request(f'{REPO}/resolve/{revision}/{name}?download=true') as response, partial.open('wb') as output:
                received = 0
                last_report = time.monotonic()
                while True:
                    block = response.read(8 * 1024**2)
                    if not block:
                        break
                    received += len(block)
                    if received > size:
                        raise ValueError(f'Unexpected size for {name}')
                    output.write(block)
                    if time.monotonic() - last_report > 10:
                        print(f'{name}: {received/1024**2:.1f}/{size/1024**2:.1f} MiB ({100*received/size:.1f}%)', flush=True)
                        last_report = time.monotonic()
            if partial.stat().st_size != size or (expected and digest(partial) != expected):
                raise ValueError(f'Integrity check failed: {name}')
            partial.replace(path)
        sha = digest(path)
        records.append({'file': name, 'bytes': size, 'sha256': sha, 'lfs_sha256_verified': bool(expected)})
        print(f'Verified {name}: {size} bytes', flush=True)
    manifest = {'source': REPO, 'revision': revision, 'files': records, 'total_bytes': sum(r['bytes'] for r in records), 'complete': True}
    (DEST / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
