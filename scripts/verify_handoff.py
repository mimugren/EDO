"""Verify the distributed snapshot using only the Python standard library."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    manifest = json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    failed = []
    for row in manifest['files']:
        path = (ROOT/row['path']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            failed.append(row['path'] + ': missing or invalid path')
        elif path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            failed.append(row['path'] + ': changed')
    print(json.dumps({'checked':len(manifest['files']), 'failed':failed}, indent=2))
    return int(bool(failed))

if __name__ == '__main__':
    raise SystemExit(main())
