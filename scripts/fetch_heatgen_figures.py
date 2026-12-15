"""Download public author figures solely for documented geometry digitization."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/literature_benchmarks_20261110/heatgen'
BASE = 'https://arxiv.org/html/2511.09578v1/'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ('zero.png', '550_2_cropped.png', '500_2_cropped.png', '475_2_cropped.png', 'schematic.png'):
        path = OUT / name
        if not path.exists():
            request = urllib.request.Request(BASE + name, headers={'User-Agent': 'EDO-academic-geometry-comparison/1.0'})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read(20_000_001)
            if len(data) > 20_000_000 or not data.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('Unexpected figure payload')
            path.write_bytes(data)
        records.append({'file': name, 'url': BASE+name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size})
        print(name, path.stat().st_size, flush=True)
    (OUT/'sources.json').write_text(json.dumps({'paper': 'https://arxiv.org/html/2511.09578v1', 'files': records,
        'scope': 'Published figure pixels for approximate digitization; no author CAD, design vector, or model weights retrieved.'}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
