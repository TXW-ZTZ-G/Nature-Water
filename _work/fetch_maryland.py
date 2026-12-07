"""Fetch exactly the 122 Maryland exports listed in the frozen manifest; verify SHA-256.

Writes to _repro/data/raw/{code}.{year}.csv (the names download.py uses) and a verification CSV in _work.
Polite: 2 workers, 3 retries with backoff, existing files reused.
"""
import concurrent.futures, hashlib, time
from pathlib import Path
import pandas as pd, requests

MANIFEST = Path(__file__).resolve().parents[1] / '_work/orig/md_manifest.csv'
RAW = Path(__file__).resolve().parents[1] / '_repro/data/raw'; RAW.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parents[1] / '_work/verify_maryland.csv'

def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=90); r.raise_for_status(); return r.content
        except requests.RequestException:
            if attempt == 2: raise
            time.sleep(2 ** (attempt + 1))

def one(row):
    path = RAW / f"{row.code}.{row.year}.csv"
    try:
        data = path.read_bytes() if path.exists() else get(row.url)
        if not path.exists(): path.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        return dict(code=row.code, year=row.year, status='match' if sha == row.sha256 else 'differs',
                    bytes=len(data), manifest_bytes=row.bytes)
    except Exception as e:
        return dict(code=row.code, year=row.year, status='failed', detail=str(e)[:200])

m = pd.read_csv(MANIFEST)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    res = pd.DataFrame(list(pool.map(one, m.itertuples(index=False))))
res.to_csv(OUT, index=False)
print(res.status.value_counts().to_dict(), 'bytes', res.bytes.sum())
