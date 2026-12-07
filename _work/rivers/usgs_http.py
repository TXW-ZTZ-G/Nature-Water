"""HTTP helper for the USGS water-data API (river replication). An optional API key is read from ~/.usgs_api_key and
sent as the X-Api-Key header. One request at a time, 4 s pause after each, 3 retries with back-off for timeouts and 5xx.
A 429 or 403 raises Refused, carrying the status and any rate-limit headers."""
import time
from pathlib import Path
import requests

KEY_FILE = Path.home() / '.usgs_api_key'
UA = 'research-replication/1.0'
PAUSE = 4.0
LAST_LIMITS = {}   # rate-limit headers of the last successful response


class Refused(Exception):
    pass


def _key():
    try:
        k = KEY_FILE.read_text(encoding='utf8').strip()
        return k or None
    except OSError:
        return None


def mode():
    return 'api key (X-Api-Key header)' if _key() else 'anonymous'


def get(url, params, timeout=180):
    key = _key(); hdr = {'User-Agent': UA}
    if key:
        hdr['X-Api-Key'] = key
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=hdr, timeout=timeout)
        except requests.RequestException as e:
            last = str(e).replace(key, '[REDACTED]') if key else str(e)
            time.sleep(PAUSE * 2 ** attempt); continue
        if r.status_code == 200:
            global LAST_LIMITS
            LAST_LIMITS = {k: v for k, v in r.headers.items() if 'ratelimit' in k.lower() or k.lower() == 'retry-after'}
            time.sleep(PAUSE); return r
        if r.status_code in (429, 403):
            lim = {k: v for k, v in r.headers.items() if 'limit' in k.lower() or k.lower() in ('retry-after',)}
            body = r.text[:300].replace(key, '[REDACTED]') if key else r.text[:300]
            raise Refused(f'HTTP {r.status_code}; headers {lim}; body {body!r}')
        last = f'HTTP {r.status_code}'
        time.sleep(PAUSE * 2 ** attempt)
    raise RuntimeError(f'failed after retries: {last}')
