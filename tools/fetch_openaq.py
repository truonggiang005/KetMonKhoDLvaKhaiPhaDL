"""Download public OpenAQ daily archives for one Hanoi station."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://openaq-data-archive.s3.amazonaws.com/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", type=int, default=2161292)
    parser.add_argument("--start", default="2026-06-01")
    parser.add_argument("--end", default="2026-12-20")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    if args.location <= 0 or end < start:
        parser.error("Invalid location or date range")
    prefix = f"records/csv.gz/locationid={args.location}/"
    keys = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(get(BASE + "?" + urllib.parse.urlencode(query)))
        for item in root.findall("s:Contents/s:Key", NS):
            key = item.text
            stamp = key.rsplit("-", 1)[-1].split(".")[0]
            try:
                day = datetime.strptime(stamp, "%Y%m%d").date()
            except ValueError:
                continue
            if start <= day <= end:
                keys.append(key)
        token = root.findtext("s:NextContinuationToken", namespaces=NS)
        if not token:
            break
    if not keys:
        raise SystemExit("No archived files found for the requested period")
    args.out.mkdir(parents=True, exist_ok=True)

    def download(key):
        url = BASE + urllib.parse.quote(key, safe="/=")
        path = args.out / key.rsplit("/", 1)[-1]
        data = get(url)
        path.write_bytes(data)
        return {"file": path.name, "url": url, "sha256": hashlib.sha256(data).hexdigest()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(download, sorted(set(keys))))
    manifest = {"provider": "OpenAQ public archive", "location_id": args.location,
                "requested_start": args.start, "requested_end": args.end,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Downloaded {len(files)} daily files to {args.out}")


if __name__ == "__main__":
    main()
