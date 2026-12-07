"""Download the SAR Morocco Flood Dataset from Zenodo (doi:10.5281/zenodo.22964153, CC BY 4.0).

Usage:
    python data/scripts/download_data.py --out data/raw
"""
import argparse
import json
import urllib.request
from pathlib import Path

RECORD_ID = "22964153"
API = f"https://zenodo.org/api/records/{RECORD_ID}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(API) as r:
        record = json.load(r)
    files = record.get("files", [])
    print(f"Record {RECORD_ID}: {record.get('metadata', {}).get('title', '')} | {len(files)} file(s)")
    for f in files:
        name = f.get("key") or f.get("filename")
        url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
        dest = out / name
        if dest.exists() and dest.stat().st_size == f.get("size", -1):
            print("  already downloaded:", name)
            continue
        print(f"  downloading {name} ({f.get('size', 0) / 1e6:.1f} MB)")
        urllib.request.urlretrieve(url, dest)
    print("Done. Set SAR_ZIP to the zip file (or zip the extracted zenodo/ folder as SAR_Morocco.zip).")


if __name__ == "__main__":
    main()
