"""Download the public BDG2 files PeakPilot needs.

Source: Building Data Genome Project 2 (CC BY-SA 4.0)
https://github.com/buds-lab/building-data-genome-project-2
Citation: Miller et al., Scientific Data 7, 368 (2020).
"""
from pathlib import Path

import requests

BASE = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master"
FILES = {
    "metadata.csv": f"{BASE}/data/metadata/metadata.csv",
    "weather.csv": f"{BASE}/data/weather/weather.csv",
    "electricity_cleaned.csv": f"{BASE}/data/meters/cleaned/electricity_cleaned.csv",
}
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(name: str, url: str) -> Path:
    dest = RAW_DIR / name
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"skip {name} ({dest.stat().st_size / 1e6:.1f} MB already here)")
        return dest
    print(f"downloading {name} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
        tmp.rename(dest)
    print(f"done {name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(name, url)
