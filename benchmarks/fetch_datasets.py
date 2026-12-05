"""Download the public research datasets into ``data/`` (not committed to the repository).

``python -m benchmarks.fetch_datasets``. The files are only ever parsed as text.
"""

from __future__ import annotations

from pathlib import Path

import httpx

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = {
    "csic2010/normalTrafficTraining.txt": "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTraining.txt",
    "csic2010/anomalousTrafficTest.txt": "https://raw.githubusercontent.com/Monkey-D-Groot/Machine-Learning-on-CSIC-2010/master/anomalousTrafficTest.txt",
    "nslkdd/KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "nslkdd/KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}


def main() -> None:
    for relative, url in FILES.items():
        target = DATA_DIR / relative
        if target.exists():
            print(f"present  {relative}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, follow_redirects=True, timeout=120)
        response.raise_for_status()
        target.write_bytes(response.content)
        print(f"fetched  {relative} ({len(response.content)} bytes)")


if __name__ == "__main__":
    main()
