"""Download the Telco customer churn dataset into data/.

Source: the IBM sample file published with the "telco-customer-churn-on-icp4d"
repository, 7,043 rows and 21 columns, one row per customer. The file is small
enough to keep the download script rather than the data in the repo.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
TARGET = Path(__file__).resolve().parent / "data" / "telco_churn.csv"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 100_000:
        print(f"cached  {TARGET.name}  {TARGET.stat().st_size / 1024:.0f} KB")
        return
    with urllib.request.urlopen(URL, timeout=120) as resp:
        TARGET.write_bytes(resp.read())
    print(f"fetched {TARGET.name}  {TARGET.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
