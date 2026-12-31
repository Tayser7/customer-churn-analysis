import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cleaning  # noqa: E402

DATA = ROOT / "data" / "telco_churn.csv"


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    if not DATA.exists():
        pytest.skip("run download_data.py first")
    return pd.read_csv(DATA)


@pytest.fixture(scope="session")
def cleaned(raw):
    frame, log = cleaning.clean(raw)
    return frame, log
