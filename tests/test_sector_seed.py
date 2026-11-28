"""dbt/seeds/sector_map.csv must match dashboard/constants.py SECTOR_MAP,
otherwise the marts and the dashboard/Q&A would average different stocks."""
from pathlib import Path

import pandas as pd

from dashboard.constants import SECTOR_MAP

SEED = Path(__file__).resolve().parents[1] / "dbt" / "seeds" / "sector_map.csv"


def test_seed_matches_constants():
    seed = pd.read_csv(SEED)
    expected = {(s, t) for s, ts in SECTOR_MAP.items() for t in ts}
    assert set(map(tuple, seed[["sector", "ticker"]].values)) == expected
    assert seed["ticker"].is_unique
