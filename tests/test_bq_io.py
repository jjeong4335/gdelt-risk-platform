"""Unit tests for the pure parts of orchestration/bq_io.py (no BigQuery needed)."""
import math

import pandas as pd

from data_collection.build_history import build_index, group_events
from orchestration import bq_io


def test_prices_wide_to_long_drops_missing_and_normalizes_dates():
    wide = pd.DataFrame({"AAPL": [1.0, None], "LMT": [2.0, 3.0]},
                        index=pd.to_datetime(["2024-01-02 00:00", "2024-01-03 00:00"]))
    long = bq_io.prices_wide_to_long(wide)
    assert list(long.columns) == ["date", "ticker", "close"]
    assert len(long) == 3  # AAPL's missing close is dropped
    assert str(long["date"].iloc[0]) == "2024-01-02"


def _fake_daily(n_days=400, spikes=("2016-03-22", "2016-03-24", "2016-11-09")):
    days = pd.date_range("2016-01-01", periods=n_days, freq="D")
    df = pd.DataFrame({"date": days.strftime("%Y-%m-%d"),
                       "total_events": 1000, "avg_negative_tone": 3.0 + (days.day % 7) * 0.01,
                       "dominant_category": "CONFLICT"})
    df.loc[df["date"].isin(spikes), "total_events"] = 60000
    df.loc[df["date"].isin(spikes), "avg_negative_tone"] = 6.0
    return df


def test_events_for_export_matches_build_history_format():
    """What `export` writes must be indistinguishable from build_history's events.csv."""
    ev_py = group_events(build_index(_fake_daily()))
    # shape of int_spike_events as it comes back from BigQuery
    ev_dbt = ev_py.rename(columns={"dominant_category": "peak_day_category"}).copy()
    ev_dbt["geo_tension_index"] = ev_dbt["geo_tension_index"] + 0.0012
    out = bq_io.events_for_export(ev_dbt.sample(frac=1, random_state=0))
    assert list(out.columns) == bq_io.EVENT_COLS
    assert out["date"].tolist() == ev_py["date"].tolist()     # sorted back
    assert out["geo_tension_index"].tolist() == ev_py["geo_tension_index"].tolist()  # rounded to 2
    # the two March spike days are 2 days apart -> one event
    assert len(out) == 2 and int(out.iloc[0]["spike_days"]) == 2


def test_news_is_current(tmp_path):
    events = pd.DataFrame({"date": ["2016-03-22", "2016-11-09"]})
    csv = tmp_path / "event_news.csv"
    assert not bq_io.news_is_current(csv, events)
    pd.DataFrame({"event_date": ["2016-03-22", "2016-03-22", "2016-11-09"], "url": ["a", "b", "c"]}).to_csv(csv, index=False)
    assert bq_io.news_is_current(csv, events)
    assert not bq_io.news_is_current(csv, pd.DataFrame({"date": ["2016-03-22"]}))


def test_compare_tolerates_matching_nans_but_not_real_differences():
    a = pd.Series([1.0, math.nan, 3.0])
    assert bq_io.compare("x", a, pd.Series([1.0, math.nan, 3.0]))["ok"]
    assert not bq_io.compare("x", a, pd.Series([1.0, math.nan, 3.1]))["ok"]
    assert not bq_io.compare("x", a, pd.Series([1.0, 2.0, 3.0]))["ok"]  # NaN vs number
