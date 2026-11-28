"""BigQuery I/O for the daily DAG: the steps dbt can't do.

    load-prices     sp500_prices.parquet (wide) -> geo_raw.sp500_prices (long)
    load-daily-csv  gdelt_daily.csv -> geo_raw.gdelt_daily_csv (one-off bootstrap)
    export          dbt tables -> the files the existing Python steps read
                    (geo_tension_index.parquet, events.csv, event_news.sql)
    event-news      run event_news.sql (skipped when the events haven't changed)
    reconcile       re-run the pandas code on the same inputs and check that
                    dbt gives the same index, spike days, events and returns

Everything after `export` (build_events.py, rag/) is unchanged and still
reads files, so the dashboard and Q&A work exactly as before.

Environment: GCP_PROJECT (required), DBT_DATASET (default geo),
GEO_RAW_DATASET (default geo_raw), BQ_MAX_BYTES_BILLED (default 100 GB).

Run (from the repo root):
    python -m orchestration.bq_io export --data-dir ~/dashboard_data_rebuilt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = os.environ.get("GEO_RAW_DATASET", "geo_raw")
DBT = os.environ.get("DBT_DATASET", "geo")
MAX_BYTES = int(os.environ.get("BQ_MAX_BYTES_BILLED", 100 * 10**9))

# columns build_history.py writes, in the same order, so downstream code can't tell the difference
INDEX_COLS = ["date", "geo_tension_index", "geo_tension_raw", "z_score", "total_events"]
EVENT_COLS = ["date", "start_date", "end_date", "spike_days", "geo_tension_index", "z_score",
              "total_events", "dominant_category"]


# ── pure helpers (unit-tested in tests/test_bq_io.py, no BigQuery needed) ──

def prices_wide_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Rows = dates, columns = tickers  ->  (date, ticker, close), NaNs dropped."""
    long = (wide.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="ticker", value_name="close")
            .dropna(subset=["close"]))
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize().dt.date
    long["ticker"] = long["ticker"].astype(str)
    return long.sort_values(["date", "ticker"]).reset_index(drop=True)


def events_for_export(ev: pd.DataFrame) -> pd.DataFrame:
    """int_spike_events -> events.csv with build_history.group_events' columns and rounding."""
    out = ev.rename(columns={"peak_day_category": "dominant_category"}).copy()
    for c in ("date", "start_date", "end_date"):
        out[c] = pd.to_datetime(out[c].astype(str)).dt.date
    out["geo_tension_index"] = [round(float(x), 2) for x in out["geo_tension_index"]]
    out["z_score"] = [round(float(x), 2) for x in out["z_score"]]
    out["spike_days"] = out["spike_days"].astype(int)
    out["total_events"] = out["total_events"].astype(int)
    return out.sort_values("date")[EVENT_COLS].reset_index(drop=True)


def news_is_current(news_csv: Path, events: pd.DataFrame) -> bool:
    """event_news.sql is fully determined by the event dates, so if the saved
    event_news.csv covers exactly these events there is nothing to re-query."""
    if not news_csv.exists():
        return False
    have = set(pd.read_csv(news_csv, usecols=["event_date"])["event_date"].astype(str))
    want = {str(pd.Timestamp(d).date()) for d in events["date"]}
    return have == want


def compare(name: str, ours: pd.Series, theirs: pd.Series, tol: float = 1e-9) -> dict:
    """Max abs difference between two aligned numeric series."""
    a, b = ours.astype(float), theirs.astype(float)
    both_nan = a.isna() & b.isna()
    diff = (a - b).abs().where(~both_nan, 0.0)
    # NaN on one side only is a mismatch (pandas .max() would skip it)
    worst = float(diff.fillna(np.inf).max()) if len(diff) else 0.0
    return {"check": name, "rows": int(len(a)), "max_abs_diff": worst,
            "ok": bool(np.isfinite(worst) and worst <= tol)}


# ── BigQuery ──

def _project() -> str:
    project = os.environ.get("GCP_PROJECT")
    if not project:
        sys.exit("Set GCP_PROJECT to your Google Cloud project id.")
    return project


def _client():
    from google.cloud import bigquery
    return bigquery.Client(project=_project()), bigquery


def _query(sql: str) -> pd.DataFrame:
    client, bq = _client()
    cfg = bq.QueryJobConfig(maximum_bytes_billed=MAX_BYTES)
    return client.query(sql, job_config=cfg).to_dataframe()


def _table(dataset_suffix: str, name: str) -> str:
    return f"`{_project()}.{DBT}_{dataset_suffix}.{name}`"


def _load(df: pd.DataFrame, table: str, schema):
    client, bq = _client()
    client.create_dataset(f"{client.project}.{RAW}", exists_ok=True)
    job = client.load_table_from_dataframe(
        df, f"{client.project}.{RAW}.{table}",
        job_config=bq.LoadJobConfig(schema=schema, write_disposition="WRITE_TRUNCATE"))
    job.result()
    print(f"Loaded {len(df):,} rows into {client.project}.{RAW}.{table}")


def load_prices(d: Path):
    from google.cloud.bigquery import SchemaField
    long = prices_wide_to_long(pd.read_parquet(d / "sp500_prices.parquet"))
    _load(long, "sp500_prices", [SchemaField("date", "DATE"), SchemaField("ticker", "STRING"),
                                 SchemaField("close", "FLOAT64")])


def load_daily_csv(d: Path):
    from google.cloud.bigquery import SchemaField
    df = pd.read_csv(d / "gdelt_daily.csv")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    _load(df[["date", "total_events", "avg_negative_tone", "dominant_category"]], "gdelt_daily_csv",
          [SchemaField("date", "DATE"), SchemaField("total_events", "INT64"),
           SchemaField("avg_negative_tone", "FLOAT64"), SchemaField("dominant_category", "STRING")])


def export(d: Path):
    from data_collection.build_history import write_news_sql

    idx = _query(f"select {', '.join(INDEX_COLS)} from {_table('intermediate', 'int_daily_tension')} order by date")
    idx["date"] = pd.to_datetime(idx["date"].astype(str)).dt.date
    idx.to_parquet(d / "geo_tension_index.parquet")

    events = events_for_export(_query(f"select * from {_table('intermediate', 'int_spike_events')}"))
    events.to_csv(d / "events.csv", index=False)
    n_days = write_news_sql(events, d / "event_news.sql")
    print(f"Exported {len(idx)} days and {len(events)} events to {d}; "
          f"event_news.sql reads {n_days} GDELT days.")


def event_news(d: Path, force: bool):
    events = pd.read_csv(d / "events.csv")
    if not force and news_is_current(d / "event_news.csv", events):
        print("event_news.csv already covers these events; skipping the BigQuery query.")
        return
    client, bq = _client()
    sql = (d / "event_news.sql").read_text()
    dry = client.query(sql, job_config=bq.QueryJobConfig(dry_run=True, use_query_cache=False))
    print(f"event_news.sql will process {dry.total_bytes_processed / 1e9:.1f} GB "
          f"(cap {MAX_BYTES / 1e9:.0f} GB, BQ_MAX_BYTES_BILLED)")
    df = client.query(sql, job_config=bq.QueryJobConfig(maximum_bytes_billed=MAX_BYTES)).to_dataframe()
    df.to_csv(d / "event_news.csv", index=False)
    print(f"Wrote {len(df):,} rows to {d / 'event_news.csv'}")


def reconcile(d: Path, out: Path | None):
    """dbt vs the original pandas code, on the same inputs."""
    from data_collection.build_history import build_index, group_events
    from data_collection.common import build_reactions

    results = []
    daily = _query(f"select date, total_events, avg_negative_tone, dominant_category "
                   f"from {_table('staging', 'stg_gdelt__daily')} order by date")
    daily["date"] = daily["date"].astype(str)
    ref = build_index(daily)  # pandas (drops the last day if it looks incomplete)
    ours = _query(f"select * from {_table('intermediate', 'int_daily_tension')} order by date")
    ours["date"] = pd.to_datetime(ours["date"].astype(str))
    m = ref.merge(ours, on="date", suffixes=("_py", "_dbt"))
    results.append({"check": "days in both", "rows": int(len(m)),
                    "only_pandas": int(len(ref) - len(m)), "only_dbt": int(len(ours) - len(m)),
                    "ok": len(m) == len(ref) == len(ours)})
    for col in ("geo_tension_raw", "geo_tension_index", "z_score"):
        results.append(compare(col, m[f"{col}_dbt"], m[f"{col}_py"]))
    results.append({"check": "spike days identical", "rows": int(m["is_spike_py"].sum()),
                    "ok": bool((m["is_spike_py"] == m["is_spike_dbt"]).all())})

    ev_py = group_events(ref)
    ev_dbt = events_for_export(_query(f"select * from {_table('intermediate', 'int_spike_events')}"))
    same = (len(ev_py) == len(ev_dbt) and
            (ev_py[["date", "start_date", "end_date", "spike_days"]].astype(str).values ==
             ev_dbt[["date", "start_date", "end_date", "spike_days"]].astype(str).values).all())
    results.append({"check": "events identical (peak, start, end, spike days)",
                    "rows": int(len(ev_dbt)), "ok": bool(same)})

    prices_path = d / "sp500_prices.parquet"
    if prices_path.exists():
        r_py = build_reactions(pd.read_parquet(prices_path), [str(x) for x in ev_dbt["date"]])
        r_dbt = _query(f"select event_date, ticker, days_from_spike, return_pct "
                       f"from {_table('marts', 'fct_event_ticker_returns')}")
        r_py["spike_date"] = r_py["spike_date"].astype(str)
        r_dbt["event_date"] = r_dbt["event_date"].astype(str)
        r_dbt["days_from_spike"] = r_dbt["days_from_spike"].astype(int)
        rm = r_py.merge(r_dbt, left_on=["spike_date", "ticker", "days_from_spike"],
                        right_on=["event_date", "ticker", "days_from_spike"])
        results.append({"check": "return rows in both", "rows": int(len(rm)),
                        "only_pandas": int(len(r_py) - len(rm)), "only_dbt": int(len(r_dbt) - len(rm)),
                        "ok": len(rm) == len(r_py) == len(r_dbt)})
        results.append(compare("return_pct", rm["return_pct"], rm["avg_return_pct"], tol=1e-6))

    width = max(len(r["check"]) for r in results)
    for r in results:
        extra = {k: v for k, v in r.items() if k not in ("check", "ok")}
        print(f"  {'OK  ' if r['ok'] else 'FAIL'} {r['check']:<{width}}  {extra}")
    if out:
        out.write_text(json.dumps(results, indent=2))
        print(f"Wrote {out}")
    if not all(r["ok"] for r in results):
        sys.exit("dbt and pandas disagree (see FAIL lines above).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["load-prices", "load-daily-csv", "export", "event-news", "reconcile"])
    ap.add_argument("--data-dir", type=Path,
                    default=Path(os.environ.get("GEO_DATA_DIR", "~/dashboard_data_rebuilt")))
    ap.add_argument("--force", action="store_true", help="event-news: query even if the events are unchanged")
    ap.add_argument("--out", type=Path, help="reconcile: also write the results as JSON")
    args = ap.parse_args()
    d = args.data_dir.expanduser()
    d.mkdir(parents=True, exist_ok=True)
    {"load-prices": lambda: load_prices(d),
     "load-daily-csv": lambda: load_daily_csv(d),
     "export": lambda: export(d),
     "event-news": lambda: event_news(d, args.force),
     "reconcile": lambda: reconcile(d, args.out)}[args.command]()


if __name__ == "__main__":
    main()
