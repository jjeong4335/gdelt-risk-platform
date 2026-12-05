"""Daily GDELT batch: collect -> clean -> index -> detect events -> join prices -> app files.

Each run builds one UTC day (the run's data interval). Re-running or
backfilling a day is safe: dbt replaces just that day's partition.

    dbt_deps
      -> gdelt_staging    stg_gdelt__daily for this day (reads 2 GDELT partitions)
      -> tension_index    int_daily_tension (index, yearly z-score, spike flag)
      -> spike_events     int_spike_events  (spike days grouped into events)
    latest_only           only the newest run goes past here; backfill runs stop
      -> download_prices  yfinance, S&P 500 + VIX
      -> load_prices      geo_raw.sp500_prices
    spike_events + load_prices
      -> event_returns    sector_map seed, stg_market__prices, marts (event x stock / sector)
      -> reconcile        dbt vs the original pandas code; fails on any mismatch
      -> export_for_app   geo_tension_index.parquet, events.csv, event_news.sql
      -> event_news       BigQuery; skipped if the events haven't changed
      -> name_events      data_collection/build_events.py (+ build_analysis)
      -> rag_corpus -> rag_index

Every dbt task runs `dbt build`, so a model's tests run right after it and a
failing test stops everything downstream.

Backfill a range of days (Airflow 3):
    airflow backfill create --dag-id gdelt_daily --from-date 2026-11-20 --to-date 2026-11-25
"""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.latest_only import LatestOnlyOperator
from airflow.sdk import DAG
from airflow.timetables.interval import CronDataIntervalTimetable

REPO = os.environ.get("GEO_REPO_DIR", "/opt/airflow/repo")
DATA = os.environ.get("GEO_DATA_DIR", "/opt/airflow/data")
DBT_BIN = os.environ.get("DBT_BIN", "dbt")
PY = os.environ.get("GEO_PYTHON", "python")

# The UTC day this run builds. With CronDataIntervalTimetable the 03:00 UTC run
# on day D+1 has data_interval_start = D, and day D closed three hours ago.
DAY = "{{ data_interval_start | ds }}"


def dbt_build(select: str) -> str:
    dbt_vars = '{"start_date": "' + DAY + '", "end_date": "' + DAY + '"}'
    # keep each task's run_results.json (models, tests, bytes billed, timing) for
    # orchestration/run_report.py; the task still fails if dbt fails
    keep = f"{DATA}/run_logs/{{{{ ts_nodash }}}}"
    return (f"cd {REPO}/dbt && {DBT_BIN} build --select {select} "
            f"--indirect-selection buildable --profiles-dir . --vars '{dbt_vars}'; rc=$?; "
            f"mkdir -p {keep} && cp target/run_results.json {keep}/{select}.json; exit $rc")


def repo_cmd(args: str) -> str:
    return f"cd {REPO} && {PY} -m {args}"


with DAG(
    dag_id="gdelt_daily",
    description="GDELT Geo-Tension Index, event detection and market reactions",
    schedule=CronDataIntervalTimetable("0 3 * * *", timezone="UTC"),
    # The committed gdelt_daily.csv bootstrap ends on 2026-11-17, so the first
    # unpause catches up from there, one day at a time.
    start_date=datetime(2026, 11, 17),
    catchup=True,
    max_active_runs=1,   # dbt's incremental temp tables are per model, not per run
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "retry_exponential_backoff": True,
        "execution_timeout": timedelta(hours=1),
    },
    tags=["gdelt", "dbt", "bigquery"],
) as dag:
    dbt_deps = BashOperator(task_id="dbt_deps",
                            bash_command=f"cd {REPO}/dbt && {DBT_BIN} deps --profiles-dir .")

    gdelt_staging = BashOperator(task_id="gdelt_staging", bash_command=dbt_build("stg_gdelt__daily"))
    tension_index = BashOperator(task_id="tension_index", bash_command=dbt_build("int_daily_tension"))
    spike_events = BashOperator(task_id="spike_events", bash_command=dbt_build("int_spike_events"))

    latest_only = LatestOnlyOperator(task_id="latest_only")
    download_prices = BashOperator(
        task_id="download_prices",
        # a fresh cache folder per run, so prices are re-downloaded each day
        # but a retry continues from the batches that already finished
        bash_command=repo_cmd(f"data_collection.download_prices --out-dir {DATA} "
                              "--cache-dir /tmp/price_cache/{{ data_interval_end | ds }}"),
        retries=3,
        retry_delay=timedelta(minutes=10),   # Yahoo rate limits clear slowly
    )
    load_prices = BashOperator(task_id="load_prices",
                               bash_command=repo_cmd(f"orchestration.bq_io load-prices --data-dir {DATA}"))

    event_returns = BashOperator(task_id="event_returns",
                                 bash_command=dbt_build("sector_map stg_market__prices marts"))
    reconcile = BashOperator(task_id="reconcile",
                             bash_command=repo_cmd(f"orchestration.bq_io reconcile --data-dir {DATA} "
                                                   f"--out {DATA}/reconcile.json"))
    export_for_app = BashOperator(task_id="export_for_app",
                                  bash_command=repo_cmd(f"orchestration.bq_io export --data-dir {DATA}"))
    event_news = BashOperator(task_id="event_news",
                              bash_command=repo_cmd(f"orchestration.bq_io event-news --data-dir {DATA}"))
    name_events = BashOperator(task_id="name_events",
                               bash_command=repo_cmd(f"data_collection.build_events --data-dir {DATA}"))
    rag_corpus = BashOperator(task_id="rag_corpus",
                              bash_command=repo_cmd(f"rag.build_corpus --data-dir {DATA}"))
    rag_index = BashOperator(task_id="rag_index", bash_command=repo_cmd("rag.index"))

    dbt_deps >> gdelt_staging >> tension_index >> spike_events
    latest_only >> download_prices >> load_prices
    [spike_events, load_prices] >> event_returns >> reconcile >> export_for_app
    export_for_app >> event_news >> name_events >> rag_corpus >> rag_index
