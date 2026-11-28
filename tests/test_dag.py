"""DAG structure check. Runs where Airflow is installed (e.g. inside the
orchestration container: `docker compose exec airflow pytest /opt/airflow/repo/tests`)."""
from pathlib import Path

import pytest

pytest.importorskip("airflow")

DAGS = Path(__file__).resolve().parents[1] / "orchestration" / "dags"


def test_dag_loads_and_order_is_right():
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(DAGS), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    dag = bag.dags["gdelt_daily"]
    up = {t.task_id: {u.task_id for u in t.upstream_list} for t in dag.tasks}
    assert up["tension_index"] == {"gdelt_staging"}
    assert up["spike_events"] == {"tension_index"}
    assert up["event_returns"] == {"spike_events", "load_prices"}
    assert up["download_prices"] == {"latest_only"}
    assert up["rag_index"] == {"rag_corpus"}
    assert dag.max_active_runs == 1
    assert all(t.retries >= 2 for t in dag.tasks if t.task_id != "latest_only")
