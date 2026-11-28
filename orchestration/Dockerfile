FROM apache/airflow:3.3.1

# dbt gets its own virtualenv: its dependency pins often clash with Airflow's.
RUN python -m venv /home/airflow/dbt-venv \
 && /home/airflow/dbt-venv/bin/pip install --no-cache-dir "dbt-core>=1.10,<2" "dbt-bigquery==1.12.1"

# CPU-only torch first, so sentence-transformers doesn't pull the CUDA build (~2 GB).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt orchestration/requirements-airflow.txt /tmp/
# Pin Airflow itself so the pipeline's packages can't up- or downgrade it.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" \
    -r /tmp/requirements.txt -r /tmp/requirements-airflow.txt

ENV DBT_BIN=/home/airflow/dbt-venv/bin/dbt
