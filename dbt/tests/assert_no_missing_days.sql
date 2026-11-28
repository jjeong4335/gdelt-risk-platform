-- No UTC day may be missing in the recent window that the daily DAG fills
-- (last gap_check_days days up to the newest loaded day). A missing day shifts
-- the yearly mean/sd and can hide a spike, so this fails the run; fix it with
-- an Airflow backfill for the listed days.
--
-- Older history is not checked: GDELT itself has a few outage days in
-- 2016-2026 (the README counts 3,956 days with data), and no re-run brings
-- those back.
with bounds as (
    select
        greatest(min(date), date_sub(max(date), interval {{ var('gap_check_days', 60) }} day)) as first_day,
        max(date) as last_day
    from {{ ref('stg_gdelt__daily') }}
)

select day as missing_day
from bounds, unnest(generate_date_array(first_day, last_day)) as day
where day not in (select date from {{ ref('stg_gdelt__daily') }})
