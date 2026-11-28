{{ config(severity='warn') }}

-- Warn if the newest day has under half the usual article count (same rule
-- build_history.py uses to drop a partial day). Usually means GDELT was late;
-- re-running that day's Airflow task fixes it.
with recent as (
    select date, total_events,
           row_number() over (order by date desc) as rn
    from {{ ref('stg_gdelt__daily') }}
),

usual as (
    select any_value(m) as median_events
    from (select percentile_cont(total_events, 0.5) over () as m
          from recent where rn between 2 and 31)
)

select r.date, r.total_events, u.median_events
from recent as r
cross join usual as u
where r.rn = 1
  and r.total_events < 0.5 * u.median_events
