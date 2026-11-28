-- Daily Geo-Tension Index and spike flag. SQL port of build_index() in
-- data_collection/build_history.py (orchestration/bq_io.py reconcile checks
-- that both give the same numbers):
--     raw   = avg_negative_tone * ln(article_count + 1)
--     index = raw scaled to 0..10 with the 1st/99th percentiles (display only)
--     z     = (raw - that year's mean) / that year's sample sd
--     spike = z > 3
-- The pandas version drops an incomplete last day; staging only holds closed
-- UTC days, so there is nothing to drop here.

with scored as (
    select
        date,
        extract(year from date) as year,
        total_events,
        avg_negative_tone,
        dominant_category,
        avg_negative_tone * ln(total_events + 1) as geo_tension_raw
    from {{ ref('stg_gdelt__daily') }}
),

-- pandas .quantile() uses linear interpolation, same as PERCENTILE_CONT
bounds as (
    select any_value(p1) as p1, any_value(p99) as p99
    from (
        select
            percentile_cont(geo_tension_raw, 0.01) over () as p1,
            percentile_cont(geo_tension_raw, 0.99) over () as p99
        from scored
    )
),

yearly as (
    select
        *,
        avg(geo_tension_raw)         over (partition by year) as raw_mean,
        stddev_samp(geo_tension_raw) over (partition by year) as raw_std  -- pandas .std() is ddof=1
    from scored
)

select
    y.date,
    y.year,
    y.total_events,
    y.avg_negative_tone,
    y.dominant_category,
    y.geo_tension_raw,
    least(greatest(safe_divide(y.geo_tension_raw - b.p1, b.p99 - b.p1) * 10, 0), 10) as geo_tension_index,
    y.raw_mean,
    y.raw_std,
    safe_divide(y.geo_tension_raw - y.raw_mean, y.raw_std) as z_score,
    coalesce(safe_divide(y.geo_tension_raw - y.raw_mean, y.raw_std) > {{ var('spike_z') }}, false) as is_spike
from yearly as y
cross join bounds as b
