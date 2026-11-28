-- Spike days grouped into events (gaps-and-islands). SQL port of
-- group_events() in data_collection/build_history.py: a spike day more than
-- group_gap_days after the previous spike day starts a new event; the event
-- is dated by its peak (highest raw score; earliest day on a tie).

with spikes as (
    select date, geo_tension_raw, geo_tension_index, z_score, total_events, dominant_category
    from {{ ref('int_daily_tension') }}
    where is_spike
),

flagged as (
    select
        *,
        -- first spike day (lag is null) or a gap > group_gap_days starts an event
        if(date_diff(date, lag(date) over (order by date), day) <= {{ var('group_gap_days') }}, 0, 1) as starts_event
    from spikes
),

numbered as (
    select *, sum(starts_event) over (order by date) as event_seq
    from flagged
),

grouped as (
    select
        event_seq,
        min(date) as start_date,
        max(date) as end_date,
        count(*)  as spike_days,
        array_agg(
            struct(date, geo_tension_index, z_score, total_events, dominant_category)
            order by geo_tension_raw desc, date
            limit 1
        )[offset(0)] as peak
    from numbered
    group by event_seq
)

select
    peak.date               as date,        -- event date = peak day
    start_date,
    end_date,
    spike_days,
    peak.geo_tension_index  as geo_tension_index,
    peak.z_score            as z_score,
    peak.total_events       as total_events,
    peak.dominant_category  as peak_day_category  -- build_events.py names the event from its news
from grouped
