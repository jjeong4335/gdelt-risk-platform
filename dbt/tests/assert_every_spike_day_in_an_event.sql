-- Grouping must not lose or double-count spike days: the events' spike_days
-- add up to the number of spike days, and every spike day lies inside
-- exactly one event's start..end range.
with spike_days as (
    select date from {{ ref('int_daily_tension') }} where is_spike
),

matches as (
    select s.date, count(e.date) as n_events
    from spike_days as s
    left join {{ ref('int_spike_events') }} as e
      on s.date between e.start_date and e.end_date
    group by s.date
)

select date, n_events, 'spike day not in exactly one event' as problem
from matches
where n_events != 1

union all

select null, null, 'sum of spike_days != number of spike days'
from (select (select count(*) from spike_days) as n_days,
             (select sum(spike_days) from {{ ref('int_spike_events') }}) as n_grouped)
where n_days != coalesce(n_grouped, 0)
