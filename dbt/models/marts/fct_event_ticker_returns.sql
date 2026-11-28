-- Every S&P 500 stock's return around every event. SQL port of
-- build_reactions() in data_collection/common.py:
--   base day = first trading day on or after the news peak (a weekend peak
--              uses Monday's close), within price_window_days
--   return   = close / base close - 1, for every trading day within
--              +-price_window_days calendar days of the peak
--   days_from_spike counts calendar days from the peak itself.

{%- set w = var('price_window_days') %}

with events as (
    select date as event_date from {{ ref('int_spike_events') }}
),

prices as (
    select * from {{ ref('stg_market__prices') }}
),

trading_days as (
    select distinct date from prices
),

base_day as (
    select e.event_date, min(t.date) as base_date
    from events as e
    join trading_days as t
      on t.date between e.event_date and date_add(e.event_date, interval {{ w }} day)
    group by e.event_date
),

base_close as (
    select b.event_date, b.base_date, p.ticker, p.close as base_close
    from base_day as b
    join prices as p on p.date = b.base_date
)

select
    bc.event_date,
    bc.base_date,
    bc.ticker,
    p.date                                   as price_date,
    date_diff(p.date, bc.event_date, day)    as days_from_spike,
    (p.close / bc.base_close - 1) * 100      as return_pct
from base_close as bc
join prices as p
  on p.ticker = bc.ticker
 and p.date between date_sub(bc.event_date, interval {{ w }} day)
                and date_add(bc.event_date, interval {{ w }} day)
