-- Trading-day matching. For every event:
--   1. no trading day falls between the news peak and the base day
--      (the base is the FIRST trading day on/after the peak), and
--   2. every stock's return on the base day is exactly 0.
-- The original course pipeline broke rule 1 on weekend spikes by borrowing
-- another spike's numbers; this keeps that bug from coming back.
with bases as (
    select distinct event_date, base_date from {{ ref('fct_event_ticker_returns') }}
),

trading_days as (
    select distinct date from {{ ref('stg_market__prices') }}
)

select b.event_date, b.base_date, t.date as earlier_trading_day, 'skipped a trading day' as problem
from bases as b
join trading_days as t
  on t.date >= b.event_date and t.date < b.base_date

union all

select event_date, base_date, null, 'base-day return is not 0'
from {{ ref('fct_event_ticker_returns') }}
where price_date = base_date
  and abs(return_pct) > 1e-9
