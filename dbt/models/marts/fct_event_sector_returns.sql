-- Event x sector x day: the sector-group average return (same groups and
-- averaging as rag/build_corpus.py) and the excess over the average S&P 500
-- stock on the same day (the comparison build_analysis.py uses).

with returns as (
    select * from {{ ref('fct_event_ticker_returns') }}
),

market as (
    select event_date, days_from_spike, avg(return_pct) as market_return_pct, count(*) as market_tickers
    from returns
    group by event_date, days_from_spike
),

by_sector as (
    select
        r.event_date,
        r.base_date,
        r.days_from_spike,
        s.sector,
        avg(r.return_pct)        as sector_return_pct,
        count(distinct r.ticker) as n_tickers
    from returns as r
    join {{ ref('sector_map') }} as s on s.ticker = r.ticker
    group by r.event_date, r.base_date, r.days_from_spike, s.sector
)

select
    b.event_date,
    e.z_score,
    e.peak_day_category,
    b.base_date,
    b.days_from_spike,
    b.sector,
    b.sector_return_pct,
    m.market_return_pct,
    b.sector_return_pct - m.market_return_pct as excess_return_pct,
    b.n_tickers,
    m.market_tickers
from by_sector as b
join market as m
  on m.event_date = b.event_date and m.days_from_spike = b.days_from_spike
join {{ ref('int_spike_events') }} as e on e.date = b.event_date
