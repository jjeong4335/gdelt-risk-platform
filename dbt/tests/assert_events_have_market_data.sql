{{ config(severity='warn') }}

-- An event with no trading day within 30 days after it has no reactions
-- (normal for an event detected in the last day or two, before the market
-- opens; anything older means prices are missing).
select e.date as event_date
from {{ ref('int_spike_events') }} as e
left join (select distinct event_date from {{ ref('fct_event_ticker_returns') }}) as r
  on r.event_date = e.date
where r.event_date is null
  and e.date < date_sub(current_date(), interval 5 day)
