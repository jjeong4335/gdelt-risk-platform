{{ config(materialized='view') }}

-- Adjusted daily closes, one row per (date, ticker). Loaded by
-- `python -m orchestration.bq_io load-prices` from sp500_prices.parquet.
select
    cast(date as date)      as date,
    cast(ticker as string)  as ticker,
    cast(close as float64)  as close
from {{ source('geo_raw', 'sp500_prices') }}
where close is not null
  and close > 0
