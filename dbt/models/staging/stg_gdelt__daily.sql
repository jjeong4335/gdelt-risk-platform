{#-
  One row per UTC day: how many geopolitical, international GDELT articles
  there were and how negative they were. Same filter and output as
  data_collection/bigquery_daily_index.sql (keep the two in sync), but
  incremental: a daily run reads only the partitions for the days it builds,
  and insert_overwrite replaces just those day partitions, so re-running or
  backfilling a day is idempotent.

  Which days are built:
    incremental run   start_date..end_date (vars; default = yesterday)
                      Airflow passes the run's day for both.
    --full-refresh    first_day..end_date, or, with bootstrap_from_csv=true,
                      a copy of the existing gdelt_daily.csv (no GDELT scan).
-#}
{{ config(
    materialized='incremental',
    incremental_strategy='insert_overwrite',
    partition_by={'field': 'date', 'data_type': 'date', 'granularity': 'day'},
    on_schema_change='fail'
) }}

{%- set dt = modules.datetime -%}
{%- set yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat() -%}
{%- set start_day = (var('start_date', yesterday if is_incremental() else var('first_day'))) | string -%}
{%- set end_day = var('end_date', yesterday) | string -%}
{#- an article published late on day D can be ingested into partition D+1 -#}
{%- set last_partition = (dt.date.fromisoformat(end_day) + dt.timedelta(days=1)).isoformat() -%}

{% if var('bootstrap_from_csv') and not is_incremental() %}

select
    cast(date as date)                 as date,
    cast(total_events as int64)        as total_events,
    cast(avg_negative_tone as float64) as avg_negative_tone,
    cast(dominant_category as string)  as dominant_category,
    'csv_bootstrap'                    as loaded_from
from {{ source('geo_raw', 'gdelt_daily_csv') }}
where cast(date as date) >= date '{{ var("first_day") }}'

{% else %}

with raw_rows as (
    select
        parse_date('%Y%m%d', substr(cast(DATE as string), 1, 8)) as day,
        safe_cast(split(V2Tone, ',')[safe_offset(2)] as float64) as neg,
        case
            when regexp_contains(Themes, r'(^|[;_])(MILITARY|ARMEDCONFLICT|WAR|WEAPONS?|MISSILES?|INVASION|AIRSTRIKES?)([;_,]|$)') then 'CONFLICT'
            when regexp_contains(Themes, r'(^|[;_])(SANCTIONS?|EMBARGO|TARIFFS?|EXPORT_CONTROLS?)([;_,]|$)') then 'ECONOMIC_PRESSURE'
            when regexp_contains(Themes, r'(^|[;_])(COUP|PROTESTS?|RIOTS?)([;_,]|$)') then 'POLITICAL_INSTABILITY'
            when regexp_contains(Themes, r'(^|[;_])(DIPLOMATIC|DIPLOMACY|EXPULSION)([;_,]|$)') then 'DIPLOMATIC_TENSION'
            when regexp_contains(Themes, r'(^|[;_])(CEASEFIRE)([;_,]|$)') then 'DEESCALATION'
            when regexp_contains(Themes, r'(^|[;_])(ESPIONAGE|CYBERATTACK|CYBER_ATTACK)([;_,]|$)') then 'INTELLIGENCE_CYBER'
            when regexp_contains(Themes, r'(^|[;_])(NUCLEAR|BLOCKADE|ANNEXATION)([;_,]|$)') then 'SPECIAL'
        end as category,
        -- Locations entries look like "1#Russia#RS#RS#55.75#37.61#-1;" (field 3 = country code)
        exists(
            select 1 from unnest(split(Locations, ';')) as loc
            where split(loc, '#')[safe_offset(2)] not in ('', 'US')
        ) as international
    from {{ source('gdelt', 'gkg_partitioned') }}
    -- constants only, so BigQuery prunes to these partitions
    where _PARTITIONTIME between timestamp('{{ start_day }}') and timestamp('{{ last_partition }}')
),

kept as (
    select day, neg, category
    from raw_rows
    where category is not null
      and international
      and neg between 0 and 50
      and day between date '{{ start_day }}' and date '{{ end_day }}'
),

daily as (
    select day, count(*) as total_events, avg(neg) as avg_negative_tone
    from kept
    group by day
),

dominant as (
    select day, array_agg(category order by n desc, category limit 1)[offset(0)] as dominant_category
    from (select day, category, count(*) as n from kept group by day, category)
    group by day
)

select
    d.day               as date,
    d.total_events,
    d.avg_negative_tone,
    m.dominant_category,
    'gdelt'             as loaded_from
from daily as d
join dominant as m using (day)

{% endif %}
