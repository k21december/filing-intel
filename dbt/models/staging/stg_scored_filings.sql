-- Typed, UTC timestamps, form normalized, one row per accession.
-- A task (b) release can appear twice in RAW (it fed two quarters); keep the earliest period_end,
-- the "next reported quarter" the model was asked about.
with src as (
    select * from {{ source('raw', 'scored_filings') }}
),

typed as (
    select
        trim(accession)                                              as accession,
        lpad(trim(cik), 10, '0')                                     as cik,
        nullif(upper(trim(ticker)), '')                              as ticker,
        replace(upper(trim(form)), '_', '/')                         as form,
        to_timestamp_ntz(accepted_ts, 'YYYY-MM-DD"T"HH24:MI:SS"Z"')  as accepted_ts_utc,
        items,
        event_type,
        event_type_source,
        try_parse_json(event_probs)                                  as event_probs,
        event_type_label,
        eps_up_prob::float                                           as eps_up_prob,
        eps_up_label::int                                            as eps_up_label,
        try_to_date(period_end)                                      as period_end,
        test_year::int                                               as test_year,
        model_version,
        source
    from src
)

select
    *,
    convert_timezone('UTC', 'America/New_York', accepted_ts_utc)::date as accepted_date_et
from typed
qualify row_number() over (
    partition by accession order by period_end asc nulls last, source, model_version) = 1
