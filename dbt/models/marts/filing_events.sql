-- One row per filing. eps_up_decile: 1..10 within test_year over rows that have eps_up_prob
-- (ties broken by accession so reruns are stable); NULL when there is no eps_up_prob.
with f as (
    select * from {{ ref('stg_scored_filings') }}
),

deciles as (
    select
        accession,
        ntile(10) over (partition by test_year order by eps_up_prob, accession) as eps_up_decile
    from f
    where eps_up_prob is not null
)

select
    f.accession,
    f.cik,
    f.ticker,
    f.form,
    f.accepted_ts_utc,
    f.accepted_date_et,
    f.event_type,
    f.event_type_source,
    f.event_type_label,
    f.eps_up_prob,
    d.eps_up_decile,
    f.eps_up_label,
    f.period_end,
    f.test_year,
    f.model_version,
    f.source
from f
left join deciles d using (accession)
