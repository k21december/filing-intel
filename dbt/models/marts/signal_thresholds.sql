-- For each calendar year Y (ET accepted date) that has filings: the 20th/80th percentile of
-- eps_up_prob over filings accepted in year Y-1 only, so a year's signal never sees its own data.
with f as (
    select year(accepted_date_et) as yr, accepted_date_et, eps_up_prob
    from {{ ref('filing_events') }}
),

years as (
    select distinct yr as signal_year from f
)

select
    y.signal_year,
    y.signal_year - 1                                              as threshold_year,
    percentile_cont(0.2) within group (order by f.eps_up_prob)     as p20,
    percentile_cont(0.8) within group (order by f.eps_up_prob)     as p80,
    count(f.eps_up_prob)                                           as n_threshold_rows,
    max(f.accepted_date_et)                                        as max_threshold_date
from years y
join f on f.yr = y.signal_year - 1 and f.eps_up_prob is not null
group by 1, 2
