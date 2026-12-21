-- One row per accepted date (ET) x ticker. eps stats over non-NULL eps_up_prob only (NULL when the
-- day has no Item 2.02 release). signal: +1 if mean >= prior-year p80, -1 if <= prior-year p20,
-- else 0 (also 0 when there is no eps_up_prob or no prior-year thresholds).
with f as (
    select * from {{ ref('filing_events') }} where ticker is not null
),

agg as (
    select
        accepted_date_et,
        ticker,
        count(*)          as n_filings,
        max(eps_up_prob)  as max_eps_up_prob,
        avg(eps_up_prob)  as mean_eps_up_prob
    from f
    group by 1, 2
),

dominant as (
    select accepted_date_et, ticker, event_type as dominant_event_type
    from (
        select accepted_date_et, ticker, event_type, count(*) as n
        from f
        group by 1, 2, 3
    )
    qualify row_number() over (
        partition by accepted_date_et, ticker order by n desc, event_type) = 1
)

select
    a.accepted_date_et,
    a.ticker,
    a.n_filings,
    a.max_eps_up_prob,
    a.mean_eps_up_prob,
    d.dominant_event_type,
    t.threshold_year,
    t.p20,
    t.p80,
    case
        when a.mean_eps_up_prob is null or t.p20 is null then 0
        when a.mean_eps_up_prob >= t.p80 then 1
        when a.mean_eps_up_prob <= t.p20 then -1
        else 0
    end as signal
from agg a
join dominant d using (accepted_date_et, ticker)
left join {{ ref('signal_thresholds') }} t on t.signal_year = year(a.accepted_date_et)
