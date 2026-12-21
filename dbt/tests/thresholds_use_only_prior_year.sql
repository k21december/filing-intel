-- Fails for any daily_signals row whose thresholds came from data on or after Jan 1 of its own year.
select s.accepted_date_et, s.ticker, s.threshold_year, t.max_threshold_date
from {{ ref('daily_signals') }} s
join {{ ref('signal_thresholds') }} t on t.signal_year = year(s.accepted_date_et)
where s.threshold_year >= year(s.accepted_date_et)
   or t.max_threshold_date >= date_from_parts(year(s.accepted_date_et), 1, 1)
