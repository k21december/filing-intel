select accepted_date_et, ticker, count(*) as n
from {{ ref('daily_signals') }}
group by 1, 2
having count(*) > 1
