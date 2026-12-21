-- eps_up_prob may only exist on 8-K/8-K/A filings whose items include 2.02 (scoring rule).
select accession, form, items, eps_up_prob
from {{ ref('stg_scored_filings') }}
where eps_up_prob is not null
  and (form not in ('8-K', '8-K/A') or coalesce(items, '') not like '%2.02%')
