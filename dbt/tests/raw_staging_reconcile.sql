-- Row counts must reconcile: distinct accessions in RAW = rows in staging = rows in filing_events.
with c as (
    select
        (select count(distinct accession) from {{ source('raw', 'scored_filings') }}) as raw_distinct,
        (select count(*) from {{ ref('stg_scored_filings') }})                         as stg_rows,
        (select count(*) from {{ ref('filing_events') }})                              as mart_rows
)
select * from c where raw_distinct != stg_rows or stg_rows != mart_rows
