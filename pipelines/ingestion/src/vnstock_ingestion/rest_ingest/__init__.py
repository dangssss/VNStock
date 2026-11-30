"""DNSE REST → dnse.bars.v1 (snapshot every 6', history, backfill).

Outputs : bronze.dnse_bars (one record per bar, validated by ContractRouter); run log in Mongo ops.ingest_runs
Run     : python -m vnstock_ingestion.rest_ingest [run|snapshot|history|backfill] [SYM ...]
Ported  : archive/v1-poc → pipeline/jobs.py (refs + instruments wait for contracts, see MIGRATION.md)
"""
