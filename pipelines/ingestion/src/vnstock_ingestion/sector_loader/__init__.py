"""DNSE price-board sectors (Playwright) → dnse.sectors.v1, weekly, all-or-nothing.

Outputs : bronze.dnse_sectors (silver.sector_map is built from it by a batch job)
Run     : python -m vnstock_ingestion.sector_loader [--dry-run]   (image vnstock/crawler; make job J=sector-loader)
Ported  : archive/v1-poc → pipeline/tools/fetch_sectors_dnse.py (+ data/sectors_dnse.csv no longer needed)
"""
