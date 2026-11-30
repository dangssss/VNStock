"""DNSE WebSocket → dnse.tick.v1 / dnse.quote.v1 / dnse.index.v1.

Outputs : bronze.dnse_tick, bronze.dnse_quote, bronze.dnse_index (validated by ContractRouter)
Run     : python -m vnstock_ingestion.producer_dnse
Ported  : archive/v1-poc → pipeline/producer_dnse.py, dnse_common.py, symbols.py
"""
