"""Spark batch jobs: silver/gold views recomputed from the Delta lake.

Outputs : silver.sector_map, gold.bars_1d, gold.market_snapshot, gold.sector_volatility
          (+ Parquet exports, Mongo copies)
Port from: archive/v1-poc → batch/views.py, pipeline/analytics.py
"""
