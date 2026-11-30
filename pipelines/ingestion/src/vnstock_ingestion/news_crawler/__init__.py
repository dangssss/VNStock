"""DNSE Senses (Playwright) → news.raw.v1 + senses.top_search.v1.

Outputs : bronze.news_raw (no full text, ADR-0009), bronze.senses_top_search
Run     : python -m vnstock_ingestion.news_crawler [run|news SYM ...|top_search]   (image vnstock/crawler)
Ported  : archive/v1-poc → pipeline/crawler.py (news + top_search; events/results wait for contracts)
"""
