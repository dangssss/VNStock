"""DNSE Senses (Playwright) → news.raw.v1, senses.top_search.v1, corp.events.v1, corp.results.v1.

Outputs : bronze.news_raw (no full text, ADR-0009), bronze.senses_top_search, bronze.corp_events,
          bronze.business_results (numbers only)
Run     : python -m vnstock_ingestion.news_crawler [run|news SYM ...|top_search|events SYM ...|results SYM ...|corp]
          (image vnstock/crawler)
Ported  : archive/v1-poc → pipeline/crawler.py + corp_events.py (parsers; merging/adjustments go to the batch layer)
"""
