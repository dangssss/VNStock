# tests/ — test xuyên module

- Test đơn vị nằm **cạnh package** (`libs/*/tests`, `pipelines/*/tests`, `services/*/tests`).
- Thư mục này dành cho test cần nhiều module hoặc cần Docker:
  - `tests/integration/` — đánh dấu `@pytest.mark.integration`, chạy khi stack đang bật:
    `uv run pytest -m integration tests/integration`
  - Ví dụ nên có: producer → Kafka → sink ghi đúng schema; API trả đúng metric so với Spark batch;
    speed và batch cho cùng kết quả trên một phiên mẫu (bảo đảm ADR-0001/0005).
- CI chỉ chạy `-m "not integration"`.
