# vnstock-ingestion

Ingestion layer — collectors đẩy dữ liệu nguồn vào Kafka (bronze topics).

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_ingestion`

## Module

| Module | Làm gì | Output (contract) |
|---|---|---|
| `producer_dnse` | DNSE WebSocket → dnse.tick / quote / index / foreign / expected / session `.v1` | bronze.dnse_tick, dnse_quote, dnse_index, dnse_foreign, dnse_expected, dnse_session |
| `rest_ingest` | DNSE REST → dnse.bars.v1 (snapshot 6', lịch sử, backfill) | bronze.dnse_bars |
| `news_crawler` | DNSE Senses (Playwright) → news.raw.v1, senses.top_search.v1, corp.events.v1, corp.results.v1 | bronze.news_raw, senses_top_search, corp_events, business_results |
| `sector_loader` | Bảng giá DNSE → silver.sector_map (job tuần) | silver.sector_map |

## Chạy producer_dnse

```bash
make up-de-ingest && make topics                 # Kafka + producer trong Docker (cần DNSE key trong .env)

# hoặc từ host, với mock DNSE (không cần key):
uv run python pipelines/ingestion/tests/fixtures/mock_dnse_server.py &
VNSTOCK__DNSE__WS_URL=ws://localhost:8765 DNSE_API_KEY=test DNSE_API_SECRET=test \
VNSTOCK__KAFKA__BOOTSTRAP=127.0.0.1:9094 VNSTOCK__MARKET__BASKETS='[]' \
VNSTOCK__MARKET__EXTRA_SYMBOLS='[FPT, HPG, VCB]' uv run python -m vnstock_ingestion.producer_dnse
```

### rest_ingest

```bash
uv run python -m vnstock_ingestion.rest_ingest snapshot            # nến 1D 14 ngày toàn thị trường
uv run python -m vnstock_ingestion.rest_ingest backfill FPT VNINDEX # 1D/1H/1m đủ độ sâu
uv run python -m vnstock_ingestion.rest_ingest instruments         # danh mục mã (mọi nhóm), 1 lần/ngày
uv run python -m vnstock_ingestion.rest_ingest refs 20             # giá TC/trần/sàn chính thức, 15 mã/phút
uv run python -m vnstock_ingestion.rest_ingest                     # vòng lặp: lịch 6'/10'/chốt 15:05/history/refs 08:01
```

**Một thang giá cho mỗi mã.** Sau ngày GDKHQ, DNSE sửa lại toàn bộ giá quá khứ của mã đó. `history` và `snapshot` ghi giá
đóng cửa 10 phiên đã xong gần nhất vào Mongo `ops.ingest_state` (trường `closes`). `snapshot` lần sau thấy giá của phiên cũ
khác giá đã ghi thì kéo lại cả lịch sử mã đó ngay trong lượt chạy, nên lake không nối giá cũ với giá mới. Danh sách mã kéo
lại nằm ở `ops.ingest_runs.rescaled`. Mã chưa có `closes` (mã mới, hoặc lake nạp từ trước khi có luật này) được `history`
kéo lại một lần. Nến 1H/1m không áp dụng: chưa có bảng nào đọc chúng.

Có Airflow (prod, `make up-all`) thì từng lệnh trên chạy thành task của DAG (`vnstock_ingestion_daily`,
`vnstock_batch_intraday`, `vnstock_batch_daily`), **không** bật vòng lặp. Vòng lặp chỉ là service `rest-ingest` ở profile
`rest-loop` (role `de-ingest`); chạy cả hai thì DNSE bị gọi hai lần.

### trading_day — gate cho Airflow

```bash
uv run python -m vnstock_ingestion.trading_day 2026-12-07   # exit 0 = ngày giao dịch, 99 = không
uv run python -m vnstock_ingestion.trading_day --time       # bây giờ: exit 0 chỉ trong giờ khớp lệnh
```

Lịch DNSE `/market/working-dates`; thiếu key hoặc DNSE lỗi thì coi T2–T6 là ngày giao dịch (không bao giờ chặn pipeline).
Mã 99 = `skip_on_exit_code` của DockerOperator: task gate và mọi task sau bị *skipped*.

Trạng thái vận hành (hạn mức OHLC/ngày, mã đã có lịch sử, `ingest_runs` kèm offset Kafka) ở Mongo DB `ops`;
không có `MONGO_URI` thì dùng bộ nhớ tạm (không lưu). Cấu hình: `configs/env/base.yaml → rest_ingest.*`.
Hành vi API DNSE đã quan sát (nến 1D trong phiên…): [log 2026-11-30](../../docs/log/2026-11-30-dnse-observations.md).

### news_crawler (Playwright — chạy trong image `vnstock/crawler`)

```bash
make build S=news-crawler
docker compose run --rm news-crawler python -m vnstock_ingestion.news_crawler news FPT HPG
docker compose run --rm news-crawler python -m vnstock_ingestion.news_crawler top_search
docker compose run --rm news-crawler python -m vnstock_ingestion.news_crawler events FPT VNM   # sự kiện DN
docker compose run --rm news-crawler python -m vnstock_ingestion.news_crawler results FPT      # KQKD
```

Chỉ lưu tiêu đề, sapo, URL, thời điểm đăng, mã Senses gắn — **không lưu toàn văn** (ADR-0009). Trạng thái (bài đã
thấy, lỗi trích xuất, lần chạy) ở Mongo DB `ops`. Cấu hình: `configs/env/base.yaml → news_crawler.*`.

Sự kiện + KQKD chạy 1 lần/ngày sau 18:00 trong service loop. Sự kiện: mỗi lần đọc trang là 1 quan sát
(`list`, `upcoming`, `detail`), chỉ gửi khi nội dung chưa từng gửi; **không** gộp đợt chi, không tính `complete` hay
hệ số điều chỉnh giá — đó là việc của batch (`silver.corp_events`). KQKD: tối đa 5 bài BCTC mới/mã/lần, chỉ số liệu.

### sector_loader (Playwright — job hằng tuần, image `vnstock/crawler`)

```bash
make job J=sector-loader                                         # đọc 22 ngành, publish nếu đủ
docker compose run --rm sector-loader python -m vnstock_ingestion.sector_loader --dry-run
```

Chỉ publish khi số mã đọc được của **mọi** ngành khớp số trang ghi (thiếu ⇒ không publish, cảnh báo #stock-ops,
exit 1). Cấu hình: `configs/env/base.yaml → sector_loader.*`.

Cấu hình ở `configs/env/base.yaml → dnse.*` (kênh, route message → dataset, giới hạn kết nối). Message không
khớp contract → `ops.deadletter.v1` (xem bằng `kafka-console-consumer --topic ops.deadletter.v1`).
5 kênh theo mã (tick, top_price, security_definition, foreign, expected_price) → 38 mã/kết nối, tối đa 380 mã; kênh
session.<sàn> là kênh chung trên kết nối 0. Giá dự kiến chỉ có trong ATO/ATC; `multicastReceiveTime` của DNSE chậm
~34 s nên `time` luôn là giờ sàn.

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_ingestion.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-ingestion pytest pipelines/ingestion
```
