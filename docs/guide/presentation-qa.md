# Kịch bản thuyết trình và hỏi đáp (bảo vệ đồ án, 12/2026)

Tài liệu cho cả team dùng khi trình bày slide `vnstock_slides.tex`. Mỗi slide ghi bốn thứ:

- **Ý chính**: một câu, nói đầu tiên.
- **Nói gì**: 2–4 ý, khoảng 45–60 giây.
- **Hỏi đáp**: câu hội đồng hay hỏi, kèm câu trả lời ngắn.
- **Tra ở đâu / tái hiện**: đường dẫn trong repo và lệnh chạy lại.

Ai được hỏi về phần nào thì trả lời phần đó (cột *Người trả lời*). Không chắc thì nói "em sẽ kiểm tra trong `<file>`", đừng đoán.

**Quy tắc khi trả lời**
1. Phân biệt **quan sát** (đã đo), **giả thuyết** (chưa kiểm định) và **nhân quả** (cần thiết kế thí nghiệm). Báo cáo không đưa ra khẳng định nhân quả nào.
2. Nêu số kèm nguồn và ngày đo. Mọi số trên slide đều có trong `docs/log/` hoặc báo cáo.
3. Thừa nhận giới hạn trước khi bị hỏi:
   - Một broker Kafka và một node, nên có điểm lỗi đơn.
   - Luồng realtime chỉ phủ 44–45 mã.
   - Khối ML chưa có số đo trên staging: mọi số lấy trên máy DS, từ bản kéo DNSE 10/12. Mô hình phục vụ là HAR-log; LightGBM chưa được promote.
   - Chưa đo độ trễ đầu–cuối.

## Bản đồ nhanh: chủ đề → file

| Chủ đề | File / thư mục | Người trả lời |
|---|---|---|
| Bài toán, KPI §5 | `docs/01-problem-framing/README.md` | Lead |
| Contract (nguồn, topic, dataset, metric, luật, API) | `contracts/` (`topics.yaml`, `datasets/{bronze,silver,gold}`, `metrics/`, `rules/`, `api/openapi.yaml`) | DE-1 |
| Data catalog sinh tự động | `docs/02-data-layer/data-catalog.md` (`make catalog`) | DE-1 |
| Kiến trúc, ADR | `docs/03-architecture/README.md`, `docs/03-architecture/adr/0001…0013` | Lead |
| HLD | `docs/03-architecture/diagrams/solution-architecture.png` (+ `.excalidraw`) | Lead |
| Thu thập | `pipelines/ingestion/src/vnstock_ingestion/{producer_dnse,rest_ingest,news_crawler,sector_loader}` | DE-1 |
| Bronze sink, ES sink | `pipelines/batch/src/vnstock_batch/sinks/{hdfs_sink,bronze_delta,es_sink}.py` | DE-2 |
| Spark batch job | `pipelines/batch/src/vnstock_batch/jobs/{views,corp,registry}.py` | DE-2 |
| Data quality | `pipelines/batch/src/vnstock_batch/quality/runner.py`, `contracts/rules/quality/*.yaml` | DE-2 |
| Airflow | `pipelines/orchestration/dags/*.py`, `vnstock_common_tasks.py`, `docs/runbook/airflow.md` | DE-2 |
| Speed layer | `pipelines/speed/src/vnstock_speed/streaming/{job,transform}.py`, `pipelines/speed/src/vnstock_speed/health.py` | DE-3 |
| Alert engine, notifier | `pipelines/speed/src/vnstock_speed/alerts/{engine,rules,service}.py`, `services/notifier/`, `contracts/rules/alerts/default.yaml` | DE-3 |
| API (LA-01, trending) | `services/api/src/vnstock_api/{market,calc,content}.py` | DE-3 |
| Streamlit | `services/app/src/vnstock_app/views/*.py` | DA |
| Kibana | `infra/kibana/{kibana_setup.py,vnstock.ndjson}` | DA |
| Metric dùng chung | `contracts/metrics/{market,risk}.yaml` | DA |
| ML: train, predict, monitor | `pipelines/ml/README.md`; `pipelines/ml/src/vnstock_ml/{train,predict,monitor}.py`, `training/`, `serving/`, `monitoring/` | DS |
| ML: feature, nhãn, chất lượng nến | `pipelines/ml/src/vnstock_ml/{features,data}/`, `labels.py`; job Spark `features/job.py` ghi `gold.ml_features` | DS |
| ML: cổng duyệt, registry | `pipelines/ml/src/vnstock_ml/{governance,tracking}/`; MLflow experiment `vnstock-volatility` | DS |
| ML: tuning, ablation, so sánh thuật toán | `docs/log/2026-12-16-ml-{lgbm-tuning-t061,ablation-t062}.md`, `docs/log/2026-12-23-ml-alternatives-t069.md`, `notebooks/ds/` | DS |
| EDA của ML | `docs/log/2026-12-11-ml-eda.md`, `notebooks/ds/20261211-dang-eda-0{1..5}*.ipynb`, `…20261212-dang-eda-06*` | DS |
| Compose, RAM, preset | `infra/compose/*.yml`, `Makefile`, `docs/guide/dev-roles.md` | Lead |
| Load test | `infra/scripts/load/{load_sampler,load_report}.py`, `runs/load-20261127.jsonl` | Lead |
| Demo staging | `docs/runbook/staging-demo.md`, `docs/runbook/staging-access.md` | Lead |
| Sự cố đã gặp | `docs/runbook/troubleshooting.md`, `docs/log/` | Lead |

---

## 0 · Trang tiêu đề (Lead, 15 s)

Giới thiệu tên đề tài và 5 thành viên: DE-1 Khánh, DE-2 Sơn (lead), DE-3 Phan Anh, DA Minh, DS Đăng.

## 1 · Our challenges and motivations (Lead)

**Ý chính:** nhà đầu tư cá nhân phải xem giá, tin, công bố và lịch sự kiện ở nhiều nơi khác nhau, nên bỏ lỡ tin và thấy biến động bất thường quá muộn.

**Nói gì**
- Ba con số về dữ liệu:
  - 3,52 triệu nến ngày của 1.513 mã (03/2012–12/2026).
  - 610 nghìn message Kafka trong một phiên, đỉnh 293 msg/s.
  - 19 topic từ 4 kênh DNSE.
- Bốn nhóm người dùng: nhà đầu tư, analyst, data scientist, vận hành.
- KPI lấy từ problem framing §5: giá ≤ 3 s, cảnh báo ≤ 10 s (p95); model ≥ 10 % QLIKE so với naive và thắng HAR-log.

**Hỏi đáp**
- *"Dữ liệu có đủ lớn để gọi là Big Data không?"* Velocity là chiều mạnh nhất: dữ liệu đến dồn từng đợt, 3.848 tick/s lúc công bố ATC (phát lại phiên 26/11). Volume hiện vừa phải vì luồng realtime chỉ có 44–45 mã; phủ toàn thị trường (~1.500 mã) sẽ tăng tải tương ứng, và Kafka chia partition theo mã để scale ngang. Đây là ước lượng, chưa đo. Xem bảng 5V và đoạn *Ingest latency* trong báo cáo.
- *"KPI đo ở đâu?"* Bảng §5 trong `docs/01-problem-framing/README.md` ghi rõ nơi đo và owner. Độ trễ đầu–cuối **chưa đo**; mới đo chặng đầu (sàn → ingest, p95 0,84 s).

**Tra / tái hiện**
- `docs/01-problem-framing/README.md` §5.
- Số 610k và 293 msg/s: `python infra/scripts/load/load_report.py runs/load-20261127.jsonl`.
- p95 0,84 s (ATO 5,4 s): đoạn *Ingest latency* trong `content/devops.tex`. Đỉnh 3.848 tick/s lúc công bố ATC có trong bản report trước (đã lược khỏi devops.tex rút gọn); tính lại từ file replay 26/11 nếu bị hỏi.

## 2 · Our methodology (Lead)

**Ý chính:** ba lựa chọn nền tảng là Lambda, contract-first và medallion, cộng với một vòng lặp: hiểu dữ liệu xong thì quay lại sửa khâu thu thập.

**Nói gì**
- Lambda: `query = merge(batch(all), realtime(recent))`. Đường speed lo độ tươi, đường batch lo sửa đúng (ADR-0001).
- Contract-first: mọi thứ khai báo trong YAML/OpenAPI và được CI kiểm (ADR-0003).
- Medallion: bronze bất biến; silver và gold luôn tính lại từ bronze (ADR-0002).
- Ba lần vòng lặp quay lại khâu thu thập:
  - **L1:** nến ngày của hôm nay chưa có trong phiên → thêm bước snapshot chốt phiên lúc 15:10.
  - **L2:** 1.098 nến trùng vì DNSE đổi giờ đóng dấu nến → thêm luật vào DQ gate.
  - **L3:** lịch sử trong lake chưa được điều chỉnh sau ngày GDKHQ → `snapshot` nhớ giá đóng cửa 10 phiên, thấy DNSE đổi giá phiên cũ thì kéo lại cả lịch sử mã đó.

**Hỏi đáp**
- *"Sao không dùng Kappa?"* Kafka chỉ giữ 7 ngày, nên không replay được lịch sử. Phần sửa giá sau GDKHQ phải làm trên toàn bộ lịch sử (ADR-0001). Uber cũng giới hạn retention vì cùng lý do.
- *"Contract kiểm thế nào?"* Chạy `make contracts` để kiểm schema và tham chiếu chéo. Code chỉ được đọc/ghi những gì đã khai báo.

**Tra / tái hiện**
- `docs/03-architecture/adr/0001-lambda-architecture.md`, `0002-delta-lake-on-hdfs.md`, `0003-contract-first.md`.
- L1: `docs/log/2026-11-30-dnse-observations.md`.
- L2, L3: `docs/log/2026-12-11-ml-eda.md`, ADR-0013 mục 2.

## 3 · Problem & motivation: bốn câu hỏi, ba thách thức mở rộng (Lead)

**Ý chính:** bốn câu hỏi phân tích (Q1–Q4) gắn với từng lớp kiến trúc; ba thách thức mở rộng (dữ liệu, use case, người dùng) là thước đo cho mọi thành phần.

**Nói gì**
- Q1 mô tả realtime → speed + serving.
- Q2 chẩn đoán → batch + search.
- Q3 dự báo → batch + ML.
- Q4 kê đơn → speed + notifier.
- Use case cạnh tranh nhau: cảnh báo cần độ tươi, xếp hạng cần dữ liệu đã sửa đúng, ML cần lịch sử tái lập được.

**Hỏi đáp**
- *"Q4 'prescriptive' ở đâu?"* Luật cảnh báo trong `contracts/rules/alerts/default.yaml`, chạy bởi `pipelines/speed/src/vnstock_speed/alerts/engine.py`. Model ML sẽ tham gia qua luật `ml_band_breach` loại `ml_signal` (ADR-0013 mục 10): đã khai trong contract nhưng đang tắt, chờ alert engine đọc dự báo (T085).

**Tra:** báo cáo §1.2 (Scaling Challenges), `tables/analytical_questions.tex`.

## 4 · EDA (DS)

**Ý chính:** biến động có tính bám cụm, phản ứng bất đối xứng, và dữ liệu thô cần một cổng kiểm chất lượng.

**Nói gì**
- Lỗi nguồn có thật:
  - 1.098 cặp (mã, ngày) trùng.
  - 29.286 nến (0,83 %) có open/close nằm ngoài [low, high].
  - 2 mã giá ≤ 0.
  - VNINDEX thiếu 35 phiên.
- Sau ngày giảm 6–7,5 %, biến động 5 phiên tới cao hơn dự báo HAR 30 %; sau ngày tăng tương đương chỉ 12 %. Sau phiên chạm sàn: +34 %.
- ACF của |r| ở lag 1 là 0,26; Q(22) có ý nghĩa ở 392/392 mã. Vì vậy dự báo biến động, không dự báo giá.

**Hỏi đáp**
- *"Đây là quan hệ nhân quả?"* Không. Đây là quan sát. Phần H4 (đòn bẩy) và H5 (trần/sàn) có kiểm định chính thức trong notebook 05, nhưng vẫn là tương quan.
- *"Độ nhọn 6,18 trong báo cáo khác số trên slide?"* Khác mẫu và khác phép biến đổi. 6,18 là lợi suất thô trên snapshot staging (324.305 quan sát); 6–10 là sau khi chia cho biến động quá khứ. Log EDA dòng 44–46 ghi rõ hai số không mâu thuẫn.

**Tra / tái hiện**
- `docs/log/2026-12-11-ml-eda.md`; hình trong `docs/log/2026-12-11-ml-eda/`.
- Chạy `uv sync --package vnstock-ml --extra train`, rồi chạy các notebook `notebooks/ds/20261211-dang-eda-01…05` theo thứ tự (khoảng 3 phút).

## 5 · Data infrastructure (Lead)

**Ý chính:** sáu tầng (storage → stream → compute → serving → query → app) và hai mặt phẳng xuyên suốt (contract, Airflow). Tầng nào cũng dùng open source; team chỉ viết phần "keo" nối giữa các tầng.

**Nói gì:** phần team tự viết thêm:
- Sink exactly-once.
- Code transform dùng chung cho batch và streaming.
- Luật merge LA-01.
- Gate ngày giao dịch.
- Preset theo role.

**Hỏi đáp**
- *"Sao HDFS mà không phải S3/MinIO?"* Môn học yêu cầu HDFS. Delta trên HDFS cho ACID và time travel (ADR-0002).
- *"Sao vừa Mongo vừa Elasticsearch?"* Mỗi store phục vụ một kiểu truy cập. Mongo đọc nhanh theo khoá (realtime view, batch view, dữ liệu app). Elasticsearch phục vụ tìm kiếm không dấu (`vi_fold`) và Kibana.

**Tra:** báo cáo §3.2–3.3, `figures/{abstraction,components}.tex`; `docs/03-architecture/README.md` (bảng thành phần → thư mục).

## 6 · High-level design (Lead)

**Ý chính:** Kafka giữ dữ liệu gốc. Đường speed phục vụ trong vài giây. Đường archive giữ mọi message, nên batch view luôn tính lại được.

**Nói gì**
- `make up-all` bật 22 service trên VM 12 GB.
- Dọn dẹp định kỳ: `OPTIMIZE` + `VACUUM` mỗi thứ Bảy 02:00, TTL của Mongo, ILM của Elasticsearch.
- Khôi phục: checkpoint của streaming, offset lưu trong Delta commit, tính lại từ bronze.

**Hỏi đáp**
- *"Broker Kafka chết thì sao?"* Hiện chỉ có 1 broker, đó là SPOF (ghi trong HLD và phần hạn chế). Collector thử lại với back-off. Consumer đọc tiếp từ offset đã commit. Để chịu lỗi thật cần cụm nhiều broker và replication ≥ 3.
- *"Mất dữ liệu ở đâu được?"* Khi Kafka hết retention 7 ngày trước khi sink kịp ghi. Lag thực tế chỉ tính bằng phút (load test 27/11).

**Tra:** `docs/03-architecture/diagrams/solution-architecture.png`; `pipelines/orchestration/dags/vnstock_lake_maintenance.py`; `infra/scripts/mongo-backup.sh`.

## 7 · Data collection (DE-1)

**Ý chính:** bốn kênh DNSE đổ vào một bus có kiểm contract; collector không bao giờ nói chuyện trực tiếp với consumer.

**Nói gì**
- WebSocket, chạy bằng Compose: tối đa 38 mã mỗi kết nối và 10 kết nối. Danh sách mã được làm mới mỗi 60 s.
- REST, chạy bằng Airflow: 08:01, mỗi 6 phút trong phiên, 15:10. Quota 100.000 lần gọi OHLC mỗi ngày.
- Senses, crawl bằng Playwright: chỉ lưu metadata của tin (ADR-0009).
- Bảng giá: chạy thứ Hai 07:00; chỉ publish nếu đủ toàn bộ 22 ngành.
- Topic đặt tên `<domain>.<entity>.v<MAJOR>`, key = mã, `acks=all`. Bản ghi sai đi vào DLQ.

**Hỏi đáp**
- *"Sao chỉ 44–45 mã realtime?"* Mỗi kết nối WebSocket chỉ có 200 stream, và mỗi mã cần 5 kênh. Danh sách theo dõi là hợp của watchlist, VN30, top tìm kiếm và top giao dịch.
- *"Thời gian sự kiện lấy ở đâu?"* Lấy giờ của sàn, vì `multicastReceiveTime` trễ khoảng 34 s.
- *"Trùng message thì sao?"* Giao nhận là at-least-once. `event_id` = SHA-1 của nội dung, cộng với `MERGE` ở downstream, nên bản trùng bị loại.

**Tra / tái hiện**
- `contracts/sources/*.yaml`, `contracts/topics.yaml`.
- `pipelines/ingestion/src/vnstock_ingestion/producer_dnse/{producer,symbols}.py`, `rest_ingest/jobs.py`.
- Chạy `make up-de-ingest && make topics`, rồi `make logs S=producer-dnse`.

## 8 · Data storage (DE-2)

**Ý chính:** lakehouse kiểu medallion; mỗi kiểu truy cập dùng đúng một store.

**Nói gì**
- Sink bronze có ba cam kết:
  1. Không mất: cột ngoài contract dồn vào `_extra`.
  2. Commit theo lô, tối đa 200 partition mỗi commit.
  3. Khôi phục theo offset lưu bằng `SetTransaction`.
- Retention: Mongo RT 7 ngày (TTL), batch 30 ngày, app vĩnh viễn; Elasticsearch ILM 30 ngày; Kafka 7 ngày.

**Hỏi đáp**
- *"Exactly-once thật không?"* Exactly-once **vào bronze**: offset nằm trong cùng Delta commit với dữ liệu, nên chết giữa chừng thì lần sau bỏ qua phần đã ghi. Toàn hệ thống vẫn là at-least-once và khử trùng ở downstream.
- *"Sao giới hạn 200 partition?"* delta-rs mở một writer cho mỗi partition. Khi nạp lịch sử, một lô chạm khoảng 6.500 partition và sink bị OOM (xem Lessons).

**Tra / tái hiện**
- `pipelines/batch/src/vnstock_batch/sinks/{hdfs_sink,bronze_delta}.py`; `pipelines/batch/README.md`.
- Xem lake trên NameNode UI (`HDFS_UI_PORT`, mặc định :9870), đường dẫn `/lake`.

## 9 · Processing (DE-2 batch, DE-3 speed)

**Ý chính:** Spark batch tính lại từ toàn bộ lịch sử; Structured Streaming giữ view realtime; alert engine là một Python consumer riêng.

**Nói gì**
- Lịch DAG: 08:01 → mỗi 6 phút → 15:10. Quality và reconcile chạy khi asset gold được ghi xong.
- Cơ chế kiểm soát: gate ngày giao dịch, chờ sink flush 150 s, pool Spark 1 slot. Hiện có **9 DAG**, gồm hai DAG ML: predict → monitor hằng ngày, train challenger hằng tuần.
- Streaming: trigger 5 s, watermark 30 s, `MERGE` vào `silver.tick`, upsert Mongo.
- Alert engine giữ cooldown và cửa sổ trượt; `alert_id` xác định nên không gửi trùng.

**Hỏi đáp**
- *"Sao alert không chạy trong Spark?"* Cooldown và luật nạp lại mỗi 30 s là state sống lâu, không hợp với `foreachBatch` (ADR-0010).
- *"Ngày GDKHQ xử lý sao?"* Job `market` tính giá tham chiếu lý thuyết từ `silver.corp_events`, có regression test (`jobs/corp.py`).

**Tra / tái hiện**
- `pipelines/batch/src/vnstock_batch/jobs/views.py` (`job_bars`, `job_market`, `job_reconcile`).
- `pipelines/orchestration/dags/`; `pipelines/speed/src/vnstock_speed/streaming/job.py`.
- Chạy job: `make spark-job J=bars` hoặc `make spark-job J=reconcile`.
- Kiểm DAG: `make airflow-check`.
- Spark UI của streaming: cổng 4040, tab Structured Streaming.

## 10 · Query & data quality (DE-3 API, DE-2 DQ)

**Ý chính:** mỗi mã một câu trả lời đã merge, và dữ liệu được kiểm hai lần: khi ghi và cuối ngày.

**Nói gì**
- LA-01: dùng speed view nếu nó thuộc phiên hiện tại và mới hơn batch; ngược lại dùng batch view. Mỗi giá trị ghi kèm lớp đã sinh ra nó.
- Luật `error` dừng việc ghi; luật `warn` chỉ ghi log. Trong streaming, bản ghi sai đi vào DLQ.
- Reconcile: lệch giá đóng cửa > 0,5 % hoặc khối lượng > 5 % thì tính là lệch. Nếu hơn 5 % số mã lệch thì báo #stock-ops.

**Hỏi đáp**
- *"Reconcile có chặn pipeline không?"* Không, nó chỉ để quan sát. Kết quả ghi ở `serving_batch.dq_runs`.
- *"1h nghĩa là gì?"* 60 phút giao dịch gần nhất, bỏ giờ nghỉ trưa (`calc.trading_minutes_back`).

**Tra / tái hiện**
- `services/api/src/vnstock_api/market.py` (đầu file mô tả LA-01, `merged_rows`), `calc.py`.
- `pipelines/batch/src/vnstock_batch/quality/runner.py`; `contracts/rules/quality/*.yaml`.
- API: `http://localhost:8000/docs`, header `X-API-Key`; kiểm nhanh bằng `make smoke`.

## 11 · Analytics (DA)

**Ý chính:** platform tự tính breadth, trending score, sự kiện bất thường và rủi ro theo ngành; bốn năm dữ liệu cho ra bốn quan sát.

**Nói gì**
- Metric khai báo **một lần** trong `contracts/metrics/`. Số nào xuất hiện ở hai nơi thì phải là metric trong contract.
- Bốn quan sát:
  - Đuôi dày: 4,6 % ngày gần biên độ.
  - Bám cụm: độ lớn của lợi suất kéo dài, dấu thì không.
  - Khác biệt theo ngành: ngân hàng 25,5 %, bán lẻ 51,3 %.
  - Thanh khoản tăng 95 % từ 2023 đến 2025.

**Hỏi đáp**
- *"Trending score tính sao?"* Trung bình có trọng số của z-score: (ln VR, |Δ%|, số tin) với trọng số (0,5; 0,3; 0,2) (`calc.trending`).
- *"UPCoM biến động cao vì sổ lệnh mỏng?"* Đó là **giả thuyết H1**, chưa kiểm định. Có thể kiểm bằng cách kiểm soát theo giá trị giao dịch.

**Tra:** `contracts/metrics/{market,risk}.yaml`; `services/api/src/vnstock_api/calc.py`; báo cáo §7.1–7.2 (script tái lập ở Appendix B, code v1 tại commit `719f2f1`).

## 12–13 · Machine learning 1/2 và 2/2 (DS)

**Ý chính:** dự báo biến động thực hiện 5 phiên cho khoảng 254 mã thanh khoản mỗi ngày, trên cả ba sàn. Các mốc cổ điển (naive, EWMA, HAR-log, GARCH) là thước đo cần vượt; LightGBM có QLIKE thấp hơn mọi mốc trên fold chấm và đang là `@challenger`; mô hình phục vụ là HAR-log (`@champion`).

**Nói gì (slide 12, phạm vi và cách chấm)**
- Ba sàn, biên độ lấy theo ngày:
  - HOSE ±7 % (±5 % trước 15/01/2013): 182 mã/ngày, 72 % ô chấm.
  - HNX ±10 % (±7 %): 38 mã/ngày, 15 %.
  - UPCoM ±15 % trên giá bình quân (±10 % trước 07/2015): 34 mã/ngày, 13 %.
- Universe tại ngày t: GTGD **trung vị** 20 phiên ≥ 1 tỷ, khớp ≥ 90 % số phiên, ≥ 60 phiên lịch sử. Kết quả ≈ 254 mã/ngày trên fold chấm (236–269), 297 trên validation.
- Point-in-time: sàn lấy theo ngày t vì 3,9 % mã-ngày giao dịch ở sàn khác sàn hiện tại; cờ chạm trần/sàn dùng biên độ của chính ngày đó.
- Walk-forward 12 fold × 21 phiên: train cuộn 1.000 phiên (~4 năm), cách 5 phiên; 6 fold validation (11/2025–06/2026) để chọn mọi thứ, 6 fold chấm (05/06–03/12/2026) chỉ báo cáo một lần.

**Nói gì (slide 13, model và kết quả)**
- Mốc: HAR-log gộp, cửa sổ 1 năm, QLIKE 0,630, tốt hơn naive hiệu chỉnh 20,2 %, fold tệ nhất +9,5 %.
- LightGBM: QLIKE 0,583, tốt hơn naive hiệu chỉnh 26,1 % (KPI 10 %) và hơn HAR-log 7,3 % (khoảng tin cậy 95 % 4,0–11,0; DM một phía p = 0,0009). Thắng HAR ở cả 6 fold, fold sát nhất +1,7 %.
- Cách train LightGBM: objective gamma trên y², nên ½ deviance = QLIKE. Early stopping trên 126 phiên cuối của cửa sổ train (cách 5 phiên) rồi fit lại toàn cửa sổ.
- Chọn model: Latin hypercube 30 cấu hình + ablation feature, chỉ trên validation. So model bằng Diebold–Mariano, hiệu chỉnh Holm khi so nhiều ứng viên.
- MLflow (máy DS): hơn 550 run tính đến 24/12; mỗi model × role một parent run, mỗi fold một child run; model log dạng pyfunc có signature.

**Hỏi đáp**
- *"Sao chọn LightGBM mà không phải XGBoost, Random Forest hay LSTM?"* Đã đo cả bốn trên cùng 19 feature, cùng fold, cùng 30 lượt dò tham số: QLIKE 0,5805–0,5836, không cặp nào khác LightGBM có ý nghĩa. Giữ LightGBM vì train nhanh nhất trong bốn (4,2 giây mỗi fold, XGBoost 8,5) và cho kết quả trùng từng bit ở mọi số luồng CPU.
- *"Cái gì làm nên phần thắng HAR-log?"* Khoảng 70 % đến từ feature: hồi quy tuyến tính với đủ 19 feature đã hơn HAR 5,1 %. Phần thêm của LightGBM so với hồi quy đó là 2,3 %, chưa có ý nghĩa thống kê.
- *"Tốt hơn mà sao chưa đưa LightGBM vào phục vụ?"* LightGBM qua đủ 8 luật của cổng (24/12), nhưng ADR-0013 còn đòi chấm bóng ít nhất 2 tuần trên dữ liệu thật rồi mới promote qua PR. HAR-log đứng trước để lúc nào cũng có chỗ quay về.
- *"Sao 254 mà không phải 302?"* 302 là trung bình 4 năm (log M2); 254 là trên 6 fold chấm (31.950 ô / 126 phiên), 297 trên validation (37.431 ô).
- *"Sao dùng trung vị GTGD?"* Ít bị một phiên thoả thuận lớn kéo lệch hơn trung bình (`features/grid.py`, `roll(..., "median")`).
- *"Sao gamma objective?"* Với nhãn y² và dự báo h², ½ deviance của phân phối gamma bằng đúng QLIKE, nên model tối ưu đúng thước đo báo cáo (log M3 mục thước đo).
- *"Tại sao Holm?"* Khi so nhiều ứng viên với HAR-log, p-value DM phải hiệu chỉnh đa kiểm định, nếu không sẽ có ứng viên "thắng" do may.
- *"Số này đã merge chưa?"* Rồi: khối ML vào `main` ở PR 65 (23/12), dự báo theo ngành ở PR 67 (24/12). Số tái lập được: clone sạch, chạy lại, dự báo trùng tuyệt đối (`docs/log/2026-12-24-ml-reproduce-t093.md`).
- *"Sao chọn HAR-log mà không chọn HAR mức?"* Luật chọn khai trước trên validation; DM giữa hai bản p = 0,73; không đổi lựa chọn sau khi xem fold chấm.
- *"Naive hiệu chỉnh là gì?"* σ̂² = c·cc20², c tối ưu QLIKE trên cửa sổ train; so với naive thô thì mọi model được tặng ~9 % skill chỉ nhờ chỉnh thang.
- *"Ảnh MLflow có run cũ `hgb`?"* Slide Demo 3 đã thay bằng ảnh run LightGBM (`lgbm-v1-01f8bd04-*`). Staging có thể vẫn còn run cũ.

**Tra / tái hiện**
- `docs/03-architecture/adr/0013-ml-block-mlops-lifecycle.md` (§1, §4, §5 cổng promote).
- Cấu hình: `configs/env/base.yaml` mục `ml.universe`, `ml.training`.
- DQ gate: `pipelines/ml/src/vnstock_ml/data/quality.py`; biên độ, sàn theo ngày: `data/price_limits.py` (`band_limits`, `exchange_at`).
- Log: `docs/log/2026-12-15-ml-{dq-gate,features-labels,walk-forward-baselines}.md`; số ↔ run MLflow: `docs/log/2026-12-23-ml-report-ch7.md`, `docs/log/2026-12-24-ml-ablation-rerun.md`.
- Chạy lại mốc: `python -m vnstock_ml.train baselines --garch-top 50 --sanity` (~5,5 phút) hoặc `make build S=ml-train && make job J=ml-train`.
- Dựng lại số của báo cáo từ bản clone sạch: `pipelines/ml/README.md`, mục cùng tên. Cần bản nến 10/12, hỏi DS.

## 14 · Data DevOps (Lead)

**Ý chính:** ba môi trường dev/staging/prod; dung lượng được khai báo cho từng service; mỗi đường dữ liệu đều quan sát được.

**Nói gì**
- 22 service, mỗi service có giới hạn RAM. Đo bằng `make mem` ngày 07/12, khi VM chỉ chạy VNStock: đang dùng 6,9/11,6 GB (60 %). Elasticsearch đã ở 90 % giới hạn.
- Demo dùng quick tunnel: link công khai, chỉ có mật khẩu app, tắt ngay sau buổi demo. Khi có tên miền sẽ chuyển sang tunnel có Access.
- CI chạy `ruff`, kiểm contract và 258 test trong 34 module.

**Hỏi đáp**
- *"95 % RAM lúc đo lần đầu?"* Lúc đó một stack `hadoop-docker` của dự án khác chạy chung VM (khoảng 3,1 GB). Đo lại khi chỉ có VNStock thì còn 60 %.
- *"Bảo mật demo?"* Mọi cổng bind 127.0.0.1, secret chỉ ở `.env`. Quick tunnel thì công khai, nên thu hồi bằng `make stg-quick-off`, kiểm link cũ trả 530.

**Tra / tái hiện**
- `make mem`, `make check-compose`; `docs/log/2026-12-07-airflow-first-day.md`.
- `docs/runbook/{prod,airflow,staging-access,troubleshooting}.md`.
- `.github/workflows/` (CI).

## 15–17 · Demo 1–3 (người phụ trách từng phần, chỉ chiếu ảnh, không giải thích dài)

| Demo | Ảnh | Nếu bị hỏi, mở |
|---|---|---|
| 1 · Streamlit | `img/streamlit-market.png`, `img/streamlit-symbol.png` | `services/app/src/vnstock_app/views/{market,symbol}.py` (DA) |
| 2 · Cảnh báo | `img/demo-watchlist-alerts.png` (nếu thiếu, dùng ảnh dự phòng `streamlit-alerts.png`), `img/slack-alerts.png` | `views/watchlist.py`, `views/alerts.py`, `alerts/engine.py`, `services/notifier/` (DE-3) |
| 3 · Vận hành | `img/kibana-dashboards.png`, `img/airflow-dags.png`, `img/mlflow-lgbm-runs.png` | `infra/kibana/`, `pipelines/orchestration/dags/`, MLflow UI (DE-2, DS) |

**Việc cần làm trước buổi bảo vệ:** chụp lại `img/demo-watchlist-alerts.png` trong giờ giao dịch, khi watchlist có mã và chuông có cảnh báo. Ảnh dự phòng hiện tại là watchlist trống.

Demo trực tiếp làm theo kịch bản 15 phút trong `docs/runbook/staging-demo.md` §4.

## 18 · Way of working (Lead)

**Ý chính:** ba role, mỗi artifact có một người chịu trách nhiệm cuối, bàn giao qua contract.

**Nói gì**
- Phân vai:
  - DE-1 Khánh: platform, ingestion.
  - DE-2 Sơn (lead): lake, batch, orchestration.
  - DE-3 Phan Anh: speed, serving.
  - DA Minh: metric, dashboard.
  - DS Đăng: toàn bộ khối ML.
- Bàn giao bằng file có đường dẫn và có điều kiện chấp nhận (bảng hand-off).

**Hỏi đáp**
- *"CODEOWNERS?"* Hiện mọi đường dẫn đều trỏ về lead (`@sonkd`). Đây là việc còn nợ: cập nhật theo bảng phân vai.

**Tra:** `docs/team/roles-and-ownership.md`, `docs/team/working-agreement.md`, `.github/CODEOWNERS`.

## 19 · Future & conclusion (Lead)

**Ý chính:** ba thách thức đều có lời giải. Hạn chế lớn nhất: một broker, một node, khối ML chưa có số đo trên staging.

**Nói gì:** Definition of Done của việc tiếp theo:
- ML: hai DAG chạy hằng ngày trên staging, chấm bóng LightGBM ≥ 2 tuần rồi mới promote.
- Trang Dự báo trên Streamlit.
- Đo p95 độ trễ đầu–cuối ≤ 3 s tại API.
- Cụm Kafka nhiều broker.

---

## Câu hỏi khó — trả lời mẫu

| Câu hỏi | Trả lời | Nguồn |
|---|---|---|
| Lambda tốn hai đường code? | Có. Team giảm chi phí bằng transform DataFrame dùng chung cho batch và streaming; reconcile đo độ lệch giữa hai đường mỗi ngày | ADR-0001, `jobs/views.py`, `streaming/transform.py` |
| Spark có thật sự cần với dữ liệu này? | Batch view tính lại toàn lịch sử (3,5 triệu nến trong 161 s ở local mode); Structured Streaming cho đường speed; đây cũng là yêu cầu của môn học | `docs/log/2026-12-01-ram-presets.md` |
| Sao Airflow không chạy luôn service dài hạn? | Airflow chạy job có điểm kết thúc. Service chạy liên tục để Compose giữ (`restart: unless-stopped`); Airflow chỉ kiểm sức khoẻ | `pipelines/orchestration/README.md` |
| Model có rò rỉ tương lai? | Luật `s + 5 < t`; universe và sàn lấy point-in-time tại ngày t; test `test_pit.py`, `test_split.py` | log M2, M3 |
| Dữ liệu có được phép phân phối? | Không. Chỉ dùng nội bộ; tin tức chỉ lưu metadata; Streamlit có mật khẩu | ADR-0009, problem framing §6 |
| Số liệu load test cũ? | Đo 27/11 trên VM 7,75 GB, trước khi có Airflow, chưa có ATO. Kế hoạch đo lại trên VM 12 GB có trong báo cáo | `infra/scripts/load/` |
