# 2026-12-01 — RAM từng preset theo role

**Máy:** VM Docker ~7,9 GB của macOS, stack `hadoop-docker` (~3,4 GB) chạy song song. **Đo bằng:** `make mem`, lấy mẫu
15 giây. Hai preset de-ingest và da-kibana được đo liên tục 10 phút. **Liên quan:** PR #34, #35, #36.

| Preset | Trung bình | Đỉnh | Tải khi đo |
|---|---|---|---|
| `up-da` | ~0,6 GB | | mongo, api, app; `make smoke` OK |
| `up-ds` | 366 MB | | MLflow SQLite, tạo và xoá experiment |
| `up-de-speed` | ~1,9 GB | | 9 service, streaming local, 0 restart |
| `load-mode` / `up-de-lake` | ~1,4 GB | | kafka, mongo, HDFS, hdfs-sink, news-processor |
| `up-de-ingest` | 2,3 GB | 2,5 GB | rest-ingest snapshot, crawler trọn một vòng (151 bài), hdfs-sink ghi bars 50k/lô |
| `up-da-kibana` | 2,4 GB | 2,65 GB | ~28k truy vấn aggregation trên 475k tick, 3 người xem song song |
| `up-de-airflow` | ~2,5 GB (ước, chưa đo) | | +2 GB mỗi task |

Kết quả:
- Không container nào restart hay bị OOM-kill.
- **de-ingest**, đỉnh từng service: Kafka 590, crawler 429, hdfs-sink 382, news-processor 380, namenode 370 MB.
  Trong giờ giao dịch producer nhận thêm tick realtime, tốn dưới 100 MB.
- **da-kibana**: ES chạm limit 1 GB (đỉnh 1022 MB), Kibana 822 MB, Kafka 641 MB. Nếu đông người xem hơn hoặc index lớn
  hơn, đặt `ES_MEM_LIMIT=1536m`.
- **Spark local:** `bars --since 2000-01-01` (3.512.670 nến) xong trong 161 giây, container 2 GB, heap 1 GB.
  Với heap 1,5 GB thì container bị OOM, nên mặc định là 1 GB.
- **mongo-dump → seed-da:** 3.515.654 document, số lượng từng collection khớp trước khi restore.
