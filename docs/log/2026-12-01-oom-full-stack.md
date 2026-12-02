# 2026-12-01 — VM Docker 8 GB hết RAM khi chạy cả stack

**Máy:** VM Docker ~7,7 GB RAM + 1 GB swap, chạy toàn bộ stack `vnstock` cùng stack `hadoop-docker` (~2 GB).

## Diễn biến

- Kernel OOM killer kill container lớn nhất thay vì service gây ra. Container thoát `137` nhưng `OOMKilled=false`,
  nên trông giống lỗi ứng dụng.
- Trong một buổi tối, Elasticsearch khởi động lại 658 lần. hdfs-sink và rest-ingest bị kill, Kafka và Mongo timeout.
- Khi nạp lịch sử nến 1D, hdfs-sink bị kill ở gần như mọi lần flush (10 lần restart trong 10 phút). Nguyên nhân là một lô
  50k nến chạm khoảng 6.500 partition `trade_date`, và delta-rs giữ một writer mở cho mỗi partition.

## Đã sửa

| PR | Thay đổi |
|---|---|
| #29 | hdfs-sink ghi tối đa 200 partition mỗi commit Delta |
| #34 | Mọi service có giới hạn RAM; ES dev heap 512 MB; `make mem`, `make check-compose` |
| #35 | Preset theo role (`make up-<role>`), Spark local mode, MLflow SQLite |

Sau các PR này, chạy theo role thì không còn OOM ([số đo](2026-12-01-ram-presets.md)). Cách xử lý khi gặp lại:
[troubleshooting](../runbook/troubleshooting.md#docker-và-ram).
