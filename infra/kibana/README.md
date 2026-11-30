# Kibana — admin portal (nội bộ)

```bash
python infra/kibana/kibana_setup.py --kibana http://localhost:5601     # tạo/ghi đè data view + dashboard (id cố định)
python infra/kibana/kibana_setup.py --ndjson infra/kibana/vnstock.ndjson   # sinh lại bản export commit trong repo
```

Hoặc import tay `vnstock.ndjson` (Stack Management → Saved objects → Import). Sửa dashboard = sửa script rồi sinh lại
ndjson trong cùng PR (docs/04: không chỉnh tay trên UI rồi bỏ đó).

| Dashboard | Data view | Nội dung |
|---|---|---|
| Thị trường (tick realtime) | `vnstock-tick-*` (`time`) | giá khớp theo thời gian (5 mã KL lớn), top KL / GT, bảng giá cuối (giá, TC, trần, sàn) — đơn vị DNSE |
| Tin tức (Senses) | `vnstock-news` (`published_at`) | số bài theo ngày, mã được nhắc nhiều, chủ đề |
| Vận hành pipeline | cả hai | tick theo thời gian theo mã, số mã có tick, số bài |

Index do `pipelines/batch/sinks/es_sink` ghi theo `serving` của contract. Deadletter ở Kafka `ops.deadletter.v1`
(notifier báo #stock-ops); kết quả DQ ở Mongo `serving_batch.dq_runs`.
