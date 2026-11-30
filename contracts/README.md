# contracts/ — hợp đồng dữ liệu (nguồn sự thật giữa các role)

Mọi thứ **một role tạo ra để role khác dùng** phải được khai báo ở đây bằng YAML trước khi viết code.
CI chạy `make contracts` ⇒ contract sai schema hoặc tham chiếu gãy thì PR không merge được.

```
contracts/
├── _meta/                 # JSON Schema kiểm cấu trúc từng loại contract (ít khi sửa)
├── sources/               # Source        — nguồn bên ngoài: endpoint, auth, giới hạn, lịch, quirks
├── datasets/
│   ├── bronze/            # Dataset       — dữ liệu thô, giữ nguyên trường/đơn vị gốc (append-only)
│   ├── silver/            #                 đã làm sạch, khử trùng, chuẩn đơn vị, gắn tham chiếu
│   └── gold/              #                 bảng phục vụ phân tích / dashboard / ML
├── metrics/               # MetricSet     — định nghĩa metric DUY NHẤT (Spark, API, dashboard dùng chung)
├── rules/
│   ├── quality/           # QualityRuleSet — kiểm chất lượng (not_null, unique, range, freshness…)
│   └── alerts/            # AlertRuleSet   — luật cảnh báo mặc định
├── topics.yaml            # TopicRegistry — danh bạ Kafka topic, key, producer, consumer
└── api/openapi.yaml       # OpenAPI 3.1   — contract REST của serving API
```

## Cấu trúc chung

```yaml
apiVersion: vnstock/v1
kind: Dataset | Source | MetricSet | QualityRuleSet | AlertRuleSet | TopicRegistry
metadata:
  name: silver.tick          # dataset: <layer>.<tên file>; loại khác: = tên file
  version: 1.0.0             # SemVer
  owner: data-engineering    # data-engineering | data-analysis | data-science
  consumers: [data-analysis] # role đang dùng — bắt buộc họ review khi đổi
  status: draft | active | deprecated
  description: ...
spec: { ... }                # xem _meta/<kind>.schema.json
```

## Quy tắc thay đổi (tóm tắt — đầy đủ ở `docs/team/working-agreement.md`)

| Thay đổi | Version | Ai duyệt |
|---|---|---|
| Thêm field tuỳ chọn, thêm metric/check, sửa mô tả | MINOR / PATCH | owner |
| Thêm field `required`, đổi kiểu, đổi tên/xoá field, đổi nghĩa metric | **MAJOR** | owner + **mọi role trong `consumers`** |
| Kafka topic đổi schema không tương thích | topic mới `.v<N+1>`, chạy song song ≥ 2 tuần | owner + consumers |

Quy trình: mở issue *Contract change* → PR sửa YAML (chưa code) → consumer approve → PR code theo contract.

## Lệnh

```bash
make contracts                                    # validate toàn bộ
uv run vnstock-contracts list                     # liệt kê
uv run vnstock-contracts schema silver.tick       # JSON Schema của 1 bản ghi (để validate message Kafka)
```

Trong code:

```python
from vnstock_common.contracts import load_registry, record_errors

reg = load_registry()
errors = record_errors(reg.dataset("bronze.dnse_tick"), msg)  # [] nếu hợp lệ → else gửi ops.deadletter.v1
```
