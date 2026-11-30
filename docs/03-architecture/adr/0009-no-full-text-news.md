# ADR-0009: Không lưu toàn văn bài viết DNSE Senses

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering / lead (sonkd)

## Bối cảnh
v1 (`archive/v1-poc:pipeline/crawler.py`) lưu toàn văn từng bài Senses vào Kafka, Mongo, ES và HDFS; bộ gắn mã
(`news_tagging.py`) tìm mã trong `title + sapo + content`. Bài viết là nội dung của bên thứ ba. Khi port sang v2,
contract `bronze.news_raw` 1.0.0 và điều khoản source `dnse_senses` chỉ cho lưu metadata, mâu thuẫn với v1.

## Quyết định
Không lưu toàn văn ở bất kỳ tầng nào (Kafka, lake, serving). Mỗi bài chỉ giữ: tiêu đề, sapo, URL, thời điểm đăng,
danh sách mã Senses gắn (`symbols_source`), mã có trang tin dẫn tới bài (`seed_symbol`). Crawler vẫn kiểm tra thân bài
có tồn tại (dấu hiệu trang không đổi cấu trúc) nhưng không trích văn bản.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Không lưu toàn văn (chọn) | Ít rủi ro bản quyền/phân phối lại; dữ liệu nhỏ | Gắn mã chỉ dựa trên tiêu đề + sapo + mã Senses gắn |
| Lưu toàn văn, chỉ dùng nội bộ (như v1) | Gắn mã đầy đủ nhất | Giữ bản sao nội dung bên thứ ba vô thời hạn |
| Lưu toàn văn tạm thời 30 ngày | Gắn mã đầy đủ | Phức tạp: xoá cột theo tuổi ở mọi tầng |

## Hệ quả
- Bộ gắn mã (port `news_tagging.py` → `pipelines/batch/enrichment`) mất các mã chỉ được nhắc trong thân bài; nguồn chính
  là `symbols_source`. Chỉ tiêu "gắn đúng mã ≥ 90%" (docs/01) phải đo lại trên mẫu 100 bài sau khi port.
- Dashboard tin tức hiển thị tiêu đề + sapo + link về DNSE (vốn đã là cách hiển thị đúng).
- Muốn đổi quyết định → ADR mới, đổi contract `bronze.news_raw` (MAJOR nếu thêm trường bắt buộc).
