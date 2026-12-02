# Onboarding — ngày đầu tiên

## 1. Cài đặt (mọi role)

1. Cài Docker Desktop (cấp ≥ 8 GB RAM cho Docker), Git, [uv](https://docs.astral.sh/uv/) ≥ 0.13 và `make`.
2. Clone và cài:

   ```bash
   git clone https://github.com/sonkd/VNStock.git && cd VNStock
   make setup          # Python 3.12 + workspace + pre-commit + nbstripout, tạo .env từ .env.example
   ```
3. Điền `.env`: đổi mọi `change-me`. DE xin DNSE API key riêng (Light Speed). Webhook Slack lấy từ lead, không gửi qua chat công khai.
4. Chạy `make check`; lệnh phải xanh.

## 2. Chạy phần của mình

Mỗi role có một lệnh `make up-<role>` vừa với laptop 8 GB: [chạy theo role](dev-roles.md). Mọi lệnh `make` khác:
[bảng lệnh make](make-commands.md).
Muốn biết dev, staging và prod khác nhau thế nào, xem [môi trường](environments.md).

## 3. Đọc theo thứ tự

1. [docs/01-problem-framing](../01-problem-framing/): mục tiêu và chỉ số thành công.
2. [docs/03-architecture](../03-architecture/): HLD v2 và ADR.
3. [contracts/README.md](../../contracts/README.md) và [data-catalog](../02-data-layer/data-catalog.md).
4. [Quy ước làm việc](../team/working-agreement.md), nhất là §1 (Git) và §3 (API/contract).
5. README của module mình phụ trách (`pipelines/<module>/README.md`, `services/<svc>/`).

## 4. PR đầu tiên

1. Nhận một issue *Task* của module mình.
2. Tạo nhánh `<type>/<module>-<mô-tả>`.
3. Viết code và test, rồi chạy `make check`.
4. Mở PR theo template và nhờ owner hoặc backup review.
