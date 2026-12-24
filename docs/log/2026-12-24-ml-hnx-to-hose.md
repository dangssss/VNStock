# HNX chuyển sang HOSE từ 28/12/2026: bảng sàn theo ngày phải đi cùng code

- **Ngày:** 24/12/2026. **Máy:** laptop DS. Code `504f99a` cộng các sửa đổi trong log này.
- **Để làm gì:** từ 28/12 mọi mã niêm yết HNX giao dịch trên HOSE. Khối ML xét lợi suất theo biên độ của sàn tại ngày đó, nên cần biết
  nhãn sàn đổi thì khối ML còn đúng không, trước khi ngày đó tới.
- **Kết luận:** không sửa thì nơi không có bảng sàn theo ngày (staging, prod) sẽ bỏ nhầm thêm 12.269 lợi suất thật của 290 mã mà cổng kiểm
  vẫn cho qua. Đã đưa bảng sàn vào `configs/ml/`, image nào cũng có, và thêm 299 dòng chuyển sàn. Sau khi sửa, đổi nhãn không làm đổi
  kết quả nào. [Log T093](2026-12-24-ml-reproduce-t093.md) mục 4 viết "luồng trên lake chạy được khi chưa có bảng sàn": câu đó chỉ
  đúng tới 27/12/2026.

## 1. Sự kiện

- 23/12/2026 là phiên cuối trên HNX, nghỉ 24 và 25/12, giao dịch trên HOSE từ 28/12: Quyết định 122/QĐ-SGDCKVN ngày 22/12/2026
  ([bnews](https://bnews.vn/chuyen-niem-yet-co-phieu-tu-hnx-sang-hose-hoan-tat-giao-dich-tai-hnx-vao-ngay-23-12-2026/468231.html)).
- 299 mã ([VnEconomy](https://vneconomy.vn/ngay-mai-23122026-la-ngay-giao-dich-cuoi-cung-tai-san-hnx-cua-299-co-phieu.htm)), đúng bằng số mã
  DNSE đang gắn nhãn HNX ngày 23/12. UPCoM giữ nguyên, giá tham chiếu phiên 28/12 là giá đóng cửa 23/12
  ([SHS](https://www.shs.com.vn/tin-tuc/thong-bao-lich-trinh-chuyen-co-phieu-niem-yet-tren-hnx-sang-hose-va-nhung-luu-y-quan-trong-cho-nha-dau-tu)).

**Thấy trong dữ liệu.** Lần đầu chạy khối ML trên lake ([log](2026-12-24-ml-first-lake-run.md)), phiên 24/12 chỉ có 642 mã: HOSE 366,
UPCoM 272, HNX 0 (hôm trước 182). Hỏi thẳng DNSE: PVS, SHS, IDC, MBS không có nến nào trong ngày, chỉ số HNX đứng yên với khối lượng 0. Nguồn
trả đúng, lake kéo đủ. Cổng kiểm của khối ML không báo gì, vì luật "phiên cuối đủ mã" chỉ xét tổng số mã và 76 % vẫn trên ngưỡng 50 %.

## 2. Đổi nhãn thì hỏng gì

`gold.bars_1d.exchange` là sàn hiện tại, áp cho cả lịch sử của mã. Biên độ HNX là 10 %, HOSE là 7 %, nên phiên tăng giảm 7–10 % thời còn ở
HNX bị xét theo HOSE sẽ thành "vượt biên độ": lợi suất bị coi là lỗi hoặc bước nhảy, và nhãn có cửa sổ chứa phiên đó bị bỏ trống.
Mô phỏng trên bản kéo tới 23/12 (3.528.178 nến), chỉ đổi nhãn HNX thành HOSE, code cũ, số của riêng 299 mã:

| | Có bảng sàn, nhãn HNX | Có bảng sàn, nhãn HOSE | Không có bảng, nhãn HNX | Không có bảng, nhãn HOSE |
|---|---|---|---|---|
| Ca vượt biên độ | 560 | 698 | 1.925 | **54.778** |
| Lợi suất bị bỏ | 114 | 166 | 434 | **12.652** |
| Cờ bước nhảy | 443 | 529 | 1.481 | **42.048** |
| Cổng kiểm | qua | qua | qua | qua |

- **Có bảng sàn (máy DS):** bảng dừng ở 10/12, nên các phiên 11–23/12 dùng nhãn hiện tại. 52 lợi suất thật của 34 mã bị bỏ, trung vị 8,5 %.
- **Không có bảng (staging, prod):** 12.269 lợi suất thật của 290 mã bị bỏ, trung vị 9,2 %. Bị bỏ toàn là phiên biến động mạnh, nên nhãn và
  feature biến động của mã HNX sẽ thấp hơn thật trong cả lịch sử. Chỉ có cảnh báo, và cảnh báo của cổng kiểm trước đây không được in ra.

## 3. Sửa

| Việc | Vì sao |
|---|---|
| Bảng sàn chuyển vào `configs/ml/ml_exchange_history_approx.csv` (67 KB) | DAG chỉ gắn volume `ml-state` vào `data/`, còn `configs/` nằm sẵn trong image. File cũ ở `data/interim` chỉ có trên máy DS |
| Đoạn HNX của 299 mã kéo tới 25/12/2026, thêm đoạn HOSE từ 28/12 | Ghi sự kiện vào dữ liệu, code không cần luật riêng cho một đợt chuyển sàn |
| Đoạn HOSE có hạn tới 08/01/2027 | `silver.sector_map` chỉ làm lại vào 7:00 thứ hai, trước lượt chụp danh mục mã lúc 8:01, nên nhãn HNX có thể còn trong gold tới 04/01/2027. Hết hạn thì dùng nhãn hiện tại, không phải nuôi bảng mãi |
| Luật mới `last_session_exchanges`, mức `warn` | Báo khi một sàn thiếu nến ở phiên cuối. Không chặn, vì ngày 24/12 cho thấy cả một sàn có thể nghỉ thật |
| Cảnh báo của cổng kiểm được ghi ra log | Trước đây chỉ lỗi mức `error` mới hiện |
| Hết bảng mà sàn hiện tại vẫn như cũ thì không tính là "phải đoán" | Không thì cảnh báo hiện mỗi ngày cho mọi mã, không ai đọc nữa. Còn 43 nến: ngày đầu của dữ liệu (19/03/2012) và vài mã gần như không giao dịch |

## 4. Kiểm

- **Đổi nhãn không còn tác dụng phụ:** chạy lại mô phỏng, hai cột "có bảng sàn" trùng nhau (1.413 ca vượt, 1.147 chưa giải thích được trên
  mọi mã). Lệnh `predict` cho phiên 23/12 trên bộ nến đã đổi nhãn ra 456/456 dự báo trùng từng bit với bản chấm trước đó.
- **Số của báo cáo không đổi:** trên bản nến 10/12/2026, cổng kiểm trả 3.516.669 nến × 20 cột trùng tuyệt đối giữa bảng cũ và bảng mới.
- **Trên lake:** phiên 24/12 chấm lại ra 456/456 dự báo trùng từng bit. Log của job có dòng "sàn thiếu nến ở phiên cuối 24/12/2026: HNX còn
  0% số mã".
- **Chạy thử ngày 28/12:** nến giả cho 24, 25 và 28/12, mã HNX mang nhãn HOSE. `predict` và `monitor` chạy hết, hai model qua mọi phép kiểm,
  30 mã HNX cũ được chấm.
- **Test:** thêm năm ca trong `test_dq_gate.py`. Bốn ca đầu chạy trên code cũ thì trượt.

## 5. Phiên nghỉ làm σ̂ của mã HNX thấp đi

Phiên không khớp lệnh được tính lợi suất 0, cả ở feature lẫn ở nhãn (ADR-0013 mục 3). Ngày 24/12 có 31 mã HNX trong 228 mã được chấm:

| σ̂ trung vị, %/ngày | 23/12 | 24/12 | Đổi |
|---|---|---|---|
| HNX, LightGBM | 2,522 | 1,983 | −21 % |
| HNX, HAR-log | 2,513 | 2,372 | −6 % |
| HOSE, LightGBM | 2,199 | 2,375 | +8 % |
| HOSE, HAR-log | 2,226 | 2,295 | +3 % |

- **Nhãn:** cửa sổ 5 phiên chứa hai phiên nghỉ thì nhãn bằng khoảng √(3/5) = 0,77 lần bình thường, một phiên nghỉ thì 0,89 lần. Dính ở các
  ngày chấm 17–24/12.
- **Feature:** `cc5` còn chứa phiên nghỉ tới 31/12, `cc20` tới 22/01/2027. Từ 25/12 nhãn không còn phiên nghỉ mà feature thì còn, nên σ̂ của
  nhóm này sẽ thấp hơn thật.
- **Quyết định:** không đổi định nghĩa feature vì một sự kiện chỉ xảy ra một lần (đổi là phải train lại và đổi `feature_set_version`). Đợt chấm
  bóng từ 24/12 đọc theo hai bảng: mọi mã, và bỏ 299 mã HNX cũ. So hai model bằng bảng thứ hai, vì LightGBM chịu ảnh hưởng nặng hơn.
- **Monitor:** PSI của `ex_code` sẽ vượt ngưỡng từ 28/12 (chạy thử ra 1,18), vì cửa sổ tham chiếu còn mã HNX. Lớp drift không tự gửi cảnh báo.

## 6. Việc cần để ý ngày 28/12 (phần DE, chưa sửa)

- **Mã sàn của DNSE.** Contract `dnse_expected`, `dnse_foreign`, `dnse_session` chỉ nhận `STO`, `STX`, `UPX`. HOSE có thêm Bảng Chính và Bảng Tiêu
  chuẩn từ 28/12 ([VietnamPlus](https://www.vietnamplus.vn/co-phieu-niem-yet-tap-trung-ve-hose-hinh-thanh-2-bang-giao-dich-tu-ngay-28122026-post1152561.vnp));
  nếu DNSE dùng mã mới thì cần thêm vào contract, `configs/env/base.yaml` và hai bảng `EXCHANGES` (batch, speed).
- **Bảng ngành.** Chạy `make spark-job J=sectors` sau 8:01 ngày 28/12 để nhãn sàn trong gold không đợi tới 04/01/2027.
- **Chỉ số `HNX`, `HNX30`.** Xem DNSE còn trả không; ingestion và API đang liệt kê cả hai.

## 7. Chưa chắc

- Biên độ của phiên đầu trên HOSE: các thông báo đọc được chỉ ghi "theo quy định của HOSE". Không ảnh hưởng cổng kiểm, vì lợi suất 23 → 28/12
  cách nhau ba phiên nên không bị so với biên độ.
- Bảng sàn vẫn là bản gần đúng suy từ biên độ ([log EDA](2026-12-11-ml-eda.md)). Đề nghị DE làm bảng lịch sử sàn vẫn còn nguyên.
