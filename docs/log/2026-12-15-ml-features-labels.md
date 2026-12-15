# 2026-12-15 — Lưới phiên, nhãn và bộ feature v1 của khối ML (M2: T040–T043)

**Loại:** Số đo · **Máy:** máy DS (Windows, venv) · **Code:** `pipelines/ml/src/vnstock_ml/{features,labels.py}` ·
**ADR:** 0013 mục 3 · **Trước đó:** [DQ gate M1](2026-12-15-ml-dq-gate.md), [EDA](2026-12-11-ml-eda.md)

## Đã làm

- `features/grid.py` dựng lưới phiên (mã × phiên, không ffill) và universe point-in-time. Lợi suất `bad_return` mà gate
  gắn cờ được đặt về 0.
- `labels.py` tính nhãn (T041): `y = max(sqrt(mean r²_{t+1..t+5}), 0,001)` trên lưới phiên. Nhãn để trống khi chưa đủ
  5 phiên tương lai, hoặc khi cửa sổ có `bad_return` hay `is_jump`.
- `features/v1.py` tính 19 feature chốt ở T024 (T040). `feature_set_version` = `v1-<sha256 danh sách + tham số>`,
  hiện là `v1-01f8bd043f76`.

So với notebook EDA có ba chỗ sửa:

1. `hit_up/hit_dn`, `rel_tick`, `ex_code` dùng sàn **tại ngày t**, không dùng sàn hiện tại (rò rỉ tương lai).
2. Trần/sàn dùng biên độ của ngày đó, ví dụ HOSE 5 % trước 15/01/2013.
3. Parkinson bỏ các nến bị kéo high/low, và nến `is_bad_bar` không vào MA/Bollinger.

## Số đo (bản kéo DNSE 10/12/2026)

Dựng lưới mất 5,2 s, nhãn 1,0 s, feature 6,1 s. Lưới có 4.169.410 ô của 1.513 mã.

| Đại lượng | Kết quả | EDA |
|---|---|---|
| Universe, 4 năm gần nhất | 302,0 mã/ngày; 609 mã từng vào | ~302 mã/ngày; 609 mã |
| `in_universe` khớp EDA (672.764 ô từ 2016) | 100 % | — |
| Nhãn trống trong universe | 0,24 % (EDA 0,18 %; phần thêm do cửa sổ chạm nến lỗi) | — |
| Nhãn bằng sàn | 0,24 % | 0,21 % |
| Cửa sổ 5 phiên tới có đủ 5 phiên khớp | 99,6 % | 99,8 % |

Đối chiếu từng cột với `ml_eda_vol.parquet` trên 672.764 ô trong universe từ 2016:

| Cột | Giống EDA (lệch tương đối < 1e-6) | Lệch p99 | Spearman |
|---|---|---|---|
| y | 96,5 % | 0,15 % | 1,0000 |
| cc5 / cc20 / cc60 | 96,7 % / 96,4 % / 95,8 % | ≤ 0,12 % | 0,9995 |
| ewma | 93,6 % | 0,12 % | 0,9995 |
| pk20 | 96,6 % | 0,03 % | 1,0000 |
| ret5 / ret20 | 96,9 % / 96,5 % | ≤ 0,17 % | 0,9995 |
| log_adv | 96,9 % | 0,003 % | 1,0000 |
| rel_tick | 91,2 % | — | 0,90 |

Khoảng 3,5 % ô lệch EDA. Nguyên nhân là gate M1 đặt lợi suất của nến lỗi về 0, còn EDA giữ nguyên. `rel_tick` lệch nhiều
hơn vì 1,4 % ô trong universe có sàn tại ngày khác sàn hiện tại. Bước giá phụ thuộc vào sàn, nên đây là chỗ sửa rò rỉ
chứ không phải lỗi.

## Point-in-time: phần còn nhìn sau

Một số cờ DQ chỉ xác định được nhờ phiên sau, ví dụ nến sai thì phiên sau quay về. Đo trên bản kéo:

- **Nến sai lẻ** (35 đoạn dài 1): feature tại t dùng cờ biết ở t+1. Nhưng cửa sổ nhãn tại t chứa lợi suất quay về
  (`bad_return`), nên nhãn trống và dòng đó không vào train.
- **Đoạn sai hệ số** (12 đoạn dài > 1): còn 185 ô trong universe có nhãn hợp lệ và feature dùng cờ biết sau, tức
  **0,025 %** của 747.221 ô.
- **Ngày lệch**: 169 lợi suất. Mỗi ca lệch < 2 điểm %, cờ dựa trên số ca vượt trong ±250 phiên.

Quyết định: chấp nhận và ghi vào hạn chế. Lúc dự báo, gate hằng ngày chỉ thấy dữ liệu tới t nên không dùng được thông
tin sau. Phần lệch giữa train và predict nhỏ hơn nhiều so với ngưỡng thắng 10 % của KPI.

## Kiểm chứng

24 test mới, cùng với test cũ của `ml`, `libs`, `tests` và `orchestration`, đều pass (131 test).

- **C01**:
  - nhãn đúng công thức trên lưới phiên, kể cả phiên volume 0 và dòng thiếu;
  - cửa sổ tính theo phiên, không theo dòng;
  - cuối dữ liệu nhãn trống, 5 phiên đứng giá thì nhãn bằng sàn;
  - cửa sổ có nến lỗi hoặc bước nhảy thì nhãn trống.
- **C02**:
  - sinh lại toàn bộ dữ liệu sau t (giá, khối lượng, bỏ bớt dòng) với 5 seed, thì feature và universe tại mọi phiên ≤ t
    không đổi;
  - bằng nhau tuyệt đối tới từng bit, đúng tiêu chí C02;
  - đã thử cài rò rỉ `ret5` lệch 1 phiên và test bắt được.
- **C18**:
  - đổi lợi suất ở t−3, t, t+6, t+9 thì nhãn tại t không đổi (bằng tuyệt đối); đổi ở t+1..t+5 thì đổi;
  - bảng feature không chứa nhãn;
  - cc5 tại t đúng bằng nhãn tại t−5, tức hai cửa sổ không chồng nhau phiên nào.
- Thêm test riêng: trần/sàn theo biên độ ngày, bước giá, `feature_set_version`.

C18 là dòng mới trong sheet Kiểm chứng. Kế hoạch cũ ghi T043 → C03, nhưng C03 là test chia fold của T050 nên vẫn để
Chưa làm.

Nhãn ban đầu tính bằng tổng trượt trên chuỗi đảo ngược. Cách đó để lợi suất ngoài cửa sổ lọt vào nhãn dưới dạng nhiễu
3e-18, nên test C18 dạng bằng tuyệt đối không qua. Đã đổi sang cộng thẳng 5 giá trị dịch: kết quả trên bản kéo không đổi
và tính nhanh hơn (2,6 s → 1,0 s).
