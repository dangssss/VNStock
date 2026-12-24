# Kiểm chỗ nối của khối ML: test đầu–cuối, CI chạy image ML và Spark, API dự báo trả đúng bản

- **Ngày:** 24/12/2026.
- **Để làm gì:** test đơn vị thay từng mảnh bằng đồ giả, nên lỗi nằm giữa hai mảnh thì không test nào thấy. Có ca thật: API
  dự báo trả lẫn hai mô hình (mục 3), nằm trên `main` từ khi `predict` ghi thêm bản challenger, trong khi mọi test đều xanh.
- **Kết quả:** một test chạy cả luồng bằng đúng các lệnh DAG gọi; CI build thêm image `vnstock/ml` và chạy job Spark ngay
  trong image vừa build; API lọc theo `model_alias` như contract. Làm thêm phép kiểm C05 còn thiếu của kế hoạch (mục 4).

## 1. Test đầu–cuối

`pipelines/ml/tests/test_end_to_end.py`. Nến giả 12 mã HOSE × 347 phiên, seed cố định, không cần mạng hay dữ liệu thật.

- **Chạy gì:** `train baselines` → `train registry register` → `train challenger` → `predict --asof` ba phiên, mỗi phiên
  thêm nến mới → `monitor --asof` → `predict --feature-date` (chấm bù). Cấu hình đặt bằng biến môi trường như trong
  container. MLflow thật trên SQLite, model thật ghi ra rồi nạp lại.
- **Vì sao tính lại bằng numpy:** số cần kiểm được tính từ nến gốc và file dự báo, không gọi lại hàm của package. Gọi lại thì
  sai công thức vẫn khớp.
- **Thời gian:** 15 giây dựng luồng, cả file khoảng 20 giây, nên chạy chung với test thường.

Thử làm hỏng năm chỗ trong một bản sao của code, bản đối chứng không sửa gì thì xanh:

| Chỗ làm hỏng | Test đỏ |
|---|---|
| Nhãn lấy lệch một phiên | QLIKE của monitor khác số tính tay |
| Tráo model của `@champion` và `@challenger` khi chấm | version ghi trong dự báo |
| Điểm ngành lấy trung vị thay vì trung bình | điểm ngành khác trung bình các mã |
| Chấm bù đọc cả nến sau ngày cần chấm | bước chấm bù dừng với lỗi |
| Đăng ký model mà không gắn `@challenger` | registry, dự báo và monitor (3 test) |

Không nằm trong test này: job Spark (mục 2) và cổng duyệt (`test_governance_*`, `test_registry`), nên HAR-log được gắn thẳng
`@champion`.

## 2. CI

Trước đó job `build images` chỉ build `vnstock/api` và `vnstock/spark`, không chạy gì trong image. PR chỉ đổi
`pipelines/ml/src` thì image Spark không được build lại, dù job feature nằm trong đó.

| Bước mới | Bắt được gì | Đo trên máy DS |
|---|---|---|
| Bộ lọc `spark` thêm `pipelines/ml/src/**` | đổi code feature mà không build lại image Spark | — |
| `features.job self-check` trong `vnstock/spark` | Spark tính khác pandas (C11); test tương ứng bị bỏ qua ở job `check` vì không có Java | 21 giây, exit 0 |
| Build `vnstock/ml` (`EXTRAS=train`) | image của `ml-train`, `predict`, `monitor` không dựng được | 27 giây khi đã có cache |
| Gọi `--help` của 4 lệnh DAG, nạp `lightgbm`, `mlflow`, `arch`, `deltalake`, `pymongo`, `statsmodels` | thiếu thư viện hệ thống hay gói trong image (LightGBM cần `libgomp1`, image slim không có sẵn) | 12 giây, exit 0 |

**Quyết định:** không chạy `features.job build` đủ 4,17 triệu dòng trong CI, vì cần bản nến thật và hơn 2 phút. Lần chạy đủ
nằm ở [log chạy lại trên Spark](2026-12-24-ml-spark-rerun.md).

## 3. API dự báo

`GET /api/v1/predictions` bỏ qua tham số `model_alias` mà contract OpenAPI 1.2.0 đã có. `predict` ghi mỗi ngày hai bản
(champion phát hành, challenger chấm bóng), nên mỗi mã trả về hai dòng, và nơi gọi theo đúng contract có thể lấy nhầm bản
chấm bóng làm dự báo.

- **Sửa** (`services/api/src/vnstock_api/market.py`): không truyền `model_alias` thì lấy bản phát hành, tức champion hoặc
  fallback, của ngày phát hành mới nhất. Lọc trước rồi mới tìm ngày mới nhất: ngày chỉ có bản chấm bóng không che mất bản
  phát hành của hôm trước.
- **Vì sao test cũ không thấy:** FastAPI lặng lẽ bỏ qua tham số lạ, trả 200 như thường. Test cũ chỉ so đường dẫn với
  contract. Test mới so cả tham số của mọi thao tác; `/predictions` là chỗ duy nhất code thiếu so với contract.
- **Kiểm:** hai test mới đỏ với code cũ, xanh với code mới; 20 test của `services/api` qua. Lấy bản ghi của test đầu–cuối ghi
  qua `write_mongo` rồi đọc lại bằng API: Mongo có 24 dòng mỗi ngày, mặc định trả 12 dòng champion, `model_alias=challenger`
  trả 12 dòng challenger, đủ field bắt buộc của contract.

## 4. C05: ước lượng biến động có lệch không

Feature `cc*`, `pk*`, `gk20` đều dựa trên giả thiết kỳ vọng của ước lượng bằng phương sai thật. Kế hoạch yêu cầu kiểm bằng
chuyển động Brown biết trước σ, lệch dưới 2 % trên 10⁵ ngày. `pipelines/ml/tests/unit/test_estimators.py` mô phỏng 100 mã ×
1.000 ngày (σ = 1 %/ngày), cho nến đi qua DQ gate, lưới phiên và hàm feature thật:

| Ước lượng | Lệch so với σ² |
|---|---|
| Close-to-close (`cc20`) | −0,40 % |
| Parkinson (`pk20`) | −0,16 % |
| Garman–Klass (`gk20`) | −0,06 % |

- **Cách mô phỏng:** đỉnh và đáy trong từng bước lấy từ phân phối đúng của cầu Brown. Chỉ nhìn giá ở cuối mỗi bước (64
  bước/ngày) thì Parkinson thấp đi 15,5 %, là lỗi của cách mô phỏng chứ không phải của công thức.
- **Bắt được lỗi:** sai hằng số của Parkinson 4 %, hoặc bỏ sót số hạng −1 trong hệ số của Garman–Klass, thì test đỏ.
- **Giới hạn:** phép này chỉ nói công thức đúng khi giá đi liên tục. Với dữ liệu thật, ít lệnh khớp làm đỉnh–đáy hẹp hơn, xem
  notebook EDA 02.

## 5. Chưa kiểm được

- API đọc Mongo thật: lần kiểm trên dùng mongomock.
- API chưa có đường dẫn cho `gold.sector_predictions`; thêm thì phải sửa contract, cần DE và DA đồng ý.
- Sáu thao tác của watchlist, cảnh báo và danh mục nhận `user_id` mà contract không ghi. Không ảnh hưởng dự báo, để chủ
  phần API quyết.
