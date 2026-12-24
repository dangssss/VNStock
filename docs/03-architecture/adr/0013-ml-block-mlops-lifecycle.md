# ADR-0013: Dựng lại khối ML theo vòng đời MLOps — feature store offline, validation gate, champion–challenger, monitoring

- **Trạng thái:** proposed (bổ sung ADR-0008, ADR-0011)
- **Ngày:** 2026-12-10
- **Người đề xuất / duyệt:** data-science / cả team

## Bối cảnh

Khối ML cũ (`pipelines/ml`, commit `719f2f1`) chạy được từ đầu đến cuối nhưng mới dừng ở mức "script hoá train/predict"
(MLOps L1). Các lỗ hổng khi đối chiếu với vòng đời chuẩn *dữ liệu → feature → train → validate → registry → deploy →
monitor → rollback*:

| Khâu | Hiện trạng | Hệ quả |
|---|---|---|
| Dữ liệu | Không có DQ gate trước khi tính feature | Lỗi nguồn (trùng nến, giá 0, đổi đơn vị) đi thẳng vào model |
| Feature | `predict` tự tính lại feature từ 180 ngày bars, `train` tính từ 4 năm | Hai đường tính → nguy cơ **training–serving skew**; không có bảng feature để audit |
| Validate | Chỉ MAE/RMSE; Spearman, precision@k, importance trong report không tái lập được từ code | Chương 7 không bảo vệ được |
| Registry | Chỉ có `@champion`; không có alias để rollback | Rollback = train lại |
| Serving | Không có fallback; `score` là std ngày (~0,01–0,03) nhưng luật `ml_high_volatility` đặt ngưỡng 0,8 | Cảnh báo ML không bao giờ kích hoạt |
| Lineage | `gold.price_predictions` thiếu ngày của feature, phiên bản feature, run id | Không nối được dự báo với kết quả thật để đo hiệu năng |
| Monitoring | Không có | Không biết model xuống cấp khi thị trường đổi chế độ |

Dữ liệu nến 1D kéo lại từ DNSE (10/12/2026: 3,52 triệu nến, 1.513 mã, 03/2012 → nay) cho thấy các lỗi nguồn có thật:
1.098 cặp trùng (mã, ngày) do DNSE đổi giờ nến 07:00 → 09:00, 2 mã UPCoM giá 0, 4.280 nến `close` ngoài `[low, high]`,
22 % nến không khớp lệnh (volume 0, O=H=L=C), giá gốc tính theo nghìn đồng.

Nến trong lake còn thêm một rủi ro: `rest_ingest` chỉ lấy toàn bộ lịch sử 1D **một lần cho mỗi mã** (`history()` →
`mark_have`), sau đó `snapshot` chỉ làm mới 14 ngày gần nhất. DNSE điều chỉnh lại giá lịch sử sau ngày GDKHQ, nên phần
cũ trong lake giữ thang giá trước điều chỉnh, nối với 14 ngày mới đã điều chỉnh → bước nhảy giá giả, kéo theo log-return,
feature và nhãn sai. Bản kéo một lượt trên máy DS không bị lỗi này; train trên bản kéo mà chấm điểm trên lake thì feature
hai bên lệch nhau.

**Mức rủi ro của model: thấp.** Dự báo chỉ là tín hiệu tham khảo, không ra quyết định giao dịch, không dùng dữ liệu cá
nhân. Vì vậy governance ở mức vừa: duyệt qua PR là đủ, không cần hạ tầng shadow/canary theo traffic, không có
fairness/PII review.

## Quyết định

**1. Bài toán.** Giữ Q3: dự báo biến động thực hiện (realized volatility) `H = 5` phiên của từng mã thanh khoản, gộp
thêm theo ngành. Thước đo (nhóm thống nhất 11/12/2026):
- **Chính — QLIKE trên phương sai** (bền với nhãn nhiễu, Patton 2011): dùng để train (LightGBM `objective="gamma"`),
  chọn mô hình và tính KPI.
- **Phụ — MAE trên độ lệch chuẩn:** báo cáo song song ở mọi bảng kết quả (dễ hiểu, so được với số cũ). Không dùng để
  chặn promote. Khi hai thước đo cho kết luận ngược nhau thì theo QLIKE và ghi rõ trong báo cáo.
- Bổ sung: RMSE, Spearman theo ngày, precision@top 10 %, độ ổn định qua các fold (fold tệ nhất).

Baseline: naive `vol_20`, EWMA (λ = 0,94), HAR-RV.

**2. Dữ liệu + DQ gate.** Bước đầu của mọi pipeline: chốt snapshot (`data_version` = phiên bản Delta hoặc SHA-256
Parquet) → kiểm 6 chiều (đủ, đúng miền, duy nhất, nhất quán, đúng hạn, chính xác) theo contract `gold.bars_1d`. Lỗi
chặn pipeline, giữ snapshot tốt gần nhất. Nguồn đọc qua adapter (`DeltaSource`, `ParquetSource`, `DnseCrawlSource`
cho dữ liệu crawl trên máy DS — đổi nghìn đồng → VND, có unit test chống lỗi đổi đơn vị).

| Lỗi nguồn | Luật |
|---|---|
| Trùng (mã, ngày) | giữ nến có volume lớn nhất, hoà thì lấy 09:00 (luật "luôn giữ 09:00" sai ở ngày 07/04/2023, xem [log EDA](../../log/2026-12-11-ml-eda.md)); báo DE nếu còn lọt vào gold |
| Giá ≤ 0 | loại dòng |
| `close` ngoài `[low, high]` | `high = max(OHLC)`, `low = min(OHLC)`, cờ `is_repaired` |
| Volume 0 | cờ `is_traded = false`; không sinh log-return 0 giả cho feature và nhãn |
| Lợi suất ngày vượt biên độ sàn (HOSE ±7 %, HNX ±10 % quanh giá đóng cửa phiên trước; UPCoM ±15 % quanh giá bình quân, tức `close_t` trong `[0,85·low_{t−1}; 1,15·high_{t−1}]`; trước 15/01/2013 HOSE ±5 %, HNX ±7 %; trước 01/07/2015 UPCoM ±10 %) | biên độ lấy theo **sàn tại ngày đó** và **biên độ của ngày đó**; ngày giá chỉ nhích một bước 100 đồng luôn hợp lệ. Sàn tại ngày đó lấy từ bảng lịch sử sàn của DE; trong lúc chờ, dùng bảng gần đúng `ml_exchange_history_approx` (suy từ biên độ + `listedDate`, notebook EDA 06; cột `exchange` của gold là sàn hiện tại). Nhãn nhiều sàn (vd `HNX|UPCoM`) thì lấy biên độ rộng nhất, `hit_up`/`hit_dn` = NaN; `ex_code` cũng lấy sàn tại ngày đó, vì sàn hiện tại cho dữ liệu cũ là rò rỉ tương lai; bước nhảy bị đảo lại (phiên sau quay về, hoặc hai bước ≥ 12 % ngược dấu trong ≤ 250 phiên) là nến sai: loại khỏi nhãn và feature; còn lại cờ `is_jump`, đối chiếu ngày GDKHQ (`silver.corp_events`) và phiên giao dịch đầu tiên, không giải thích được thì loại khỏi nhãn. EDA: 92,7 % ca vượt là giao dịch hợp lệ bị so sai biên độ, lỗi thật chạm 0,08 % nhãn; dùng bảng sàn gần đúng và biên độ theo ngày, ca vượt trong universe ở cửa sổ chấm giảm 158 → 58 (44 là lỗi nến), và 3,89 % quan sát universe 12/2022–11/2026 có sàn khác sàn hiện tại |
| Chỗ nối lịch sử chưa điều chỉnh (lake) | phát hiện bằng cách so với bản kéo lại; đề nghị DE gọi lại `history(only=…)` cho mã vừa qua GDKHQ |

Độ tươi so với lịch giao dịch (`market_calendar`), **không** so với ngày lớn nhất trong dữ liệu. Code cũ so với ngày lớn
nhất, nên khi job batch 15:30 lỗi thì predict vẫn chạy trên dữ liệu cũ mà ghi `prediction_date` là hôm nay.

**3. Feature store offline: dataset mới `gold.ml_features`** (Delta, owner `data-science`), tính bằng **Spark** trong
batch layer (Window theo `symbol` sắp theo `trade_date`). Entity key `symbol`, event time `trade_date`, cột
`feature_set_version`; contract khai owner, freshness `P1D`, luật DQ. `train` và `predict` **cùng đọc bảng này** — một
logic feature duy nhất. Point-in-time: mọi feature tại `t` chỉ dùng dữ liệu `≤ t`; dữ liệu tham chiếu thay đổi theo thời
gian (ngành) nối kiểu as-of. Nhãn tính riêng (`labels`), không nằm trong bảng feature:
`y_t = max( sqrt( (1/5)·Σ_{k=1..5} r²_{t+k} ), 0,001 )`, với `r` là log-lợi suất trên **lưới phiên** (lịch giao dịch ×
mã; phiên không khớp có `r = 0`) và `t+k` là phiên thứ k trên lịch, không phải dòng thứ k (từ 2022 DNSE không trả dòng
cho ngày không khớp). Universe tại `t`: ADV20 ≥ 1 tỷ đồng, khớp lệnh ≥ 90 % số phiên trong 20 phiên, ≥ 60 phiên lịch sử
(~300 mã/ngày). Phiên trống không được điền hay nội suy: ngày cả thị trường nghỉ (cuối tuần, lễ, Tết) không có trên lưới, và
không `reindex` về lịch ngày liên tục rồi forward-fill (cách đó chèn 31,8 % ngày có lợi suất 0 giả, kéo cc20 xuống ~15 %,
tới ~35 % khi cửa sổ trùm Tết); ngày nguồn thiếu cả
thị trường bị loại khỏi lịch; phiên mã không khớp giữ giá cũ (`r = 0`), thay đổi giá dồn vào lần khớp lại; mã bị hạn chế
giao dịch (chỉ khớp thứ Sáu) tự rơi khỏi universe. Số liệu chọn nhãn, universe và cách xử lý phiên trống:
[log EDA](../../log/2026-12-11-ml-eda.md).

**4. Training pipeline** (job tay + DAG tuần sinh ứng viên):
resolve snapshot → DQ gate → đọc `gold.ml_features` → walk-forward có khoảng trống `H` → baseline + ứng viên
(LightGBM; Spark ML `VectorAssembler → GBTRegressor`) → log MLflow (seed, `data_version`, `feature_set_version`, git
commit, version thư viện, model signature, metric từng fold) → giải thích (permutation importance) → kiểm độ bền (theo
fold, theo sàn) → so challenger với champion (kiểm định Diebold–Mariano trên chuỗi sai số) → model card → đăng ký
`@challenger`.

**Chọn feature** bằng ablation theo nhóm (biến động, đà giá, biên độ, thanh khoản, thị trường/ngành): mỗi bộ feature là
một run MLflow chạy trên cùng walk-forward, nên phần selection tái lập được. Bộ khởi đầu `v1` gồm 19 feature chốt từ
EDA: biến động 5/20/60 phiên, EWMA, Parkinson, biên độ trong ngày; lợi suất và khoảng cách tới MA20; cờ chạm trần/sàn
trong phiên (đặc thù thị trường Việt Nam); giá trị giao dịch bất thường, ADV, bước giá, sàn (danh sách và bằng chứng ở
[log EDA](../../log/2026-12-11-ml-eda.md)). Ablation thử thêm: biến động thị trường (trung bình đều universe, vì VNINDEX
trong dữ liệu thiếu 35 phiên), mùa BCTC, Garman–Klass, khoảng trống qua đêm, mức giá (log), biến động tính theo dòng có
khớp thay vì theo phiên, số ngày nghỉ trong 5 phiên tới; và bỏ lợi suất 20 phiên, khoảng cách tới MA20. Quyết định giữ/bỏ
chỉ dựa trên các fold validation đặt trước sáu tháng chấm chính thức; sáu fold chấm chỉ để báo kết quả (IC của nhóm đà giá
chỉ có ý nghĩa trên 12/2022–12/2026, giai đoạn trùm các tháng chấm; trên 2016–11/2022 thì không). Đã loại: số phiên chạm trần/sàn trong 20
phiên (không thêm thông tin khi đã có biến động 5 phiên). Biến động ngành để giai đoạn 2 (chưa có dữ liệu ngành).

**5. Validation gate dạng policy-as-code** (hàm Python, có unit test). Từ chối promote nếu: thiếu model card hoặc báo
cáo validation; thiếu `data_version`/`feature_set_version`; skill QLIKE so với naive < 10 % (problem framing §5); không
thắng HAR-log bằng kiểm định Diebold–Mariano p < 0,05 trên chuỗi QLIKE theo ngày (cách fit HAR-log ở dưới; thêm ngày
12/12/2026 vì riêng EWMA đã đạt skill 11 %, xem [log EDA](../../log/2026-12-11-ml-eda.md)); thua
champion hoặc chênh lệch không có ý nghĩa thống kê; fold tệ nhất kém hơn naive; chưa có `@previous` để rollback (trừ lần đăng ký HAR-log làm champion đầu tiên, xem
dưới).

Bổ sung 15/12/2026, sau khi đọc tài liệu (T003, T005):

- **Cách fit HAR-log làm mốc.** Fit lại **mỗi phiên** trên cửa sổ cuộn, thử 1 / 2 / 3 / 4 năm (250 / 500 / 750 / 1.000
  phiên). Thử 4 biến thể: từng mã hoặc gộp mọi mã, mỗi kiểu fit bằng OLS hoặc WLS. Biến thể và độ dài cửa sổ được chọn
  trên các fold validation đặt trước sáu fold chấm, rồi giữ cố định khi chấm.
  - Căn cứ: Audrino & Chassot (2024, *HARd to Beat*, 1.445 mã Mỹ). HAR fit riêng từng mã bằng WLS đạt QLIKE 0,314, còn
    HAR gộp bằng OLS đạt 0,346 (kém 10,2 %). Fit lại thưa hơn mỗi phiên (2 hoặc 5 phiên một lần) đã làm HAR kém rõ, và
    cửa sổ tốt nhất dài 2,5–4 năm. Corsi (2009) cũng fit lại mỗi ngày.
  - Mục đích: ML phải thắng một HAR được fit đúng cách. Con số "LightGBM tốt hơn HAR-log 7,4 %" trong EDA so với HAR chỉ
    fit một lần, nên có thể đang phóng đại.
  - Vì sao thử cả cửa sổ 1 và 2 năm (thêm 15/12/2026): con số 2,5–4 năm đo trên cổ phiếu Mỹ, chưa chắc đúng cho VN.
    - Thị trường VN có đổi chế độ, EDA đã thấy hai dấu hiệu. Hiệu ứng đòn bẩy có ý nghĩa ở 2016–11/2022 (t = 4,8) nhưng
      mất ở 12/2022–11/2026 (p = 0,11). IC của nhóm đà giá chỉ có ở giai đoạn sau.
    - HAR lấy mức biến động hiện tại từ đầu vào (cc5/cc20/cc60 của 60 phiên gần nhất). Phần bị dữ liệu cũ kéo lệch là hệ
      số chặn, tức mức dài hạn mà biến động quay về.
    - Cửa sổ ngắn bắt kịp chế độ mới nhưng hệ số nhiễu hơn. HAR gộp vẫn có khoảng 75 nghìn quan sát với cửa sổ 1 năm
      (~300 mã). Để fold validation quyết định.
- **Báo cáo thêm, không dùng để chặn promote.** Tỉ lệ mã mà ML thắng / thua HAR-log có ý nghĩa (DM riêng từng mã, theo
  cách trình bày ở bảng 10 của Kılıç 2025), cùng Model Confidence Set 90 %.
  - Lý do: chỉ có 126 phiên chấm, nên DM trên chuỗi QLIKE trung bình có thể thiếu lực. Hansen & Lunde (2005) đã nêu vấn
    đề này với mẫu khoảng 255 ngày.
- **HAR-log là `@champion` đầu tiên.** Chọn xong cấu hình HAR (T052) thì đăng ký ngay vào registry làm `@champion`, qua
  PR kèm model card như mọi lần promote.
  - Với lần đăng ký này, cổng bỏ ba điều kiện không áp dụng được: thắng HAR-log (chính nó), thắng champion (chưa có),
    có `@previous` (chưa có). Fallback khi lỗi vẫn là naive `vol_20`.
  - LightGBM và Spark GBT vào với vai `@challenger`. Khi HAR-log là champion, điều kiện "thắng HAR-log" và "thắng
    champion" là một phép kiểm.
  - Ứng viên ML qua cổng và được promote: HAR-log tự thành `@previous`, nên rollback luôn có chỗ quay về.
  - Không ứng viên ML nào qua cổng: HAR-log giữ champion. Kết quả vẫn được viết vào chương 7 như một phát hiện.
  - Lợi ích: hệ thống có champion thật từ M3, nên predict, monitor và DAG (M5) dựng và chạy thử được mà không chờ ML.
  - Căn cứ: ở horizon 5 phiên, mô hình ML tốt nhất của Kılıç (2025) thua HAR có ý nghĩa ở 52,5 % trong 40 mã Mỹ, và không
    thắng có ý nghĩa ở mã nào. Vì vậy khả năng HAR-log giữ champion lâu dài là có thật.
- **Không thêm MSHAR / ARFIMA làm baseline**, dù Kılıç (2025) cho thấy chúng thắng HAR khoảng 5 % QLIKE ở horizon 5
  phiên. Lý do là quỹ thời gian; ghi vào phần hạn chế của chương 7.

**6. Registry & vòng đời.** Alias `@challenger` → `@champion` → `@previous`; tag `status` ∈ {candidate, validating,
approved, retired}. Promote: PR có link run + model card, rồi `--promote` (giữ ADR-0008). **Rollback:** `--rollback`
trỏ `@champion` về `@previous`, không train lại.

**7. Batch scoring** (`vnstock_ml_daily`, kích hoạt bởi asset `bars_1d`): DQ gate trên feature ngày cuối → chấm bằng
`@champion` và chấm bóng (shadow) bằng `@challenger` → kiểm tra điểm số (miền giá trị, số mã, phân phối so với 20 ngày
trước) → ghi `gold.price_predictions`. **Fallback:** không nạp được model hoặc DQ fail → chấm bằng naive `vol_20`,
`model_alias = fallback`; lỗi ML không làm dừng pipeline của các lớp khác. `score` = biến động năm hoá (%); thêm
`sigma_1d` (σ ngày dự báo, cho cảnh báo), `baseline_score` (`vol_20` hiện tại, để người xem so) và `score_rank`
(percentile trong ngày, cho trang Dự báo).

Bổ sung 24/12/2026: cùng lần chạy ghi thêm `gold.sector_predictions` 1.0.0 cho câu Q3 về ngành. `score` của ngành là trung
bình đều bản phát hành của các mã, chỉ cho ngành có từ 5 mã. Lý do và số đo: log 2026-12-24-ml-sector-forecast.

**8. Prediction log & lineage.** `gold.price_predictions` thêm (MINOR) `feature_date`, `feature_set_version`,
`run_id`, `model_alias`. Chuỗi truy vết: dự báo → model version → MLflow run → `data_version` + `feature_set_version` →
git commit → PR duyệt. API mặc định chỉ trả bản `champion`.

**9. Monitoring 5 lớp** (`vnstock_ml.monitor`, chạy sau predict, ghi `gold.ml_monitoring` + Kibana, báo #stock-ops):

| Lớp | Tín hiệu |
|---|---|
| Hệ thống | trạng thái/thời gian task Airflow, lỗi nạp model |
| Chất lượng dữ liệu | tỉ lệ thiếu, miền giá trị, độ tươi của `gold.ml_features` |
| Drift | PSI từng feature và của `score` so với tập train (0,1 theo dõi · 0,25 cảnh báo) |
| Hiệu năng (nhãn trễ) | sau `H` phiên: nối dự báo theo `feature_date` với biến động thật → QLIKE/MAE trượt 20 ngày của champion, challenger, naive |
| Nghiệp vụ | số mã được chấm, số cảnh báo `ml_signal`/ngày |

Chỉ cảnh báo khi drift đi kèm hiệu năng xấu đi, không cảnh báo vì một feature lệch đơn lẻ.

**10. Nối ML với speed layer: cảnh báo vượt dải dự báo.** Alert engine nạp `serving_batch.predictions` (bản
`champion`) vào bộ nhớ mỗi 10 phút, giống cách đang nạp KL trung bình 20 phiên từ `market_snapshot`. Trong phiên, khi
`|giá khớp / tham chiếu − 1| > k · sigma_1d` (k mặc định 2, khai trong luật) thì bắn `ml_signal`. Luật này (`ml_band_breach`) thay
`ml_high_volatility` (ngưỡng 0,8 đang không bao giờ kích hoạt). Đây là chỗ ML chạm realtime trên sơ đồ Lambda mà chưa
cần online feature store: Mongo đóng vai kho phục vụ, contract đóng vai feature registry.

**11. Continuous training có kiểm soát.** DAG tuần `vnstock_ml_training` (hoặc khi monitoring báo xấu) chỉ tạo
`@challenger`; **không bao giờ tự promote**. Đường lên production: ứng viên → validation gate → chấm bóng ≥ 2 tuần → PR
→ `--promote`.

**12. Cấu trúc code** (`pipelines/ml/src/vnstock_ml/`): `config` · `data/` (sources, schema, quality, snapshot) ·
`features/` (spark job + định nghĩa) · `labels` · `modeling/` (split, baselines, models, metrics, explain, compare) ·
`governance/` (policy, model_card) · `tracking/` (MLflow, registry) · `serving/` (scoring, records, sinks, fallback) ·
`monitoring/` (psi, live_eval). Entrypoint giữ `vnstock_ml.train`, `vnstock_ml.predict`; thêm `vnstock_ml.features`,
`vnstock_ml.monitor`. Test: `tests/unit`, `tests/data_quality`, `tests/model` — chạy trong CI hiện có.

Bổ sung 23/12/2026: `train` chỉ còn bảng các bước. Code từng bước nằm ở `training/` (luồng chạy thật), `evaluation/` (kiểm
định, báo cáo mà cổng duyệt đọc lại) và `experiments/` (thí nghiệm chạy một lần để ra quyết định). Luật phụ thuộc giữa
các gói có test. Bản đồ gói: `pipelines/ml/README.md`; lý do và phép so cũ–mới: log 2026-12-23-ml-code-cleanup.

## Phương án đã cân nhắc

| Phương án | Ưu | Nhược |
|---|---|---|
| Feature tính bằng pandas trong train/predict (cũ) | Đơn giản | Hai đường tính → skew; không audit được feature đã dùng |
| **Bảng `gold.ml_features` bằng Spark (chọn)** | Một logic, tính lại toàn lịch sử trong batch layer, đúng kiến trúc Lambda và nội dung Spark của môn học | Thêm job Spark + contract; test cần JVM |
| Feast (registry + online store) | Chuẩn công nghiệp | Cần Redis/online store cho bài toán batch 1 lần/ngày — thừa |
| Shadow/canary theo traffic | Chuẩn cho model rủi ro cao | Không có traffic quyết định; champion–challenger chấm bóng hằng ngày đủ |
| Tự promote khi metric tốt hơn | Nhanh | Trái ADR-0008; model dễ overfit một chế độ thị trường |
| HAR-log fit lại mỗi fold (bản 12/12/2026) | Ít lần fit | HAR yếu đi giả tạo, ML dễ "thắng ảo" (Audrino & Chassot 2024); fit lại mỗi phiên vẫn rẻ vì HAR chỉ là OLS |

## Hệ quả

- **Contract (PR riêng, cần consumer duyệt):** *đã làm ở #57 (20/12/2026)*: thêm `gold.ml_features` 1.0.0,
  `gold.ml_monitoring` 1.0.0; `gold.price_predictions` 1.1.0 (field mới, optional; `write_mode: append` → `merge`;
  upstream chỉ còn `gold.ml_features`); OpenAPI 1.2.0 (`/predictions` thêm tham số `model_alias` và các field mới); luật
  `ml_high_volatility` → luật vượt dải `ml_band_breach` (k = 2, `enabled: false`), luật cảnh báo 1.2.0. **Còn lại:**
  API lọc bản `champion`/`fallback` khi không truyền `model_alias`; alert engine thêm xử lý `ml_signal` (DE-3, T085);
  đưa nến chỉ số (VNINDEX…) vào gold, vì `gold.bars_1d` chỉ giữ cổ phiếu.
- **Tài liệu:** problem framing §5 đổi KPI sang QLIKE (MAE báo cáo kèm); runbook `staging-demo` và `staging-access`
  đang nhắc metric cũ `mae`, `fold_mae`, model `hgb` → sửa theo tên metric mới khi có predict (M5).
- **Orchestration:** `vnstock_ml_daily` thành features → predict → monitor; thêm `vnstock_ml_training` (tuần);
  `PASS_ENV` thêm `MLFLOW_TRACKING_USERNAME/PASSWORD` (thiếu thì task gặp 401 khi MLflow bật basic-auth).
- **Ingestion (DE):** gọi lại `history(only=…)` cho mã vừa qua GDKHQ để lake có lịch sử đã điều chỉnh.
- **Tài nguyên:** job Spark feature chạy local mode trong image `vnstock/spark`, cùng pool `spark` 1 slot với batch.
- **Ngoài phạm vi:** fairness/PII (không có dữ liệu cá nhân), K8s. **Giai đoạn 2, ADR riêng khi làm:** online feature
  store + dự báo cập nhật trong phiên (feature trong phiên tính bằng Spark Structured Streaming, test so khớp
  online/offline bằng `tick-replay`).
- **Lộ trình:** M0 dữ liệu + EDA → M1 data/DQ gate + test → M2 `gold.ml_features` + labels → M3 walk-forward,
  baseline, MLflow → M4 ứng viên, validation gate, model card → M5 predict + fallback + monitor + DAG → M6 chương 7 report.
