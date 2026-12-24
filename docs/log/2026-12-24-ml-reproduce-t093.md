# Dựng lại số của báo cáo từ bản clone sạch (T093, phép kiểm C17)

- **Ngày:** 24/12/2026. Máy DS (Windows 11, 16 GB RAM), commit `528ec5b` clone từ GitHub vào thư mục mới.
- **Để làm gì:** chương 7 của báo cáo dẫn số của các run nằm trên một máy. Người khác phải dựng lại được số đó từ những gì có
  trong repo, không nhờ file nằm sẵn trên máy (rủi ro K10 của kế hoạch ML).
- **Kết luận:** C17 đạt (yêu cầu lệch ≤ 1e-6, đo được 0). Đi từ nến thô qua job Spark rồi một lệnh train, mọi ô của bảng kết
  quả và file dự báo trùng tuyệt đối với bản báo cáo. Có hai điều kiện: đúng bản nến 10/12/2026, và feature lấy từ bảng của
  job Spark (mục 3). Train trong container Linux ra cùng số, lệch tương đối dưới 1e-12 (mục 6).

## 1. Các bước và số đo

| Bước | Lệnh | Kết quả |
|---|---|---|
| Clone, cài môi trường | `git clone`; `uv sync --all-packages --frozen` | 4 và 58 giây, đúng version trong `uv.lock` |
| Nến và danh mục mã | bản kéo 10/12/2026, `data_version` `sha256:f1b50df1…` | lấy từ bản sao lưu; DVC đang giữ bản 23/12 (mục 5) |
| Bảng sàn theo ngày | notebook EDA 01, 02, 05, 06 | 141 giây; file trùng từng byte với bản đang dùng, hình trong `docs/log` không đổi |
| Bảng feature | `features.job build` trong `vnstock/spark` (= `make job J=ml-features`) | 140 giây; 100.123.008 ô, không ô nào khác bảng đang dùng |
| Train: mốc, HAR-log, LightGBM | `python -m vnstock_ml.train challenger` | 301 giây, đỉnh RAM 2.867 MiB |

Lệnh đầy đủ: [README của `pipelines/ml`](../../pipelines/ml/README.md#dựng-lại-số-của-báo-cáo-từ-bản-clone-sạch-m6-t093).

## 2. So với bản báo cáo

So mọi cột số của mọi CSV và hai file dự báo với `data/processed/ml_baselines`, `ml_lgbm` (bản chạy ngày 23/12/2026, nguồn của
các bảng trong chương 7).

| Nhóm | Số ô so | Ô khác |
|---|---|---|
| Bảng điểm của mốc và HAR-log, lưới 16 biến thể HAR | 1.372 | 0 |
| Bảng điểm của LightGBM, số cây từng fold | 1.394 | 0 |
| Dự báo từng (mã, phiên): 69.388 dòng × 11 cột (mốc) và × 6 cột (LightGBM) | 1.179.596 | 0 |
| Chạy thêm `train baselines --garch-top 50 --sanity` (300 giây): bảng 50 mã thanh khoản nhất, 1.200 lần fit GARCH/GJR, phép xáo nhãn, hai cột dự báo GARCH | 153.392 | 0 |

- **Các bảng đánh giá tính tiếp từ dự báo** (`stability`, `inference`, `calibration`, `ranking`; 133 giây): 352.438 ô số trùng
  tuyệt đối với bảng dùng cho chương 7. File JSON kèm theo chỉ khác thời gian fit.
- **Phép so có bắt được lỗi không:** cộng 5e-6 vào một ô của mỗi bảng thì báo lệch ở cả 12/12 bảng. Lần thử đầu báo đạt vì
  đoạn làm lệch không chạy (cột đầu của bảng là chữ); đã sửa rồi so lại.
- **Vì sao trùng được tới bit cuối:** seed cố định, LightGBM chạy `deterministic`, cùng version thư viện nhờ `uv.lock`, và
  bảng feature đầu vào trùng từng bit.

## 3. Tính feature bằng pandas thì LightGBM lệch

Chạy cùng lệnh train nhưng bỏ job Spark (`VNSTOCK__ML__FEATURES__SOURCE=compute`), feature tính bằng pandas trong tiến trình
train. Hai cách tính khớp nhau tới 1,8e-15 ([log T080](2026-12-22-ml-features-spark-t080.md) mục 2.4): `log` của Java và của
numpy lệch nhau ở bit cuối.

| | Qua bảng Spark | Tính bằng pandas |
|---|---|---|
| Mốc và HAR-log | trùng tuyệt đối | lệch ≤ 2,9e-14 |
| LightGBM, QLIKE test | 0,583339 | 0,582934 |
| LightGBM, QLIKE val | 0,619736 | 0,619617 |
| Diebold–Mariano so với HAR-log, test | −3,20 (p = 0,0009) | −3,18 (p = 0,0009) |
| Số cây do early stopping chọn | — | khác ở 7/12 fold; fold cuối 1.785 → 1.076 |
| σ̂ từng (mã, phiên) | — | lệch trung vị 0,26 %, phân vị 99 là 3,7 %, lớn nhất 13,4 % |
| Thứ hạng trong ngày (Spearman giữa hai bản) | — | trung bình 0,9991, thấp nhất 0,9947 |

- **Cơ chế:** cây chọn điểm chia bằng cách so các giá trị sát nhau. Đổi bit cuối là đủ để một điểm chia khác đi, các cây sau
  học trên phần dư khác, rồi early stopping dừng ở chỗ khác. HAR-log là hồi quy tuyến tính nên không khuếch đại sai số này.
- **Cách đọc số từ nay:** hai lần train LightGBM chỉ khác nhau ở bit cuối của đầu vào đã chênh 4e-4 QLIKE. Chênh lệch cỡ đó
  giữa hai cấu hình hay hai mô hình cây không có ý nghĩa. Khoảng cách với HAR-log là 0,046, gấp khoảng 110 lần, nên kết luận
  của chương 7 không đổi.
- **Quyết định:** số chính thức là số đi qua bảng Spark, cũng là đường chạy thật (train, predict, monitor cùng đọc bảng).
  Đường pandas chỉ dùng cho phép so và ablation, không dùng để đối chiếu số tới 1e-6.
- **Chưa làm:** làm tròn feature về float32 trước khi đưa vào LightGBM có thể khử phần nhạy này. Chưa thử, và nếu làm thì mọi
  số LightGBM của báo cáo phải chạy lại.

## 4. Thiếu bảng sàn theo ngày thì sao

`ml_exchange_history_approx.parquet` do notebook EDA 06 sinh ra, không nằm trong DVC và cũng chưa có trên lake. Thiếu file thì
cổng DQ chỉ ghi một dòng cảnh báo rồi so biên độ theo sàn hiện tại. Chạy lại để biết cái giá, cùng đường pandas để chỉ khác
đúng một yếu tố:

| | Có bảng sàn | Thiếu bảng sàn |
|---|---|---|
| Số ô chấm, val / test | 37.431 / 31.950 | 37.396 / 31.950 |
| HAR-log, QLIKE test | 0,629524 | 0,629239 |
| LightGBM, QLIKE test | 0,582934 | 0,581316 |
| Diebold–Mariano so với HAR-log, test | −3,18 (p = 0,0009) | −3,32 (p = 0,0006) |
| σ̂ lệch, trung vị / lớn nhất | — | HAR-log 0,29 % / 1,0 %; LightGBM 1,6 % / 13,9 % |

- **Thứ tự mô hình và kết luận không đổi.** Luồng trên lake chạy được khi chưa có bảng sàn của DE.
- **Số thấp hơn ở cột phải không phải là tốt hơn.** Chênh 0,0016 lớn hơn mức nhiễu 4e-4 của mục 3, và dùng sàn hiện tại cho
  ngày cũ là rò rỉ: `ex_code` biết trước mã sẽ chuyển sàn ([log EDA](2026-12-11-ml-eda.md), notebook 06). Phép chạy này không
  tách được bao nhiêu phần là do rò rỉ.
- **Quyết định:** giữ bảng sàn trong quy trình dựng lại số (bước 2 của README) và giữ đề nghị DE làm bảng sàn theo ngày.

## 5. Dùng bản nến đang có trên DVC

DVC giữ bản kéo 23/12 ([log](2026-12-23-dnse-recrawl.md)), nên người clone repo rồi `make data-pull` sẽ train trên bản đó. Để
biết khi ấy ra số nào, ngày 24/12 kéo lại đủ lịch sử tới 23/12 (527 giây): 3.528.178 nến, 1.513 mã, bằng đúng bản DVC. File chỉ
số trùng mã băm với DVC. File cổ phiếu khác mã băm (`sha256:30b7174a…`), khớp với việc API trả giá đã điều chỉnh tại lúc gọi.

Train lại trên bản này (đường pandas, 355 giây):

| | Nến 10/12 (báo cáo) | Nến 23/12 |
|---|---|---|
| Cùng 31.935 ô test của báo cáo: HAR-log | 0,629490 | 0,629345 |
| Cùng 31.935 ô test của báo cáo: LightGBM | 0,583315 | 0,582444 |
| Bảng điểm lệnh train in ra, 126 phiên test | kết thúc 03/12 | kết thúc 16/12 |
| HAR-log | 0,629524 | 0,625828 |
| LightGBM | 0,583339 | 0,577203 |
| LightGBM hơn HAR-log (Diebold–Mariano) | 7,3 % (p = 0,0009) | 7,8 % (p = 0,0005) |

- **Kết luận của báo cáo không phụ thuộc bản nến:** trên cùng ô, số chênh dưới 0,001; bảng điểm chênh nhiều hơn vì khoảng test
  dời 9 phiên.
- 33/66.688 ô rớt khỏi universe ở bản mới, do khối lượng không được điều chỉnh theo chia tách:
  [log các phiên mới](2026-12-24-ml-new-sessions.md) mục 4.
- **Quyết định:** báo cáo giữ số của bản 10/12 vì mọi run và hình đều gắn với `data_version` đó. README ghi cả hai bộ số để người
  dựng lại biết mình đang ở trường hợp nào.

## 6. Train trong container Linux

Năm mục trên đều chạy trên Windows, còn luồng thật (DAG, `make job`) chạy trong image `vnstock/ml`. Phép thử này xem số của báo cáo có
phụ thuộc hệ điều hành không. Image build từ `528ec5b`, giới hạn 4 CPU và 4 GB như `infra/compose/ml.yml`, cùng nến và cùng bảng feature
với mục 1, cùng lệnh `train challenger` của DAG tuần.

| | Clone trên Windows (mục 1) | Container Linux |
|---|---|---|
| Python; numpy, scipy, pandas, LightGBM | 3.12.13; 2.5.5, 1.18.1, 3.1.1, 4.7.0 | 3.12.16; bốn thư viện cùng version |
| Thời gian | 301 giây | 252 giây, gồm khởi động container và ghi MLflow |
| Đỉnh RAM | 2.867 MiB | 3.335 và 3.544 MiB qua hai lần (`memory.peak`, tính cả page cache), trần 4.096 MiB |
| QLIKE test, HAR-log / LightGBM | 0,629524 / 0,583339 | 0,629524 / 0,583339 |
| Số ô trùng tuyệt đối với bản báo cáo | 1.182.362 / 1.182.362 | 1.175.340 / 1.182.362 |
| Lệch tương đối lớn nhất | 0 | 8,6e-13 ở bảng điểm; dự báo HAR-log 1,3e-13, LightGBM 2,2e-16 |

- **C17 vẫn đạt** (yêu cầu ≤ 1e-6). Số cây do early stopping chọn giống hệt ở cả 12 fold.
- **Chỗ lệch nằm ở bit cuối:** 6.599/69.388 dự báo HAR-log và 178/69.388 dự báo LightGBM. Version thư viện giống nhau, nên nhiều khả năng
  là do hàm toán của hai hệ điều hành làm tròn khác nhau; chưa truy tới từng hàm.
- **LightGBM không khuếch đại như ở mục 3** vì bảng feature đầu vào trùng từng bit, nên cây chọn cùng điểm chia. Đây là thêm một lý do để
  train, predict và monitor cùng đọc bảng của job Spark.
- **Chạy hai lần trong container:** mọi bảng điểm và file dự báo trùng từng byte. `lgbm_folds.csv` chỉ khác cột thời gian và hai ô điểm early
  stopping lệch 1e-16.
- **Lần đầu thoát mã 1 ở bước cuối**, sau khi đã ghi đủ bảng: MLflow không tạo được thư mục `mlruns` vì user `app` của image không có quyền
  ghi vào `/opt/vnstock`. Nguyên nhân là phép thử dùng file SQLite thay cho server. Khi chạy thật, artifact đi qua server MLflow
  (`--serve-artifacts`) nên không đụng thư mục này. Lần hai gắn `mlruns` vào RAM của container: mã thoát 0, ghi run và đăng ký được
  `@challenger`.

## 7. Chưa phủ

- **Vẫn là một máy, một CPU.** Chưa dựng lại trên máy khác. Mức lệch của mục 6 là mức nên chờ đợi khi đổi hệ điều hành, chưa phải khi đổi
  CPU.
- **Dò tham số (T061), Spark GBT (T068), so sánh thuật toán (T069)** không dựng lại ở đây. Ablation và importance có
  [log riêng](2026-12-24-ml-ablation-rerun.md).
- **Bản nến 10/12 chưa có trên DVC.** Người dựng lại phải hỏi chủ khối ML; đưa lên được khi có quyền ghi MinIO.
