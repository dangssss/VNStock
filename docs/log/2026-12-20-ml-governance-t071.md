# T071 — Cổng duyệt (validation gate) dạng policy-as-code và model card tự sinh

- **Ngày:** 20/12/2026
- **Task:** T071 (M4), sau T063–T067 ([log T063](2026-12-17-ml-inference-t063.md),
  [T064](2026-12-17-ml-stability-t064.md), [T065](2026-12-17-ml-calibration-t065.md),
  [T066](2026-12-17-ml-ranking-t066.md), [T067](2026-12-17-ml-importance-t067.md))
- **Mục tiêu trong kế hoạch:** policy-as-code (hàm + test) từ chối promote khi thiếu card hoặc `data_version`, không thắng
  naive 10 %, thua champion, fold tệ nhất kém naive; model card tự sinh. Đầu ra: `governance/*.py` và `model_card.md`.
  Tiêu chí xong: test của policy đạt. Chứng minh: pytest và một model card mẫu.
- **Căn cứ:**
  - ADR-0013:
    - mục 5: danh sách điều kiện từ chối promote; phần bổ sung 15/12 về HAR-log làm champion đầu tiên;
    - mục 6: promote bằng PR có link run và model card;
    - mục 8: chuỗi lineage;
    - mục 11: không bao giờ tự promote;
  - notebook MLOps tham chiếu:
    - §19 (Model Validation Gate): bốn nhóm kiểm định, gồm dữ liệu, thống kê, vận hành, rủi ro và governance;
    - §52: 19 mục bắt buộc của model card;
    - §61 (Policy-as-Code): luật dạng `DENY ... IF`, gồm thiếu báo cáo validation, thiếu chủ model, thiếu cấu hình
      monitoring, thiếu chỗ rollback, lineage không đủ;
    - §67: checklist trước khi đưa model vào production;
  - problem framing §5: ≥ 10 % QLIKE tốt hơn naive **và** thắng HAR-log (DM p < 0,05);
  - [log M3](2026-12-15-ml-walk-forward-baselines.md) mục 3: mốc của KPI là naive hiệu chỉnh `naive_cal`, vì EDA đặt
    ngưỡng 10 % theo mốc này, và so với naive thô thì mọi mô hình được tặng khoảng 9 % skill chỉ nhờ chỉnh thang;
  - rủi ro K10 trong kế hoạch (số trong report không khớp run thật): cách xử lý là bảng đối chiếu số ↔ run id MLflow.

## 1. Thiết kế (ghi trước khi chạy)

### 1.1 Phạm vi

- **Làm:**
  - `governance/policy.py`: hàm thuần, nhận số đo đã tính, trả quyết định và lý do của từng luật;
  - `governance/model_card.py`: sinh model card markdown từ bảng của T060–T067, cấu hình và MLflow;
  - stage `train governance`: đọc bảng, tìm run ứng viên và registry trong MLflow, sinh card, chạy cổng, ghi kết quả.
- **Không làm ở T071:**
  - Không đăng ký model, không gán alias. Việc này thuộc T072.
  - Cổng không promote. Kết quả chỉ trả lời câu hỏi "đủ điều kiện mở PR promote chưa" (ADR-0013 mục 11).
- **Card của HAR-log** (champion đầu tiên) làm ở T072, khi đăng ký, dùng lại cùng hàm sinh card. Ở T071, policy đã có chế
  độ "champion đầu tiên" và có test cho chế độ này.
- **Mục của notebook không áp dụng ở đây**, có ghi rõ trong card:
  - chữ ký artifact và quét lỗ hổng image (§61): hạ tầng dùng chung, ngoài khối ML. ADR-0013 xếp rủi ro thấp nên bỏ phần
    này;
  - p95/p99 latency, throughput (§19, nhóm vận hành): chấm theo lô mỗi ngày, không phục vụ online. Phần này đo ở M5
    (T081);
  - fairness (§52): không có dữ liệu cá nhân.

### 1.2 Cổng đọc số trên phần nào

- Đọc trên **6 fold chấm** (31.950 ô, 126 phiên), giống cách đọc H7 và H8.
- Lý do: cấu hình LightGBM được chọn trên 6 fold validation, nên số validation lạc quan (log T064 mục 5). Phần chấm chưa
  được dùng để chọn bất cứ thứ gì.
- Validation vẫn bắt buộc có mặt (luật G2) và được in trong card cạnh số của phần chấm.

### 1.3 Luật: một luật trượt là từ chối

| Mã | Luật (từ chối nếu không đạt) | Ngưỡng | Số lấy từ | Căn cứ |
|---|---|---|---|---|
| G1 | Model card đủ 19 mục của §52 và có chủ model | mọi mục có nội dung | card vừa sinh | ADR-0013 mục 5; notebook §52, §61 |
| G2 | Đủ báo cáo kiểm định và cùng lineage: T063 (val và chấm), T064, T065, T066, T067; `data_version` và `feature_set_version` của mọi bảng trùng nhau và trùng snapshot hiện tại | đủ 6 báo cáo, trùng tuyệt đối | thư mục `data/processed/ml_*` | ADR-0013 mục 5; notebook §19, §61 |
| G3 | Lineage của run ứng viên đầy đủ: tìm được run trong MLflow (cùng `data_version`, `feature_set_version`, QLIKE chấm trùng bảng T060 tới 1e−12); `git_commit` là 40 ký tự hex và **không** có hậu tố `-dirty` | đúng định dạng | MLflow | ADR-0013 mục 8; notebook §61 |
| G4 | KPI: skill QLIKE so với `naive_cal` | ≥ 10 % | `inference_test_hypotheses.csv` | ADR-0013 mục 5; problem framing §5; log M3 |
| G5 | Thắng HAR-log: DM một phía trên chuỗi QLIKE theo phiên | p < 0,05 | `inference_test_dm.csv` | ADR-0013 mục 5 |
| G6 | Thắng champion hiện tại trong registry, DM một phía | p < 0,05 | registry + bảng DM | ADR-0013 mục 5 |
| G7 | Fold tệ nhất không kém naive: skill nhỏ nhất qua 6 fold chấm so với `naive_cal` | ≥ 0 | `stability_test_groups.csv` | ADR-0013 mục 5 |
| G8 | Có chỗ rollback: registry có `@champion` (sẽ thành `@previous` khi promote) hoặc đã có `@previous` | có | registry | ADR-0013 mục 5, 6; notebook §61 |

- **G3 chặt hơn ADR.** ADR-0013 mục 5 chỉ đòi `data_version` và `feature_set_version`. Thêm điều kiện "commit sạch" vì
  một run mang `-dirty` không chỉ ra được code đã chạy, tức thiếu một mắt xích trong chuỗi lineage của mục 8 (notebook §61,
  "data lineage incomplete").
- **G6 khi champion là HAR-log:** cùng một phép kiểm với G5 (ADR-0013 mục 5). Báo một lần và ghi "trùng G5".
- **G6 khi registry chưa có champion:** trượt. Theo ADR-0013, HAR-log phải được đăng ký làm champion trước (T072), rồi ứng
  viên ML mới vào với vai `@challenger`.
- **G7 dùng `naive_cal` chứ không dùng naive thô.** Lý do giống KPI (log M3); `naive_cal` là mốc chặt hơn. Skill so với
  naive thô vẫn được in trong card.
- **Cửa sổ stress 2022–2023 không nằm trong cổng.** T064 đã ghi trước rằng cửa sổ này chỉ để báo cáo. Card đưa tháng tệ
  nhất của cửa sổ này vào mục hạn chế.
- **Chế độ "champion đầu tiên"** (chỉ dùng khi registry chưa có champion, cho lần đăng ký HAR-log):
  - G5, G6, G8 là "không áp dụng" (ADR-0013 mục 5, phần bổ sung 15/12);
  - các luật khác giữ nguyên.

  Gọi chế độ này khi registry đã có champion thì báo lỗi. Ở mọi chế độ khác, "không áp dụng" bị tính là trượt, để không
  có luật nào bị bỏ qua lặng lẽ.
- **Ngưỡng** nằm trong cấu hình `ml.governance` (10 %, 0,05, 0), kèm chủ model. Không viết cứng trong code.

### 1.4 Model card

- **Sinh tự động, không chép tay số.** Mọi con số lấy từ bảng CSV của T060–T067, từ cấu hình và từ MLflow.
- **Các mục:**
  - đủ 19 mục của §52;
  - mục "Kết quả cổng": bảng G1–G8;
  - mục "Nguồn số liệu": file nào, run MLflow nào, theo cách xử lý rủi ro K10.
- **Câu chữ cố định** (mục đích dùng, ngoài phạm vi, fallback, rollback, retrain, ngưỡng monitoring) lấy từ ADR-0013
  mục 6, 7, 9, 11. Ngưỡng PSI 0,1 / 0,25 và cửa sổ QLIKE trượt 20 ngày được đưa vào cấu hình `ml.governance.monitoring`,
  để M5 (T082) đọc cùng một chỗ.
- **Đầu ra:**
  - `data/processed/ml_governance/model_card_lgbm.md` và `gate_lgbm.json`;
  - bản mẫu: `docs/log/2026-12-20-ml-governance-t071/model-card-lgbm.md`;
  - 1 run MLflow `run_kind=governance`: card và kết quả cổng là artifact, có tag `gate_decision` và `candidate_run_id`.

### 1.5 Kỳ vọng ghi trước khi chạy

| Luật | Dự kiến | Vì sao |
|---|---|---|
| G4 | đạt | skill 26,0 % (T063) |
| G5 | đạt | DM p 0,0011 (T063) |
| G7 | đạt | fold tệ nhất +11,0 % so với `naive_cal`, ở test3 (T064) |
| G1, G2 | đạt | đủ bảng của T060–T067 |
| G3 | **trượt** | mọi run M4 mang `git_commit` `33477466…-dirty` vì chưa commit |
| G6, G8 | **trượt** | registry `vnstock-volatility` chưa có model nào (kiểm 20/12: danh sách rỗng); HAR-log chưa đăng ký (T072) |

- **Kết luận dự kiến:** từ chối.
- Đây là hành vi đúng: cổng chặn vì lineage và registry, không chặn vì hiệu năng.
- Sau khi commit, chạy bộ run chính thức và đăng ký HAR-log làm champion (T072), chạy lại cổng sẽ đạt.

### 1.6 Test của policy (tiêu chí xong)

- Mọi luật đạt thì cho qua. Mỗi luật trượt riêng lẻ thì từ chối, và chỉ đúng luật đó bị ghi trượt.
- Biên:
  - skill đúng 10 % thì đạt;
  - p đúng 0,05 thì trượt, vì luật là p < 0,05;
  - fold tệ nhất skill đúng 0 thì đạt;
  - giá trị thiếu (NaN) thì trượt.
- Lineage: `-dirty` trượt; `data_version` sai định dạng trượt.
- Chế độ champion đầu tiên:
  - G5, G6, G8 là "không áp dụng" và cổng vẫn cho qua;
  - KPI dưới 10 % thì vẫn từ chối;
  - gọi chế độ này khi registry đã có champion thì báo lỗi.
- Card:
  - đủ mục thì G1 đạt;
  - thiếu một mục hoặc chủ model rỗng thì G1 trượt;
  - cùng đầu vào sinh ra cùng văn bản.

## 2. Kết quả chạy

- **Lệnh:** `python -m vnstock_ml.train governance`, với `VNSTOCK__ML__TRACKING_URI` trỏ tới server MLflow cục bộ.
- **Thời gian:** 14 s; phần lớn là nạp và kiểm DQ của snapshot (khoảng 8 s).
- **Snapshot đang qua gate:** `sha256:f1b50df1…`, trùng `data_version` của ứng viên.
- **Run MLflow:** `852a64ef1fc64f92804919b3ace9cdfe` (`run_kind=governance`, tên `lgbm-v1-01f8bd04-governance-test`).
  - Tag: `gate_decision = từ chối`, `gate_failed = G3,G6,G8`, `candidate_run_id = 25c4c20a…`.
  - Metric: `gate_allowed = 0`, `gate_n_failed = 3`.
  - Artifact: `governance/model_card_lgbm.md`, `governance/gate_lgbm.json`, `tables/gate.csv`.
- Run `c8f88504…` là lần chạy đầu, trước khi thêm phép đối chiếu file ↔ bảng của run (mục 3). Run này bị thay bởi
  `852a64ef`. Quyết định và các luật trượt của hai lần chạy giống nhau.

| Luật | Dự kiến (mục 1.5) | Kết quả | Giá trị | Ghi chú |
|---|---|---|---:|---|
| G1 | đạt | đạt | thiếu 0/19 mục | chủ model `data-science` |
| G2 | đạt | đạt | 6/6 | cùng lineage; file khớp bảng của run |
| G3 | trượt | **trượt** | `33477466…-dirty` | run ứng viên `25c4c20a`, chạy trên code chưa commit |
| G4 | đạt | đạt | +25,96 % | ngưỡng ≥ 10 % |
| G5 | đạt | đạt | p 0,0011 | ngưỡng p < 0,05 |
| G6 | trượt | **trượt** | không có champion | registry rỗng; cần T072 |
| G7 | đạt | đạt | +11,00 % (test3) | ngưỡng ≥ 0 |
| G8 | trượt | **trượt** | không có | registry rỗng |

- **Quyết định: từ chối**, đúng như dự kiến đã ghi trước ở mục 1.5.
- Cả ba luật trượt đều thuộc lineage và registry. Bốn luật về hiệu năng (G4, G5, G7, và G6 khi đã có champion HAR-log)
  đều đạt bằng số của T063 và T064.
- Run mà cổng tìm thấy trùng các run đã dẫn trong log trước:

  | Nguồn | Run | Log |
  |---|---|---|
  | ứng viên (vai test) | `25c4c20a` | T060/T061 |
  | inference val / test | `c1c03c95` / `23f3ba61` | T063 |
  | stability | `dfad883a` | T064 |
  | calibration | `52bf09e6` | T065 |
  | ranking | `f54b43ca` | T066 |
  | importance | `c7fbe49d` | T067 |

## 3. Đối chiếu file ↔ bảng của run (rủi ro K10)

- **Vấn đề:** card đọc số từ file CSV trên đĩa, còn cổng dẫn run MLflow. File báo cáo không có cột `data_version`, nên
  chỉ kiểm tag của run thì chưa chứng minh được số trong card là số của run đó. Ví dụ: một stage chạy lại với
  `--no-mlflow` trên snapshot khác sẽ đổi file mà không đổi run.
- **Cách làm:** tải bảng mà run đã ghi làm artifact (`tables/<tên>.csv`), rồi so với file trên đĩa. Có 20 cặp file.
- **Lần so đầu, chưa có luật:**
  - 17/20 file trùng từng byte.
  - `calibration_folds.csv` (252 dòng, artifact 168) và `ranking_pairs.csv` (36 dòng, artifact 24): file trên đĩa gộp ba
    frame `val`, `test`, `stress`. Run vai `test` chỉ ghi `test` và `stress`; dòng `val` nằm ở run vai `val`. Lọc file
    theo frame của artifact thì trùng tuyệt đối.
  - `lgbm_folds.csv`: mọi cột trùng, trừ `seconds` (thời gian fit, ví dụ 3,0 s và 3,4 s). File được ghi lại lúc
    16/12 22:10 bởi một lần chạy cho kết quả y hệt; run `25c4c20a` bắt đầu lúc 15/12 20:52. Các cột kết quả
    (`best_iter`, `n_train`, `es_qlike`…) trùng tuyệt đối, và QLIKE chấm trùng bảng T060 tới 1e−12.
- **Luật đưa vào G2** (`evidence.tables_mismatch`):
  - có cột `frame` thì chỉ so các frame có trong artifact;
  - bỏ cột thời gian chạy (`seconds`);
  - các cột còn lại so tuyệt đối (`check_exact`);
  - run không có bảng tương ứng thì tính là khác.
- **Kết quả:** cả 7 nguồn (ứng viên và 6 báo cáo) đều "khớp". Card in cột này trong bảng "Nguồn số liệu".

## 4. Model card

- **Bản mẫu:** [model-card-lgbm.md](2026-12-20-ml-governance-t071/model-card-lgbm.md), trùng từng byte với
  `data/processed/ml_governance/model_card_lgbm.md`.
- Đủ 19 mục theo thứ tự của notebook §52, thêm hai mục cuối là "Kết quả cổng duyệt" và "Nguồn số liệu".
- **Mục có số** sinh từ bảng T060–T067:
  - giai đoạn train: 12 fold với ngày train và ngày chấm, số ô, số cây;
  - hiệu năng: validation đặt cạnh phần chấm;
  - hiệu chuẩn, giải thích mô hình, độ bền theo fold và theo sàn, cửa sổ stress.
- **Mục cố định** lấy từ ADR-0013 mục 6, 7, 9, 11 và cấu hình: mục đích, fairness, monitoring, train lại,
  fallback/rollback, lịch sử duyệt.
- **Mục "Hạn chế"** sinh từ số, không viết tay:

  | Hạn chế | Số |
  |---|---|
  | Tháng sốc: fold stress tệ nhất 18/10–15/11/2022 | −26,7 % so với `naive_cal`, −0,3 % so với naive thô; biến động thực hiện gấp 1,49 lần dự báo |
  | H9 không vững | KTC của b tới 1,299; Wald p 0,0003; tỉ số mean(y²)/mean(σ̂²) 0,878 |
  | Xếp hạng so với EWMA | hơn, chưa có ý nghĩa; Spearman p một phía 0,0508 |
  | Thứ hạng feature từ hạng 4 trở xuống | Spearman cặp nhỏ nhất 0,17 |
  | Từng mã | 5,9 % số mã thua HAR-log có ý nghĩa, ngang mức nền 5 % |
  | Cỡ mẫu | 126 phiên chấm |
  | Nguồn dữ liệu | `dnse_crawl`, chờ DE kéo lại các mã qua GDKHQ |

  Mỗi dòng chỉ in khi điều kiện còn đúng. Ví dụ: dòng H9 chỉ in khi `solid = False`; dòng EWMA chỉ in khi p ≥ α.
- **Câu chữ đã đối chiếu với code trước khi chốt:**
  - nhãn để trống khi cửa sổ tương lai có `bad_return` hoặc `is_jump` (`labels.make_labels`);
  - cửa sổ stress là khối 126 phiên có `mkt_cc20` trung bình lớn nhất (`stress_window.json`);
  - ngày của fold stress tính từ `train_end` của `stress_window.json` cộng 5 phiên gap.

## 5. Lệch so với thiết kế

- **G2 thêm phép so file ↔ bảng của run** (mục 3).
  - Lý do: thiết kế ghi "`data_version` của mọi bảng", nhưng bảng không có cột này. Lineage của bảng phải lấy từ tag
    run cộng với phép so nội dung.
  - Run báo cáo được tìm theo đúng `data_version` và `feature_set_version` của ứng viên. Vì vậy run khác lineage sẽ hiện
    là "không thấy run MLflow" chứ không phải "lineage khác". Kết quả vẫn là trượt. Thông báo "lineage khác" vẫn còn,
    cho trường hợp đầu vào đưa thẳng vào.
- **Stage không có cờ `--first-champion`.**
  - Chế độ champion đầu tiên giữ trong policy, có test, nhưng chỉ dành cho lần đăng ký HAR-log ở T072.
  - Lý do: mở chế độ này cho `lgbm` sẽ bỏ qua G5 và G6, trái ADR-0013 mục 5 (ML phải thắng HAR-log).
- **G2 cũng trượt khi snapshot hiện tại khác `data_version` của ứng viên**, đúng như mục 1.3 ghi. Trường này được thêm
  vào `GateInput` (`snapshot_data_version`).

## 6. Test

- **Mới:**

  | File | Số test | Nội dung |
  |---|---:|---|
  | `test_governance_policy.py` | 38 | mọi luật đạt thì cho qua; 29 ca, mỗi ca một luật trượt (chỉ đúng luật đó bị ghi trượt, trừ hai chỗ thiết kế ghi rõ: G6 trùng G5 khi champion là HAR-log, registry rỗng làm trượt cả G6 và G8); biên 10 %, p = 0,05, 0; kết quả dự kiến của mục 1.5; chế độ champion đầu tiên; ngưỡng đọc từ cấu hình; JSON |
  | `test_model_card.py` | 18 | 19 mục đúng thứ tự; parse; mục thiếu hoặc rỗng; tất định; mục cố định lấy từ cấu hình; nối kết quả cổng không làm hỏng 19 mục; định dạng số kiểu Việt |
  | `test_governance_evidence.py` | 10 | tìm run ứng viên theo QLIKE tới 1e−12 và lọc lineage; registry rỗng, lỗi khác, đọc alias; đối chiếu file ↔ bảng (lọc frame, bỏ `seconds`, lệch 1e−7 là khác, thừa dòng, run thiếu bảng) |

- **Sửa:** `test_config.py` thêm giá trị mặc định của `ml.governance` và 5 ca cấu hình sai.
- Không test nào cần server MLflow hay registry thật: client MLflow được thay bằng client giả.

## 7. Đầu ra và cách chạy lại

| Đầu ra | Đường dẫn |
|---|---|
| Code | `pipelines/ml/src/vnstock_ml/governance/` (`policy.py`, `model_card.py`, `evidence.py`); stage `governance` trong `train.py` |
| Cấu hình | `ml.governance` trong `configs/env/base.yaml` |
| Card, kết quả cổng | `data/processed/ml_governance/model_card_lgbm.md`, `gate_lgbm.json` (không commit, `data/` nằm trong `.gitignore`) |
| Bản mẫu card | `docs/log/2026-12-20-ml-governance-t071/model-card-lgbm.md` |
| MLflow | run `852a64ef…`, experiment `vnstock-volatility` |

```bash
VNSTOCK__ML__TRACKING_URI=http://127.0.0.1:5000 python -m vnstock_ml.train governance \
  --sample docs/log/2026-12-20-ml-governance-t071/model-card-lgbm.md
python -m vnstock_ml.train governance --no-mlflow   # thử offline: G2, G3, G6, G8 trượt
```

Từ T072, bản mẫu chỉ được ghi khi có `--sample`. Trước đó, lệnh mặc định ghi vào đúng đường dẫn trên, nên chạy lại cổng sẽ
đè bản mẫu của log này. Cờ `--no-sample` được bỏ ([log T072](2026-12-20-ml-registry-t072.md)).

## 8. Để cổng cho qua

Theo thứ tự (cổng tự kiểm lại cả ba):

1. **Commit code** để run mới mang `git_commit` sạch (G3).
2. **Chạy lại bộ run chính thức trên commit đó:** `lgbm`, `inference` (val và test), `stability`, `calibration`,
   `ranking`, `importance`.
   - Run ứng viên và mọi báo cáo phải cùng lineage và khớp file (G2, G3).
   - Cấu hình và seed giữ nguyên, nên số dự kiến không đổi. T067 đã cho thấy chạy lại cho bảng trùng từng byte.
3. **T072: đăng ký HAR-log làm champion đầu tiên** (chế độ champion đầu tiên). Sau đó:
   - G6 trùng G5 (p 0,0011, đạt);
   - G8 có chỗ rollback (HAR-log).
4. **Chạy lại cổng.** Cho qua nghĩa là đủ điều kiện mở PR promote; vẫn còn chấm bóng ≥ 2 tuần (ADR-0013 mục 11).
