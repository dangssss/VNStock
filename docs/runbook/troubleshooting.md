# Runbook: sự cố thường gặp

Tra theo triệu chứng. Khi gặp lỗi mới đã có cách sửa, thêm một dòng vào đây; nếu có số đo hay diễn biến thì ghi thêm vào [log](../log/).

## Docker và RAM

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Container thoát `137`, ES khởi động lại liên tục, Kafka/Mongo timeout | VM Docker hết RAM, kernel kill container lớn nhất | `make mem` để xem ai chiếm RAM. Dùng preset nhỏ hơn ([theo role](../guide/dev-roles.md)), dừng bớt stack khác. Trước lần nạp lớn: `make load-mode` |
| Job Spark bị kill khi đang có stack chạy | Job cần thêm ~2 GB | Dừng ES/Kibana/streaming hoặc dùng `make load-mode` rồi chạy lại job |
| Namenode khởi động lại liên tục, không có mạng, sau khi dừng stack bằng `docker stop` | Container giữ network cũ đã bị xoá | `docker compose --profile lake up -d --force-recreate namenode datanode` |
| Cổng đã bị chiếm khi `make up-<role>` hoặc `make stg-up` | Project kia (`vnstock` / `vnstock-staging`) còn chạy | Các lệnh `make` tự dừng project kia; nếu bật bằng tay thì chạy `make stop-main` hoặc `make stop-stg` |
| `port is already allocated` với cổng 8088, 9870, 4040… | Ứng dụng khác trên máy đã giữ cổng đó | Đổi cổng host trong `.env` (`AIRFLOW_PORT`, `HDFS_UI_PORT`, `SPARK_STREAMING_UI_PORT`…) rồi bật lại |
| Không mở được Spark Streaming UI (:4040) | Container `spark-streaming` tạo trước khi compose publish cổng 4040, hoặc streaming không chạy | `docker compose --profile speed up -d --force-recreate spark-streaming`. Ngoài giờ giao dịch cột Avg Input/Process = NaN là bình thường |

## Kafka và dữ liệu

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Producer/consumer báo topic không tồn tại | Kafka tắt auto-create topic | `make topics` (staging: `make stg-up` tự chạy) |
| Bản ghi biến mất khỏi luồng | Không khớp contract, đã vào dead-letter | Xem topic `ops.deadletter.v1` (trường `error`) |
| Trang Tin tức: "Dịch vụ dữ liệu tạm thời chưa sẵn sàng" | API trả `503`: không kết nối được Elasticsearch. Trên staging là bình thường: không bật ES (`serving.elasticsearch.enabled: false`) | `docker compose ps elasticsearch`, bật lại ES (hoặc `make mem` nếu bị kill vì RAM). Index chưa có tin thì trang chỉ trống, không lỗi |
| Nến 1D của hôm nay chưa có trong phiên | API 1D của DNSE chưa trả nến ngày đang giao dịch ([log](../log/2026-11-30-dnse-observations.md)) | Đợi snapshot chốt phiên sau 15:05 |

## Airflow

Các bước vận hành đầy đủ: [runbook Airflow](airflow.md).

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Không đăng nhập được Airflow | Thiếu `AIRFLOW_ADMIN_PASSWORD`, hoặc đổi trong `.env` mà container chưa tạo lại | Đặt `AIRFLOW_ADMIN_USER`/`AIRFLOW_ADMIN_PASSWORD` trong `.env` rồi `docker compose --profile orchestration up -d --force-recreate airflow`. Để trống thì Airflow tự sinh: `make airflow-password` |
| DAG có trong danh sách nhưng không bao giờ chạy theo lịch | Airflow tạo DAG mới ở trạng thái pause | Bật toggle trên UI, hoặc `airflow dags unpause <dag_id>` ([runbook](airflow.md) §1) |
| Cả run màu hồng (*skipped*) | Gate `is_trading_day` / `in_session` thoát mã 99: ngày nghỉ hoặc ngoài giờ khớp lệnh | Bình thường, không cần làm gì |
| Task Spark nằm *queued* lâu | Pool `spark` chỉ 1 slot, đang có driver khác chạy | Chờ task trước xong. Không tăng slot trên VM 8 GB |
| Task chuyển *failed* giữa chừng, log không có traceback, lúc máy tải cao | Scheduler mất heartbeat, coi task là zombie | Đã nới timeout trong `orchestration.yml`. `make mem`, giảm tải (dừng ES/Kibana) rồi Clear task |
| Task job thoát `137` | Container job vượt `VNSTOCK_TASK_MEM` (mặc định 2g) hoặc VM hết RAM | `make mem`; dừng bớt stack hoặc `make load-mode`, rồi Clear task |
| DAG báo lỗi import / không hiện trên UI | Lỗi cú pháp, key lịch hoặc job không tồn tại | `uv run pytest pipelines/orchestration` (tĩnh) rồi `make airflow-check` (trong container) |
| Quota OHLC/secdef DNSE cạn nhanh gấp đôi | `rest-ingest` (profile `rest-loop`) chạy cùng lúc với Airflow | `docker compose --profile rest-loop stop rest-ingest`. Chỉ dùng `rest-loop` khi không có Airflow |
| `vnstock_speed_health` đỏ | `serving_rt.tick`/`rt_index` cũ hơn ngưỡng, hoặc lag consumer group vượt `max_lag` | Đọc log task (JSON từng check) → `make logs S=spark-streaming` hoặc `S=producer-dnse`; ngưỡng ở `speed.health` |

## Staging và MLflow

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| MLflow trả 403 khi vào qua `mlflow.<domain>` | Hostname lạ chưa được cho phép | Đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>` trong `.env.staging` (`make stg-tunnel` in ra giá trị) rồi `make stg-up` |
| Đăng nhập Streamlit staging báo sai mật khẩu | Dùng `APP_PASSWORD` của `.env`; staging đọc `.env.staging` sau nên giá trị đó đè lên | Dùng `APP_PASSWORD` trong `.env.staging` ([runbook demo](staging-demo.md) bước 2) |
| `spark-streaming` khởi động lại vài lần ngay sau `make stg-up`, log có `SafeModeException` | Namenode vừa tạo lại, còn ở safe mode | Chờ ~1 phút. Bình thường nếu sau đó có "speed layer running" và số restart đứng yên |
| `make stg-up` dừng ở `dependency failed to start: container vnstock-staging-namenode-1 is unhealthy`, `app`/`spark-streaming` kẹt *Created* | Namenode ở safe mode quá 5 phút vì không datanode nào đăng ký (22/12: namenode chạy 39 phút không có datanode) | `stg-up` giờ chạy `make stg-lake` trước: chờ safe mode OFF, sau 30 s chưa có datanode thì restart datanode. Chạy lại `make stg-up`; còn lỗi thì `make stg-logs S=namenode` |
| `make stg-ps` chỉ còn `tunnel-named` (hoặc trống) | Container staging đã bị `docker compose down`; volume vẫn còn | `make stg-up` (không cần `stg-init`) |
| Link `*.trycloudflare.com` báo "không tìm thấy địa chỉ" ngay sau `make stg-quick` | DNS của link mới chưa có, hoặc máy đã nhớ kết quả "không tồn tại" từ lần thử quá sớm | Đợi 1–2 phút hoặc mở bằng 4G |
| Link `*.trycloudflare.com` trả 530 | Quick tunnel đã tắt hoặc khởi động lại (link cũ chết vĩnh viễn) | `make stg-quick` để lấy link mới rồi gửi lại |
| Link MLflow quick tunnel trả 403 | `MLFLOW_ALLOWED_HOSTS` chưa có `*.trycloudflare.com` | Đặt trong `.env.staging` rồi `make stg-up` |
| `make stg-tunnel` báo chưa có hostname dù đã thêm route | Route thêm ở *Hostname routes* (route riêng cho WARP) hoặc sai tunnel, không phải *Published application routes* của tunnel `vnstock` | Thêm lại đúng chỗ ([truy cập](staging-access.md) bước 1.2); chưa có tên miền thì dùng `make stg-quick` |
| `make stg-tunnel` báo tunnel chưa kết nối | Token sai, hết hạn, hoặc mạng chặn kết nối ra 443 | Chép lại token của tunnel `vnstock` vào `CLOUDFLARE_TUNNEL_TOKEN`; xem `make stg-logs S=tunnel-named` |
| `make stg-tunnel` báo chưa có hostname nào | Tunnel chưa có route | Thêm Public hostname trên dashboard ([truy cập](staging-access.md) bước 1.2) |
| Hostname báo lỗi 502 hoặc 1033 | Connector không chạy (1033), hoặc staging chưa bật / service sai (502) | `make stg-up` rồi `make stg-tunnel`; service phải là `http://app:8501`, `http://mlflow:5000` |
| Mở hostname không hỏi đăng nhập Access | Chưa có Access application cho hostname đó | Tạo ngay ([truy cập](staging-access.md) bước 1.3); trong lúc chờ thì `make stg-tunnel-off` |
| MLflow lỗi khi bật đăng nhập | Thiếu khoá CSRF | Đặt `MLFLOW_SECRET_KEY` (chuỗi ngẫu nhiên) trong `.env.staging` |
| Đổi `MLFLOW_ADMIN_PASSWORD` không có tác dụng | Mật khẩu chỉ được ghi khi tạo volume MLflow lần đầu | `make stg-reset` rồi `make stg-init` |
| Container staging vẫn dùng secret của `.env` | Thiếu overlay | `.env.staging` phải có `VNSTOCK_ENV_OVERLAY=.env.staging` |
| `make stg-*` dừng với "Thiếu …" hoặc "còn change-me" | Thiếu `.env.staging`, snapshot hoặc bản dump Mongo | Làm theo đúng lệnh in ra ([runbook demo](staging-demo.md) bước 1–2) |
| `make stg-*` cảnh báo "đang ở nhánh …" | Đang chạy staging ngoài worktree nhánh `staging` | `cd ../<repo>-staging`, hoặc `make stg-worktree` |
| Streamlit báo khoá đăng nhập | Sai `APP_PASSWORD` 5 lần | Đợi 5 phút |

## DVC và MinIO

Thiết lập remote: [data/README.md](../../data/README.md).

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| `make data-pull/push`: `Could not connect to the endpoint URL` | MinIO không chạy, hoặc laptop còn trỏ `localhost:9010` thay vì máy chủ | Máy chạy MinIO: `make data-store` (`make stg-up` dừng MinIO local). Laptop: `dvc remote modify --local team endpointurl http://<máy chủ>:9010` |
| `make data-store`: `Bind for 0.0.0.0:9000 failed: port is already allocated` | `.env` cũ đặt `MINIO_PORT=9000`; HDFS của stack khác giữ cổng 9000 | Đổi `MINIO_PORT=9010` (mặc định), sửa `endpointurl` cho khớp |
| `InvalidAccessKeyId` / `SignatureDoesNotMatch` / `Unable to locate credentials` | Thiếu `MINIO_ROOT_*` trong `.env`, hoặc key trong `.dvc/config.local` không khớp máy chủ | Thêm biến theo `.env.example`; sửa `access_key_id`/`secret_access_key` bằng `dvc remote modify --local` |
| `NoSuchBucket` | Bucket chưa được tạo | `make data-store` (service `minio-init` tạo `vnstock-dvc`) |
| MinIO không khởi động, log `MINIO_ROOT_PASSWORD length should be at least 8` | Mật khẩu trống hoặc quá ngắn | Đặt `MINIO_ROOT_PASSWORD` ≥ 8 ký tự, chỉ chữ + số, rồi `make data-store` |
| `docker pull minio/minio` báo `pull access denied` | MinIO đã ngừng phát hành image community | Dùng image đã ghim trong compose (`coollabsio/minio`); không đổi về `minio/minio` |
| `dvc remote modify team endpointurl http://<team-server>:9000` báo `no such file or directory` | zsh đọc `<…>` là chuyển hướng file | Viết địa chỉ thật, bỏ dấu `< >` |

## Notebook và môi trường Python (máy DS)

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Notebook EDA: `IO Error: No files found … data/interim/dnse_bars_1d_stock.parquet` | Máy chưa có bản kéo DNSE (nguồn `dnse_crawl`) | `make data-pull` (cần MinIO: `make data-store` hoặc máy chủ). Remote chưa có thì `make ml-crawl` rồi `dvc add` + `make data-push` ([log](../log/2026-12-23-dnse-recrawl.md)) |
| `import lightgbm` / `make test` trên macOS: `Library not loaded: @rpath/libomp.dylib` | LightGBM cần OpenMP, macOS không có sẵn | `brew install libomp` |
