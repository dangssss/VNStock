# VNStock — lệnh chuẩn cho cả team. `make help` để xem.
SHELL := /bin/bash
.DEFAULT_GOAL := help
COMPOSE := docker compose
PROFILES ?=
PROJECT ?= vnstock
# Commit của code đang build (+ -dirty nếu file đã track có thay đổi chưa commit), giống vnstock_ml.tracking.git_commit.
# Compose truyền vào build arg của image ml → tag git_commit của run MLflow. Không có git → để trống → "unknown".
ifeq ($(origin GIT_COMMIT),undefined)
GIT_COMMIT := $(shell c=$$(git rev-parse HEAD 2>/dev/null) && { git diff --quiet HEAD || c=$$c-dirty; echo $$c; })
endif
export GIT_COMMIT

# Preset theo role cho VM Docker 8 GB (đo thật: docs/guide/dev-roles.md). `make up-<role>` DỪNG các
# service vnstock ngoài role rồi bật role đó; muốn cộng thêm: make up PROFILES="…".
# Profile: bus=Kafka · store=Mongo · lake=HDFS · spark-cluster=Spark standalone (prod) · ingest · batch
#          speed (streaming, alert-engine, notifier) · serving (API, Streamlit) · search (ES, Kibana, es-sink)
#          orchestration (Airflow + Postgres) · ml (MLflow) · dvc (MinIO, remote DVC: make data-store)
#          rest-loop = vòng lặp rest-ingest, chỉ dùng khi không có Airflow (all/prod: Airflow gọi REST theo DAG)
ROLE_de-ingest  := bus store lake ingest batch rest-loop
ROLE_de-lake    := bus store lake batch
ROLE_de-airflow := store lake orchestration
ROLE_de-speed   := bus store lake speed serving
ROLE_da         := store serving
ROLE_da-kibana  := bus store serving search
ROLE_ds         := ml
ROLE_load       := bus store lake batch
ROLE_all        := all
ROLES := de-ingest de-lake de-airflow de-speed da da-kibana ds load all

define profile_flags
$(foreach p,$(1),--profile $(p))
endef

##@ Thiết lập
.PHONY: setup
setup: ## Cài Python 3.12 + toàn bộ workspace + pre-commit hook
	uv python install 3.12
	uv sync --all-packages
	uv run pre-commit install --install-hooks
	uv run nbstripout --install --attributes .gitattributes
	@test -f .env || (cp .env.example .env && echo "→ Đã tạo .env từ .env.example — điền secret trước khi chạy stack")

##@ Chất lượng code
.PHONY: lint format test contracts catalog check
lint: ## Ruff lint + kiểm format
	uv run ruff check .
	uv run ruff format --check .

format: ## Tự sửa lint/format
	uv run ruff check --fix .
	uv run ruff format .

test: ## Unit test toàn workspace (bỏ test integration)
	uv run python -m pytest -m "not integration"

contracts: ## Validate contracts/ (schema + tham chiếu chéo)
	uv run python -m vnstock_common.contracts validate

catalog: ## Sinh lại docs/02-data-layer/data-catalog.md từ contracts/
	uv run python -X utf8 -m vnstock_common.contracts catalog > docs/02-data-layer/data-catalog.md

check: lint contracts test ## Mọi thứ CI chạy — chạy trước khi push

##@ Docker theo role
.PHONY: up-core $(addprefix up-,$(ROLES)) load-mode roles up down ps logs build job topics
up-core: ## Chỉ Kafka + Mongo
	$(COMPOSE) --profile bus --profile store up -d

$(addprefix up-,$(ROLES)): up-%:
	@keep="$$($(COMPOSE) $(call profile_flags,$(ROLE_$*)) config --services)"; \
	  stop="$$($(COMPOSE) --profile all config --services | grep -vxF "$$keep" || true)"; \
	  running="$$($(COMPOSE) --profile all ps --services 2>/dev/null)"; \
	  stop="$$(printf '%s\n' $$stop | grep -xF "$$running" || true)"; \
	  if [ -n "$$stop" ]; then echo "→ dừng service ngoài role $*:" $$stop; $(COMPOSE) --profile all stop $$stop; fi
	@$(MAKE) -s stop-stg
	$(COMPOSE) $(call profile_flags,$(ROLE_$*)) up -d --build

load-mode: up-load ## Nạp dữ liệu lớn (rest_ingest history): chỉ Kafka, Mongo, HDFS, sink — dừng ES/Kibana/streaming/serving

roles: ## In profile của từng preset (CI kiểm từng preset bằng lệnh này)
	@$(foreach r,$(ROLES),echo "$(r): $(ROLE_$(r))";)

up: ## Profile tuỳ chọn: make up PROFILES="lake ml"
	$(COMPOSE) $(call profile_flags,$(PROFILES)) up -d --build

down: ## Dừng mọi container (giữ volume)
	$(COMPOSE) --profile all --profile jobs down

ps: ## Trạng thái container
	$(COMPOSE) --profile all ps

logs: ## Log 1 service: make logs S=producer-dnse
	$(COMPOSE) --profile all logs -f --tail=200 $(S)

build: ## Build lại image: make build S=api
	$(COMPOSE) --profile all --profile jobs build $(S)

job: ## Chạy job 1 lần: make job J=sector-loader | ml-train (đổi code thì make build S=ml-train trước)
	$(COMPOSE) --profile all --profile jobs run --rm $(J)

topics: ## Tạo Kafka topic theo contracts/topics.yaml
	uv run python infra/scripts/create_topics.py

##@ Vận hành stack vnstock
.PHONY: init kibana spark-job batch-job smoke mem check-compose mongo-dump seed-da
NETWORK ?= vnstock_default
JOB_MEM ?= 2g
# local mode: heap JVM + Python worker (ghi Mongo) phải vừa JOB_MEM — bars toàn lịch sử (3,5 triệu nến): 161 s
JOB_DRIVER_MEM ?= 1g
# Spark local trong container job (laptop); prod đặt SPARK_MASTER=spark://spark-master:7077 trong .env
SPARK_MASTER_DOCKER = $$(m=$$(grep -s '^SPARK_MASTER=' .env | cut -d= -f2- | sed -E 's/[[:space:]]+\#.*//'); echo "$${m:-local[2]}")
IMAGE_TAG_DOCKER = $$(t=$$(grep -s '^VNSTOCK_IMAGE_TAG=' .env | cut -d= -f2- | sed -E 's/[[:space:]]+\#.*//'); echo "$${t:-dev}")
SEED_DIR ?= data/seed
SPARK_ENTRY := /opt/venv/lib/python3.12/site-packages/vnstock_batch/jobs/__main__.py
MONGO_URI_DOCKER = mongodb://$${MONGO_ROOT_USER:-root}:$$(grep '^MONGO_ROOT_PASSWORD=' .env | cut -d= -f2-)@mongo:27017/?authSource=admin

init: topics ## Lần đầu sau khi up: topic Kafka (Kibana: make kibana)

kibana: ## Data view + dashboard Kibana (cần profile search đang chạy)
	uv run python infra/kibana/kibana_setup.py --kibana http://localhost:$${KIBANA_PORT:-5601}

spark-job: ## Job Spark 1 lần như Airflow: make spark-job J=bars ARGS="--since 2000-01-01"
	docker run --rm --memory $(JOB_MEM) --network $(NETWORK) --env-file .env -e VNSTOCK_ENV=$${VNSTOCK_ENV:-dev} -e MONGO_URI="$(MONGO_URI_DOCKER)" \
	  vnstock/spark:$(IMAGE_TAG_DOCKER) spark-submit --master "$(SPARK_MASTER_DOCKER)" --driver-memory $(JOB_DRIVER_MEM) $(SPARK_ENTRY) $(J) $(ARGS)

batch-job: ## Job Python 1 lần (không JVM): make batch-job J=corp_events
	$(COMPOSE) --profile all run --rm --no-deps news-processor python -m vnstock_batch.jobs $(J) $(ARGS)

smoke: ## Kiểm nhanh stack đang chạy: API health + xếp hạng
	@curl -fs localhost:$${API_PORT:-8000}/api/v1/health | python3 -m json.tool
	@curl -fs -H "X-API-Key: $$(grep '^API_KEY=' .env | cut -d= -f2-)" "localhost:$${API_PORT:-8000}/api/v1/rankings/gainers?limit=3" | python3 -m json.tool | head -30

mem: ## RAM: VM Docker (tổng/còn trống) + từng container vnstock, lớn nhất trước
	@docker run --rm --entrypoint free $${MONGO_IMAGE:-mongo:9.0.8} -m | awk 'NR<=2{print "VM Docker (MB)  " $$0}'
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=$(PROJECT)); \
	  if [ -n "$$ids" ]; then docker stats --no-stream --format '{{.MemUsage}}\t{{.Name}}' $$ids | sort -h -r; \
	  else echo "(không có container $(PROJECT) nào đang chạy)"; fi

SEED_DBS := serving_batch app    # không admin (hash mật khẩu), không ops/serving_rt

mongo-dump: ## (máy có dữ liệu, vd máy chủ prod) $(SEED_DBS) → $(SEED_DIR)/<db>.archive.gz (rồi dvc add + make data-push)
	@mkdir -p $(SEED_DIR)
	@for db in $(SEED_DBS); do \
	  $(COMPOSE) --profile store exec -T mongo mongodump --uri="$(MONGO_URI_DOCKER)" --db=$$db --gzip --archive \
	    > $(SEED_DIR)/$$db.archive.gz.part && mv $(SEED_DIR)/$$db.archive.gz.part $(SEED_DIR)/$$db.archive.gz || exit 1; \
	done; ls -lh $(SEED_DIR)

seed-da: ## (DA) Nạp $(SEED_DBS) từ $(SEED_DIR) vào Mongo local (--drop collection trùng tên): make data-pull && make seed-da
	@for db in $(SEED_DBS); do \
	  test -s $(SEED_DIR)/$$db.archive.gz || { echo "Thiếu $(SEED_DIR)/$$db.archive.gz — make data-pull (hoặc make mongo-dump trên máy có dữ liệu)"; exit 1; }; \
	  $(COMPOSE) --profile store exec -T mongo mongorestore --uri="$(MONGO_URI_DOCKER)" --gzip --archive --drop \
	    < $(SEED_DIR)/$$db.archive.gz || exit 1; \
	done

check-compose: ## Mọi service có giới hạn RAM + profile (CI chạy lệnh này)
	@docker compose --env-file .env.example --profile all --profile jobs --profile staging --profile staging-tunnel --profile staging-quick config --format json | python3 infra/scripts/check_compose.py

##@ Staging (docs/runbook/staging-demo.md) — nhánh staging, worktree riêng, project vnstock-staging, secret .env.staging
STG_ENV ?= .env.staging
STG_DIR := data/staging
STG_PROJECT := vnstock-staging
STG := $(COMPOSE) -p $(STG_PROJECT) --env-file .env --env-file $(STG_ENV)
STG_PROFILES ?= bus store lake speed serving ml staging
STG_ALL := --profile all --profile staging --profile staging-tunnel --profile staging-quick
STG_WT ?= $(abspath $(CURDIR)/../$(notdir $(CURDIR))-staging)
# thư mục chỉ dùng khi phát triển, không đưa lên nhánh staging (ADR-0012)
STG_EXCLUDE ?= docs notebooks poc
.PHONY: stop-main stop-stg stg-worktree stg-release stg-lake stg-snapshot stg-check stg-init stg-up stg-tunnel stg-tunnel-off \
        stg-quick stg-quick-off \
        stg-down stg-reset stg-ps stg-logs stg-mem

stop-main:
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=vnstock); \
	  [ -z "$$ids" ] || { echo "→ dừng project vnstock (VM 8 GB: một project mỗi lúc)"; docker stop $$ids >/dev/null; }

stop-stg:
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=$(STG_PROJECT)); \
	  [ -z "$$ids" ] || { echo "→ dừng project $(STG_PROJECT)"; docker stop $$ids >/dev/null; }

stg-worktree: ## (máy dev, 1 lần) worktree nhánh staging ở ../<repo>-staging, dùng chung .env* và data/{staging,seed}
	@git fetch -q origin staging
	@test -d "$(STG_WT)" || git worktree add "$(STG_WT)" -B staging origin/staging
	@mkdir -p $(STG_DIR) $(SEED_DIR) "$(STG_WT)/data"
	@for f in .env $(STG_ENV) $(STG_DIR) $(SEED_DIR); do \
	  [ -e "$(STG_WT)/$$f" ] || ln -s "$(CURDIR)/$$f" "$(STG_WT)/$$f"; done
	@git -C "$(STG_WT)" status -sb | head -1; echo "→ cd $(STG_WT) && make stg-init && make stg-up"

stg-release: ## staging = origin/main bỏ STG_EXCLUDE: docs, notebooks, poc (commit release, fast-forward, không force) [TAG=demo-YYYYMMDD]
	@STG_EXCLUDE="$(STG_EXCLUDE)" bash infra/scripts/stg-release.sh $(TAG)
	@[ ! -d "$(STG_WT)" ] || git -C "$(STG_WT)" pull -q --ff-only origin staging

stg-snapshot: stop-stg ## (máy dev, project vnstock có lake) chụp bars_1d 4 năm + sector_map + 1 phiên tick → data/staging
	@mkdir -p $(STG_DIR)
	$(COMPOSE) --profile lake up -d --wait namenode datanode
	$(COMPOSE) --profile all --profile jobs run --rm --no-deps --build staging-data \
	  python -m vnstock_batch.staging snapshot --out /snapshot $(ARGS)

stg-check:
	@test -f $(STG_ENV) || { echo "Thiếu $(STG_ENV): cp .env.staging.example $(STG_ENV) rồi đổi mọi change-me"; exit 1; }
	@! grep -q '=change-me' $(STG_ENV) || { echo "$(STG_ENV) còn change-me"; exit 1; }
	@test -s $(STG_DIR)/ticks.parquet || { echo "Thiếu $(STG_DIR) — make stg-snapshot (ở máy dev)"; exit 1; }
	@for db in $(SEED_DBS); do test -s $(SEED_DIR)/$$db.archive.gz || \
	  { echo "Thiếu $(SEED_DIR)/$$db.archive.gz — make mongo-dump (hoặc make data-pull)"; exit 1; }; done
	@b=$$(git rev-parse --abbrev-ref HEAD); [ "$$b" = staging ] || \
	  echo "⚠ đang ở nhánh $$b — bản demo chạy từ worktree nhánh staging (make stg-worktree)"

stg-init: stg-check stop-main ## (1 lần) nạp Mongo + lake staging từ snapshot (train + predict trở lại ở M5, ADR-0013)
	$(STG) --profile store --profile lake --profile ml up -d --build --wait mongo namenode datanode mlflow
	@for db in $(SEED_DBS); do \
	  $(STG) --profile store exec -T mongo mongorestore --uri="$(MONGO_URI_DOCKER)" --gzip --archive --drop --quiet \
	    < $(SEED_DIR)/$$db.archive.gz || exit 1; done
	$(STG) --profile all --profile jobs run --rm --no-deps --build staging-data \
	  python -m vnstock_batch.staging restore --src /snapshot

stg-up: stg-check stop-main ## Bật staging: Kafka, streaming, cảnh báo, API, Streamlit, MLflow + phát lại phiên đã chụp
	$(STG) --profile bus up -d --wait kafka
	COMPOSE_PROJECT_NAME=$(STG_PROJECT) $(MAKE) -s topics
	@$(MAKE) -s stg-lake
	$(STG) $(call profile_flags,$(STG_PROFILES)) up -d --build
	@echo "App http://localhost:$${APP_PORT:-8501} · MLflow http://localhost:$${MLFLOW_PORT:-5000} · make stg-tunnel"

STG_NN = $(STG) --profile lake exec -T namenode hdfs dfsadmin
stg-lake: ## HDFS staging sẵn sàng: chờ namenode rời safe mode; 30 s chưa có datanode nào thì restart datanode
	$(STG) --profile lake up -d namenode datanode
	@ok=; for i in $$(seq 1 60); do \
	  if $(STG_NN) -safemode get 2>/dev/null | grep -q OFF; then ok=1; break; fi; \
	  if [ $$i -eq 6 ] && $(STG_NN) -report -live 2>/dev/null | grep -q 'Live datanodes (0)'; then \
	    echo "→ namenode ở safe mode, chưa datanode nào đăng ký: restart datanode"; $(STG) --profile lake restart datanode; fi; \
	  sleep 5; done; \
	[ -n "$$ok" ] || { echo "namenode vẫn ở safe mode sau 5 phút — make stg-logs S=namenode"; exit 1; }
	@for i in $$(seq 1 12); do \
	  [ "$$(docker inspect -f '{{.State.Health.Status}}' $(STG_PROJECT)-namenode-1)" = healthy ] && break; sleep 5; done
	@echo "HDFS staging sẵn sàng (safe mode OFF)"

stg-tunnel: ## Mở đường vào qua Cloudflare tunnel (hostname + Access cấu hình trên dashboard Zero Trust)
	@grep -qE '^CLOUDFLARE_TUNNEL_TOKEN=.+' $(STG_ENV) || { echo "Chưa có CLOUDFLARE_TUNNEL_TOKEN trong $(STG_ENV) — docs/runbook/staging-access.md"; exit 1; }
	$(STG) --profile staging-tunnel up -d tunnel-named
	@for i in $$(seq 1 20); do $(STG) --profile staging-tunnel logs tunnel-named 2>&1 | grep -q 'Registered tunnel connection' && break; sleep 2; done
	@$(STG) --profile staging-tunnel logs tunnel-named 2>&1 | python3 infra/scripts/tunnel_routes.py $(STG_ENV)

stg-tunnel-off: ## Đóng đường vào (dừng connector; hostname báo lỗi cho tới khi stg-tunnel lại)
	$(STG) --profile staging-tunnel stop tunnel-named

stg-quick: ## Quick tunnel (không cần tên miền): in link *.trycloudflare.com CÔNG KHAI cho Streamlit + MLflow
	$(STG) --profile staging-quick up -d tunnel-quick-app tunnel-quick-mlflow
	@# Chỉ đọc log từ lần khởi động hiện tại: stop/start giữ log cũ, link cũ (đã chết) vẫn nằm trong đó.
	@for s in tunnel-quick-app tunnel-quick-mlflow; do u=""; \
	  since=$$(docker inspect -f '{{.State.StartedAt}}' $(STG_PROJECT)-$$s-1); \
	  for i in $$(seq 1 20); do \
	  u=$$($(STG) --profile staging-quick logs --since "$$since" $$s 2>&1 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1); \
	  [ -n "$$u" ] && break; sleep 2; done; echo "$$s: $${u:-chưa có link — make stg-logs S=$$s}"; done
	@grep -qE '^MLFLOW_ALLOWED_HOSTS=[^#]*trycloudflare' $(STG_ENV) || \
	  echo "! MLflow trả 403 qua link này: đặt MLFLOW_ALLOWED_HOSTS=*.trycloudflare.com trong $(STG_ENV) rồi make stg-up"
	@echo "⚠ link công khai, không có Cloudflare Access — tắt bằng make stg-quick-off sau buổi demo"

stg-quick-off: ## Tắt quick tunnel (link cũ chết luôn; bật lại sẽ ra link mới)
	$(STG) --profile staging-quick stop tunnel-quick-app tunnel-quick-mlflow

stg-down: ## Dừng staging (giữ volume — stg-up lại không cần init)
	$(STG) $(STG_ALL) stop

stg-reset: ## XOÁ volume project staging (Mongo/HDFS/MLflow staging) — rồi stg-init lại
	$(STG) $(STG_ALL) --profile jobs down -v

stg-ps: ## Trạng thái staging
	$(STG) $(STG_ALL) ps

stg-logs: ## Log 1 service staging: make stg-logs S=tick-replay
	$(STG) $(STG_ALL) logs -f --tail 100 $(S)

stg-mem: ## RAM project staging
	@$(MAKE) -s mem PROJECT=$(STG_PROJECT)

##@ Dữ liệu & ML
.PHONY: data-store data-pull data-push airflow-password airflow-check
# Remote DVC = MinIO (profile dvc). Key S3 lấy từ MINIO_ROOT_* trong .env; máy trỏ server khác thì đặt
# endpointurl/access_key_id/secret_access_key bằng `dvc remote modify --local team …` (đè biến môi trường này).
env_val = $$(grep -s '^$(1)=' .env | cut -d= -f2- | sed -E 's/[[:space:]]+\#.*//')
DVC = AWS_ACCESS_KEY_ID="$(call env_val,MINIO_ROOT_USER)" AWS_SECRET_ACCESS_KEY="$(call env_val,MINIO_ROOT_PASSWORD)" \
	uv run --with "dvc[s3]" dvc
data-store: ## Bật MinIO (remote DVC, profile dvc) và tạo bucket vnstock-dvc
	$(COMPOSE) --profile dvc up -d minio minio-init
	@$(COMPOSE) --profile dvc wait minio-init >/dev/null && echo "MinIO sẵn sàng: S3 localhost:$${MINIO_PORT:-9010}, console localhost:$${MINIO_CONSOLE_PORT:-9011}"

data-pull: ## Kéo dataset (DVC) về máy (cần MinIO: make data-store)
	$(DVC) pull

data-push: ## Đẩy dataset đã `dvc add` lên remote chung (MinIO)
	$(DVC) push

# Bản kéo DNSE cho nguồn dnse_crawl (máy DS): crawler REST của v1 (poc/, không có trên nhánh staging) ghi CSV vào
# CRAWL_DIR (chạy lại thì chỉ tải phần thiếu), rồi vnstock_ml.data.crawl_export xuất data/interim/dnse_bars_1d_*.parquet.
CRAWL_DIR ?= data/raw/dnse
CRAWL_FROM ?= 2012-03-01
CRAWLER = export DNSE_API_KEY="$(call env_val,DNSE_API_KEY)" DNSE_API_SECRET="$(call env_val,DNSE_API_SECRET)" \
	DATA_DIR="$(CURDIR)/$(CRAWL_DIR)" && cd poc/vnstock-data-stack-1.0.0 && uv run -q --no-project --with "dnse-sdk-openapi==2.4.1" --with "urllib3>=2.2,<3" --with "websockets>=13,<16" \
	--with "msgpack>=1.0,<2" --with certifi --with tzdata python -m dnse_crawl.rest --env /dev/null
.PHONY: ml-crawl
ml-crawl: ## (DS) Kéo nến 1D cổ phiếu + chỉ số từ DNSE REST (~15 phút) → data/interim/dnse_bars_1d_{stock,index}.parquet
	$(CRAWLER) instruments
	$(CRAWLER) index-history --from 2000-07-28
	$(CRAWLER) ohlc --all --resolution 1D --from $(CRAWL_FROM)
	uv run python -m vnstock_ml.data.crawl_export --crawl $(CRAWL_DIR) --out data/interim
	@echo "→ dvc add data/interim/dnse_bars_1d_stock.parquet data/interim/dnse_bars_1d_index.parquet $(CRAWL_DIR)/instruments.csv && make data-push"

airflow-password: ## In mật khẩu admin Airflow (sinh lần đầu)
	$(COMPOSE) --profile orchestration exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated

airflow-check: ## Nạp mọi DAG trong container Airflow (DagBag): lỗi import, pool, task
	$(COMPOSE) --profile orchestration exec -T airflow python - < pipelines/orchestration/check_dags.py

.PHONY: help
help:
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage: make \033[36m<target>\033[0m\n"} \
	  /^[a-zA-Z0-9_%-]+:.*?##/ { printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2 } \
	  /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@printf "\n\033[1mRole presets\033[0m (make up-<role>: dừng service ngoài role rồi bật role)\n"
	@$(foreach r,$(ROLES),printf "  %-16s %s\n" up-$(r) "$(ROLE_$(r))";)
