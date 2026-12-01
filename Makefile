# VNStock — lệnh chuẩn cho cả team. `make help` để xem.
SHELL := /bin/bash
.DEFAULT_GOAL := help
COMPOSE := docker compose
PROFILES ?=
PROJECT ?= vnstock

# Preset theo role cho VM Docker 8 GB (đo thật, docs/team/working-agreement.md §2). `make up-<role>` DỪNG các
# service vnstock ngoài role rồi bật role đó; muốn cộng thêm: make up PROFILES="…".
# Profile: bus=Kafka · store=Mongo · lake=HDFS · spark-cluster=Spark standalone (team server) · ingest · batch
#          speed (streaming, alert-engine, notifier) · serving (API, Streamlit) · search (ES, Kibana, es-sink)
#          orchestration (Airflow + Postgres) · ml (MLflow)
ROLE_de-ingest  := bus store lake ingest batch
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
	uv run pytest -m "not integration"

contracts: ## Validate contracts/ (schema + tham chiếu chéo)
	uv run vnstock-contracts validate

catalog: ## Sinh lại docs/02-data-layer/data-catalog.md từ contracts/
	uv run vnstock-contracts catalog > docs/02-data-layer/data-catalog.md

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
	@$(MAKE) -s stop-demo
	$(COMPOSE) $(call profile_flags,$(ROLE_$*)) up -d --build

load-mode: up-load ## Nạp dữ liệu lớn (history, backfill-v1): chỉ Kafka, Mongo, HDFS, sink — dừng ES/Kibana/streaming/serving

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

job: ## Chạy job 1 lần: make job J=sector-loader | ml-predict
	$(COMPOSE) --profile all --profile jobs run --rm $(J)

topics: ## Tạo Kafka topic theo contracts/topics.yaml
	uv run python infra/scripts/create_topics.py

##@ Vận hành stack vnstock
.PHONY: init kibana spark-job batch-job backfill-v1 smoke mem check-compose mongo-dump seed-da
NETWORK ?= vnstock_default
JOB_MEM ?= 2g
# local mode: heap JVM + Python worker (ghi Mongo) phải vừa JOB_MEM — bars toàn lịch sử (3,5 triệu nến): 161 s
JOB_DRIVER_MEM ?= 1g
# Spark local trong container job (laptop); team server đặt SPARK_MASTER=spark://spark-master:7077 trong .env
SPARK_MASTER_DOCKER = $$(m=$$(grep -s '^SPARK_MASTER=' .env | cut -d= -f2-); echo "$${m:-local[2]}")
SEED_DIR ?= data/seed
SPARK_ENTRY := /opt/venv/lib/python3.12/site-packages/vnstock_batch/jobs/__main__.py
MONGO_URI_DOCKER = mongodb://$${MONGO_ROOT_USER:-root}:$$(grep '^MONGO_ROOT_PASSWORD=' .env | cut -d= -f2-)@mongo:27017/?authSource=admin

init: topics ## Lần đầu sau khi up: topic Kafka (Kibana: make kibana)

kibana: ## Data view + dashboard Kibana (cần profile search đang chạy)
	uv run python infra/kibana/kibana_setup.py --kibana http://localhost:$${KIBANA_PORT:-5601}

spark-job: ## Job Spark 1 lần như Airflow: make spark-job J=bars ARGS="--since 2000-01-01"
	docker run --rm --memory $(JOB_MEM) --network $(NETWORK) --env-file .env -e VNSTOCK_ENV=$${VNSTOCK_ENV:-dev} -e MONGO_URI="$(MONGO_URI_DOCKER)" \
	  vnstock/spark:dev spark-submit --master "$(SPARK_MASTER_DOCKER)" --driver-memory $(JOB_DRIVER_MEM) $(SPARK_ENTRY) $(J) $(ARGS)

batch-job: ## Job Python 1 lần (không JVM): make batch-job J=corp_events
	$(COMPOSE) --profile all run --rm --no-deps news-processor python -m vnstock_batch.jobs $(J) $(ARGS)

backfill-v1: ## Phát lại master v1 (bản copy hdfs dfs -get): make backfill-v1 DIR=/duong/dan/master
	$(COMPOSE) --profile all run --rm --no-deps -v $(DIR):/v1master:ro rest-ingest \
	  python -m vnstock_ingestion.backfill_v1 --dir /v1master tick quote index foreign expected session news

smoke: ## Kiểm nhanh stack đang chạy: API health + xếp hạng
	@curl -fs localhost:$${API_PORT:-8000}/api/v1/health | python3 -m json.tool
	@curl -fs -H "X-API-Key: $$(grep '^API_KEY=' .env | cut -d= -f2-)" "localhost:$${API_PORT:-8000}/api/v1/rankings/gainers?limit=3" | python3 -m json.tool | head -30

mem: ## RAM: VM Docker (tổng/còn trống) + từng container vnstock, lớn nhất trước
	@docker run --rm --entrypoint free $${MONGO_IMAGE:-mongo:9.0.8} -m | awk 'NR<=2{print "VM Docker (MB)  " $$0}'
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=$(PROJECT)); \
	  if [ -n "$$ids" ]; then docker stats --no-stream --format '{{.MemUsage}}\t{{.Name}}' $$ids | sort -h -r; \
	  else echo "(không có container $(PROJECT) nào đang chạy)"; fi

SEED_DBS := serving_batch app    # không admin (hash mật khẩu), không ops/serving_rt

mongo-dump: ## (máy có dữ liệu, vd team server) $(SEED_DBS) → $(SEED_DIR)/<db>.archive.gz (rồi dvc add + make data-push)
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
	@docker compose --env-file .env.example --profile all --profile jobs --profile demo --profile demo-tunnel --profile demo-share config --format json | python3 infra/scripts/check_compose.py

##@ Demo / staging (docs/team/demo-staging.md) — project riêng vnstock-demo, secret riêng .env.demo
DEMO_ENV ?= .env.demo
DEMO_DIR := data/demo
DEMO := $(COMPOSE) -p vnstock-demo --env-file .env --env-file $(DEMO_ENV)
DEMO_PROFILES ?= bus store lake speed serving ml demo
.PHONY: stop-main stop-demo demo-snapshot demo-check demo-init demo-up demo-tunnel demo-tailscale demo-tailscale-off \
        demo-share demo-down demo-reset \
        demo-ps demo-logs demo-mem

stop-main:
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=vnstock); \
	  [ -z "$$ids" ] || { echo "→ dừng stack vnstock (VM 8 GB: một project mỗi lúc)"; docker stop $$ids >/dev/null; }

stop-demo:
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=vnstock-demo); \
	  [ -z "$$ids" ] || { echo "→ dừng project vnstock-demo"; docker stop $$ids >/dev/null; }

demo-snapshot: stop-demo ## (stack vnstock, có lake) chụp bars_1d 4 năm + sector_map + 1 phiên tick → data/demo
	@mkdir -p $(DEMO_DIR)
	$(COMPOSE) --profile lake up -d --wait namenode datanode
	$(COMPOSE) --profile all --profile jobs run --rm --no-deps --build demo-data \
	  python -m vnstock_batch.demo snapshot --out /demo $(ARGS)

demo-check:
	@test -f $(DEMO_ENV) || { echo "Thiếu $(DEMO_ENV): cp .env.demo.example $(DEMO_ENV) rồi đổi mọi change-me"; exit 1; }
	@! grep -q '=change-me' $(DEMO_ENV) || { echo "$(DEMO_ENV) còn change-me"; exit 1; }
	@test -s $(DEMO_DIR)/ticks.parquet || { echo "Thiếu $(DEMO_DIR) — make demo-snapshot"; exit 1; }
	@for db in $(SEED_DBS); do test -s $(SEED_DIR)/$$db.archive.gz || \
	  { echo "Thiếu $(SEED_DIR)/$$db.archive.gz — make mongo-dump (hoặc make data-pull)"; exit 1; }; done

demo-init: demo-check stop-main ## (1 lần) nạp Mongo + lake demo từ snapshot, train + predict lên MLflow demo
	$(DEMO) --profile store --profile lake --profile ml up -d --build --wait mongo namenode datanode mlflow
	@for db in $(SEED_DBS); do \
	  $(DEMO) --profile store exec -T mongo mongorestore --uri="$(MONGO_URI_DOCKER)" --gzip --archive --drop --quiet \
	    < $(SEED_DIR)/$$db.archive.gz || exit 1; done
	$(DEMO) --profile all --profile jobs run --rm --no-deps --build demo-data python -m vnstock_batch.demo restore --src /demo
	$(DEMO) --profile all --profile jobs run --rm --no-deps --build ml-train
	$(DEMO) --profile all --profile jobs run --rm --no-deps ml-predict python -m vnstock_ml.predict --no-kafka

demo-up: demo-check stop-main ## Bật demo: Kafka, streaming, cảnh báo, API, Streamlit, MLflow + phát lại phiên đã chụp
	$(DEMO) --profile bus up -d --wait kafka
	COMPOSE_PROJECT_NAME=vnstock-demo $(MAKE) -s topics
	$(DEMO) $(call profile_flags,$(DEMO_PROFILES)) up -d --build
	@echo "App http://localhost:$${APP_PORT:-8501} · MLflow http://localhost:$${MLFLOW_PORT:-5000} · make demo-tunnel | demo-share"

demo-tunnel: ## Cloudflare named tunnel (CLOUDFLARE_TUNNEL_TOKEN trong .env.demo) — app/mlflow/ssh theo hostname
	@grep -qE '^CLOUDFLARE_TUNNEL_TOKEN=.+' $(DEMO_ENV) || { echo "Chưa có CLOUDFLARE_TUNNEL_TOKEN trong $(DEMO_ENV)"; exit 1; }
	$(DEMO) --profile demo-tunnel up -d tunnel-named
	@sleep 5; $(DEMO) --profile demo-tunnel logs tunnel-named | grep -E "Registered tunnel connection|ERR" | tail -4

TAILSCALE ?= $(shell command -v tailscale 2>/dev/null || echo /Applications/Tailscale.app/Contents/MacOS/Tailscale)

demo-tailscale: ## Không có tên miền: Streamlit (https://<máy>.<tailnet>.ts.net) + MLflow (:5000) chỉ cho máy trong tailnet
	@test -x "$(TAILSCALE)" || { echo "Chưa cài Tailscale (https://tailscale.com/download) hoặc đặt TAILSCALE=<đường dẫn CLI>"; exit 1; }
	@$(TAILSCALE) status >/dev/null || { echo "Tailscale chưa đăng nhập/kết nối — mở app Tailscale"; exit 1; }
	$(TAILSCALE) serve --bg --https=443 http://127.0.0.1:$${APP_PORT:-8501}
	$(TAILSCALE) serve --bg --https=5000 http://127.0.0.1:$${MLFLOW_PORT:-5000}
	@$(TAILSCALE) serve status
	@host=$$($(TAILSCALE) status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))'); \
	  grep -q "^MLFLOW_ALLOWED_HOSTS=.*$$host" $(DEMO_ENV) || \
	  echo "→ đặt MLFLOW_ALLOWED_HOSTS=$$host:* trong $(DEMO_ENV) rồi make demo-up (MLflow chặn Host lạ)"

demo-tailscale-off: ## Gỡ mọi cấu hình tailscale serve (sau buổi demo)
	$(TAILSCALE) serve reset

demo-share: ## Không có tên miền, người xem ngoài tailnet: link *.trycloudflare.com công khai, chỉ cho Streamlit
	$(DEMO) --profile store --profile serving --profile demo-share up -d tunnel-quick
	@sleep 5; $(DEMO) --profile demo-share logs tunnel-quick | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1

demo-down: ## Dừng project demo (giữ volume — demo-up lại không cần init)
	$(DEMO) --profile all --profile demo --profile demo-tunnel --profile demo-share stop

demo-reset: ## XOÁ volume project demo (Mongo/HDFS/MLflow demo) — rồi demo-init lại
	$(DEMO) --profile all --profile jobs --profile demo --profile demo-tunnel --profile demo-share down -v

demo-ps: ## Trạng thái project demo
	$(DEMO) --profile all --profile demo --profile demo-tunnel --profile demo-share ps

demo-logs: ## Log 1 service demo: make demo-logs S=tick-replay
	$(DEMO) --profile all --profile demo --profile demo-tunnel logs -f --tail 100 $(S)

demo-mem: ## RAM project demo
	@$(MAKE) -s mem PROJECT=vnstock-demo

##@ Dữ liệu & ML
.PHONY: data-pull data-push airflow-password
data-pull: ## Kéo dataset (DVC) về máy
	uv run --with "dvc[gdrive]" dvc pull

data-push: ## Đẩy dataset đã `dvc add` lên remote chung
	uv run --with "dvc[gdrive]" dvc push

airflow-password: ## In mật khẩu admin Airflow (sinh lần đầu)
	$(COMPOSE) --profile orchestration exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated

.PHONY: help
help:
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage: make \033[36m<target>\033[0m\n"} \
	  /^[a-zA-Z0-9_%-]+:.*?##/ { printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2 } \
	  /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@printf "\n\033[1mRole presets\033[0m (make up-<role>: dừng service ngoài role rồi bật role)\n"
	@$(foreach r,$(ROLES),printf "  %-16s %s\n" up-$(r) "$(ROLE_$(r))";)
