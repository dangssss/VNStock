# VNStock — lệnh chuẩn cho cả team. `make help` để xem.
SHELL := /bin/bash
.DEFAULT_GOAL := help
COMPOSE := docker compose
PROFILES ?=

# Mỗi role chỉ bật phần mình cần (RAM laptop 8 GB). Kafka + Mongo luôn chạy.
ROLE_de-ingest := ingest search
ROLE_de-lake   := lake batch search orchestration
ROLE_de-speed  := lake speed serving
ROLE_da        := search serving
ROLE_ds        := lake ml
ROLE_all       := all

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
.PHONY: up-core up-de-ingest up-de-lake up-de-speed up-da up-ds up-all up down ps logs build job share topics
up-core: ## Chỉ Kafka + Mongo
	$(COMPOSE) up -d

up-de-ingest up-de-lake up-de-speed up-da up-ds up-all: up-%:
	$(COMPOSE) $(call profile_flags,$(ROLE_$*)) up -d --build

up: ## Profile tuỳ chọn: make up PROFILES="lake ml"
	$(COMPOSE) $(call profile_flags,$(PROFILES)) up -d --build

down: ## Dừng mọi container (giữ volume)
	$(COMPOSE) --profile all --profile jobs --profile share down

ps: ## Trạng thái container
	$(COMPOSE) --profile all ps

logs: ## Log 1 service: make logs S=producer-dnse
	$(COMPOSE) --profile all logs -f --tail=200 $(S)

build: ## Build lại image: make build S=api
	$(COMPOSE) --profile all --profile jobs build $(S)

job: ## Chạy job 1 lần: make job J=sector-loader | ml-predict
	$(COMPOSE) --profile jobs --profile lake --profile ml run --rm $(J)

share: ## Mở link HTTPS demo cho team (Cloudflare quick tunnel)
	$(COMPOSE) --profile serving --profile share up -d tunnel
	@sleep 5; $(COMPOSE) --profile share logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1

topics: ## Tạo Kafka topic theo contracts/topics.yaml
	uv run python infra/scripts/create_topics.py

##@ Vận hành stack vnstock
.PHONY: init kibana spark-job batch-job backfill-v1 smoke mem check-compose
NETWORK ?= vnstock_default
JOB_MEM ?= 2g
SPARK_ENTRY := /opt/venv/lib/python3.12/site-packages/vnstock_batch/jobs/__main__.py
MONGO_URI_DOCKER = mongodb://$${MONGO_ROOT_USER:-root}:$$(grep '^MONGO_ROOT_PASSWORD=' .env | cut -d= -f2-)@mongo:27017/?authSource=admin

init: topics ## Lần đầu sau khi up: topic Kafka (Kibana: make kibana)

kibana: ## Data view + dashboard Kibana (cần profile search đang chạy)
	uv run python infra/kibana/kibana_setup.py --kibana http://localhost:$${KIBANA_PORT:-5601}

spark-job: ## Job Spark 1 lần như Airflow: make spark-job J=bars ARGS="--since 2000-01-01"
	docker run --rm --memory $(JOB_MEM) --network $(NETWORK) --env-file .env -e VNSTOCK_ENV=$${VNSTOCK_ENV:-dev} -e MONGO_URI="$(MONGO_URI_DOCKER)" \
	  vnstock/spark:dev spark-submit --master spark://spark-master:7077 --driver-memory 1g $(SPARK_ENTRY) $(J) $(ARGS)

batch-job: ## Job Python 1 lần (không JVM): make batch-job J=corp_events
	$(COMPOSE) --profile all run --rm --no-deps news-processor python -m vnstock_batch.jobs $(J) $(ARGS)

backfill-v1: ## Phát lại master v1 (bản copy hdfs dfs -get): make backfill-v1 DIR=/duong/dan/master
	$(COMPOSE) --profile ingest run --rm --no-deps -v $(DIR):/v1master:ro rest-ingest \
	  python -m vnstock_ingestion.backfill_v1 --dir /v1master tick quote index foreign expected session news

smoke: ## Kiểm nhanh stack đang chạy: API health + xếp hạng
	@curl -fs localhost:$${API_PORT:-8000}/api/v1/health | python3 -m json.tool
	@curl -fs -H "X-API-Key: $$(grep '^API_KEY=' .env | cut -d= -f2-)" "localhost:$${API_PORT:-8000}/api/v1/rankings/gainers?limit=3" | python3 -m json.tool | head -30

mem: ## RAM: VM Docker (tổng/còn trống) + từng container vnstock, lớn nhất trước
	@docker run --rm --entrypoint free $${MONGO_IMAGE:-mongo:9.0.8} -m | awk 'NR<=2{print "VM Docker (MB)  " $$0}'
	@ids=$$(docker ps -q --filter label=com.docker.compose.project=vnstock); \
	  if [ -n "$$ids" ]; then docker stats --no-stream --format '{{.MemUsage}}\t{{.Name}}' $$ids | sort -h -r; \
	  else echo "(không có container vnstock nào đang chạy)"; fi

check-compose: ## Mọi service có giới hạn RAM + profile (CI chạy lệnh này)
	@docker compose --env-file .env.example --profile all --profile jobs --profile share config --format json | python3 infra/scripts/check_compose.py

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
	@printf "\n\033[1mRole presets\033[0m (make up-<role>)\n"
	@printf "  %-16s %s\n" up-de-ingest "$(ROLE_de-ingest)" up-de-lake "$(ROLE_de-lake)" up-de-speed "$(ROLE_de-speed)" \
	  up-da "$(ROLE_da)" up-ds "$(ROLE_ds)" up-all "$(ROLE_all)"
