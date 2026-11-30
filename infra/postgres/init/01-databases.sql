-- Postgres dùng chung cho metadata: Airflow + MLflow (mỗi hệ 1 database riêng).
-- Chạy 1 lần khi volume rỗng (docker-entrypoint-initdb.d).
CREATE DATABASE airflow;
CREATE DATABASE mlflow;
