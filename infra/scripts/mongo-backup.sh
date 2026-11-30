#!/usr/bin/env bash
# Backup Mongo hằng ngày (PRD-09 / T-503).
#   - mongodump --gzip --archive ra /backups/<db>-YYYYmmdd-HHMM.archive.gz, giữ BACKUP_KEEP bản mới nhất.
#   - Chạy lúc BACKUP_AT (giờ TZ). Khi khởi động: nếu bản mới nhất cũ hơn 26 giờ thì chạy bù ngay.
#   - Kết quả lần chạy gần nhất ghi vào /backups/last_status (ok|failed, thời gian, file, dung lượng).
#   - Chạy tay:  docker compose run --rm mongo-backup now
# Khôi phục: xem README (mục Backup & khôi phục).
set -uo pipefail

DIR=/backups
DB=${BACKUP_DB:-market}
KEEP=${BACKUP_KEEP:-7}
AT=${BACKUP_AT:-02:00}
STALE_S=$((26 * 3600))

log() { echo "$(date '+%F %T') [mongo-backup] $*"; }

run() {
  local f="$DIR/$DB-$(date +%Y%m%d-%H%M).archive.gz" t0=$SECONDS
  if mongodump --uri="$MONGO_URI" --db="$DB" --gzip --archive="$f.part" --quiet; then
    mv "$f.part" "$f"
    local size; size=$(du -h "$f" | cut -f1)
    log "ok $f ($size, $((SECONDS - t0))s)"
    echo "ok $(date -Iseconds) $(basename "$f") $size" > "$DIR/last_status"
    ls -1t "$DIR/$DB"-*.archive.gz | tail -n +$((KEEP + 1)) | while read -r old; do
      rm -f "$old" && log "xoá bản cũ $(basename "$old")"
    done
  else
    rm -f "$f.part"
    log "FAILED"
    echo "failed $(date -Iseconds)" > "$DIR/last_status"
    return 1
  fi
}

if [ "${1:-}" = "now" ]; then run; exit $?; fi

log "lịch: mỗi ngày $AT ($TZ), giữ $KEEP bản, db=$DB"
while true; do
  latest=$(ls -1t "$DIR/$DB"-*.archive.gz 2>/dev/null | head -1)
  if [ -z "$latest" ] || [ $(( $(date +%s) - $(stat -c %Y "$latest") )) -gt $STALE_S ]; then
    log "bản mới nhất quá 26h hoặc chưa có → chạy bù"
    run || true
  fi
  now=$(date +%s)
  next=$(date -d "today $AT" +%s)
  [ "$next" -le "$now" ] && next=$(date -d "tomorrow $AT" +%s)
  sleep $((next - now))
  run || true
done
