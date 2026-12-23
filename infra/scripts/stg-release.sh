#!/usr/bin/env bash
# Đưa nhánh staging lên origin/main, bỏ các thư mục chỉ dùng khi phát triển (ADR-0012, sửa đổi 21/12/2026).
#
# staging = một commit release có cây = cây của origin/main trừ STG_EXCLUDE, cha duy nhất là origin/staging (nhánh bắt
# buộc lịch sử tuyến tính: cấm merge commit). Push luôn là fast-forward, không bao giờ force; SHA main ghi trong message
# và trailer `Main-Commit:`. Cây không đổi thì không tạo commit.
#
#   infra/scripts/stg-release.sh [TAG]        # TAG=demo-YYYYMMDD: gắn tag lên commit release
#   STG_EXCLUDE="docs notebooks poc" ...      # thư mục cấp gốc bị bỏ (mặc định)
set -euo pipefail

TAG="${1:-}"
EXCLUDE="${STG_EXCLUDE:-docs notebooks poc}"

git fetch -q origin
main=$(git rev-parse origin/main)
stg=$(git rev-parse --verify -q origin/staging || true)

pattern=$(printf '%s\n' $EXCLUDE | sed 's/[.[\*^$]/\\&/g' | paste -sd'|' -)
tree=$(git ls-tree origin/main | grep -v -E $'\t('"$pattern"')$' | git mktree)

if [ -n "$stg" ] && [ "$(git rev-parse "$stg^{tree}")" = "$tree" ]; then
  echo "staging đã ở origin/main $(git log -1 --format=%h "$main") (bỏ: $EXCLUDE), không có gì mới"
  new=$stg
else
  msg="release: staging = main@$(git log -1 --format=%h "$main") (bỏ: $EXCLUDE)

$(git log -1 --format=%s "$main")

Main-Commit: $main"
  new=$(git commit-tree "$tree" ${stg:+-p "$stg"} -m "$msg")
  git push origin "$new:refs/heads/staging"
fi

if [ -n "$TAG" ]; then
  git tag -a "$TAG" "$new" -m "Bản demo $TAG (main@$(git log -1 --format=%h "$main"))"
  git push origin "$TAG"
fi
echo "staging = $(git log -1 --format='%h' "$new") ← main $(git log -1 --format='%h %s' "$main")"
