#!/usr/bin/env bash
# 增量安装v3软件；只改白名单文件，先备份，不运行Git/测试/训练。
set -euo pipefail
V3_INSTALL_SELF="$(realpath -- "${BASH_SOURCE[0]}")"
V3_INSTALL_DIR="$(dirname "$V3_INSTALL_SELF")"
V3_INSTALL_ROOT="${V3_INSTALL_ROOT:-$HOME/zrq/mjlab_lego2}"
V3_INSTALL_BASE="${V3_INSTALL_BASE:-$HOME/zrq/backups}"
V3_INSTALL_DEFAULT="$V3_INSTALL_DIR/lego2_v3_trial_20261117_v1.tar.gz"
V3_INSTALL_BUNDLE="${V3_INSTALL_BUNDLE:-$V3_INSTALL_DEFAULT}"
V3_INSTALL_SHA=8e293f1fa4445dcd7827cecb0a1c6f200e7d5359d6c9f25f9077ed90f20ebb0f
printf '%s  %s\n' "$V3_INSTALL_SHA" "$V3_INSTALL_BUNDLE" \
  | sha256sum -c -
cd "$V3_INSTALL_ROOT"
mkdir -p "$V3_INSTALL_BASE"
V3_INSTALL_BACKUP="$(mktemp -d "$V3_INSTALL_BASE/reward_v3_sync_20261117_XXXXXX")"
printf 'v3增量安装/备份：%s\n' "$V3_INSTALL_BACKUP"
cp -- "$V3_INSTALL_SELF" "$V3_INSTALL_BACKUP/installer.sh"
mkdir "$V3_INSTALL_BACKUP/staged"
tar -xzf "$V3_INSTALL_BUNDLE" --no-same-owner --no-same-permissions \
  -C "$V3_INSTALL_BACKUP/staged"
V3_INSTALL_STAGE="$V3_INSTALL_BACKUP/staged"
V3_INSTALL_SOURCES=docs/codex/artifacts/v3_trial_sources_20261117.sha256
V3_INSTALL_FILES=docs/codex/artifacts/v3_trial_20261117_files.txt
V3_INSTALL_PRE=docs/codex/artifacts/v3_trial_prerequisites_20261117.sha256
diff -u <(sort "$V3_INSTALL_STAGE/$V3_INSTALL_FILES") \
  <(tar -tzf "$V3_INSTALL_BUNDLE" | sort)
if sha256sum --quiet -c "$V3_INSTALL_STAGE/$V3_INSTALL_SOURCES" 2>/dev/null; then
  printf '目标已是本批版本，无需覆盖；未测试或训练。\n'
  exit 0
fi
sha256sum -c "$V3_INSTALL_STAGE/$V3_INSTALL_PRE" \
  | tee "$V3_INSTALL_BACKUP/prerequisites_check.txt"
cp "$V3_INSTALL_STAGE/$V3_INSTALL_FILES" "$V3_INSTALL_BACKUP/incoming_files.txt"
: > "$V3_INSTALL_BACKUP/existing_files.txt"
while IFS= read -r file; do
  if [[ -L "$file" ]]; then
    printf '目标是符号链接，停止覆盖：%s\n' "$file" >&2
    exit 1
  fi
  if [[ -e "$file" ]]; then
    # 只有任务注册文件允许替换，旧内容已由前置50项清单核对。
    if [[ "$file" != scripts/tools/evaluate_lego2_blind_pit.py ]] && \
      ! cmp -s "$file" "$V3_INSTALL_STAGE/$file"; then
      printf '未知同名文件，停止覆盖：%s\n' "$file" >&2
      exit 1
    fi
    printf '%s\n' "$file" >> "$V3_INSTALL_BACKUP/existing_files.txt"
  else
    printf '%s\n' "$file" >> "$V3_INSTALL_BACKUP/previously_absent.txt"
  fi
done < "$V3_INSTALL_BACKUP/incoming_files.txt"
tar -czf "$V3_INSTALL_BACKUP/files_before.tar.gz" --verbatim-files-from \
  --files-from "$V3_INSTALL_BACKUP/existing_files.txt"
while IFS= read -r file; do
  mkdir -p "$(dirname "$file")"
  cp -- "$V3_INSTALL_STAGE/$file" "$file"
done < "$V3_INSTALL_BACKUP/incoming_files.txt"
sha256sum -c "$V3_INSTALL_SOURCES" | tee "$V3_INSTALL_BACKUP/installed_check.txt"
printf 'v3同步完成，未测试或训练；旧模型/日志/.venv及上下文保留。\n'
printf '下一步在screen zrq运行run_reward_v3_trial_20261117.sh。\n'
