#!/usr/bin/env bash
# 本地运行：校验交付物，SSH备份远程同名上传物，再SCP到artifacts并核对内容。
# 只传包/安装器/校验清单，不安装源码、不测试、不训练、不操作Git。
set -euo pipefail
V3_SYNC_DIR="$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")"
cd "$V3_SYNC_DIR"
sha256sum -c lego2_reward_v3_20261117_v1.sha256
V3_SYNC_HOST=ajifang@27.128.203.222
ssh -p 10395 "$V3_SYNC_HOST" 'bash -s' <<'REMOTE'
set -euo pipefail
dir="$HOME/zrq/mjlab_lego2/docs/codex/artifacts"
mkdir -p "$dir" "$HOME/zrq/backups"
backup=$(mktemp -d "$HOME/zrq/backups/reward_v3_upload_XXXXXX")
for name in lego2_reward_v3_20261117_v1.tar.gz \
            apply_reward_v3_20261117.sh lego2_reward_v3_20261117_v1.sha256; do
  file="$dir/$name"
  if [[ -L "$file" || ( -e "$file" && ! -f "$file" ) ]]; then
    printf '上传目标不是普通文件，停止：%s\n' "$file" >&2
    exit 1
  fi
  if [[ -f "$file" ]]; then cp -a -- "$file" "$backup/"; fi
done
printf '远程同名上传物备份：%s\n' "$backup"
REMOTE
scp -P 10395 \
  "$V3_SYNC_DIR/lego2_reward_v3_20261117_v1.tar.gz" \
  "$V3_SYNC_DIR/apply_reward_v3_20261117.sh" \
  "$V3_SYNC_DIR/lego2_reward_v3_20261117_v1.sha256" \
  "$V3_SYNC_HOST:/home/ajifang/zrq/mjlab_lego2/docs/codex/artifacts/"
ssh -p 10395 "$V3_SYNC_HOST" \
  'cd ~/zrq/mjlab_lego2/docs/codex/artifacts &&
   sha256sum -c lego2_reward_v3_20261117_v1.sha256'
printf '传输校验完成；尚未安装/测试/训练。\n'
