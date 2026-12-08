#!/usr/bin/env bash
# 本地执行：按已回传的run精确寻找证据，SSH只读打包并下载。
# 读取比较/轨迹/审计/配置/训练输出；不下载权重和缓存，不启动训练。
set -euo pipefail
umask 077
script=$(realpath -- "${BASH_SOURCE[0]}")
root=$(cd "$(dirname "$script")/../../.." && pwd)
dest="${V3_EVIDENCE_DIR:-$root/docs/codex/diagnostics/20261118_reward_v3_trial_remote}"
mkdir -p "$dest"
part=$(mktemp "$dest/remote_evidence_XXXXXX.tar.gz.partial")
printf '正在下载到：%s\n' "$part"
if ! ssh -p 10395 ajifang@27.128.203.222 'bash -s' > "$part" <<'REMOTE'
set -euo pipefail
cd "$HOME/zrq"
run=mjlab_lego2/logs/rsl_rl/lego2_blind_pit_reward_v3/
run+=20261117_212626_3403595_pose_1024x1000
matches=()
for dir in backups/v3_trial_20261117_*; do
  [[ -f "$dir/run_dir.txt" ]] || continue
  if [[ "$(cat "$dir/run_dir.txt")" == "${run#mjlab_lego2/}" ]]; then
    matches+=("$dir")
  fi
done
if [[ ${#matches[@]} != 1 ]]; then
  printf '匹配到%s个证据目录，需要恰好1个；停止。\n' "${#matches[@]}" >&2
  exit 1
fi
evidence="${matches[0]}"
printf '已定位远程证据：%s\n' "$HOME/zrq/$evidence" >&2
test "$(cat "$evidence/exit_code.txt")" == 0
for label in step500 step1000; do
  for speed in 0.3 0.5; do
    test -f "$evidence/comparison_${label}_${speed}.json"
  done
done
for label in parent step500 step1000; do
  for speed in 0.3 0.5; do
    test -f "$evidence/${label}_${speed}/report.json"
  done
done
tar --exclude='*.pt' --exclude='*/cache' -czf - \
  "$evidence" "$run/params" "$run/warmstart.json" "$run/invocation.json"
REMOTE
then
  printf '下载未完成，保留partial；重跑使用新文件，不覆盖旧证据。\n' >&2
  exit 1
fi
tar -tzf "$part" > "$part.list.txt"
final="${part%.partial}"
test ! -e "$final"
mv -- "$part" "$final"
sha256sum "$final" > "$final.sha256"
printf '证据下载完成：%s\n' "$final"
