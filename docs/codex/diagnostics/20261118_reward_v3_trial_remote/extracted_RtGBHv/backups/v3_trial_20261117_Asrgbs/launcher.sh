#!/usr/bin/env bash
# 新工具检查、2198迁移、1000次有限更新，再比较+500/+1000快照。
set -euo pipefail
self=$(realpath -- "${BASH_SOURCE[0]}")
trial_error() {
  local rc="$1" line="$2"
  if [[ -n "${out:-}" ]]; then printf '%s\n' "$rc" > "$out/exit_code.txt"; fi
  printf '失败 line=%s exit=%s；证据：%s\n' "$line" "$rc" "${out:-未创建}" >&2
  exit "$rc"
}
trap 'trial_error "$?" "$LINENO"' ERR
case "${STY:-}" in *.zrq) ;; *) printf '请先进入screen zrq。\n' >&2; exit 1 ;; esac
uv="${V3_TRIAL_UV:-$HOME/.local/bin/uv}"
cd "${V3_TRIAL_ROOT:-$HOME/zrq/mjlab_lego2}"
base="${V3_TRIAL_BASE:-$HOME/zrq/backups}"
mkdir -p "$base"
out=$(mktemp -d "$base/v3_trial_20261117_XXXXXX")
printf '本次证据：%s\n' "$out"
cp "$self" "$out/launcher.sh"
manifest=docs/codex/artifacts/v3_trial_sources_20261117.sha256
sha256sum -c "$manifest" | tee "$out/source_check.txt"
cp "$manifest" "$out/"
export XDG_CACHE_HOME="$base/phase3_20261031_214701_2152912/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export MPLCONFIGDIR="$out/cache/matplotlib"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1
free -m | tee "$out/memory.txt"
"$uv" run --no-sync python - <<'PY'
from pathlib import Path
mem = dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0]) >= 8*2**20
PY
FORCE_CPU=1 "$uv" run --no-sync pytest -q tests/test_lego2_blind_pit_v3_trial.py \
  2>&1 | tee "$out/cpu_tests.txt"
nvidia-smi | tee "$out/gpu.txt"
"$uv" run --no-sync python - <<'PY'
import torch
assert torch.cuda.is_available()
free,_ = torch.cuda.mem_get_info(0)
assert free >= 12*2**30, '空闲显存不足12 GiB'
print(torch.cuda.get_device_name(0), 'free MiB:', free//2**20)
PY
FORCE_CPU=0 "$uv" run --no-sync pytest -q tests/test_lego2_blind_pit_v3_trial.py \
  2>&1 | tee "$out/gpu_tests.txt"
parent=logs/rsl_rl/lego2_blind_pit_reward_v2/
parent+=2026-11-16_22-25-03_v2_continue_1024x1900_20261116_222451_3365307/model_2198.pt
"$uv" run --no-sync python scripts/tools/train_lego2_blind_pit_reward_v3.py \
  --checkpoint "$parent" --output "$out/transfer_check" --num-envs 2 \
  --iterations 1 --validate-only --device cuda:0 \
  2>&1 | tee "$out/transfer_check.txt"
if [[ "${V3_TRIAL_CHECK_ONLY:-0}" == 1 ]]; then
  printf '仅预检完成，真实父策略未更新：%s\n' "$out"
  exit 0
fi
stamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
run="logs/rsl_rl/lego2_blind_pit_reward_v3/${stamp}_pose_1024x1000"
printf '%s\n' "$run" > "$out/run_dir.txt"
"$uv" run --no-sync python scripts/tools/train_lego2_blind_pit_reward_v3.py \
  --checkpoint "$parent" --output "$run" --num-envs 1024 --iterations 1000 \
  --seed 7 --device cuda:0 2>&1 | tee "$out/train_stdout.txt"
sha256sum "$parent" "$run/model_499.pt" "$run/model_999.pt" \
  > "$out/checkpoints.sha256"
printf '训练结束；现在评估父模型及第500/1000次更新快照，共90回合。\n'
for label in parent step500 step1000; do
  checkpoint="$parent"
  if [[ "$label" == step500 ]]; then checkpoint="$run/model_499.pt"; fi
  if [[ "$label" == step1000 ]]; then checkpoint="$run/model_999.pt"; fi
  for speed in 0.5 0.3; do
    heights=(0.30)
    if [[ "$speed" == 0.5 ]]; then heights=(0.03 0.30); fi
    "$uv" run --no-sync python scripts/tools/evaluate_lego2_blind_pit.py \
      --checkpoint "$checkpoint" --output "$out/${label}_${speed}" \
      --reward-version v3 --heights "${heights[@]}" --forward-speed "$speed" \
      --paired-seed-base 11 --episodes 10 --seed 7 --device cuda:0 \
      2>&1 | tee "$out/${label}_${speed}.txt"
  done
done
for label in step500 step1000; do
  for speed in 0.5 0.3; do
    "$uv" run --no-sync python scripts/tools/compare_lego2_reward_v3.py \
      --reference "$out/parent_${speed}/report.json" \
      --candidate "$out/${label}_${speed}/report.json" \
      --output "$out/comparison_${label}_${speed}.json" \
      | tee "$out/comparison_${label}_${speed}.txt"
  done
done
printf '0\n' > "$out/exit_code.txt"
printf '有限微调/配对完成，仍非正式验收。\n模型：%s/model_999.pt\n证据：%s\n' "$run" "$out"
