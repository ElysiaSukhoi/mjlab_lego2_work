#!/usr/bin/env bash
# 只核验v3软件/小场景，不加载真实策略、不更新PPO、不执行Git或同步源码。
set -euo pipefail
V3_CHECK_LAUNCHER="$(realpath -- "${BASH_SOURCE[0]}")"
v3_check_error() {
  local rc="$1" line="$2"
  printf '核验失败 line=%s exit=%s；证据：%s\n' \
    "$line" "$rc" "${V3_CHECK_OUT:-未创建}" >&2
  if [[ -n "${V3_CHECK_OUT:-}" ]]; then
    printf '%s\n' "$rc" > "$V3_CHECK_OUT/exit_code.txt"
  fi
  exit "$rc"
}
trap 'v3_check_error "$?" "$LINENO"' ERR
case "${STY:-}" in
  *.zrq) ;;
  *) printf '请先进入screen zrq。\n' >&2; exit 1 ;;
esac
V3_CHECK_UV="${V3_CHECK_UV:-$HOME/.local/bin/uv}"
test -x "$V3_CHECK_UV"
cd "${V3_CHECK_ROOT:-$HOME/zrq/mjlab_lego2}"
V3_CHECK_BASE="${V3_CHECK_BASE:-$HOME/zrq/backups}"
mkdir -p "$V3_CHECK_BASE"
V3_CHECK_OUT="$(mktemp -d "$V3_CHECK_BASE/reward_v3_checks_20261117_XXXXXX")"
printf 'v3软件核验证据：%s\n' "$V3_CHECK_OUT"
cp -- "$V3_CHECK_LAUNCHER" "$V3_CHECK_OUT/launcher.sh"
V3_CHECK_SOURCES=docs/codex/artifacts/reward_v3_sources_20261117.sha256
sha256sum -c "$V3_CHECK_SOURCES" | tee "$V3_CHECK_OUT/source_check.txt"
cp "$V3_CHECK_SOURCES" "$V3_CHECK_OUT/"
V3_CHECK_DEFAULT_CACHE="$V3_CHECK_BASE/phase3_20261031_214701_2152912/cache"
export XDG_CACHE_HOME="${V3_CHECK_CACHE:-$V3_CHECK_DEFAULT_CACHE}"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export MPLCONFIGDIR="$V3_CHECK_OUT/cache/matplotlib"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1
free -m | tee "$V3_CHECK_OUT/memory_before.txt"
"$V3_CHECK_UV" run --no-sync python - <<'PY'
from pathlib import Path
mem = dict(
    line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines()
)
assert int(mem['MemAvailable'].split()[0]) >= 8 * 2**20, '可用内存不足8 GiB'
PY
printf '[1/3] 注册入口；使用模块入口，避免任务数作为console退出码\n'
"$V3_CHECK_UV" run --no-sync python -m mjlab.scripts.list_envs \
  | tee "$V3_CHECK_OUT/tasks.txt"
printf '[2/3] CPU回归，含两环境100步静态支撑及门控启用/reset\n'
FORCE_CPU=1 "$V3_CHECK_UV" run --no-sync pytest -q \
  tests/test_lego2_blind_pit_reward_v3.py \
  tests/test_lego2_blind_pit_reward_v2.py \
  tests/test_lego2_blind_pit_stage3.py tests/test_lego2_blind_pit.py \
  tests/test_lego2_blind_pit_terrain.py tests/test_lego2_blind_pit_speed_eval.py \
  2>&1 | tee "$V3_CHECK_OUT/cpu_tests.txt"
if [[ "${REWARD_V3_GPU_CHECK:-0}" == 1 ]]; then
  printf '[3/3] GPU资源和两环境软件步进；不终止其他任务\n'
  nvidia-smi | tee "$V3_CHECK_OUT/gpu_before.txt"
  "$V3_CHECK_UV" run --no-sync python - <<'PY' \
    | tee "$V3_CHECK_OUT/gpu_resources.txt"
import torch
assert torch.cuda.is_available(), 'CUDA不可用'
free, _ = torch.cuda.mem_get_info(0)
assert free >= 3 * 2**30, '空闲显存不足3 GiB'
print(torch.cuda.get_device_name(0), 'free MiB:', free // 2**20)
PY
  FORCE_CPU=0 "$V3_CHECK_UV" run --no-sync pytest -q \
    tests/test_lego2_blind_pit_reward_v3.py \
    -k real_v3_rewards_metrics_activation_and_inference_reset \
    2>&1 | tee "$V3_CHECK_OUT/gpu_tests.txt"
else
  printf '[3/3] 未请求GPU，不计为GPU通过。\n'
fi
printf '0\n' > "$V3_CHECK_OUT/exit_code.txt"
printf 'v3软件核验结束；尚无v3策略训练或效果结论。\n证据：%s\n' "$V3_CHECK_OUT"
