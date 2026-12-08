"""为v3继承已有网络与优化器，同时保持新环境和新计数。

独立训练入口调用这里；绕开runner.load对旧env计数的恢复。
actor/critic包含各自归一化，探索分布属于actor；加载后逐项校验。
"""

import hashlib
import math
from pathlib import Path
from typing import Any

import torch

from mjlab.rl import MjlabOnPolicyRunner

from .blind_pit_warmstart import state_digest


def optimizer_digest(value: Any) -> str:
  """校验优化器的矩估计、步数和参数组；设备位置不影响内容校验。"""
  h = hashlib.sha256()

  def visit(x):
    if isinstance(x, torch.Tensor):
      t = x.detach().cpu().contiguous()
      h.update(f"tensor:{t.dtype}:{tuple(t.shape)}:".encode())
      h.update(t.numpy().tobytes())
    elif isinstance(x, dict):
      for k in sorted(x, key=repr):
        visit(k)
        visit(x[k])
    elif isinstance(x, (list, tuple)):
      h.update(type(x).__name__.encode())
      for item in x:
        visit(item)
    else:
      h.update(f"{type(x).__name__}:{x!r};".encode())

  visit(value)
  return h.hexdigest()


def transfer_training_state(
  runner: MjlabOnPolicyRunner, checkpoint: Path, expected_sha256: str
) -> dict:
  """只向新训练器复制学习状态，旧回合、课程和迭代编号均不恢复。"""
  digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  if digest != expected_sha256:
    raise ValueError("Parent checkpoint SHA256 mismatch")
  assert runner.current_learning_iteration == 0
  assert runner.env.unwrapped.common_step_counter == 0
  assert not runner.alg.save()["optimizer_state_dict"]["state"]
  parent = torch.load(checkpoint, map_location=runner.device, weights_only=False)
  assert parent["actor_state_dict"]["mlp.0.weight"].shape[1] == 144
  assert parent["critic_state_dict"]["mlp.0.weight"].shape[1] == 254
  assert parent["optimizer_state_dict"]["state"]
  restored = runner.alg.load(
    parent,
    {
      "actor": True,
      "critic": True,
      "optimizer": True,
      "iteration": False,
      "rnd": False,
    },
    strict=True,
  )
  actual = runner.alg.save()
  for key in ("actor_state_dict", "critic_state_dict"):
    assert state_digest(actual[key]) == state_digest(parent[key]), key
  assert optimizer_digest(actual["optimizer_state_dict"]) == optimizer_digest(
    parent["optimizer_state_dict"]
  )
  lr = runner.alg.learning_rate
  assert math.isfinite(lr) and lr > 0
  assert lr == actual["optimizer_state_dict"]["param_groups"][0]["lr"]
  assert not restored and runner.current_learning_iteration == 0
  assert runner.env.unwrapped.common_step_counter == 0
  return {
    "parent_checkpoint": str(checkpoint.resolve()),
    "parent_sha256": digest,
    "parent_iteration": parent.get("iter"),
    "actor_sha256": state_digest(actual["actor_state_dict"]),
    "critic_sha256": state_digest(actual["critic_state_dict"]),
    "optimizer_sha256": optimizer_digest(actual["optimizer_state_dict"]),
    "actual_learning_rate": lr,
    "iteration": 0,
    "env_step_counter": 0,
    "transfer_type": "v3 fine-tuning: networks/optimizer retained; counters fresh",
  }
