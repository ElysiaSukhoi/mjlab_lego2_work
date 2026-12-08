"""Real synthetic warmstart/PPO and independent-window comparison contracts."""

import copy
import hashlib
import json
import runpy
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.velocity.config.lego2.blind_pit_reward_v3_env_cfg import (
  lego2_blind_pit_reward_v3_eval_cfg,
)
from mjlab.tasks.velocity.config.lego2.blind_pit_v3_warmstart import optimizer_digest
from mjlab.tasks.velocity.config.lego2.blind_pit_warmstart import state_digest


def test_v3_state_transfer_update_evaluation_and_comparison(tmp_path):
  root = Path(__file__).resolve().parents[1]
  cfg = lego2_blind_pit_reward_v3_eval_cfg(0.03, 0.5)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    agent = load_rl_cfg("Mjlab-Blind-Pit-Lego2-RewardV3")
    agent.upload_model = False
    runner = MjlabOnPolicyRunner(
      RslRlVecEnvWrapper(env), asdict(agent), device=env.device
    )
    runner.learn(1)
    runner.current_learning_iteration = 2198
    runner.alg.optimizer.param_groups[0]["lr"] = 0.000037
    parent = tmp_path / "parent.pt"
    runner.save(str(parent))
    saved = runner.alg.save()
  finally:
    env.close()
  digest = hashlib.sha256(parent.read_bytes()).hexdigest()
  driver = runpy.run_path(
    str(root / "scripts/tools/train_lego2_blind_pit_reward_v3.py")
  )
  output = tmp_path / "new_run"
  audit = driver["run"](
    driver["FineTuneConfig"](
      checkpoint=parent,
      output=output,
      expected_sha256=digest,
      num_envs=2,
      iterations=1,
      device=get_test_device(),
    )
  )
  initial = torch.load(
    output / "initial_transfer.pt", map_location="cpu", weights_only=False
  )
  for key in ("actor_state_dict", "critic_state_dict"):
    assert state_digest(saved[key]) == state_digest(initial[key])
  assert optimizer_digest(saved["optimizer_state_dict"]) == optimizer_digest(
    initial["optimizer_state_dict"]
  )
  assert audit["actual_learning_rate"] == 0.000037
  assert (
    initial["iter"] == 0 and initial["infos"]["env_state"]["common_step_counter"] == 0
  )
  assert (output / "model_0.pt").exists()
  with pytest.raises(FileExistsError):
    driver["run"](driver["FineTuneConfig"](checkpoint=parent, output=output))
  evaluator = runpy.run_path(str(root / "scripts/tools/evaluate_lego2_blind_pit.py"))
  folder = tmp_path / "eval"
  report = evaluator["run"](
    evaluator["EvalConfig"](
      checkpoint=output / "model_0.pt",
      output=folder,
      heights=(0.03,),
      episodes=1,
      paired_seed_base=11,
      forward_speed=0.5,
      max_steps=2,
      reward_version="v3",
      device=get_test_device(),
    )
  )
  assert report["heights"][0]["n"] == 0
  rows = [
    json.loads(x) for x in (folder / "trace_0.030000.jsonl").read_text().splitlines()
  ]
  assert all("pose_active" in r and "pose_error_rad" in r for r in rows)
  comparer = runpy.run_path(str(root / "scripts/tools/compare_lego2_reward_v3.py"))
  with pytest.raises(AssertionError):
    comparer["compare"](
      comparer["CompareConfig"](
        reference=folder / "report.json",
        candidate=folder / "report.json",
        output=tmp_path / "partial.json",
      )
    )
  # Synthetic complete records: pose error must remain visible even when active=0.
  for label in ("old", "new"):
    dest = tmp_path / label
    dest.mkdir()
    complete = copy.deepcopy(report)
    sample = complete["heights"][0]["samples"][0]
    sample.update(completed=True, steps=60, passed=True, complete=True)
    sample["quality"].update(post_complete_frames=60, post_complete_nonfoot_frames=0)
    complete["heights"][0].update(n=1, passed=1, pass_rate=1.0)
    lines = []
    for i in range(60):
      row = copy.deepcopy(rows[0])
      row.update(step=i + 1, pose_active=0, pose_eligible=1, pose_error_rad=0.2)
      row["stages"]["complete"] = True
      lines.append(json.dumps(row) + "\n")
    data = "".join(lines).encode()
    (dest / "trace_0.030000.jsonl").write_bytes(data)
    complete["trace_sha256"] = {
      "trace_0.030000.jsonl": hashlib.sha256(data).hexdigest()
    }
    (dest / "report.json").write_text(json.dumps(complete))
  result = comparer["compare"](
    comparer["CompareConfig"](
      reference=tmp_path / "old/report.json",
      candidate=tmp_path / "new/report.json",
      output=tmp_path / "valid.json",
    )
  )
  stats = result["results"][0]["candidate"]
  assert stats["pose_active_fraction"] == 0
  assert stats["delayed_post_frames"] == 10 and stats[
    "delayed_pose_error_rad"
  ] == pytest.approx(0.2)
  bad = json.loads((tmp_path / "new/report.json").read_text())
  bad["heights"][0]["samples"][0]["initial_state"]["root_pose_w"][0] += 0.01
  (tmp_path / "new/report.json").write_text(json.dumps(bad))
  with pytest.raises(ValueError, match="pairing mismatch"):
    comparer["compare"](
      comparer["CompareConfig"](
        reference=tmp_path / "old/report.json",
        candidate=tmp_path / "new/report.json",
        output=tmp_path / "bad.json",
      )
    )
