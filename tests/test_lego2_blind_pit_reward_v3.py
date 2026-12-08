"""V3 isolation, generic settled-window gates and real manager/reset integration."""

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.config.lego2.blind_pit_posture import (
  SettledLegPose,
  pose_window_ready,
)
from mjlab.tasks.velocity.config.lego2.blind_pit_reward_v3_env_cfg import (
  lego2_blind_pit_reward_v3_env_cfg,
  lego2_blind_pit_reward_v3_eval_cfg,
)
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg


def test_v3_keeps_v2_rewards_and_all_policy_interfaces():
  old = load_env_cfg("Mjlab-Blind-Pit-Lego2-RewardV2")
  new = load_env_cfg("Mjlab-Blind-Pit-Lego2-RewardV3")
  assert len(old.rewards) == 13 and len(new.rewards) == 14
  assert all(new.rewards[key] == value for key, value in old.rewards.items())
  assert new.rewards["settled_leg_pose_l2"].weight == -0.05
  assert new.rewards["settled_leg_pose_l2"].params["hold_time"] == 0.5
  assert new.rewards == lego2_blind_pit_reward_v3_env_cfg(play=True).rewards
  for field in ("actions", "observations", "terminations", "curriculum", "sim"):
    assert getattr(old, field) == getattr(new, field)
  assert old.scene.entities == new.scene.entities
  assert old.scene.sensors == new.scene.sensors
  assert old.scene.terrain is not None and new.scene.terrain is not None
  assert old.scene.terrain.terrain_generator == new.scene.terrain.terrain_generator
  a = load_rl_cfg("Mjlab-Blind-Pit-Lego2-RewardV2")
  b = load_rl_cfg("Mjlab-Blind-Pit-Lego2-RewardV3")
  assert isinstance(a, RslRlOnPolicyRunnerCfg)
  assert isinstance(b, RslRlOnPolicyRunnerCfg)
  assert a.actor == b.actor and a.critic == b.critic and a.algorithm == b.algorithm
  assert b.experiment_name == "lego2_blind_pit_reward_v3"
  fixed = lego2_blind_pit_reward_v3_eval_cfg(0.3, 0.5)
  assert fixed.scene.terrain is not None
  gen = fixed.scene.terrain.terrain_generator
  assert gen is not None
  pit = gen.sub_terrains["pit"]
  assert isinstance(pit, BoxInvertedPyramidStairsTerrainCfg)
  assert pit.step_height_range == (0.3, 0.3)
  assert fixed.rewards == new.rewards and not fixed.auto_reset


def test_pose_window_rejects_climb_sidewall_turns_and_invalid_rows():
  n = 12
  level = torch.ones(n, dtype=torch.bool)
  gravity = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
  command = torch.tensor([[0.5, 0.0, 0.0]]).repeat(n, 1)
  found = torch.ones(n, 4)
  force = torch.zeros(n, 4, 3)
  force[..., 2] = 20
  normal = torch.zeros_like(force)
  normal[..., 2] = -1
  positions = torch.zeros_like(force)
  found[1, 0] = 0
  normal[2, 0] = torch.tensor([1.0, 0.0, 0.0])
  force[3, 0, 2] = 0.5
  positions[4, :2, 2] = 0.3
  gravity[5] = torch.tensor([math.sin(math.pi / 9), 0, -math.cos(math.pi / 9)])
  command[6, 2] = 0.2
  command[7, 0] = 0
  command[8, 1] = 0.1
  level[9] = False
  positions[10, 0, 2] = float("nan")
  command[11, 0] = float("nan")
  ready = pose_window_ready(level, gravity, command, found, force, normal, positions)
  assert ready.tolist() == [True] + [False] * 11


@pytest.fixture
def pose_case():
  names = [
    f"{leg}_{j}" for leg in ("RF", "LF", "RH", "LH") for j in ("HFE", "KFE", "Wheel")
  ]
  default = torch.tensor(
    [[0.72, -1.44, 0, 0.72, -1.44, 0, -0.72, 1.44, 0, -0.72, 1.44, 0]]
  ).repeat(2, 1)
  robot_data = SimpleNamespace(
    joint_pos=default.clone(),
    default_joint_pos=default,
    projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(2, 1),
    root_link_pos_w=torch.tensor([[0.0, 0.0, 0.47]]).repeat(2, 1),
  )

  def find_joints(requested, preserve_order):
    assert preserve_order
    return [names.index(n) for n in requested], list(requested)

  force = torch.zeros(2, 4, 3)
  force[..., 2] = 20
  normal = torch.zeros_like(force)
  normal[..., 2] = -1
  contact = SimpleNamespace(
    cfg=SimpleNamespace(global_frame=True),
    primary_names=[f"{leg}_foot_collision" for leg in ("RF", "LF", "RH", "LH")],
    data=SimpleNamespace(
      found=torch.ones(2, 4), force=force, normal=normal, pos=torch.zeros_like(force)
    ),
  )
  scan_normals = torch.zeros(2, 3, 3)
  scan_normals[..., 2] = 1
  command = torch.tensor([[0.5, 0.0, 0.0]]).repeat(2, 1)
  scene = {
    "robot": SimpleNamespace(data=robot_data, find_joints=find_joints),
    "pit_rim_contact": contact,
    "terrain_scan": SimpleNamespace(
      data=SimpleNamespace(
        hit_pos_w=torch.zeros_like(scan_normals),
        normals_w=scan_normals,
        distances=torch.ones(2, 3),
      )
    ),
  }
  env = cast(
    ManagerBasedRlEnv,
    SimpleNamespace(
      scene=scene,
      num_envs=2,
      device="cpu",
      step_dt=0.02,
      common_step_counter=0,
      command_manager=SimpleNamespace(get_command=lambda _: command),
      termination_manager=SimpleNamespace(terminated=torch.zeros(2, dtype=torch.bool)),
    ),
  )
  term = SettledLegPose(RewardTermCfg(func=SettledLegPose, weight=-0.05), env)
  return env, term, robot_data, command


def test_default_signs_scaling_and_wheel_exclusion(pose_case):
  env, term, data, _ = pose_case
  data.joint_pos[:, [2, 5, 8, 11]] = 1000
  env.common_step_counter = 1
  assert term(env, hold_time=0.02).tolist() == [0, 0]
  data.joint_pos[:, term.joint_ids] += 0.5
  env.common_step_counter = 2
  assert term(env, hold_time=0.02).tolist() == pytest.approx([1, 1])
  assert term(env, field="active_error_rad").tolist() == pytest.approx([0.5, 0.5])
  with pytest.raises(ValueError, match="positive"):
    term(env, pose_scale=0)


def test_v4_scan_and_same_level_contact_gate_independently(pose_case):
  env, v3_pose, data, command = pose_case
  old = load_env_cfg("Mjlab-Blind-Pit-Lego2-RewardV3")
  new = load_env_cfg("Mjlab-Blind-Pit-Lego2-RewardV4")
  assert len(new.rewards) == 16
  assert old.rewards["minimum_base_clearance_l2"].params["max_ground_relief"] == 0.03
  assert old.observations == new.observations and old.actions == new.actions
  pose_cfg = new.rewards["settled_leg_pose_l2"]
  pose = pose_cfg.func(pose_cfg, env)
  support = new.rewards["flat_wheel_support"]
  pitch = new.rewards["flat_base_pitch_l2"]
  clearance = new.rewards["minimum_base_clearance_l2"]
  scan = env.scene["terrain_scan"].data
  contacts = env.scene["pit_rim_contact"].data

  # 环境0扫到最浅台阶，但四轮已经位于同层。环境1在平地缺一轮。
  scan.hit_pos_w[0, 0, 2] = 0.03
  contacts.found[1, 0] = 0
  data.root_link_pos_w[:, 2] = 0.22
  data.projected_gravity_b[:, 0] = math.sin(math.radians(12))
  data.projected_gravity_b[:, 2] = -math.cos(math.radians(12))
  data.joint_pos[:, v3_pose.joint_ids] += 0.5
  command.zero_()
  assert pose(env, **pose_cfg.params).tolist() == pytest.approx([1, 0])
  assert support.func(env, **support.params).tolist() == [0, 1]
  assert pitch.func(env, **pitch.params).tolist() == pytest.approx(
    [0, math.sin(math.radians(12)) ** 2]
  )
  assert clearance.func(env, **clearance.params).tolist() == pytest.approx(
    [0, ((0.34 - 0.22) / 0.34) ** 2]
  )

  # 轮子重新落在同层当步恢复计分，前后轮接触点分层则关闭腿姿。
  contacts.found[1, 0] = 1
  contacts.pos[0, :2, 2] = 0.03
  assert pose(env, **pose_cfg.params).tolist() == pytest.approx([0, 1])
  assert support.func(env, **support.params).tolist() == [0, 0]


def test_hold_is_once_per_step_and_partial_reset_is_inference_safe(pose_case):
  env, term, data, command = pose_case
  data.joint_pos[:, term.joint_ids] += 0.5
  assert term(env).tolist() == [0, 0]
  env.common_step_counter = 1
  with torch.inference_mode():
    assert term(env, hold_time=0.04).tolist() == [0, 0]
    term(env, hold_time=0.04, field="active")
  assert term.hold.tolist() == pytest.approx([0.02, 0.02])
  env.common_step_counter = 2
  assert term(env, hold_time=0.04).tolist() == pytest.approx([1, 1])
  command[0, 2] = 0.3
  env.common_step_counter = 3
  with torch.inference_mode():
    assert term(env, hold_time=0.04).tolist() == pytest.approx([0, 1])
  term.reset(torch.tensor([1]))
  assert term.hold.tolist() == [0, 0]
  assert term(env, hold_time=0.04).tolist() == [0, 0]
  command[0, 2] = 0
  env.common_step_counter = 4
  with torch.inference_mode():
    term(env, hold_time=0.04)
  term.reset(torch.tensor([0]))
  assert term.hold.tolist() == pytest.approx([0, 0.02])
  env.common_step_counter = 7  # Missing observations cannot count as stable time.
  assert term(env, hold_time=0.04).tolist() == [0, 0]
  assert term.hold.tolist() == pytest.approx([0.02, 0.02])
  term.reset()
  assert not term.hold.any()


def test_real_v3_rewards_metrics_activation_and_inference_reset():
  cfg = lego2_blind_pit_reward_v3_eval_cfg(0.03, 0.5)
  cfg.scene.num_envs = 2
  cfg.seed = 7
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    obs, _ = env.reset()
    assert isinstance(obs["actor"], torch.Tensor)
    assert isinstance(obs["critic"], torch.Tensor)
    assert obs["actor"].shape == (2, 144) and obs["critic"].shape == (2, 254)
    assert len(env.reward_manager.active_terms) == 14
    term = cast(
      SettledLegPose, env.reward_manager.get_term_cfg("settled_leg_pose_l2").func
    )
    action = torch.zeros(2, 12, device=env.device)
    active_seen = False
    for _ in range(100):
      with torch.inference_mode():
        _, reward, terminated, _, _ = env.step(action)
      assert torch.isfinite(reward).all() and not terminated.any()
      rates = [float(v[0]) for _, v in env.reward_manager.get_active_iterable_terms(0)]
      assert float(reward[0]) == pytest.approx(sum(rates) * env.step_dt, abs=1e-6)
      metrics = dict(env.metrics_manager.get_active_iterable_terms(0))
      assert metrics["settled_pose_active"][0] == float(term.values["active"][0])
      active_seen |= bool(term.values["active"].any())
    assert active_seen, "The real level-ground standing window must be reachable"
    second_hold = term.hold[1].clone()
    env.reset(env_ids=torch.tensor([0], device=env.device))
    assert term.hold[0] == 0 and term.hold[1] == second_hold
  finally:
    env.close()
