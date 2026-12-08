"""配置v4平地回平、贴地及四轮同层腿姿奖励。

任务注册调用这里，训练和固定坑深评估均继承v2配置。
blind_pit_rewards.py计算平地与机身代价，blind_pit_posture.py计算轮支撑和腿姿。
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import MetricsTermCfg, RewardTermCfg

from .blind_pit_posture import SameLevelLegPose, flat_missing_wheel_support
from .blind_pit_reward_v2_env_cfg import (
  lego2_blind_pit_reward_v2_env_cfg,
  lego2_blind_pit_reward_v2_eval_cfg,
)
from .blind_pit_rewards import flat_base_pitch_l2


def _with_reward_v4(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """把新的评分与诊断挂到独立v4配置，统一三项平地代价的扫描阈值。"""
  flat = {
    "sensor_name": "terrain_scan",
    "max_ground_relief": 0.02,  # 单位米，小于课程最浅台阶的3厘米。
  }
  cfg.rewards["minimum_base_clearance_l2"].params.update(flat)
  cfg.metrics["base_clearance_eligible"].params.update(flat)
  cfg.metrics["base_clearance_below_minimum"].params.update(flat)
  cfg.rewards["flat_wheel_support"] = RewardTermCfg(
    func=flat_missing_wheel_support,
    weight=-0.10,  # 每缺一个轮的有效支撑扣0.10速率。
    params=flat.copy(),
  )
  cfg.rewards["flat_base_pitch_l2"] = RewardTermCfg(
    func=flat_base_pitch_l2,
    weight=-1.0,  # 约12度俯仰对应0.043扣分速率。
    params=flat.copy(),
  )
  pose = {
    "max_contact_height_spread": 0.02,  # 四轮接触点世界Z的允许差值，米。
    "pose_scale": 0.5,  # 每个腿关节的角度偏差先除以0.5 rad。
  }
  cfg.rewards["settled_leg_pose_l2"] = RewardTermCfg(
    func=SameLevelLegPose,
    weight=-0.05,
    params=pose.copy(),
  )
  # 帧均值分别是同层腿姿项的启用占比、关闭帧计零的平均腿角误差。
  for field in ("active", "active_error_rad"):
    cfg.metrics[f"settled_pose_{field}"] = MetricsTermCfg(
      func=SameLevelLegPose, params={**pose, "field": field}, reduce="mean"
    )
  return cfg


def lego2_blind_pit_reward_v4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """创建v4的训练或普通回放环境。"""
  return _with_reward_v4(lego2_blind_pit_reward_v2_env_cfg(play=play))


def lego2_blind_pit_reward_v4_eval_cfg(
  height: float, forward_speed: float | None = None
) -> ManagerBasedRlEnvCfg:
  """创建v4的固定坑深评估环境，用于同条件短训比较。"""
  return _with_reward_v4(lego2_blind_pit_reward_v2_eval_cfg(height, forward_speed))
