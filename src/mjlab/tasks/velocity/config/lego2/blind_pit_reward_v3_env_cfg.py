"""奖励v3配置：沿用v2，只增加平地稳定后的弱腿姿态回归。

任务注册__init__.py调用这里；blind_pit_posture.py负责启用条件、计时和偏差计算。
v2的13项权重、机器人、盲走观测、动作、课程与PPO都继续保留。
本文件给出候选权重/阈值及日志口径，不代表新策略已经学会更自然的姿态。
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import MetricsTermCfg, RewardTermCfg

from .blind_pit_posture import SettledLegPose
from .blind_pit_reward_v2_env_cfg import (
  lego2_blind_pit_reward_v2_env_cfg,
  lego2_blind_pit_reward_v2_eval_cfg,
)


def _with_reward_v3(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """仅追加一项姿态代价和三个诊断指标，旧v2配置由独立工厂保持。"""
  params = {
    "sensor_name": "terrain_scan",  # 只用于评分，不加到actor输入。
    "command_name": "twist",  # vx/vy/wz来自当前命令，不使用坑坐标。
    "hold_time": 0.5,  # 连续稳定半秒才开始；1秒会使旧轨迹覆盖过低。
    "pose_scale": 0.5,  # 角度偏差除以0.5 rad后平方，再对8个腿关节取均值。
    "max_ground_relief": 0.03,  # 扫描高差最多3厘米，漏检也关闭。
    "max_contact_height_spread": 0.02,  # 四轮支撑点高差最多2厘米。
    "max_tilt_deg": 10.0,  # 机身与竖直夹角最多10度，爬台俯仰时关闭。
    "min_forward_speed": 0.1,  # 前进命令至少0.1 m/s；停止/倒车不套此目标。
    "max_lateral_speed": 0.05,  # 横移命令幅值最多0.05 m/s。
    "max_yaw_speed": 0.1,  # 转向命令幅值最多0.1 rad/s。
  }
  cfg.rewards["settled_leg_pose_l2"] = RewardTermCfg(
    func=SettledLegPose,
    weight=-0.05,  # 弱负权重；量级和实际效果仍需门控覆盖/训练核验。
    params=params.copy(),
  )
  # 都按全回合实际记录帧取平均，关闭窗口的值为0；不要把误差变小直接当改善。
  # eligible看瞬时条件覆盖，active看连续半秒后启用覆盖；误差需与active一起读。
  for name, field in (
    ("settled_pose_eligible", "eligible"),
    ("settled_pose_active", "active"),
    ("settled_pose_active_error_rad", "active_error_rad"),
  ):
    cfg.metrics[name] = MetricsTermCfg(
      func=SettledLegPose, params={**params, "field": field}, reduce="mean"
    )
  return cfg


def lego2_blind_pit_reward_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """创建独立v3训练/普通回放配置；普通play仍从3厘米起步。"""
  return _with_reward_v3(lego2_blind_pit_reward_v2_env_cfg(play=play))


def lego2_blind_pit_reward_v3_eval_cfg(
  height: float, forward_speed: float | None = None
) -> ManagerBasedRlEnvCfg:
  """固定真实坑深和可选速度，供后续同条件比较；调用者显式reset。"""
  return _with_reward_v3(lego2_blind_pit_reward_v2_eval_cfg(height, forward_speed))
