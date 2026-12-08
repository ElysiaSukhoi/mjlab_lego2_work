"""按轮地支撑情况计算缺轮和默认腿姿的代价。

v3配置登记带计时的腿姿项，v4配置登记即时同层腿姿项和平地缺轮项。
与blind_pit_rewards.py共享地形扫描判定，支撑来自已有的pit_rim_contact。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor

from .blind_pit_rewards import _level_ground_clearance

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.manager_base import ManagerTermBaseCfg

_LEGS = ("LF", "RF", "LH", "RH")
_JOINT_NAMES = tuple(f"{leg}_{joint}" for leg in _LEGS for joint in ("HFE", "KFE"))


def _wheel_support_flags(
  found: torch.Tensor,
  force: torch.Tensor,
  normal: torch.Tensor,
  positions: torch.Tensor,
) -> torch.Tensor:
  """返回各轮的有效地面支撑标记，接触数据用世界坐标。"""
  finite = torch.isfinite(force).all(-1) & torch.isfinite(normal).all(-1)
  finite &= torch.isfinite(positions).all(-1) & torch.isfinite(found)
  # 法向沿轮到地形，排除竖直侧壁。世界竖直力幅值须超过1 N。
  return finite & (found > 0) & (normal[..., 2] < -0.5) & (force[..., 2].abs() > 1.0)


def _wheel_ground_support(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """取得四轮支撑标记与接触点世界Z，供v4奖励使用。"""
  sensor: ContactSensor = env.scene["pit_rim_contact"]
  contacts = sensor.data
  assert contacts.found is not None and contacts.force is not None
  assert contacts.normal is not None and contacts.pos is not None
  supported = _wheel_support_flags(
    contacts.found, contacts.force, contacts.normal, contacts.pos
  )
  return supported, contacts.pos[..., 2]


def flat_missing_wheel_support(
  env: ManagerBasedRlEnv, sensor_name: str, max_ground_relief: float
) -> torch.Tensor:
  """扫描判平地时，按缺少有效支撑的轮数输出0到4的代价。"""
  _, flat = _level_ground_clearance(env, sensor_name, max_ground_relief)
  supported, _ = _wheel_ground_support(env)
  missing = (~supported).sum(-1).float()
  return torch.where(flat, missing, 0.0)


class SameLevelLegPose:
  """四轮有效支撑且接触点同层时，当步计算默认腿姿误差。"""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    del cfg
    self.robot: Entity = env.scene["robot"]
    self.joint_ids, _ = self.robot.find_joints(_JOINT_NAMES, preserve_order=True)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    max_contact_height_spread: float = 0.02,
    pose_scale: float = 0.5,
    field: Literal["cost", "active", "active_error_rad"] = "cost",
  ) -> torch.Tensor:
    """返回归一化均方代价、启用标记或启用帧的平均绝对角误差。"""
    if pose_scale <= 0:
      raise ValueError("pose_scale must be positive")
    supported, heights = _wheel_ground_support(env)
    active = supported.all(-1)
    active &= heights.amax(-1) - heights.amin(-1) <= max_contact_height_spread
    default = self.robot.data.default_joint_pos
    assert default is not None
    error = self.robot.data.joint_pos[:, self.joint_ids] - default[:, self.joint_ids]
    active &= torch.isfinite(error).all(-1) & ~env.termination_manager.terminated
    if field == "active":
      return active.float()
    if field == "active_error_rad":
      return torch.where(active, error.abs().mean(-1), 0.0)
    return torch.where(active, (error / pose_scale).square().mean(-1), 0.0)


def pose_window_ready(
  level_ground: torch.Tensor,
  gravity: torch.Tensor,
  command: torch.Tensor,
  found: torch.Tensor,
  force: torch.Tensor,
  normal: torch.Tensor,
  positions: torch.Tensor,
  *,
  max_contact_height_spread: float = 0.02,
  max_tilt_deg: float = 10.0,
  min_forward_speed: float = 0.1,
  max_lateral_speed: float = 0.05,
  max_yaw_speed: float = 0.1,
) -> torch.Tensor:
  """逐环境判断是否适合恢复普通站姿；这里只判条件，不累计时间。

  command为(E,3)的vx/vy/wz命令，单位m/s、m/s、rad/s。
  四轮force/normal/positions为(E,4,3)，必须用世界坐标；距离单位m。
  """
  supported = _wheel_support_flags(found, force, normal, positions)
  heights = positions[..., 2]
  same_level = heights.amax(-1) - heights.amin(-1) <= max_contact_height_spread
  upright = torch.isfinite(gravity).all(-1)
  upright &= -gravity[:, 2] >= math.cos(math.radians(max_tilt_deg))
  straight = torch.isfinite(command).all(-1) & (command[:, 0] >= min_forward_speed)
  straight &= command[:, 1].abs() <= max_lateral_speed
  straight &= command[:, 2].abs() <= max_yaw_speed
  return level_ground & supported.all(-1) & same_level & upright & straight


class SettledLegPose:
  """条件连续满足一段时间后才计算腿姿态代价，中断立即重新计时。

  使用各关节自己的default角，自动保留前后腿的相反符号；不比较轮子累计转角。
  cost是启用后的归一化均方偏差，active_error_rad是启用后的平均绝对偏差。
  后者关闭时为0，日志分母仍是所有记录帧，应同时查看active覆盖率。
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    del cfg
    self._env = env
    self.robot: Entity = env.scene["robot"]
    self.contact: ContactSensor = env.scene["pit_rim_contact"]
    if not self.contact.cfg.global_frame:
      raise ValueError("Settled pose requires world-frame wheel contacts")
    expected = {f"{leg}_foot_collision" for leg in _LEGS}
    if set(self.contact.primary_names) != expected:
      raise ValueError("Settled pose requires exactly four named Lego2 wheels")
    self.joint_ids, names = self.robot.find_joints(_JOINT_NAMES, preserve_order=True)
    if tuple(names) != _JOINT_NAMES:
      raise ValueError("Settled pose requires the eight named leg joints")
    # 跨步缓存始终是普通张量；允许inference_mode中的step后在外部reset。
    with torch.inference_mode(False):
      self.hold = torch.zeros(env.num_envs, device=env.device)
      self.last_step = torch.full(
        (env.num_envs,), env.common_step_counter, dtype=torch.long, device=env.device
      )
      self.values = {
        field: torch.zeros_like(self.hold)
        for field in ("cost", "eligible", "active", "active_error_rad")
      }

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """只清重置环境；reset本身不算一次控制步，也不继承上一回合的稳定时间。"""
    ids = slice(None) if env_ids is None else env_ids
    self.hold[ids] = 0
    self.last_step[ids] = self._env.common_step_counter
    for value in self.values.values():
      value[ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "terrain_scan",
    command_name: str = "twist",
    hold_time: float = 0.5,
    pose_scale: float = 0.5,
    max_ground_relief: float = 0.03,
    max_contact_height_spread: float = 0.02,
    max_tilt_deg: float = 10.0,
    min_forward_speed: float = 0.1,
    max_lateral_speed: float = 0.05,
    max_yaw_speed: float = 0.1,
    field: Literal["cost", "eligible", "active", "active_error_rad"] = "cost",
  ) -> torch.Tensor:
    """按控制步更新一次计时/误差，返回所选奖励值或指标。

    hold_time单位s，pose_scale单位rad；默认0.5 rad偏差对应单关节归一化平方1。
    每关节先减自己的默认角，再对8关节取均值，不随环境数或关节排列改变尺度。
    """
    if hold_time <= 0 or pose_scale <= 0:
      raise ValueError("hold_time and pose_scale must be positive")
    step = env.common_step_counter
    fresh = self.last_step != step
    if fresh.any():
      _, level_ground = _level_ground_clearance(env, sensor_name, max_ground_relief)
      command = env.command_manager.get_command(command_name)
      assert command is not None
      contact = self.contact.data
      assert contact.found is not None and contact.force is not None
      assert contact.normal is not None and contact.pos is not None
      eligible = pose_window_ready(
        level_ground,
        self.robot.data.projected_gravity_b,
        command,
        contact.found,
        contact.force,
        contact.normal,
        contact.pos,
        max_contact_height_spread=max_contact_height_spread,
        max_tilt_deg=max_tilt_deg,
        min_forward_speed=min_forward_speed,
        max_lateral_speed=max_lateral_speed,
        max_yaw_speed=max_yaw_speed,
      )
      default = self.robot.data.default_joint_pos
      assert default is not None
      error = self.robot.data.joint_pos[:, self.joint_ids] - default[:, self.joint_ids]
      eligible &= torch.isfinite(error).all(-1)
      eligible &= ~env.termination_manager.terminated
      # 跳过某步未读时不能假定中间一直稳定；同一步重复读取则保持缓存不动。
      previous = torch.where(self.last_step == step - 1, self.hold, 0.0)
      next_hold = torch.where(eligible, previous + env.step_dt, 0.0)
      self.hold[fresh] = next_hold[fresh]
      active = eligible & (self.hold >= hold_time - 1e-6)
      normalized = (error / pose_scale).square().mean(-1)
      values = {
        "cost": torch.where(active, normalized, 0.0),
        "eligible": eligible.float(),
        "active": active.float(),
        "active_error_rad": torch.where(active, error.abs().mean(-1), 0.0),
      }
      for key, value in values.items():
        self.values[key][fresh] = value[fresh]
      self.last_step[fresh] = step
    return self.values[field]
