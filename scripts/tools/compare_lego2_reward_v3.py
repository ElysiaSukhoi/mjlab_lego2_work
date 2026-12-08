"""核对v3配对初态，并在独立于奖励门控的出坑后窗口比较姿态。

输入来自evaluate_lego2_blind_pit.py --reward-version v3。
首次完整出坑再过1秒后的所有记录帧都统计，避免靠关闭奖励窗口改善误差。
左右前伸差用原XML作运动学重建，不推进仿真；权重文件不在此加载。
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import tyro


@dataclass
class CompareConfig:
  """两份完整策略报告，以及不得已存在的新结果路径。"""

  reference: Path
  candidate: Path
  output: Path


def summary(report: dict, height: dict, folder: Path, model) -> dict:
  """先验trace内容，再汇总成功/接触及固定延迟窗口的姿态。"""
  trace = folder / f"trace_{height['height_m']:.6f}.jsonl"
  assert (
    hashlib.sha256(trace.read_bytes()).hexdigest() == report["trace_sha256"][trace.name]
  )
  episodes: dict[int, list] = {}
  for line in trace.read_text().splitlines():
    row = json.loads(line)
    episodes.setdefault(row["episode"], []).append(row)
  post_error, reach, margins = [], [], []
  active = eligible = frames = contact = post_frames = saturation = 0
  data = mujoco.MjData(model)
  for sample in height["samples"]:
    rows = episodes[sample["episode"]]
    assert len(rows) == sample["steps"]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    first = next((i for i, r in enumerate(rows) if r["stages"]["complete"]), None)
    names = rows[0]["joint_names"]
    joints = [model.joint(n).id for n in names]
    leg_ids = [i for i, n in enumerate(names) if n.endswith(("HFE", "KFE"))]
    for i, row in enumerate(rows):
      frames += 1
      active += int(row["pose_active"])
      eligible += int(row["pose_eligible"])
      if first is None or i < first + 50:
        continue
      post_error.append(row["pose_error_rad"])
      data.qpos[:7] = row["root"]
      data.qpos[model.jnt_qposadr[joints]] = row["joint_pos"]
      mujoco.mj_kinematics(model, data)
      rotation = np.empty(9)
      mujoco.mju_quat2Mat(rotation, np.array(row["root"][3:]))
      offsets = []
      for leg in ("RF", "LF"):
        wheel = data.geom_xpos[model.geom(leg + "_foot_collision").id]
        hip = data.xanchor[model.joint(leg + "_HFE").id]
        offsets.append(float(((wheel - hip) @ rotation.reshape(3, 3))[0]))
      reach.append(abs(offsets[0] - offsets[1]))
      q = np.array(row["joint_pos"])[leg_ids]
      limits = model.jnt_range[np.array(joints)[leg_ids]]
      margins.append(float(np.minimum(q - limits[:, 0], limits[:, 1] - q).min()))
      saturation += int(any(row["torque_saturated"]))
    quality = sample["quality"]
    contact += quality["post_complete_nonfoot_frames"]
    post_frames += quality["post_complete_frames"]

  def mean(values):
    return sum(values) / len(values) if values else None

  return {
    "n": height["n"],
    "passed": height["passed"],
    "complete": sum(s["complete"] for s in height["samples"]),
    "failed": sum(s["failed"] for s in height["samples"]),
    "mean_speed_rmse": mean([s["speed_rmse"] for s in height["samples"]]),
    "pose_eligible_fraction": eligible / frames,
    "pose_active_fraction": active / frames,
    "post_complete_nonfoot_fraction": contact / post_frames if post_frames else None,
    "delayed_post_frames": len(post_error),
    "delayed_pose_error_rad": mean(post_error),
    "delayed_front_reach_difference_m": mean(reach),
    "delayed_min_actual_limit_margin_deg": math.degrees(min(margins))
    if margins
    else None,
    "delayed_saturated_frames": saturation,
  }


def compare(cfg: CompareConfig) -> dict:
  """真实初态相同且回合完整才比较；无出坑后窗口时输出null，不伪装成0。"""
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  old, new = [json.loads(p.read_text()) for p in (cfg.reference, cfg.candidate)]
  assert old["mode"] == new["mode"] == "policy"
  assert old["reward_version"] == new["reward_version"] == "v3"
  for key in ("source_sha256", "paired_seed_base", "fixed_forward_speed_m_s"):
    assert old[key] == new[key], key
  xml_name = "src/mjlab/asset_zoo/robots/lego2/xmls/lego2.xml"
  xml = Path(__file__).resolve().parents[2] / xml_name
  assert hashlib.sha256(xml.read_bytes()).hexdigest() == old["source_sha256"][xml_name]
  model = mujoco.MjModel.from_xml_path(str(xml))
  results = []
  for a, b in zip(old["heights"], new["heights"], strict=True):
    assert a["height_m"] == b["height_m"]
    assert a["n"] == a["requested_n"] == b["n"] == b["requested_n"] > 0
    assert len(a["samples"]) == len(b["samples"]) == a["n"]
    for i, (x, y) in enumerate(zip(a["samples"], b["samples"], strict=True)):
      assert x["completed"] and y["completed"]
      assert x["reset_seed"] == y["reset_seed"] == old["paired_seed_base"] + i
      assert x["initial_state"].keys() == y["initial_state"].keys()
      for key, left in x["initial_state"].items():
        right = y["initial_state"][key]
        if len(left) != len(right) or not all(
          math.isclose(u, v, abs_tol=1e-6, rel_tol=0)
          for u, v in zip(left, right, strict=True)
        ):
          raise ValueError(f"Reset pairing mismatch: {i} {key}")
    results.append(
      {
        "height_m": a["height_m"],
        "speed_m_s": old["fixed_forward_speed_m_s"],
        "reference": summary(old, a, cfg.reference.parent, model),
        "candidate": summary(new, b, cfg.candidate.parent, model),
      }
    )
  result = {
    "paired_initial_states_verified": True,
    "limits": "Screening only; delayed pose window independent of reward activation; no dynamics replay",
    "reference_checkpoint_sha256": old["checkpoint_sha256"],
    "candidate_checkpoint_sha256": new["checkpoint_sha256"],
    "input_report_sha256": {
      str(p): hashlib.sha256(p.read_bytes()).hexdigest()
      for p in (cfg.reference, cfg.candidate)
    },
    "results": results,
  }
  with cfg.output.open("x") as stream:
    json.dump(result, stream, indent=2)
  print(json.dumps(result, indent=2), flush=True)
  return result


if __name__ == "__main__":
  compare(tyro.cli(CompareConfig))
