# Lego2 高台攀爬项目上下文

核订：2026-12-08（Asia/Shanghai）。本页保存长期事实与操作约定；
[HANDOFF.md](HANDOFF.md) 是唯一交接入口，当前状态见 [CURRENT_STATUS](CURRENT_STATUS.md)。

## 目标与命名

目标是让 Lego2 在没有地形扫描输入的情况下，依靠本体感知与轮腿协同稳定越过单级高台，首个目标 300 mm。
部署 actor 不读高度地图、世界位置或训练接触真值；critic、奖励和诊断可使用训练特权信息。

- **第一总体阶段**：固定高台和越台过程专项奖励，已归档。
- **第二总体阶段**：速度跟踪主导、中央坑、高度课程和盲走历史。
  [实施计划](REFACTOR_PLAN.md) 的阶段 0～5 都属于第二总体阶段，其中阶段 2 指地形/课程，
  阶段 3 的 Reward v1～v4 指奖励版本。记录模型须带奖励版本，`v2/2198` 和 `v3/2198` 是不同权重。

## 架构和默认配置

`ManagerBasedRlEnv` 按观测、动作、指令、事件、奖励、指标、课程和终止组织环境；仿真使用
MuJoCo / MuJoCo-Warp，原生 CPU 动作诊断与 Warp 动态接触软件步进是不同证据。强化学习为 RSL-RL PPO。

- 中央坑各版从 Rough 训练配置独立派生；控制周期 0.02 s，8 个腿位置目标和 4 个轮速度目标，
  动作乘数分别 0.45、5。运行时由 `lego2_constants.py:get_spec()` 加载 `xmls/lego2.xml`；
  URDF 是独立资产表示，训练不从 URDF 现场转换。资产变更会影响共用该机器人的任务。
- actor 的角速度、重力投影、腿位置偏差、全关节速度各用 5 帧，按每项从旧到新拼接；
  上一动作和前进/转向命令用当前值。actor 144 维、critic 254 维、动作 12 维。
  角速度、腿位置偏差、关节速度的输入缩放分别为 0.25、1.0、0.05。
  部署和回放需保持同一排列、缩放、动作映射和资产，不能直接加载旧 Flat/Platform-Climb 权重。
- `rl_cfg.py` 的 actor/critic 均为 512→256→128 MLP、ELU、独立输入归一化；
  新 actor 以高斯标准差 1.0 起步。PPO 默认每环境每轮采样 24 步、5 个 epoch、4 个 minibatch，
  clip=0.2、初始学习率 1e-3（按 KL 自适应）、entropy=0.01、gamma=0.99、GAE λ=0.95。
  默认保存间隔 50、预算 10000 次；训练入口可覆盖，实际看 run 的 `params/env.yaml`、
  `params/agent.yaml` 及 stdout。采样量是环境数×rollout×实际更新数。
- 每步 PPO 奖励默认是原始项×权重×控制周期。`Episode_Reward/*` 按最大回合时长归一化，
  提前结束时不等于按实际时长平均。奖励、课程、通过和门控各有不同统计口径，见实施计划 §6。

## 源码入口和日志

以下配置/奖励文件在 `src/mjlab/tasks/velocity/config/lego2/`。`__init__.py` 注册任务，
训练和回放入口 (`src/mjlab/scripts/train.py`、`play.py`) 按任务选择环境和 `rl_cfg.py` 的 PPO 配置。

| 奖励 | 任务 ID | `logs/rsl_rl/` 下的目录 | 配置/实现 |
| --- | --- | --- | --- |
| v1 | `Mjlab-Blind-Pit-Lego2` | `lego2_blind_pit/` | `blind_pit_env_cfg.py`；`blind_pit_curriculums.py`、`blind_pit_metrics.py` 提供共享课程与进度 |
| v2 | `Mjlab-Blind-Pit-Lego2-RewardV2` | `lego2_blind_pit_reward_v2/` | `blind_pit_reward_v2_env_cfg.py` 配权重，`blind_pit_rewards.py` 算代价 |
| v3 | `Mjlab-Blind-Pit-Lego2-RewardV3` | `lego2_blind_pit_reward_v3/` | `blind_pit_reward_v3_env_cfg.py` 继承 v2；`blind_pit_posture.py` 算稳定条件、计时和误差 |
| v4 | `Mjlab-Blind-Pit-Lego2-RewardV4` | `lego2_blind_pit_reward_v4/` | `blind_pit_reward_v4_env_cfg.py` 继承 v2；`blind_pit_rewards.py` 算扫描与机身代价，`blind_pit_posture.py` 算支撑与腿姿代价 |

旧 Rough/Flat/Platform-Climb 保留；其日志目录分别为 `lego2_velocity/rough/`、
`lego2_velocity/flat/`、`lego2_platform_climb/`（同属 `logs/rsl_rl/`）。
旧 Platform-Climb 注册任务固定 15 cm，使用第一总体阶段的专项配置。
正式计划 §8 的独立直线高台需按候选的观测、动作和评估条件核验。

`scripts/tools/evaluate_lego2_blind_pit.py` 的 `--reward-version` 支持 `v1`～`v4`，默认 `v1`；
固定坑深可另指定 `--forward-speed`。当前 v4 权重评估显式传 `--reward-version v4`；
`compare_lego2_reward_v2.py` 和 `compare_lego2_reward_v3.py` 用于各自的历史配对流程，
其中 v3 比较器只接受 v3 报告。最新 v4 配对的方法和结果见 [实验记录](EXPERIMENT_LOG.md)。
迁移入口 `train_lego2_blind_pit_reward_v2.py`、`train_lego2_blind_pit_reward_v3.py` 分别调用
`blind_pit_warmstart.py` 和 `blind_pit_v3_warmstart.py`。同配置续训用通用训练入口；
跨奖励迁移有不同的状态继承边界，见 [DECISIONS](DECISIONS.md)。

## 同步、训练与回放约定

| 用途 | 路径或设置 |
| --- | --- |
| 本地唯一开发入口 | `/home/asus/work/mjlab_lego2_work`，用项目 `uv run` |
| 远程连接和训练源码 | `ssh -p 10395 ajifang@27.128.203.222`；`~/zrq/mjlab_lego2` |
| 远程脚本、校验清单和上传包 | `~/zrq/mjlab_lego2/docs/codex/artifacts/` |
| 本地远程测试回传 | `/home/asus/work/mjlab_lego2_work/docs/codex/remote_results/` |
| 本地回退备份与分析 | `docs/codex/backups/` 保存改前备份，`docs/codex/diagnostics/` 保存本地核查和派生分析 |
| 远程长训 | screen `zrq`；既有 RTX 4090（24 GB），实际显存、磁盘和进程状态按启动时核对 |

1. 本地修改、中文说明和 `uv run` 专项验证按 [AGENTS.md](../../AGENTS.md)。先按清单备份远程同名
   文件，再通过 SCP/SSH 同步与核对内容 SHA256，验证单独运行；不覆盖 `logs/`、模型、`.venv` 或
   正在运行的源码。已核对 `context_20261031_remote_acceptance.tar.gz` 与旧 phase0～phase3
   同步包内含早期上下文快照，按历史档案查阅，当前交接以工作区的六个文件为准。
2. 脚本切换目录前解析自身绝对路径，测试脚本不执行 Git 下载/更新或锁定提交 SHA。
   整理旧上传物先做备份和映射，同名不覆盖，历史副本放 `artifacts/_legacy_uploads/`；旧硬编码路径
   的脚本不作为当前入口。GitHub 仅用于用户自行决定的 commit/push。旧 Git bootstrap/中转已停用；
   [本地 Git 恢复材料](../../artifacts/git_history_before_20261115_jlp8m7cp/) 保留，服务器不依赖它。
3. 长训由用户按实验需要决定。先 `screen -ls`；已有 `screen -r zrq`，否则 `screen -S zrq`；
   Ctrl-A、D 脱离。核对断点、真实配置和资源，保存新日志及模型。`--agent.resume True` 续训，
   `--agent.load-run` / `--agent.load-checkpoint` 取实际文件；`--agent.max-iterations` 是本次
   新增次数。同配置原生续训从 checkpoint 中保存的迭代编号开始，日志上限为保存编号加本次
   更新次数，末轮编号比该上限小 1。实际采样量按更新数计算。恢复学习/计数时，仿真状态和
   逐环境课程重新初始化；中断从已写盘的 checkpoint 重启。
4. 每个新奖励候选先短训约 1000～2000 次更新，用户先看 Viser 并回报观察，再按 Codex
   提供的指令在远程做基本测试。SCP 下载和采集指令给出明确的本地 `remote_results/` 路径。
   原始报告、轨迹、日志、压缩包及校验清单按批次留存。既有资料按实验记录引用原路径。
   长训资格结合回放与基本测试判断，阶段 5 另做正式验收，见 [计划 §6](REFACTOR_PLAN.md)。
5. 普通注册 play 从 3 cm 出生，关闭课程并不等于固定 30 cm。Viser 用相应 `*_eval_cfg` 设真实深度、
   速度、单环境和 seed，回放按需设 `auto_reset=True`，不启动 PPO。评估器显式 reset，结算完整回合。
   Viser 默认端口 8080，近期固定坑深回放显式监听远端 `127.0.0.1:18080`。TensorBoard 默认
   端口 6006，可在远端源码目录执行 `uv run tensorboard --logdir logs/rsl_rl --host 127.0.0.1`。
   监听端口以当次日志为准。本地另开 SSH 隧道：

```bash
ssh -N -o ExitOnForwardFailure=yes -p 10395 \
  -L 18080:127.0.0.1:18080 -L 6006:127.0.0.1:6006 ajifang@27.128.203.222
```

## 第一总体阶段归档

只保留固定正面高台、专项引导的总体思路和备份。旧参数与测试不带入当前任务；
具体旧 run / 失败范围见 [实验归档](EXPERIMENT_LOG.md#第一总体阶段实验归档)。

- [旧实验记录备份](backups/20261030_handoff_link_audit/docs/codex/EXPERIMENT_LOG.md)、
  [原人工日志](../../日志.md) 保存早期配置和观察；[旧远程快照](/home/asus/work/Jiche_Project/高台训练/remote_snapshot/20261015_204549/mjlab_lego2)
  与 [历史工作副本](/home/asus/work/Jiche_Project/高台训练/working_copy/mjlab_lego2) 是只读参考，
  不代表现行源码。远程备份记录 `~/zrq/backups/mjlab_lego2_pre_platform_climb_20261015_215244/`。
- [惯量核查](INERTIA_AUDIT_20261027.md)与[修正前资产](backups/20261027_lego2_inertia_before_v1/manifest.json)
  保留圆柱近似轴向、轮质心修正和回退依据。[旧说明恢复清单](/home/asus/work/mjlab_doc_quarantine/20261031_approved_cleanup_b5b1f0c3/manifest.json)
  可查原路径、SHA256 及旧资料存放位置。原实验、快照及这些资料均保留。
- 立项资料另见 [本地接口核查](IMPLEMENTATION_READINESS_20261030.md) 与
  [参考源码归档](backups/20261030_handoff_link_audit/manifest.json)。参考项目只借鉴思路，不替换当前训练环境；
  早期资料索引中的阶段 0 快照不作当前进展或操作依据。
