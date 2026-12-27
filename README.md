# Q1-MimicNow-Community

将 [MimicNow](https://mimicnow.github.io) 的 **全动作库、单策略人形动作追踪** 方法移植到启元
Q1（22 自由度），同时保留 Unitree G1（29 自由度）模型与 RTX 5060 Ti 16 GB 的显存优化。

原始论文：[MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula](https://arxiv.org/abs/2612.39768)

**公开在线演示**：[Q1 MimicNow Web Demo](https://dyhai.github.io/Q1-MimicNow-Community/?clip=walk_hands_on_back_loop_001__A182)
（[仓库首页入口](https://dyhai.github.io/Q1-MimicNow-Community/)）

> 三维网页播放的是 Q1 参考动作轨迹；动作是否成功、终止 margin、首次失败时间和位置 RMSE
> 来自 MuJoCo/Newton 仿真中策略的完整评测。网页不会把参考播放伪装成浏览器内策略推理。

## 已包含内容

- **Q1 22-DoF 适配**：官方 Q1 URDF/MJCF/STL、USD、关节顺序、PD 增益、力矩/速度限制、
  action scale、HOME 高度、碰撞对与自碰撞代理模型。
- **Q1 动作库**：BONES-SEED 的 129,514 段 G1 动作已按逐 clip 比例缩放并裁剪到 Q1 关节限位，
  共 47,333,530 帧 @ 50 Hz。
- **G1 5060 Ti 16 GB 适配**：紧凑 FP16 streaming reference、pinned host replay、
  actor/critic micro-batch、梯度累积、eager Newton 与受限 contact capacity。
- **训练权重**：`weights/` 存放本机训练的 G1 900 s、G1 5,100 iter 与 Q1 5,100 iter 权重；
  `checkpoints/` 保留原始 MimicNow 的 10 个 G1 seeds。
- **真实评测**：`results/` 存放训练日志、耗时与 129,514 段全库评测 JSON。
- **Q1 Web 演示站**：`website/`，支持 200 段分类动作、可搜索下拉、独立 50 项失败动作下拉、
  Three.js Q1 网格动画、可选残影（默认关闭）、镜头跟随与评测指标。

## 结果

评测规则与原论文一致：一段动作只从第一帧播放一次；骨盆高度误差超过 `0.25 m` 或
姿态倾角误差超过 `0.8` 即判失败。

| 模型 | 预算 | 实际 env steps | 训练耗时 | 全库评测耗时 | 全库失败数 / 129,514 | norm return | 平均位置 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unitree G1 · RTX 5060 Ti 16 GB | 900 s | 8,614,080（iter 772） | 893.0 s | — | 论文预算内对照，未跑 772-iter 全库 | — | — |
| Unitree G1 · 5,100 iter | 等计算量 55.36M | 55,356,480 | 4,361.2 s | 746.4 s | **0** | **0.953427** | **29.0 mm** |
| QyroTech Q1 · 5,100 iter | 等计算量 55.36M | 55,356,480 | 4,277.8 s（1 h 11 min） | 1,148.0 s | **1,494（1.154%）** | **0.852387** | **34.0 mm** |
| QyroTech Q1 · 5,100→10,000 续训 | 新增 4,900 iter / 总 108.55M | 108,552,960 | 新增 3,410.7 s（总 2 h 8 min） | 1,116.4 s | **1,494（1.154%）** | 0.844430 | 36.0 mm |

Q1 在同样的 55.36M 环境步预算下追踪 22-DoF 小尺寸人形；其动力学和关节限位与 G1 不同，
不能把 G1 的零失败率直接外推到 Q1。这里的 Q1 数字是本次公开配置实际训练、实际评测的结果。
5,100→10,000 续训使用 5,100 的 policy 热启动，world model 与 critic 重新初始化（原推理
checkpoint 不含这些训练状态）。续训后失败集合与 5,100 完全相同，norm return 和位置 RMSE
略差，因此两个权重都保留；Web 和 Remote 默认使用评测更好的 5,100 权重。

![Q1 MimicNow web viewer](docs/q1_mimicnow_web.png)

![Q1 failure drop-down and real termination margin](docs/q1_mimicnow_failure.png)

标准全库评测中，Q1 有 3,685 段动作曾进入终止边界的 80% 以内，其中 2,197 段进入
90% 以内；页面右下方的终止 margin 和失败时间都读取 `full_evaluation.json` 中的真实记录。

### 本机硬件与训练配置

| 项目 | 本次实际配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti，16,311 MiB（16 GB） |
| NVIDIA driver | `595.112.07` |
| CUDA / PyTorch | CUDA 13.0 / `torch 2.11.0+cu130` |
| CPU / RAM | Intel Core Ultra 7 270K Plus · 24 logical CPUs / 62 GiB |
| 控制频率 | 50 Hz（20 ms/control step） |
| 并行环境 | `num_envs=4320`（4064 训练 + 256 validation） |
| 更新率 | `utd=0.4`；replay buffer 1,000 vector steps + 6-level archive |
| 网络 | actor `[2048,1024,512,256]`；world model `[2048,2048,2048]` |
| history / goal | 10 帧观测历史 / 10 个未来 goal frames |
| batch / horizon | `pi_batch=1024`，critic 2 epochs × 4 minibatches，imagination horizon 32 |
| action prior | `reference_pd`，`rho=0.25` |
| Q1 专用设置 | `wm_only_iters=1200`，LR `2e-4`，10 个 2 ms 物理子步，eager Newton，`njmax=1000` |
| G1 专用设置 | 4 个物理子步，`njmax=500`；5060 Ti 使用 micro-batch / pinned host replay / eager Newton |
| Q1 峰值显存 | `9,431,388,160 B`（PyTorch allocated，约 8.78 GiB） |
| G1 900 s 峰值显存 | `11,083,329,536 B`（PyTorch allocated，约 10.32 GiB） |
| G1 5,100 iter 峰值显存 | `11,090,003,968 B`（PyTorch allocated，约 10.33 GiB） |

训练和评测参数完整保存在
[`results/q1_5100steps_129514/args.json`](results/q1_5100steps_129514/args.json)、
[`timing.json`](results/q1_5100steps_129514/timing.json) 与
[`full_evaluation.json`](results/q1_5100steps_129514/full_evaluation.json)。

## 快速开始

### 1. 环境

```bash
tools/setup_env.sh
```

要求：Python 3.12、CUDA 13 驱动、C 编译器；训练脚本默认使用 `cuda:0`。
CPU 上的其它任务与本项目独立。

### 2. 下载并准备 BONES-SEED

```bash
export HF_TOKEN=...
.venv/bin/python tools/download_bones_seed.py
.venv/bin/python tools/prepare_bones_seed.py --workers 8 \
  --clip-indices configs/bones_seed_paper_129514_indices.txt
```

生成 Q1 重定向动作库（约 11.7 GB）：

```bash
.venv/bin/python tools/retarget_bones_seed_to_q1.py \
  --input data/bones_seed/g1_50hz \
  --output data/bones_seed/q1_50hz
.venv/bin/python tools/prepare_curricula.py
```

重定向规则是确定性的逐 clip 变换：

- 骨盆 XY 相对 clip 首帧，并按 `0.42 / 0.76` 缩放；
- 骨盆 Z 按同一高度比例缩放并设置 `0.09 m` 下限；
- 保留 22 个同名关节，裁剪到 Q1 限位；
- 丢弃 G1 的 `waist_pitch` 与 6 个 wrist joints；
- 根据重定向轨迹重新计算线速度和关节速度。

详细的库哈希、裁剪帧数和 Q1 碰撞网络拟合结果在 `tools/README.md` 与 `data/q1_description/`。

### 3. 训练

默认配置 `configs/mimicnow.yaml` 使用 Q1。完整 5,100 iter 预算：

```bash
.venv/bin/python scripts/train.py \
  --config configs/mimicnow.yaml --seed 0 \
  --run-dir runs/q1_seed0_5100steps \
  --cache-dir runs/code_cache \
  --iterations 5100 --max-wall-seconds 12000 \
  --schedule-wall-seconds 900 --schedule-end-iteration 5100 \
  --evaluate
```

原始 G1 的 900 s 预算：

```bash
.venv/bin/python scripts/train.py \
  --config configs/mimicnow.yaml --seed 0 --robot g1 \
  --motion-dir data/bones_seed/g1_50hz \
  --run-dir runs/g1_rtx5060ti_900s \
  --cache-dir runs/code_cache \
  --max-wall-seconds 900 --evaluate
```

G1 等计算量 5,100 iter：

```bash
.venv/bin/python scripts/train.py \
  --config configs/mimicnow.yaml --seed 0 --robot g1 \
  --motion-dir data/bones_seed/g1_50hz \
  --run-dir runs/g1_seed0_5100steps \
  --cache-dir runs/code_cache \
  --iterations 5100 --max-wall-seconds 12000 \
  --schedule-wall-seconds 900 --schedule-end-iteration 5100 \
  --evaluate
```

### 4. 单独评测

```bash
.venv/bin/python scripts/evaluate.py \
  --checkpoint weights/q1_5100steps_129514.pt \
  --output runs/q1_full_evaluation.json
```

评测器会从 checkpoint 自动读取 `robot=q1` 和对应的 Q1 action store。

## Q1 适配细节

### 机器人 profile

`MIMICNOW_ROBOT=q1`（默认）或 `g1` 选择 `mimicnow/robot.py` 中的 profile。Q1 profile 来自
QyroTech `qyro_rl_mjlab` 的 Q1 v3 资产：

- 22 个关节，顺序固定为左右腿各 6、腰 2、左右臂各 4；
- hip/knee/waist-yaw：`kp=30, kd=1.5, effort=36, velocity=36, armature=0.002`；
- waist-roll：`kp=80, kd=3.5`；
- ankle：`kp=20, kd=0.8, effort=21, velocity=32`；
- arm：`kp=20, kd=0.8, effort=21, velocity=22`；
- action scale 全部为 `0.25`，HOME root height `0.42 m`；
- 控制周期 50 Hz，每个控制步执行 10 个 2 ms 物理子步；
- `njmax=1000`，避免 Q1 自碰撞在 500 容量时发生 `nefc overflow`。

Q1 在 Isaac Lab Newton/MuJoCo-Warp 中使用官方等价物理参数。早期测试发现 CUDA Graph
在 Q1 10-substep eager Newton 路径上出现异常奖励与 contact overflow，因此交付配置固定使用
已验证稳定的 eager Newton；不要在不重新验证物理的前提下直接开启图捕获。

### 碰撞代理

`tools/build_collision_pairs.py`、`fit_leg_gap.py`、`fit_body_gaps.py` 为 Q1 拟合：

- `leg_gap_net.pt`：近接触 MAE 5.80 mm，3 cm 内判同率 99.48%；
- `body_gap_net.pt`：147 对、2 个 structural pair，近接触 MAE 1.41 mm；
- 234 个碰撞对写入 `collision_pairs.json`。

### 优化与收敛

- Q1 将 world-model-only warmup 延长到 1,200 iter，先把较小人形的动力学拟合好；
- actor LR 降为 `2.0e-4`，原因是 Q1 官方参考 PD action prior 本身已经很强；
- Q1 使用 10 个物理子步（G1 为 4 个），因此相同迭代数下 wall time 高于 G1；
- `--schedule-wall-seconds 900 --schedule-end-iteration 5100` 把论文的 0–900 s 课程映射到
  0–5,100 iter，使 t1、LR boost 和 fallback 策略按固定迭代预算工作。

## Web 演示

```bash
cd website
python3 -m http.server 8080
# 打开 http://localhost:8080
```

页面数据由以下命令生成：

```bash
.venv/bin/python tools/export_website_assets.py \
  --evaluation results/q1_5100steps_129514/full_evaluation.json
```

右侧主下拉和滚动列表共 200 段动作：先展示 153 段成功动作并按行走、运动、舞蹈、旋转跳跃、地面动作、
日常、交流、游戏等类别排列，再把 47 段真实失败动作作为主列表末尾的“失败动作”分组。独立失败动作区位于“操作帮助”之后，默认收起为紧凑条，展开后提供下拉菜单，
失败项直接来自 129,514 段全库评测，共列出 50 个真实失败动作（15 个精选失败 + 35 个额外失败样本）。
页面共可播放 229 段不同轨迹（200 段主列表 + 29 段额外失败样本），交互和重建
说明见 [website/README.md](website/README.md)。

网页把 free-joint 的绝对 root pose 直接应用到 pelvis，不再重复叠加 MuJoCo 的
`body_pos.z=0.419 m`；后者会导致正立时悬高、倒立时整套模型穿到地板下面。重定向参考只约束
骨盆高度，部分爬行/地面动作的手、脚或头仍会比 `z=0` 低最多约 16 cm，因此导出器为每一帧
计算 Q1 可见网格的最低点并写入 ground-clearance lift；页面的“地面贴合修正”（`C`）
默认开启，关闭即可查看未修正的原始参考轨迹。训练与评测数据本身不被修改。

## 权重与结果文件

```text
weights/
  g1_rtx5060ti_900s.pt
  g1_5100steps_129514.pt
  q1_5100steps_129514.pt
  q1_10000steps_129514.pt
results/
  g1_rtx5060ti_900s/{timing.json,train_log.csv}
  g1_5100steps_129514/{timing.json,train_log.csv,full_evaluation.json}
  q1_5100steps_129514/{timing.json,train_log.csv,full_evaluation.json}
  q1_10000steps_129514/{args.json,timing.json,train_log.csv,full_evaluation.json}
checkpoints/
  mimicnow_seed0..9.pt
```

## 已知限制

- **Q1 USD 固定 root**：从 Q1 URDF 转换的 USD 在 Isaac Lab Newton 中没有 floating joint，
  `root_link_pose_w` 会停在每个 clip 的 reset 第一帧。因此当前 5,100 / 10,000 评测的
  1,494 个失败集合完全相同，主要由参考 root 相对固定 root 的偏离决定，norm return 则反映
  肢体跟踪质量。若需要真正的 floating-base 行走/翻身全身策略，需要重建含 free joint 的
  Q1 USD 并重新训练、评测；Remote 演示站为兼容现有权重采用了固定 root 锚点 + 参考 root
  驱动的混合方案。
- G1→Q1 是逐 clip 根节点缩放加同名关节重定向，不是全身运动学重定向优化；Q1 没有 G1 的
  `waist_pitch` 和 wrist 自由度，部分原动作在 Q1 限位下并不可实现为原样。
- BONES-SEED 是受控数据集，仓库不分发原始动作数据；复现需要自行接受其许可并下载。
- Web 页是 Three.js 参考轨迹与真实评测元数据浏览器，不包含浏览器内的 Q1 policy 推理；
  失败动作每次只播放参考轨迹并显示真实失败时间与 margin。
- Q1 权重针对本仓库的 22-DoF profile 和 Q1 重定向数据训练，不能直接作为真机无保护控制策略。

## 许可与致谢

本仓库代码沿用 MimicNow 的 Apache License 2.0。机器人资产、BONES-SEED、Three.js 与字体
的归属和许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及各子目录许可证。

原始 MimicNow 引用：

```bibtex
@misc{wang2026mimicnow,
  title={MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula},
  author={Yen-Jen Wang and Shuying Deng and Haozhe Jiang and S. Shankar Sastry and Haozhi Qi and Pieter Abbeel},
  year={2026},
  eprint={2612.39768},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.39768},
}
```
