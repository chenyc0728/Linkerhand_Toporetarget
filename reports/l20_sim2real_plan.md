# LinkerHand L20 左手 PenSpin Sim2Real 调研与实施计划

2026-12-17｜TopoRetarget @ `3073a56`（开始时 `linkerhand`，工作期间分支重命名为 `main`，HEAD 提交相同）｜Wuji-MJLab `7e0a3ad`（v2026.10.22 基础）

## 1. 决策摘要

**建议采用本地闭环（方案 A），服务器负责训练、导出、版本管理和离线分析。** 在连接实机的 PC 上运行相机 observer、CPU ONNX、50 Hz 策略、安全状态机和 L20 通信适配器，位置闭环由 L20 固件及经实测支持的本地通信周期承担。把上游 Hand2 部署的数学、视觉与状态机作为参考，新增 L20 左手配置和适配层。服务器可接收日志、镜像观测和推理结果做影子对照。只有本地计算实测不足、且网络时延满足验收时才考虑服务器闭环推理。

建议首批离线候选为单组 `l20_policy_iter9999.onnx`（仅 group05）和联合 `l20_policy_allgroups10k_iter4000.onnx`（优先用于跨组）；联合 9999 保留作 group01/04 对照。首个有保护的测试先做静态抓握、短前缀、小幅关节动作，优先看联合 4000 的 05/clip_001 或 04/clip_006。最终选段应根据实机安装后的视野、接触、速度和关节安全包络复核。

当前策略已有仿真生存证据，但尚未达到研究报告的部署级跟踪门。首帧抓握收敛偏差、长段掉落、L20 实际编码器映射/驱动频率与摩擦仍是上线瓶颈。现阶段可以开始感知搭建、离线契约检查、SDK 只读链路及系统辨识准备。完整动态真机转笔需等阶段门通过。

本轮仅读取源代码、文档、SDK 副本、既有产物，并进行了无硬件的 CPU ONNX 推理、40 段数据合同与 recipe hash 检查；未训练、未连接实机、未覆盖原报告/JSON/模型。两仓库检查时 TopoRetarget 已有 `l20_eval_full.py`、`l20_policy_replay.py` 未提交修改和 `l20_reset_state.py` 等未跟踪文件，Wuji 工作树干净。以下评估数字引用已保存结果；阈值中标为“建议”的部分需结合本地硬件测定。

## 2. 现有证据及策略准入

| 策略 | 01 (10) | 02 (4) | 03 (9) | 04 (10) | 05 (7) | 全部 max≤50 mm |
|---|---:|---:|---:|---:|---:|---:|
| 单组 05 iter9999 | 0 | 0 | 0 | 5 | 7 | 12/40 |
| 联合 iter4000 | 9 | 2 | 3 | 8 | 7 | 29/40 |
| 联合 iter9999 | 9 | 2 | 0 | 9 | 6 | 26/40 |
| Hand2 每组发布策略（历史对照） | 10 | 4 | 9 | 10 | 7 | 40/40 |

前 3 行从 `output/p5_l20_clip/eval_full/{iter9999_full,allgroups10k_iter4000_full,allgroups10k_iter9999_full}.summary.json` 的 40 条 clip 记录重新计数，三个文件 `failures=[]` 表示评估程序完成，任务超门限情况见上表。第 60.3 节正文中“9 个失败 clip”的表述与最终表格不一致，实际 14/40 超 50 mm（01/02/03/04/05 分别 1/2/9/1/1）。采用 JSON 的逐 clip 结果。

| group05 全长 | 各 clip max 的均值 | 各 clip P95 的均值 | 各 clip mean 的均值 | 最坏单 clip max | 无接触步 |
|---|---:|---:|---:|---:|---:|
| 单组 9999 | 35.69 | 29.26 | 15.34 | 42.35 | 13/5529 |
| 联合 4000 | 36.82 | 29.80 | 17.60 | 40.16 | 8/5529 |
| 联合 9999 | 64.95 | 57.88 | 28.40 | 233.00 | 330/5529 |
| Hand2 05 发布（第58节） | 16.59 | 13.88 | 7.22 | 23.24 | 0/5535 |

位置单位 mm。全长含 1 s hold，按实际下发参考帧配对、`auto_reset=False`；meanMax 是各段最大值的均值。联合 9999 的 group03 前 150 步 meanMax 30.04 mm，完整 meanMax 222.86 mm，9/9 后续失败。单组 9999 group05 最大 mimic 残差实际为 0.195 rad（clip002），超过第57节建议的 0.15 rad；联合 4000 group05 为 0.147 rad。训练日志存在 value loss 尖峰、个别 nan 指标、unstable 终止，历史评估可完成。逐段筛选比只看最后 checkpoint 更重要。

首段候选来自同一全长 JSON：联合 4000 的 05/clip_001（495 帧，max/P95=34.9/26.5 mm，holdmax 23.1 mm，0 无接触步，mimic max 0.112 rad），以及 04/clip_006（449 帧，20.9/15.8 mm，holdmax 17.8 mm，3 无接触步，mimic max 0.079 rad）。后者是稳定抓握旋转组且跟踪较好，可作为固定挂载有保护试验的优先观察对象；两者仍须对速度、穿透、初始接触及实物可达性做独立验收。

### 2.1 本轮 CPU 检查

在当前服务器 Intel i9-14900K、x86_64、ONNX Runtime 1.26.0、CPUExecutionProvider，单线程 intra/inter、50 次 warmup 后 1000 次零输入（float32）推理，`obs [1,157]` → `actions [1,16]` 的输入/输出类型、宽度和有限性均检查通过。每个 ONNX 文件约 3.2 MiB；sidecar 三者均为 `reference_residual`、scale 0.5、clip [-0.6,0.6]、alpha 0.5、ctrl_dt 0.02、history_len 0。

| ONNX | P50 (ms) | P95 (ms) | P99 (ms) | max (ms) |
|---|---:|---:|---:|---:|
| 单组 9999 | 0.0503 | 0.0684 | 0.0790 | 0.1945 |
| 联合 4000 | 0.0437 | 0.0595 | 0.0635 | 0.1231 |
| 联合 9999 | 0.0419 | 0.0572 | 0.0592 | 0.0693 |

这是单机推理微基准，无法替代本地 PC 的视觉、通信、调度及执行延迟测试。40 个 NPZ 的形状、有限性、单位四元数及 5 组 mimic 关系均通过 §9 阶段0检查；`resolve_recipe(..., verify_clip_hashes=True)` 实际返回 40 clips、frame_dt=0.02 s。抽检当前 05/clip_001 含 `reference_qpos (495,21)`, `wrist_pose_w (495,7)`, `object_pose_w (495,7)`, `link_pos_w (495,22,3)`。第38节早期 493 帧数据属于当时的转换样本，使用现有文件长度。后续须用 recipe/hash 锁定实际版本。

## 3. 上游部署可复用的接口及现有缺口

代码根目录 `/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/`。上游文档 `setup.md`/`setup_zh.md`、`deploy.md`/`deploy_zh.md`、`train.md` 描述固定右手夹具、250 mm 标记笔、Hikrobot MVS，相机 observer 先启动，policy 随后启动；发布版按组匹配 NPZ/ONNX，50 Hz；`pixi run export-onnx "$CHECKPOINT"` 在 checkpoint 目录导出 `policy.onnx` 和 `config.json`，L20 此次已有产物可直接用。

| 模块 | 已实现 | L20 所需修改/复用 |
|---|---|---|
| `scripts/pen_world_observer.py`, `lib/pen_pose.py`, `source_patterns.py`, `pose_visibility.py`, `camera_config.py` | camera/video/synthetic 三种源、custom tag 检测、PnP/可见性共识、腕标签固定世界、预览 | 复用视觉算法，标定新相机与真实笔；增加采集时间戳、质量、序列号、校准版本、掉帧统计、可配置 bind 地址。若 UVC/其他 SDK，替换抓帧源 |
| `lib/zmq_bridge.py`, `runtime/streams.py`, `lib/pen_frame.py`, `tag_frame.py` | PUB/SUB `tcp://*:5555`，缓存最近有效笔 pose，接收端将 xyzw 转 wxyz；tag→Hand2 palm；source-z→tracking-x | 保留坐标变换数学及有限性检查，替换 tag→L20 base 标定，新增实际 capture age/质量与版本校验、latest-only 队列策略 |
| `lib/motion_clip.py`, `runtime/obs.py` | 硬编码 20 关节/21 link、155 维；逐帧世界→腕局部；要求 `mediapipe_landmarks_w` | 合同驱动 21/22/16/157；L20 原生 NPZ 四字段，避免因缺 MANO 字段拒绝；训练顺序、边界和 phase 对齐 |
| `lib/onnx_policy.py`, `runtime/policy.py`, `config/pen_spin_policy.json` | Torch-free ORT CPU、单输入输出、预热；限定 Hand2 155→20、隐藏层 1024/512/256，运行时固定读全局 JSON | L20 独立 manifest + sidecar，核验 ONNX、clip、contract、配置及 hash；当前 Hand2 loader 会直接拒绝 L20，不可复用其常量 |
| `runtime/loop.py`, `session.py`, `main.py`, `cli.py` | 50 Hz infer，FROZEN→HOLD→POLICY、参考时钟、缓存位置差分、残差 EMA、限位、控制与可视化同进程 | 采用相同初始状态语义，拆分 IO/安全/可视化；固定长度改为 16 action、21 state；L20 本地调度、超时、显式 arm 和逐 tick 质量检查 |
| `runtime/hand.py`, `lib/hand2_adapter.py`, `hand_feedback.py`, `config/control.yaml` | Hand2 5×4 关节映射、反馈缓存、SDK gain readback、1000 Hz servo 和 20 ms 插值；Hand2 PID/effort/limit | L20 SDK 独立 adapter、原始码→弧度/拟合 DIP、独立安全限位、传输 worker、固件频率/增益/电流能力；不直接套用 Hand2 5×4 或 1 kHz 参数 |
| `runtime/preflight.py`, `safety.py` | clip/obs/限位/相机启动检查；3 s smoothstep 到首姿/零姿；键盘控制；Hand2 `curl` 的 15 个屈曲索引 | L20 特有装置/校准/反馈/故障门；20 ms 合同不匹配改为拒绝；明确安全保持与释放；不直接复用 Hand2 curl、零位、关节使能 |
| `runtime/viz.py`, `scene.py`, `scripts/pen_pose_viewer.py` | MuJoCo Hand2 live mirror、只读 pen-sim（独立 viewer） | L20 21 状态 FK、真实安装与 tracking 笔，复用 TopoRetarget 可视化；独立进程避免 UI 抢占 deadline |
| `tests/test_policy_control.py`, `test_hand2_gain_readback.py` | stub 下的状态转换、HOLD→POLICY 保留滤波器、非法输出拒绝、增益验读 | 保留行为参照，新增 L20 pure obs/action/fake SDK/故障注入用例 |

重点安全差距：`PenReceiver.latest()` age 是收到**最近有效消息**距现在的时间；缺笔消息仅计 `untracked`，旧 pose 保留。`runtime/streams.py` 明示没有 staleness policy，`loop.tick()` 只拒绝从未收到有效 pose，并继续消费缓存，启动才有 0.8 s age /50 mm/60° gate。相机 preflight 容许 1 s，只是连通性依据。`loop.run()` 在 headless 且无交互时自动进入 POLICY；`session/main/safety` 在进入 FROZEN 前会使能并缓动到首姿，reset/Ctrl+C 路径会发开手目标。`--sim` 默认开启的是实机镜像，`--no-sim` 仍控制实机，`--open-loop` 或 `--obj-from-ref` 也只是替换观测来源。L20 必须从独立无硬件 runner 开始，实机授权状态与观测检查独立于 UI/TTY。原 `pen-policy` 不用于 L20 本轮测试。

## 4. L20 推理、参考轨迹及坐标合同

### 4.1 张量及动作

以 `output/p5_l20_clip/contract.json` 的名称顺序为唯一入口，21 状态关节为拇指 `cmc_yaw,cmc_roll,cmc_pitch,mcp,dip`，后接 index/middle/ring/pinky 各 `mcp_roll,mcp_pitch,pip,dip`。主动索引 `[0,1,2,3,5,6,7,9,10,11,13,14,15,17,18,19]`；被动索引 `[4,8,12,16,20]`。四指 DIP=0.8917×PIP，拇指 DIP=1.1619×MCP，offset=0。22 link 顺序根 `hand_base_link`、五个 thumb link、四指各四 link，具体名称从 contract 读取。不要依赖 MJCF actuator 声明的顺序（声明起始为 pinky）或 SDK 线序。

actor 输入的确切拼接（半开区间，float32）：

| offset | 长度 | 实际内容 |
|---|---:|---|
| 0:21 | 21 | 当前帧 reference_qpos，全关节含 DIP，rad |
| 21:27 | 6 | 参考笔腕局部两轴点，tanh 有界 |
| 27:93 | 66 | 22 个参考 link 腕局部位置，按名称、xyz |
| 93:114 | 21 | `joint_pos_rel`（实际 q−训练 default q，含校准后 DIP） |
| 114:135 | 21 | `joint_vel_rel ×0.25`，实际 rad/s，含 DIP 速度 |
| 135:141 | 6 | live pen 的手掌局部有界轴点 |
| 141:157 | 16 | 上一策略步的 raw action（状态切换按训练重置） |

critic 额外加当前 22 link pos(66)、21 joint error、66 link error，共 310；实机推理只需 actor。笔轴点固定 `(+0.10,0,0),(-0.10,0,0)` m，依次旋转平移到腕局部，应用逐坐标 `0.15*tanh(p/0.15)`（m）；这是策略抽象的端点，物理笔长 250 mm。轴向自旋 roll 不进入两点观测，但 6D pose 仍用于视觉一致性、左右端身份/诊断和滑移分析。

动作原式（`mdp/actions.py::SingleHandResidualEMAAction`）在无模拟 encoder bias/mask 的 play 条件下为：

```
a = ONNX(obs)                             # 16 raw
r = clip(0.5 * a, -0.6, 0.6)              # rad
ema = 0.5 * r + 0.5 * ema_previous
q_des = reference_qpos[k, active_indices] + ema
```

训练还减仿真 encoder_bias、按课程随机冻结部分上一目标。实机用经标定的真实位置坐标映射实现编码器偏置补偿。不得再注入训练噪声/随机 mask 或重复 normalizer。实际读取三个 ONNX graph，均在 actor 首层 Gemm 前包含 `/normalizer/Sub`、`/normalizer/Div` 与 `normalizer._mean` initializer；PPO 配置 `obs_normalization=True`，网络 1024/512/256 ELU，ONNX 已含输入归一化。部署传原始 obs157，后续以 sim actor 相同输入的 golden 输出验收。末级安全层应用实物内缩关节限位、速度/加速度、碰撞包络、电流等；记录 `raw, clipped, ema, q_des, q_safe, sdk_codes, q_measured`，上一 raw 用 `a` 而非 `q_safe` 或 EMA。若下游持续饱和/安全裁剪，应暂停，政策动作与执行动作偏差意味着新的域偏移。`lead_frames=0`；动作和 command 用同一个 k；50 Hz，仿真物理 5 ms×4；EMA 在首次进入 HOLD 重置，HOLD→POLICY 保持 EMA 与 raw/qvel 历史，结束/故障后重新 arm 初始化。不要通过重复 1000 次/秒 EMA 改变时间常数。

### 4.2 参考/测量坐标变换

用 `T^A_B` 表示把 B 的坐标变换到 A。所有位移 m、四元数内部 wxyz、右手系、单位四元数且作半球连续性处理。原始镜像和转换已在 TopoRetarget 完成，运行时直接用 L20 左手 NPZ。

- 每个 clip 的 `wrist_pose_w[k]` 是 solver 输出的 `hand_base_link`（含原虚拟腕移动），并非 MANO wrist 或 `l20_wrist` mount。`object_pose_w` 已是 tracking-x。每帧先做 `T^H_Oref(k) = inv(T^W_Hclip(k)) T^W_Oclip(k)`；link 点同理。`commands.py::_configure_fixed_wrist_reference` 用固定 `T^W_Hfixed` 重建 object 世界位置并重新差分，其在腕局部的 command 保持一致。训练固定 wrist 来自 05/clip_001 frame0，实查为 `[-0.07136854, 0.15873055, 0.10825232, 0.23733522, 0.41453117, -0.46528983, 0.74521226]`（xyz,wxyz）。需要通过夹具使现实手掌相对重力方向匹配训练，绝对世界原点可任意；用水平/垂直基准或独立姿态测量确认重力在 H 坐标的方向。
- 设 C=相机、M=固定腕标志坐标（observer 已处理 OpenCV marker 轴半转）、H=L20 `hand_base_link`、S=笔 source-z、X=tracking-x。独立标定 `T^H_M`（实测刚性 tag 安装位置/方向）。PnP 提供 `T^C_M`, `T^C_S`，计算 `T^H_X = T^H_M inv(T^C_M) T^C_S T^S_X`，其中 `T^S_X` 只含 Ry(-90°)，对应 quat `[√0.5,0,-√0.5,0]`。observer 已发布 M 中的 S，消费端只需 `T^H_M T^M_S T^S_X`。中心不因 basis conversion 改变，source +Z 与 tracking +X 指向 A_top。若替代 tracker 已输出 tracking-x，跳过此旋转。ZMQ 原 wire xyzw → internal wxyz 仅转换一次。
- `lib/tag_frame.py` 里的 Hand2 `TAG_IN_PALM_POS=(-0.00300004,0.037157842,0.0632369)`, quaternion `(0.5,-0.5,-0.5,-0.5)` 与 viewer root 仅为 Hand2 参考。L20 用 CAD 夹具定位 + 标志实际尺寸 + 多姿态已知点/触点/第二视角校验，估计 extrinsic 及协方差，保存版本。禁止直接把镜像变换或手背/安装座当 `hand_base_link`；检查 rotation det=+1、零点、正向、A_top/A_bottom、重力方向。
- 标定误差预算示例：0.10 m 轴点半径乘 2°≈3.5 mm，腕角偏差还通过物体中心偏移传递。笔高速时 delay×速度 直接产生位置误差，角速度 10 rad/s 时 20 ms 相当于 11.5°。建议静态中心 RMS ≤2 mm、P95 ≤3 mm，轴角 RMS ≤1°、P95 ≤2°，腕 extrinsic 平移 ≤2 mm/角度 ≤1°（初始设计目标）；分别测多个位置/姿态，像素重投影小也需实际毫米校验。相机/夹具移动后重新标定或重新采样，禁止仅靠 offset 抵消系统旋转误差。

### 4.3 相位与 reset

启动状态设计为 DISARMED（只读）→ PREPOSITION（人工有意启动且受限缓动）→ FROZEN（等待放笔）→ HOLD（k=0，策略按 50 Hz 更新）→ RUN（k 每 20 ms 增 1）→ SAFE_HOLD/RELEASE/ESTOP。所有状态转换、相位、目标下发归本地唯一控制进程。首帧 hold 训练概率 0.15、0.5–3 s，评估 1.0 s；仿真 hold 下物体及参考 joint vel 为零。真实放笔保持静止，使用真实反馈速度、人工确认夹持及笔姿态稳定，再允许播放，绝不人为注入首帧参考速度到 state。报告第45节源初速与 hold reset qvel 的差异、注入源速度反而恶化位置误差，说明该过渡须成对验证。HOLD→RUN 不能跨过首帧、重置 EMA，或自动快进追赶延迟。

对照 `MotionClip` wall-clock index、`commands.py` frame_id 以及 `l20_eval_full.py` 按 applied frame 计误差。采用 monotonic 的绝对 deadline，记录 planned/applied k 和提交时间。严重 deadline miss 暂停相位并进入安全状态；禁止堆积历史目标后快速补发。速度下降/慢速播放是新的动力学条件，先用 sim 和台架检验；保留 50 Hz 推理间隔，通过受限参考段/新相位映射验证静态、小幅运动。clip 结束明确转入有时限的 SAFE_HOLD/释放方案；`--hold-last-frame` 不能成为无人值守持续夹持模式。

## 5. 实机感知、标定与日志清单

| 感知/信号 | 优先级与用途 | 实施/验收建议 |
|---|---|---|
| 笔 6D pose | 必需，actor 两轴点 + 安全 | 上游 250 mm 笔、两个 18×18×36 mm 端盒、178 mm 露出杆，tracking 光滑 core 14.9 mm、环纹/交叉纹外径约16.9 mm；两端身份不同，`SOURCE_1X2_18` 自定义 18 pattern（不同于标准 ArUco/AprilTag 数字 ID），layout 给 3D corners；至少 2 tag，优先 ≥2 非共面，检查姿态翻转、时间连续性、重投影和点深度 |
| 腕基准和固定挂载 | 必需 | 上游 wrist 是 AprilTag36h11 ID0，black edge 50.4 mm；刚性安装，默认 100 样本固定世界，采样后验证夹具/相机未动。L20 左手重新标定 tag-to-base 并测重力方向；标签可换布局/多标签，坐标须统一 |
| 相机 intrinsics/extrinsics/ROI | 必需 | 棋盘/Charuco 标定真实分辨率/镜头/焦距/畸变（标定图与工作距离）；K 的 cx,cy 按 sensor ROI offset 修正，软件 ROI 确认坐标是否恢复至全图；不复制上游 K。上游 `camera.yaml` 1280×1024、90 fps、5000 µs、gain 11.129，仅参考。斜视、补光、锁曝光及焦距，记录实际 fps、曝光/触发、USB/GigE 延迟、丢帧 |
| 主动位置/速度 | 必需 | 实际 16 通道，有时间戳与有效标志；21 状态包含推算/测量 DIP。速度用新鲜测量差分（真实采样 dt，避免同缓存重复差分制造锯齿），低通延迟实测，若 SDK 仅配置 speed 则不能当 qvel |
| 电流、温度、故障、通信 | 安全必需的反馈类别 | 明确可读字段语义、单位、刷新率；故障/通信失效独立 watchdog，电流若 SDK 无可信回读需确认固件过流保护及外部测量；温度与电源监测，按厂商安全限值设 gate。总线/固件故障事件与实际位置反馈保存 |
| 接触、滑移及掉笔 | 安全必需，策略输入之外 | 笔中心/轴向偏差、相对手掌速度、FK 指节-笔间距、关节跟踪误差、经标定电流联合推断；不能把视觉近距离当接触力。可选独立视角高速录像/力计/触觉；接触突然消失、笔落入接盘、失去追踪均触发暂停 |
| 时间与相位 | 必需 | 相机曝光中点/硬件时间、host recv/PnP/发布、SDK 四组读回各时标、obs snapshot、policy start/end、实际 target 下发或 ack；单机 monotonic ns，墙钟用于日志跨机。多设备硬件时钟转换成 host monotonic 并估计 offset/drift，不跨主机直接减 monotonic |
| 触觉阵列/指尖力 | 可选，优先作为旁路安全/诊断 | SDK 有触觉接口，报告用户规格 6×12/200FPS 待硬件确认；确认各指是否装配、实际响应、零偏和方向、摩擦滑移特征。当前 actor 不含触觉，加入输入需新模型 |
| OptiTrack/Vicon/多视角 | 替代或校验笔 6D | 可用带唯一 marker constellation 的刚体追踪作高频基准，标定到 H、笔中心和 A_top；额外标记质量/惯量影响要称重。双相机需时钟同步与外参，融合避免遮挡误匹配 |
| IMU | 可选补充 | 角速度或短时遮挡辅助，绝对位置仍依赖外部观测；需轴向、漂移、同步与重量校验，先记录对照再融合 |

`pen_pose.py` 当前 `min_tags=2,max_reproj_px=4.0`，单面可能有多解，使用可见性及近像素误差候选的连续性辅助；`--min-faces 2` 可拒绝单面解，但会降低 coverage，要比较 1/2 设定的 valid ratio、最大连续 dropout、误判/翻转。Pen tag 需匹配实际 face 方向与尺寸，不能直接把方形 PNG 方形印到长方侧面；腕标准 AprilTag 与笔自定义 pattern 区别明确。上游 `--no-world-tag` 发布 camera frame，仅 bench 使用。

训练中的 CameraModel（`pen_spin_env_cfg.py`, `mdp/observations.py`）设 episode 固定平移 bias ±8 mm、姿态 ±0.05 rad；每 tick noise ±2 mm、±0.015 rad；固定 lag=1 tick（20 ms），burst enter 0.03/continue 0.78/max 40 ticks（0.8 s），关节位置噪声 ±0.015 rad、速度项噪声 ±0.05（另有 encoder bias ±0.01 rad），动作 mask 最高 6%、3 DoF、1–5 ticks。旧文档约 21 ms pipeline 是 Hand2 实测的参考；实际设备应测 exposure→consumer age、P50/P95/P99/max、valid pose 比率和最长连续丢帧，按首帧/hold/旋转/遮挡分段统计。模拟对扰动的容忍度是训练分布，安全 watchdog 必须使用更严格的实物阈值。

建议相机目标 90 Hz（至少 50 Hz 有效姿态输入能力），无遮挡静态 valid ≥99%、运动测试 ≥95%，优先实现连续无翻转；曝光到 policy 读取 age P95 ≤30 ms、P99 ≤40 ms，连续 2–3 个 policy tick 失效即暂停，按实际速度和停止距离调严。若 camera frame 未提供真实 exposure stamp，标注估计来源/精度，用闪光 LED/运动转台、高速视频或硬件触发对照量化端到端时延。在完整候选 reference 的运动包络及遮挡条件验证，独立 ground truth 测误差，而非只看静态检测率。

## 6. 本地 L20 SDK 适配调研

已读取 `/home/chenyc/codes/Linkerhand_L20_SDK/README.md` 及 `LinkerHand/linker_hand_api.py`, `LinkerHand/core/can/linker_hand_l20_can.py`。此副本为社区修复版（原官方 v3.1.1），README 既有验证记录是 V11 左手、固件 V1.0.10、PCAN-USB 1 Mbps；用户确认本机已能控制，仍需核实本机 SDK 版本及实际适配器。支持 Windows PCAN-Basic / Linux SocketCAN 或 PCAN，左手 ID 示例 0x28（右 0x27），`LEFT_HAND.EXISTS` 匹配实物。以下全部是文件证据，当前没有硬件事务执行。

### 6.1 协议映射、反馈和时序风险

SDK `get_state()` 与 `finger_move()` 都是 20 个 byte slots（四组五指列，0..255，拇指/index/middle/ring/little，little 对应 pinky）；ROLL 仅拇指有效，其他四槽保留。候选映射如下，必须逐轴标定确认：

| SDK slot（0-based） | 作用 | 对应仿真候选 |
|---|---|---|
| 0 | thumb ROLL | thumb 一个 CMC 轴，具体 roll/yaw 待核 |
| 1–4 | reserved | 固件规定的保留值，待确认 |
| 5 | thumb YAW | thumb 另一 CMC 轴 |
| 6–9 | 四指 YAW | 各 `mcp_roll` 候选 |
| 10 | thumb ROOT1 | `thumb_cmc_pitch` 候选 |
| 11–14 | 四指 ROOT1 | `mcp_pitch` 候选 |
| 15 | thumb TIP | `thumb_mcp` 与 `thumb_dip` 耦合后的接口角待辨识 |
| 16–19 | 四指 TIP | `pip` 与 `dip` 耦合后的接口角待辨识 |

README 的四指 YAW 0–30°、ROOT1/TIP 0–75°、thumb TIP 0–155.7°，与 URDF 四指 mcp_roll ±9.74°、mcp_pitch 0–80.21°、pip 0–89.95°及拇指 mcp+dip 最大约130°的含义/范围有差异。无法直接按 255 线性映射 URDF 限位。校准表每个主动轴存 slot、符号、零偏、有效 code min/max、实测 code↔rad 曲线及误差/迟滞、被动 DIP 拟合和工作温度/载荷；先向高低码逐小步验证视觉/量角器，含往返与多关节构型。只有通过校准的 16 通道才允许映射实机；从真机独立测 DIP 负载下曲线，暂无直接测量可先估算 q_D/qd_D，日志标明 estimated 并用相机 FK 验证。勿把估算 passive 状态标成 encoder 测量。若实际耦合明显非线性/迟滞，考虑 lookup/显式耦合模型和观测域重验。

- `finger_move`→`set_joint_positions` 发四个 CAN 位置帧 0x01/02/03/06；`send_command` 每次默认 sleep=2 ms，四帧命令固定开销至少约 8 ms，非原子更新。`get_current_status()` 四次发送无参数查询，每次 sleep=10 ms，合计至少约 40 ms，再读 `x01..x04` 缓存；且缓存组无一致的 cycle seq/age。串行调用读后写最低约 48 ms，超过 20 ms；仅闭环 50Hz 理论条件也不满足。`get_current_pub_status` sleep 10 ms 后返回旧缓存，无新鲜度保证。`receive_response()` 后台线程 `bus.recv(timeout=1s)`，`send_command` 故障重连路径有两次 1 s sleep。不能让这些阻塞发生在策略 tick 或安全线程内。
- `get_speed` 0x81 返回每指五个值，与 `set_speed` 同参数码，可能是速度设定而非实际关节速度；`get_torque()` 在 L20 返回五个 0，不能当真实力矩。`get_fault` 0x07、`get_temperature` 0x09/0x0b/0x0c/0x0d、触觉/矩阵接口存在，真实返回格式、刷新/故障编码仍需核验。
- **特别注意电流接口冲突**：本地 `get_current()` 通过 `send_command(0x06,[0])` 请求，而修正版 0x06 同时定义成 TIP 位置；`process_response` 有两个 `elif frame_type == 0x06`，首个已覆盖为写 `x04` 的 TIP 缓存，后面的分支不可达。读取电流前先通过厂商当前固件协议和抓取既有安全查询帧确认指令语义，不能直接调用该方法或遗留 `set_electric_current` 当通用电流功能；`clear_faults` 是写操作。README 也注明扭矩码有固件下限、拇指自锁，`torque=0` 未必可松开。
- 初始化会建 CAN bus、触觉查询与后台接收，可能配置网络接口，需核查 `OpenCan` 及本机版本；只读测试先被动监听 CAN/静态审核，不运行 README `simple_test.py`, `test_sdk.py`, 示教/GUI 等包含运动或扭矩设置的脚本。设备启停/disable 的 L20 固件行为尚未明确，关闭 CAN 连接不能视为实机停止。

建议 adapter 采用一个独占总线的 worker（先用 fake transport 对照编码），后台异步发送经验证的读请求，接收线程给每个响应组打 monotonic stamp 并组装有质量的新鲜状态。命令 queue 容量 1，最新有效 16 目标映射为 20 槽位；整组依次发出，测首/尾发送时间和回读，异常部分写入必须立即锁定安全状态。记录 CAN bus load、error/drop、RTT、反馈组 skew、量化、实际关节响应，并配置有界生存时限与本地硬件 watchdog。若 SDK 只提供当前同步接口，需针对已确认 protocol 实现非阻塞查询或依赖厂商提供的主动上传；先做只读 benchmark 判断实际新鲜反馈能否满足 50 Hz。不能通过复用旧 cache 把表面循环频率当成读写频率。上游 Hand2 1000 Hz 是自己的 SDK/MIT 伺服接口，L20 产品“500 Hz 通信”也尚非吞吐实测。L20 使用经过验证的固件内环 + 本地目标频率（先设计 50 Hz，能力可证实再加本地插值/更高频传输）。

## 7. 网络与进程拓扑

### 7.1 推荐方案 A 与可选 B/混合

```
服务器（训练、评估、导出与版本库）
    | SSH/SFTP/rsync：策略 + manifest + NPZ + contract / 离线日志
    v
本地 PC（同一 monotonic 时间域）
  Camera grab/PnP ── latest valid pose ──┐
  L20 CAN worker ─── measured q/status ──┼→ obs/phase @50Hz → ORT CPU → safety/limits → target mailbox
  local manifest/reference + last_raw ────┘                                  |                   |
      async logger + separate viewer <──────── telemetry ────────────────────┘                   v
  物理急停/固件 watchdog ───────────────────────→ 本地 CAN/驱动内环 ←── validated targets ─────────┘
```

A 本地完全闭环。服务器/网络断开仍可按本地安全条件运行或结束；带宽用于非实时日志和模型，其大小数 MiB 可直接复制。推理 50 Hz，建议 camera 90 Hz、关节反馈希望 50–100 Hz 有效更新（具体由 CAN 实测）、健康状态例如 5–10 Hz 或事件触发、日志 50 Hz+所有异步原始事件。可视化 15–30 Hz 独立。局部视觉处理不上传原图进闭环。上游 deployment env 是 torch-free 推理路线，可按本机 OS 安装独立 ORT/numpy/OpenCV/pyzmq/SDK。上游 `pixi.toml` 仅列 linux-64（glibc 2.34），Windows 下 `runtime/safety.py` 依赖 termios/tty，建议直接原生 Python 适配，不默认通过 WSL 转发 CAN 或相机。

B 远程推理（备选）：本地仍完成 camera/PnP、q/qd、phase、obs157、watchdog、残差 EMA/限位/16→20 码、执行；服务器收到 obs 仅运行 ONNX 并返回 raw16，策略为 feedforward history_len=0。local 决定该 raw 是否与请求/phase/版本一致及是否应用，过期结果丢弃。这样即使远端失联也可安全停止。备选将远端输出 q_des 也需本地执行独立裁剪并验证 phase；更推荐 raw16，EMA 与 last_raw 由本地持有。

混合方案：本地 A 为主，服务器订阅日志/观测镜像，异步 shadow inference，验证相同 obs 的 raw/误差，展示或离线回放；切换策略只在 DISARMED 人工确认和重置状态时。若未来必须 B，只有实际网络在高峰负载下满足下述门槛且离线故障注入通过后才启用。当前 SSH `ssh chenyc@202.120.37.49` 是用户提供的本地→服务器访问方式，未实测 RTT、带宽、路由、NAT、端口开放或服务器反向可达性。

1 kHz 目标/servo 周期只有 1 ms，互联网 RTT、TCP 重传、OS 调度、Wi-Fi、NAT、GC 都可能超时多个周期。把高频 servo 放到跨主机网络会使反馈和控制过期、引入不确定相位滞后、不同关节目标不同步；稳定的阻抗/电机闭环和失联保护必须由本地控制器/驱动固件维持。网络访问只需要在 50Hz 级交流低维数据，Hand2 1000 Hz 也没有跨网络。

### 7.2 传输比较

| 方式 | 延迟、抖动和丢包 | NAT/安全 | 成本与用途 |
|---|---|---|---|
| ZMQ PUB/SUB over TCP | 简单低延迟，慢订阅端可能丢/排队，重连会漏，TCP 重传造成 head-of-line；单条 JSON 可 latest-only | 现有默认 `*:5555` 无认证/加密；跨 NAT 需主动连接或 VPN/隧道，限制 bind 和防火墙 | 最低复用成本；同机 observer/遥测最佳；网络推理另配关联 ID 的双向消息 |
| ZMQ DEALER/ROUTER 或普通 TCP | 非阻塞请求/回复、队列可控；TCP 可靠有序也可能把旧结果迟送 | TLS/VPN/CURVE 或 SSH 隧道，TCP 客户端可主动连服务器 | B 建议首选有界双向异步请求/回复；不用严格阻塞 REQ 或无限重试 |
| UDP（有序号和校验） | 无重传排队、可丢、乱序、重复；需应用版本/完整性/TTL 和测量；不能保证硬时延 | UDP NAT 映射时限、防火墙；WireGuard 等加密认证隧道 | 低负载/有线 LAN 可比较，针对短时效目标有价值，实现及故障注入成本较高 |
| WebSocket | TCP 延迟/阻塞特征，帧和 JSON 开销可控 | WSS/TLS 可复用 HTTPS 与反向代理，NAT 易 | 适合监控 UI 与远程日志，50Hz 技术可行但无实时保证 |
| gRPC streaming | protobuf 开销小、HTTP/2 flow control/重连/拥塞可能排队 | TLS/mTLS、端口/代理配置 | 接口/类型更完整，部署依赖多；适合成熟服务，首期无需 |
| SSH 隧道 | TCP 转发，叠加连接/加密、拥塞与重传，测量需在实际隧道内 | 本地向已有 SSH server 发起端口转发，localhost 限制；反向端口须经配置核实 | 模型/日志最自然，B 可 bench；避免暴露未认证 PUB/控制端口 |
| 同机/有线 LAN、VPN | 同机 IPC/loopback 延迟最小；LAN 仍受排队，VPN 封装不消除公网波动 | LAN 防火墙/隔离 VLAN；VPN WireGuard/Tailscale 等视单位网络政策，身份与 ACL | A 用 localhost 即可，B 首选可控有线网络，VPN 用于可达及认证 |

低维数据量 `157 ×4 ×50=31,400 B/s`、raw16 回复 3,200 B/s，另计元数据/协议/日志；带宽小，决定因素是尾延迟和 sample age。图像最好保留本地，视频仅独立低优先级通道上传。ZMQ 可设置 `SNDHWM/RCVHWM` 小值、单消息 `CONFLATE` 或显式 drain-to-newest 并做 seq/age gate；这些是未来 L20 修改，当前代码未设置上述 latest-only 限制。持久化日志独立有界队列，满时计数且不阻塞安全环。

### 7.3 消息契约（建议 schema v1，示例字段非现有实现）

初期使用 UTF-8 JSON 或定长 float32 binary + JSON header，字段在本地/远端一致。单位明确，帧/版本不可隐式推断。

```json
{"type":"pen_pose","v":1,"session":"run-id","seq":120,"clock":"local-monotonic","capture_ns":1000000,"publish_ns":1200000,"frame":"wrist-tag","pen_basis":"source-z","calibration_id":"cal-id","world_fixed":true,"valid":true,"position_m":[0.0,0.0,0.1],"quat_wxyz":[1.0,0.0,0.0,0.0],"tag_ids":[1,2],"faces":2,"reproj_px":0.7,"ambiguous":false}
```

当前 observer wire 为 `world_fixed` + `pen.position.{x,y,z}` + `pen.orientation.{x,y,z,w}`，无 `capture_ns`, `seq`, quality；miss 仅发送 world_fixed。新 v1 应显式 `valid=false/reason`，无效时保留上次有效值用于显示，且不得更新有效 capture age。SDK snapshot 类似 `type=hand_state`, `state_seq`, `per_group_capture_ns[4]`, `q_rad[21]`, `qd_rad_s[21]`, `passive_estimated`, `raw_codes[20]`, `current_a`, `temperature_c`, `fault_bits`, `valid`, `group_skew_ns`，字段不可得用 null 与 availability 标识。

- B 请求 `type=infer_req,v,session,req_seq,obs_ns,pen_capture_ns,joint_capture_ns,clip_id,applied_frame,phase,state,policy_sha256,contract_sha256,calibration_id,obs_f32[157],deadline_local_ns`，reply `type=infer_reply,v,session,req_seq,applied_frame,policy_sha256,raw_action_f32[16],server_compute_ns,status`；JSON 中数组长度必须验证。local 记录 request send/receive RTT 并自行算年龄，reply 回显 seq/deadline 所属时间域；远端只使用自身 processing duration，不直接比较本地 mono ns。策略版本不符、重复、旧 session、错 phase、超 TTL、异常、NaN/Inf 均丢弃。发送方/接收方无权限直接绕过本地 arm/safety。
- 本地执行命令记录 `type=target,q_rad[16],sdk_codes[20],req_seq/applied_frame,valid_until_ns,calibration_id,limits_version,mode`，每条只消费一次，watchdog 检查真实写入时间/反馈。设备无 ACK 时标明 write success 仅指 host send，实际执行用反馈确认。日志记录实际命令及安全覆盖；heartbeat 独立 5–10 Hz，指令 watchdog 20 ms 级，急停物理链路独立。
- 统一 UTC timestamp + monotonic per host；跨主机比较单向 delay 需要 NTP/chrony 偏差界（有条件 PTP/硬件时间戳），建议估计误差 ≤1ms，记录偏移/漂移。也可回显请求 ID 用本地单钟准确量 RTT。重启生成新 session。所有录像与日志用 calibration/policy/motion hash 关联。

### 7.4 时延预算与失效行为（初期建议，实测调整）

异步 camera age 与 policy tick budget 分开。50Hz 每步 20 ms；本地建议 obs/snapshot ≤1 ms、ORT P99 ≤2 ms（含临近视觉进程负载）、安全检查+入 mailbox ≤2 ms、实际本地发送目标整组 P99 ≤10 ms（测完整路径，不能忽略 8 ms SDK sleep），留约 5 ms 调度/抖动。camera 曝光到采样 P95≤30 ms/P99≤40 ms；q feedback age P95≤20 ms、P99≤30 ms，组内 skew 建议≤5 ms，超过需测策略对偏差的敏感性。连续运行 ≥10 min 测 policy 周期 P99 ≤22 ms、无连续 miss、完整 target ≤20 ms。若无法满足，先优化本地 worker/SDK，勿直接启动闭环。

B 额外 RTT/排队/序列化，按每步本地阶段实测剩余预算设置 timeout，例如要在策略请求发送后 ≤8 ms 收到 raw 且整组 target 当期完成，RTT P99≤8 ms、max 不超过本地 deadline，1000 级 pings 及应用层 loopback/echo 持续 ≥10 min、并发视频/日志测试。这是设计分配，实际 network gate 可由完整 latency trace 重算。包丢失率、迟到结果比例、抖动、连续超时、clock offset 都需记录，WAN 未测不作可用性承诺。

| 事件 | 本地安全策略（待实测） |
|---|---|
| 单帧视觉无效/远端迟到、q 仍新鲜 | 禁止使用过期 raw、冻结 reference phase；短暂保持上一已验证安全 target（电流/碰撞 gate 持续检查）；只允许有限时长 |
| pen age >40–60 ms 或连续 2–3 tick missed、q age >40 ms/组不一致、CAN/远端断连 | 进入 latched SAFE_HOLD，禁止新轨迹推进；初始设计最多 100–200 ms 保持，之后按已验证情景选择缓慢受限松开到接盘/停机；若 feedback 不可信，不走计算位置缓动而触发固件/硬件安全停止。重新拿到观测仅允许人工 re-arm、重置 phase/EMA |
| 笔超出 50 mm/60°或端身份翻转、快速滑移、落笔、夹具偏移 | 立即冻结/停止策略，保护夹具接取；真实持笔前 placement 建议≤10 mm/10°，hold 内偏差逐步收敛且状态稳定再启 RUN；实际 episode error 按 sim 可达性、停止距离设低于危险运动边界的门，不能放任到 50 mm |
| 过流/过温/机械卡滞/超限、异常 NaN、急停、严重故障 | 解除 arm，优先设备明确支持的硬件急停/安全断能，必要时由操作员处理自锁夹持；阈值来自厂商和本地校准，严禁虚构物理电流上限。故障 latch，不自动清除/重连后运动 |

`zero-residual` 只可在已独立确认安全的静态参考姿态使用并缓慢过渡。研究报告第52/57节的零残差参考跟踪本身会掉笔，故不能作为失联后继续播放方式。松开前须有接盘且路径无夹伤，hold last 也须限时并监测持续电流。手动急停回路需现场测验证（包括程序卡死、断 USB/CAN、断电时自锁/释放），软件 Ctrl+C 仅是普通结束。

## 8. Sim-to-real gap 的补齐与验证顺序

以研究报告第14–21、38–41、45–57、58/60节为证据。旧试验（1 ms 或 2 ms、hold=20 ms、原接触参数）与当前 5 ms 对齐训练模型须分开看。

| 问题 | 已有证据 | 下一阶段优先级和动作 |
|---|---|---|
| 手模型/传动与限位 | 21 revolute、16 actuators、5 joint equality，软约束残差不是跟踪平台主因。refsafe/dt 效果明显；5 ms 下过硬 0.001 s 失稳。显式 16-DoF 刚性耦合尚未做。原 URDF effort=1/velocity=1，无 transmission/dynamics | P0：确认 SDK 映射、DIP、方向、机械/软件限位、量化、反馈延迟/所支持控制模式，导入 sim 的受限执行模型。再决定显式耦合是否需要，保持当前 5 ms/0.005 s equality 基线。仿真 kp=1,kv=0.03、侧摆 ±0.3 Nm/其他 ±1 Nm 是估计，手的固件控制不能按此写入 |
| 质量惯量 | 原 URDF 0.18054 kg；22 mesh 焊接后数学可用；按历史方案总质量改为1.2 kg、固定掌0.672 kg、动态0.528 kg。Hand2 0.6878 kg 左右、动态约0.387 kg。移动质量×0.733 仅微改善 mean、gap 变差 | P1：整手/笔称重、掌与活动指节质量 CAD 核实、COM/摆测与实物 step response。固定腕时安装刚度/重力方向更关键；按辨识误差重新设惯量 DR |
| 局部接触几何、碰撞对 | L20 22 mesh、Hand2 10 capsule+11 mesh overlay；真实接触/掌撞笔及摩擦法线会改变力矩，原 mesh 可用但凸代理/接触点跳变。旧诊断中圆柱–mesh 单接触换24边笔代理后产生0.23–0.68 mm接触斑，消除部分近零gap法线翻转，但150步误差未改善。135 个结构候选 exclude 有审计背景，需保留 distal 与可接触表面 | P0：检查首批候选 clip 的指腹、指侧、掌与端盒交接、深度和近邻碰撞，结合实物 FK/点云/照片。P1：对实际接触区做 L20-specific capsule/多凸块拟合（对法线、距离、接触覆盖、signed gap、接触时序做配对），尤其近/中节，保留贴近实物的末节与掌；仿真先对比再决定是否改模型。粗略 capsule 零样本双向不迁移，300–400 iter 续训曾恢复同级但穿透加深，故当前保留 mesh checkpoint；正式拟合及策略重新验证是投入新接触代理的前置条件 |
| 摩擦与接触求解 | 训练默认 L20 mesh `condim=4,priority=1,friction=(0.7,0.005,0.0001),solref=(0.02,1.5),solimp=(0.9,0.95,0.001,0.5,2)`, `impratio=2`, pyramidal；笔0.030 kg，训练质量/尺寸/摩擦 DR。第50–51节观察摩擦锥与法线变化：金字塔弱方位摩擦模型影响早期拇指滑移，elliptic 改善旧零残差短窗、150步仍失败；按接触对提高摩擦短窗改善但长窗变差，已训策略直接切换 max~59.6 mm、gap −11.8 mm | P0：实际笔材质/涂层/胶带/指腹接触参数测量。用称重、斜坡/拉力计测静动态摩擦及方向差异，以 `mu=tan(theta_slip)` 或 `F_t/F_n` 估计；缓慢扭转测扭转阻力及载荷依赖，记录材料/温度。小范围 sim DR 和实际接触验证，不擅改 solver 摩擦锥/放宽残差 |
| 笔的实体 | 上游 ring/cross/tape 多表面，端盒质量、贴纸、额外传感器影响 COM/惯量。0.0255/0.030 kg 旧评估差别较小 | P0：称真实装配后的长度、有效杆径、端盒尺寸、质量/COM，简单摆测惯量和端到端标记中心偏差；在 sim hardware pin 尺寸/质量及 DR 中核对，重新跑目标单 clip/参数邻域 |
| 固定腕与启动状态 | 固定训练 wrist rebase；首帧非零参考速度与静止 hold 差异，注入源速未改善；早期 30–40 mm 收敛瞬态，掌触端盒可反向笔角速度 | P0：固定真实腕重力姿态、稳态预抓握，再以实际 k/时间/速度配对；用 `l20_reset_state.py` 导入仿真 reset pose（采集的估计初态需离线验证顺序/坐标），对 hold/first-150 与整段分别统计。仅在 sim 验证后选起始姿态或慢速前缀 |
| 长期滑移/掉落 | 联合4000仍 11/40 超 50 mm，最终 14/40；尤其 group03 早期稳但中后段失手；历史 Hand2 每组40/40 | P0：选有完整回放且 margin 足够的段，重复少量 deterministic 与扰动 replay；动态真机前必须有同组同参数下整段支持，短前缀实验也按已验证前缀及人为安全边界执行。group03 长序列暂缓，后续有新需求才做 targeted 长段/晚段采样与复训。禁止用短150步或零残差判定全程成功 |
| 观测/执行延迟和数值异常 | 已有 synthetic camera noise/lag/dropout、encoder noise/mask，训练日志异常；上游真实执行 cache age 无 guard；L20 SDK 查询等待超预算 | P0：录真实观测及执行时延，在单环境 CPU 对既有策略模拟实测延迟、漏帧、量化、limit/slew/feedback skew；注入 nonfinite、乱序、停相机，验证保护。若分布超训练范围或跟踪性能大幅下降，先修链路/标定，再评估是否需要小规模定向训练 |

P0 是进有保护的物理试验前必做的合同、标定、传动、传感、回放/失效核验，部分硬件物性只能在只读/安全小幅台架阶段测到；P1 为放开连续动态转笔前物理域对齐。正式 capsule 拟合有价值，但不作为开始只读感知、SDK 测量的前置条件。历史消融证实改变接触代理会导致策略失配；若实测 mesh 足够贴合且候选通过接触域验证，可以保留 mesh。如果必须采用 capsule，则拟合、对比、重新训练或微调并全长复验后才能使用相应策略。现阶段不安排大规模训练。

### 8.1 验收指标

沿用研究报告 §57 的分层门，并结合 §58/60 最新结果：

- 仿真生存门：目标 clip 全长 max≤50 mm、每 clip 接触缺失<1%、报告完整阶段/最坏 clip、无非有限数及失稳终止、不丢实际施加参考帧。超 50 mm 的观测本身不等价于真机掉笔，真实 drop 用独立视频/接盘/接触等核实。
- 仿真精度目标：P95≤10 mm/max≤20 mm 为部署级；P95≤20 mm/max≤30 mm 为近上游过渡门。早期 hold 和 first-150 单列，报告姿态轴角、中心、速度。05 两个推荐 ONNX 的组均精度未过完整部署门，允许按阶段进行有保护辨识；04/006 联合4000在历史单次评估达到过渡门。需重复后再判定其稳健性。
- 仿真接触质量：有报告 min gap、P5/P95、有效接触段/比例、真实接触包络，暂以 min gap≥−6 mm 作为待验证筛选值。上游也有 −3 至 −5 mm 等软接触，旧 ≥−1 mm 门不适用；真实手不可用仿真穿透代替接触压力/结构安全检查。mimic max<0.15 rad 为暂定数值诊断门，最新部分 clip 超过。残差饱和高须报告（05 单组9999约83%），不能直接调整动作权限，±1.2 消融无改善。
- 实机安全/精度指标：每段独立统计实际 q 跟踪、末级裁剪次数/幅度、各关节码/电流/温度、实际最大速度、失联/急停响应时间、夹具移动、中心 P95/max、轴角 P95/max、接触与滑移、任何笔落盘均记失败。部署级门在能够稳定实现上述合同、实际接触及重复安全后逐渐逼近仿真精度目标；初期有保护辨识允许低速/小幅、范围内的误差并量化实际上限。大幅 residual 是当前策略学习特征，不能把其全幅动作直接视作台架可接受目标。

## 9. 分阶段落地、验收与回退

每阶段均生成独立 run ID、artifact hash、参数与结果记录。下面给出下一阶段要执行的检查及示例命令；本轮执行了 §2.1 的纯 CPU ONNX/全40段 NPZ/recipe hash 检查。硬件阶段为拟议计划，必须等现场条件具备并由操作者控制实机动作。

### 阶段 0 — 纯离线合同、回放与假设备

输入：固定 wrist、合同、匹配 checkpoint/NPZ/recipe，已有全长度 JSON。验证 40 clip shape/order/dtype/hash，所有帧有限、四元数单位化、rebase 与 command 一致；用训练侧单环境采集 obs/动作/目标 golden vectors（包括 reset + HOLD→RUN、最后帧、DIP 值和偏置），与 numpy L20 runner 逐元素对比（参考容差 abs≤1e-5，raw≤1e-4，需以 float32 误差复核）。验证 clip 到 ONNX 到 active target 映射，测试 `ActionMap` 连续三步及重置/EMA。默认运行 fake adapter；检查拒绝错误 task/模型宽度/hash、非有限观测、错序、低质量笔 pose、断流、急停和 headless 自启问题。注入延迟、丢包/重复、CAN 部分写失败，在 fake transport 中检查安全状态转换；任何错误进入 latched fault，修复前留在本阶段。

只读命令，运行于服务器当前环境：

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
export PYTHONDONTWRITEBYTECODE=1
sha256sum output/p5_l20_clip/l20_policy_iter9999.onnx \
  output/p5_l20_clip/l20_policy_allgroups10k_iter4000.onnx \
  output/p5_l20_clip/l20_policy_allgroups10k_iter9999.onnx \
  output/p5_l20_clip/contract.json output/p5_l20_clip/recipe_all_groups.json
cat output/p5_l20_clip/l20_policy_allgroups10k_iter4000.config.json
```

可在服务器或本地 PC 的独立 Python/ORT 环境执行此检查（本地把 `BUNDLE` 改为下载目录，保持相对文件名）。零输入只是 IO/有限性/CPU 微基准，配合后续真实 golden obs 持续加载测试。

```bash
BUNDLE=output/p5_l20_clip "$PY" - <<'PY'
import os, json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
p = Path(os.environ['BUNDLE'])
c = json.loads((p/'contract.json').read_text())
assert len(c['joint_names']) == 21 and len(c['link_names']) == 22
assert len(c['active_joint_names']) == 16
assert [c['joint_names'].index(j) for j in c['active_joint_names']] == [0,1,2,3,5,6,7,9,10,11,13,14,15,17,18,19]
clips = sorted((p/'clips').glob('*/*.npz'))
assert len(clips) == 40
for f in clips:
    with np.load(f, allow_pickle=False) as d:
        n = d['reference_qpos'].shape[0]
        for key, shape in {'reference_qpos':(n,21), 'wrist_pose_w':(n,7), 'object_pose_w':(n,7), 'link_pos_w':(n,22,3)}.items():
            assert d[key].shape == shape and np.isfinite(d[key]).all(), (f,key)
        assert n > 0
        for key in ('wrist_pose_w', 'object_pose_w'):
            assert np.allclose(np.linalg.norm(d[key][:,3:],axis=1),1,atol=1e-4), (f,key)
        for passive, active, ratio in [(4,3,1.1619),(8,7,.8917),(12,11,.8917),(16,15,.8917),(20,19,.8917)]:
            err = np.max(np.abs(d['reference_qpos'][:,passive]-ratio*d['reference_qpos'][:,active]))
            assert err < 1e-4, (f,passive,err)
print('clip count:',len(clips))
for name in ('l20_policy_iter9999','l20_policy_allgroups10k_iter4000','l20_policy_allgroups10k_iter9999'):
    cfg = json.loads((p/(name+'.config.json')).read_text())
    assert cfg['control_mode']=='reference_residual' and cfg['ctrl_dt']==.02
    assert cfg['action_scale']==.5 and cfg['action_ema_alpha']==.5
    assert cfg['action_residual_clip']==[-.6,.6] and cfg['history_len']==0
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s = ort.InferenceSession(str(p/(name+'.onnx')), sess_options=opts, providers=['CPUExecutionProvider'])
    i, = s.get_inputs(); o, = s.get_outputs()
    assert i.shape == [1,157] and o.shape == [1,16]
    x = np.zeros((1,157), np.float32)
    for _ in range(50): s.run(None, {i.name:x})
    elapsed = []
    for _ in range(1000):
        t = time.perf_counter_ns()
        y, = s.run(None, {i.name:x})
        elapsed.append((time.perf_counter_ns()-t)/1e6)
        assert np.isfinite(y).all()
    print(name, i.name, o.name, 'P50/P95/P99/max ms', np.percentile(elapsed,[50,95,99,100]))
PY
```

recipe hash 校验的只读命令（已实际运行，返回 40 clip、0.02 s）。`reports/l20_convert_groups.py --verify-all` 仍进入转换流程且可能写文件，直接使用 reader 校验即可。

```bash
CUDA_VISIBLE_DEVICES='' "$PY" - <<'PY'
from pathlib import Path
from wuji_mjlab.tasks.pen_spin.tooling.recipe import resolve_recipe
p = Path('output/p5_l20_clip').resolve()
r = resolve_recipe(p/'recipe_all_groups.json', clips_root=p/'clips', verify_clip_hashes=True)
c, = r.clip_sets
print('verified clips',len(c.clips),'frame_dt',c.frame_dt)
assert len(c.clips)==40 and c.frame_dt==0.02
PY
```

少量 CPU 单环境复验和 Viser 回放使用新临时目录，已有 checkpoint、JSON 原样保留。相较于诊断 `l20_pen_spin_env_cfg`，这些脚本使用 `l20_pen_spin_train_env_cfg(play=True)`。`--start-frame`/`--reset-pose` 为当前工作区脚本的附加诊断入口，记录实际文件版本。

```bash
D=$(mktemp -d /tmp/l20-sim2real.XXXXXX)
P=output/p5_l20_clip/l20_policy_allgroups10k_iter4000.onnx
# Full clip, first choice for stable grasp
"$PY" reports/l20_eval_full.py --device cpu \
  --clip-id 04_stable_grasp_rotation/clip_006 --policy-onnx "$P" \
  --output "$D/04_006_eval.json"
# Saved dynamics for visual review, one clip only
"$PY" reports/l20_policy_replay.py --device cpu \
  --clip-id 05_multi_axis_two_rotations/clip_001 --policy-onnx "$P" \
  --output "$D/05_001_replay.npz"
"$PY" reports/view_p5_l20_dynamics_viser.py --trajectory "$D/05_001_replay.npz" --dry-run
# If manual visual review is needed, remove --dry-run, bind 127.0.0.1 and use SSH port forwarding.
```

如需迟滞/噪声小窗口，`l20_eval_full.py` 支持 `--training-obs --action-mask-prob 0.06`, `--hold-s`, `--steps`, `--kp-scale`, `--kv-scale`, `--pen-mass`, `--mimic-solref`, `--physics-dt`, `--cone`, `--capsule-proxy` 等，每次单变量、输出新的临时目录；其中 `--training-obs` 有专门 DR 隔离逻辑，应核对与目标实测分布匹配。默认 CPU，运行耗时超预期可先复用已存在的轨迹/完整 JSON，不需再做 40×checkpoint sweep。阶段验收：既有数据可复现、候选 clip 通过 §8.1 生存门，fake chain 契约和安全故障注入通过。

### 阶段 1 — observer 离线、视频和相机台架

只启动视觉，无手部连接。使用合成源验证 PnP、ZMQ schema、正负轴约定以及拒绝错误数据；真实录像用于测标签覆盖/多面/重投影/翻转，录像必须是对应相机标定的输入尺寸；原 `_video_frames` 顺序读、无真实曝光时间戳，离线统计按帧号/文件 fps，需要真实 latency bench 时采集 live camera 的时间戳。`--no-world-tag` 仅相机坐标台架。MVS 相机使用厂商 SDK；其他相机先用 `video`/capture adapter（设备索引 V4L/Windows backend 由本机确认）。下列命令仅在有 pixi 部署环境的主机、Wuji 仓库根目录运行；当前服务器未见安装 `pen-spin-deploy` 的 `.pixi` env，本轮未安装。`pixi install -e pen-spin-deploy` 可在目标 PC 适配 OS 后执行。

```bash
cd /home/chenyc/codes/wuji-mjlab
# Explicit script (avoid pixi pen-observer wrapper's default --source camera)
pixi run -e pen-spin-deploy python deploy/pen_spin/scripts/pen_world_observer.py \
  --source synthetic --no-world-tag --port 15555 --rate-hz 90
# stop the synthetic process, then a recorded video with wrist tag
pixi run -e pen-spin-deploy python deploy/pen_spin/scripts/pen_world_observer.py \
  --source video --video /path/to/calibrated_pen_recording.mp4 --port 15555 --min-faces 2 --preview
# camera after hardware config is calibrated (observer only)
pixi run -e pen-spin-deploy python deploy/pen_spin/scripts/pen_world_observer.py \
  --source camera --port 15555 --preview
```

上游 observer 默认绑定所有接口（即便使用 bench 端口），这些命令需在隔离本地网络/防火墙环境运行；正式 L20 版默认只 bind loopback。预览 `w` 重新采样腕标；保存 ROI 等配置时在独立本地配置副本操作，避免修改已提交 `camera.yaml`。另一终端可在同机直接读取消息，计算 socket 到达间隔/有效比例（旧版只能测 receipt，不能得 capture age）。

```bash
pixi run -e pen-spin-deploy python - <<'PY'
import time, json, zmq
ctx=zmq.Context(); sub=ctx.socket(zmq.SUB)
sub.setsockopt_string(zmq.SUBSCRIBE,''); sub.setsockopt(zmq.RCVTIMEO,200)
sub.connect('tcp://127.0.0.1:15555')
end=time.monotonic()+20; n=valid=0; last=None; longest=0.; t_begin=time.monotonic()
while time.monotonic()<end:
    try: m=json.loads(sub.recv_string())
    except zmq.Again: continue
    n+=1
    if m.get('world_fixed') and m.get('pen'):
        t=time.monotonic(); longest=max(longest,t-(last if last is not None else t_begin)); last=t; valid+=1
longest=max(longest,time.monotonic()-(last if last is not None else t_begin))
print('messages',n,'valid',valid,'ratio', valid/max(n,1),'max valid-receipt gap s',longest)
sub.close(linger=0);ctx.term()
PY
```

该命令是连通/节拍简检，包含 observer 的 wrist warmup 会拉低 ratio，正式质量统计在 world_fixed 后开始。`pen_pose_viewer.py --no-hand --pen-port 15555` 可查看原 Hand2 场景作为轴向检查工具（需 L20 tag 变换后才有实机意义），禁止自动发现真实 Hand2。若发现标定误差、轴 flip、低 valid 或延迟不达标，回到 tag 布局/光照/视角/相机选择；直到通过 §5 的建议门再接入真实手部反馈。

### 阶段 2 — 本地 PC 只读反馈和安全空跑

安装 L20 SDK/驱动的用户本机版本，确认手 ID、硬件固件、适配器，优先 use existing trusted read path。以 passive CAN capture 和 SDK 源码审查开始；确认所有读请求不会被该固件解释成位置/扭矩写后，才允许另写 query-only adapter（当前 SDK 电流 API 冲突须先解决）。任何 SDK init/close 副作用应在与手断开或厂商允许的安全态验证，不运行原示教/运动实例。此阶段总线动作命令通路保持物理或程序 write-disabled；fake target sink 记录 proposed SDK codes，执行端没有 live output。

Linux 本地只读检查（设备名例如 can0 需用户确认，以下 `<can-interface>` 是占位符，不配置或启动总线）：

```bash
uname -a
python --version
lsusb
ip -details -statistics link show type can
# 若 CAN 已正确连接且操作员确认只监听权限，记录现有流量
candump -L <can-interface>
# 在 SDK 源码目录只读调查入口
rg -n 'def (finger_move|get_state|get_current|get_speed|get_fault|get_temperature|close_can)' LinkerHand/linker_hand_api.py
rg -n '0x06|def get_current_status|def send_command|def process_response' LinkerHand/core/can/linker_hand_l20_can.py
```

Windows 可用 PowerShell `Get-PnpDevice -PresentOnly`、`python --version`、PCAN-View 的 listen-only/trace 功能（需确认适配器支持），并核对 SDK 版本。SDK `get_state()` 的新鲜度必须按每组响应而非调用返回确认。可用已有厂商 GUI 的 read-only trace 导出初始原始码/位置（确保无后台 command）。先做静止、已知状态、断连与重连观测，不要求运动；若实际位置回读需要手动改变姿态，留至阶段3的物理保护下，由操作者执行，不强掰自锁手指。

在本地 CPU 同时运行 observer、SDK 只读、fake 50Hz policy+logger，检查 §7.4 的所有时延、连续失效、吞吐/CPU 压力和 watchdog。测试模拟相机停止、拔线（无动作通路）、旧 seq、丢包 reorder、故障位置、故障值；实际 L20 停机/断能功能独立检查并记录。通过条件：反馈真实、映射格式清晰、时钟已知、无真机动作写入、保护触发可重复、映射未确认字段保持禁用。无法获取稳定 50 Hz 反馈时，修通信/采样方案或与厂家确认；不能上线高速闭环。

可选网络 bench，仅当本地需要测试 B/混合。已有 SSH 可先测本地至服务器，ICMP 若不可用使用 SSH/应用 echo；以下不会创建机器人控制链路：

```bash
# Linux 本地，用户已有 SSH 通路（Windows ping 使用 -n）
ping -c 100 202.120.37.49
ssh chenyc@202.120.37.49 'hostname; uname -s'
# 将服务器上自己启动的非控制 echo 服务映射到本地回环；服务和端口先自行约定
ssh -N -L 127.0.0.1:15556:127.0.0.1:15556 chenyc@202.120.37.49
```

下一步在 echo 原型中用真实大小 obs/action 构造带 seq/ttl 的 50 Hz synthetic request，测本地 monotonic RTT 分布、失效连续性及 packet late/drop；高负载条件重复并验证超时后 fake sink 保持/停止。只测试 ping 不能得出 50Hz 远端部署通过结论。SSH 若只本地发起可用，A 无需任何开放端口；B/影子数据由本地进程主动连服务器或转发，避免要求公网访问本地。

### 阶段 3 — 固定夹具、受限小幅物理验证（需具备实际设备与现场保护）

条件：可工作的本地独占 adapter，单机持续可控 feedback，真实 E-stop/断能方案、固定手掌安装方向与笔落盘路径，操作者现场掌控。先去掉笔、低速小幅单轴移动（由已校准代码、厂商支持的低电流/速度参数以及物理安全包络限制），验证正方向、角度、保留槽位、DIP 关系、反馈周期、非原子四帧偏差；再多指小范围移动，量测不同载荷条件下 position step/ramp 的 lag、settle、overshoot、稳态偏差、回差与温度。早期建议仅很小安全区间和速度上限，例如每次几度，具体从厂商规格和实测停止距离确定，不能把仿真 ±0.6 rad 当实机首轮允许幅度。

其次装有保护夹具/接盘的标志笔，在无 policy 的受限姿态先检查指腹接触点、笔中心/轴/质心、静态摩擦与握持，使用低风险力/位移实验完成标定。随后启用 policy 但冻结 k=0，先按局部安全包络限制残差，监听 actor 输出与执行差；hold 1s 为起点，须观察稳定夹持、夹具位置、pen tracking、误差和电流。若无法收敛，先定位映射/摩擦/接触/延迟/首帧几何，回阶段0–2 做离线 reset 复验。禁止直接下载动作码或靠无限增大电流/残差补偿夹持。

有保护的 HOLD 通过后做数个安全检查通过的 0.2–1 s 轨迹前缀，逐步加长；慢速时仍保持 50 Hz 策略但按新的参考速度/相位验证，监控目标 clipping 导致的域偏移。每次仅改变一项（pos envelope/速度/时长）。建议每个前缀≥5次无掉落、无故障/腕漂移、无持续饱和、时间 gate 稳定、跟踪/安全阈内才扩一个档。异常触发 §7.4，保留日志，人工重新放置和 arm。命令入口等待新 L20 适配器、校准及硬件安全核验完成，目前没有可直接用于实机的 L20 policy 命令。

### 阶段 4 — 逐步放开目标动作与组

依据已保存的候选全长结果选择通过者，先固定一个 checkpoint+clip。每次在原训练的 nominal 50 Hz 下逐步从短前缀到完整长度，复核首帧 hold 结束及中后段滑移；建议完整候选 ≥10 次连续安全完成，跨重新放笔/不同起始微偏差，报告成功率/尾部误差及真实接触断开率。再扩展至同组中已通过的完整 clip，最后才选择其他组。group03 长时程未达门，联合9999 05/005 掉落明显，因此暂缓；逐组策略切换只在 disarmed 状态确认。最终目标按 §8.1 的完整 clip 精度和生存标准、物理安全、可重复性接受，并保留含视频时间戳的 failure trace。任何更换笔材质、安装姿态、相机位置、SDK/固件、观测编码或模型均需重走相关小范围门；无须自动重训。

## 10. 需要用户提供/确认的信息

按能开始实现适配器的优先顺序收集，所有实物条件目前待确认。

1. **本地 PC**：Linux 发行版/Windows 版本（是否 WSL）、CPU 型号/核心、RAM、Python 环境、是否允许安装/运行 CPU ONNX Runtime + 相机进程 + SDK 常驻闭环；USB 类型/供电、CPU/相机/GUI 同时工作的负载。优先本地推理。
2. **手和 SDK**：具体 L20 左手 V10/V11/其他版本、软硬件/结构版本、当前正常控制脚本及 SDK commit/hash（是否和 `~/codes/Linkerhand_L20_SDK` 副本一致）；USB-CAN/PCAN/SocketCAN/RS485 型号、CAN rate/channel/ID（当前副本 L20 构造固定走 CAN，RS485 若使用须另核驱动）、厂家协议版本，主动上传/批量或异步读回/实际最大控制和反馈频率、位置码方向/归一化、真实电流与故障字段；能否提供已有只读 state/temperature/fault 日志、是否五指均带触觉、厂家安全工作范围及 enable/disable/watchdog/过流保护语义。序列号只需本地确认一致。
3. **夹具和安全**：固定手掌方向与高度照片/CAD/重力方向（可按训练腕姿重做或可调夹具）、固定腕 tag安装位置与可见面、手电源电压/供电与电流能力、可物理切断驱动的急停/复位操作、失电是否自锁或掉笔、有无接盘/围挡/安全释放姿态，谁现场操作。
4. **笔和相机**：实物笔是否使用上游 250 mm CAD，杆纹/胶带、实际重量/尺寸/质心/惯量、双端 custom layout 打印及 wrist AprilTag、是否允许替换为实际标定笔；相机型号、全局或卷帘快门、镜头/焦距/分辨率/帧率、GigE/USB/MVS/UVC/其他、安装距离/视角、补光可用性、当前标定文件及一段包含静止和受控手持旋转的视频。有 OptiTrack/Vicon/第二相机/IMU/力计可说明可用条件。
5. **网络**：现有 SSH 能从本机访问服务器，提供典型和繁忙时段 RTT 测量、办公室 LAN/Wi-Fi、是否同网段或校园公网、NAT/防火墙/VPN/SSH 端口转发权限（无需账号秘密）；如允许 A，可只考虑文件传输与日志路径，无需额外公开控制端口。
6. **首批试验目标**：是否只需复现 group05，还是先用 group04 稳定抓握旋转验证链路；是否能接受缓慢短动作+接盘、目标是抓握生存还是接近上游跟踪精度。当前默认优先已有联合 4000 + 04/006/05/001 的离线筛选。

## 11. 下一项可交付的软件工作与文件流

建议先实现无硬件路径（当前未实现）：在独立 L20 deployment 模块中定义显式 manifest、clip reader/obs157、ActionMap16、fake adapter、安全状态机与 replay logger。复用上游 `math_utils`, `pen_frame`, 通用轴点数学、`PenPoseEstimator`/camera config，保留 Hand2 既有接口。然后提供 `L20Adapter` 实现只读 `read_snapshot`、受控 `submit_safe_target`, `fault/estop/status`，以独占 CAN worker 与 L20 校准表隔离。增加 offline fake transport 测试、golden trace（实际训练侧 obs/target）、真实 camera observation replay、超时注入，才开放物理命令入口；本机与服务器可用同一 manifest 运行影子推理。

部署 bundle 内容：ONNX、对应 `.config.json`、`contract.json`、选定 clip NPZ及 catalog/index/recipe（40 段可按需同步；现有 recipe_all_groups.json 仅含组名；训练侧指向绝对路径的 recipe/clips_root 配置应改成 bundle 相对路径，由新 manifest 解释）、L20 MJCF/mesh 与镜像工具（仅 viewer/replay 可选）、独立 L20 calibration/control config、相机 intrinsics 与 tag layout（由实际 rig 产生）、SHA-256、仓库版本、SDK 版本和 run manifest。在 DISARMED 后下载/校验/原子切换 bundle，日志留到 run 目录，服务器用 rsync/SFTP 分析，避免同步中途改当前策略。

从本地 PC 使用已有 SSH（示例保存到本地新目录，服务器文件保持只读）：

```bash
mkdir -p l20_bundle
scp chenyc@202.120.37.49:/home/chenyc/codes/toporetarget/output/p5_l20_clip/l20_policy_allgroups10k_iter4000.onnx l20_bundle/
scp chenyc@202.120.37.49:/home/chenyc/codes/toporetarget/output/p5_l20_clip/l20_policy_allgroups10k_iter4000.config.json l20_bundle/
scp chenyc@202.120.37.49:/home/chenyc/codes/toporetarget/output/p5_l20_clip/contract.json l20_bundle/
scp -r chenyc@202.120.37.49:/home/chenyc/codes/toporetarget/output/p5_l20_clip/clips l20_bundle/
scp chenyc@202.120.37.49:/home/chenyc/codes/toporetarget/output/p5_l20_clip/recipe_all_groups.json l20_bundle/
```

如执行 §9 完整三模型 benchmark，另将单组9999、联合9999的 ONNX 和 sidecar 同步，或仅检查已下载模型并调整模型列表。用 hash 对照服务器计算值。运行日志一个 run 一目录，建议 JSONL 或 Parquet 保存每个 50 Hz tick 的 obs157、raw16、EMA16、参考 k/pose、q21/qd21、原始 CAN 槽位、q_safe/实际下发、camera/hand timestamp/质量、推理/发送/回读延迟、状态/故障、软件/标定/policy/clip hashes；另存原始相机帧/接触视频及异步 SDK 消息（含丢失计数），避免同步录像写入阻塞控制。离线按 seq 与时间重放，使用同一 obs/action 实现，比较误差到实际 applied k、早期/末段、完整 clip 和失败窗口。

## 12. 主要依据定位

- [TopoRetarget 迁移研究报告 §14–21、38–41、45–60](linkerhand_l20_migration_research.md)；[全长评估](l20_eval_full.py)、[策略回放](l20_policy_replay.py)、[转换](l20_convert_groups.py)、[重置状态](l20_reset_state.py)、[Viser 可视化](view_p5_l20_dynamics_viser.py)。
- [当前 L20 合同](../output/p5_l20_clip/contract.json)、[40 clip recipe](../output/p5_l20_clip/recipe_all_groups.json)、[单组9999全长结果](../output/p5_l20_clip/eval_full/iter9999_full.summary.json)、[联合4000全长结果](../output/p5_l20_clip/eval_full/allgroups10k_iter4000_full.summary.json)、[联合9999全长结果](../output/p5_l20_clip/eval_full/allgroups10k_iter9999_full.summary.json)。
- [Wuji setup](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/docs/setup.md)、[中文 setup](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/docs/setup_zh.md)、[deploy](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/docs/deploy.md)、[中文 deploy](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/docs/deploy_zh.md)、[train](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/docs/train.md)。
- [L20 env_cfg](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/linkerhand_l20_left/env_cfgs.py)、[任务通用配置](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/pen_spin_env_cfg.py)、[actions](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/mdp/actions.py)、[commands](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/mdp/commands.py)、[observations](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/mdp/observations.py)、[Hand2 配置](/home/chenyc/codes/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/wuji_hand2/env_cfgs.py)。
- [Hand2 runtime loop](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/runtime/loop.py)、[obs](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/runtime/obs.py)、[preflight](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/runtime/preflight.py)、[streams](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/runtime/streams.py)、[safety](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/runtime/safety.py)、[ONNX loader](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/onnx_policy.py)、[adapter](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/hand2_adapter.py)。
- [Pen observer](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/scripts/pen_world_observer.py)、[pose estimation](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/pen_pose.py)、[ZMQ](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/zmq_bridge.py)、[wrist tag transforms](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/tag_frame.py)、[pen frame](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/lib/pen_frame.py)、[pen tag layout](/home/chenyc/codes/wuji-mjlab/deploy/pen_spin/config/pen_tags.json)。
- [L20 SDK 副本 README](/home/chenyc/codes/Linkerhand_L20_SDK/README.md)、[API](/home/chenyc/codes/Linkerhand_L20_SDK/LinkerHand/linker_hand_api.py)、[CAN driver](/home/chenyc/codes/Linkerhand_L20_SDK/LinkerHand/core/can/linker_hand_l20_can.py)。
