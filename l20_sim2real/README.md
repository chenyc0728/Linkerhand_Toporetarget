# L20 左手 PenSpin 本机部署预研

本模块运行 L20 策略的 157→16 CPU ONNX 路径。离线目标写入 JSONL，包含参考帧、观测、原始动作、裁剪残差、EMA、目标、采样和提交时间。日志可重新推理并逐项校验。SDK 反馈诊断模块仅接收或解析 CAN 记录，策略目标没有硬件传输路径。

## 环境及运行

在 TopoRetarget 根目录的 PowerShell 执行。此次使用独立 `output/.venv-l20`，现有 conda 环境保持原样。所用 NumPy 2.5.5、ORT 1.32.0、OpenCV contrib 5.1.0.95、python-can 4.6.1，另有 pyzmq、PyYAML、SciPy。完整依赖版本见 `output/l20_sim2real/requirements_local.txt`。

规范资产包已随仓库跟踪在 `l20_sim2real/bundle/`（contract、recipe、40 段 clips、3 个 ONNX 及 sidecar、评估 summary 与小审计记录），默认命令读取该目录，不再依赖被 `.gitignore` 忽略的 `output/p5_l20_clip/`。本机计时/实机日志仍在 `output/l20_sim2real/`，需在本机保留或另行同步；运行细节见 `l20_sim2real/bundle/README.md`。

```powershell
$py = 'output/.venv-l20/Scripts/python.exe'
& $py -m l20_sim2real audit
& $py -m l20_sim2real run --clip 04_stable_grasp_rotation/clip_006 --log output/l20_sim2real/my_04_006.jsonl
& $py -m l20_sim2real run --clip 05_multi_axis_two_rotations/clip_001 --log output/l20_sim2real/my_05_001.jsonl
& $py -m l20_sim2real replay --log output/l20_sim2real/my_05_001.jsonl
& $py -m l20_sim2real.envelope --xml linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml --log output/l20_sim2real/my_05_001.jsonl
```

默认联合 4000 策略、1 s HOLD、50 Hz 参考相位，运行到最后一帧。`--model l20_policy_iter9999` 可加载单组对照。`--realtime` 使用绝对周期 deadline；默认离线尽快计算，便于回放。日志路径以独占创建方式打开，每次指定新文件。

离线使用参考位置和笔姿态作为模拟传感器输入，速度采用按 20 ms 参考周期的因果位置差分。`641c836` 的 L20 task 使用默认初始化关节状态，训练环境 `EntityCfg.InitialStateCfg` 确认所有关节默认位置、速度为零；可通过 `--default-q` 显式传入训练关节位置数组。ONNX 已含输入 normalizer。HOLD 到 RUN 延续 EMA、上一 raw、速度历史。此离线方法可验证契约和软件数学，实际手、笔的动力学跟踪须在后续仿真和台架测试测量。

`envelope` 仅检查公式生成的目标与 solver XML 中仿真关节范围的差异，记录越界与速度。真机末级限位、速度和编码器映射须经过实测确认，当前输出是 fake `q_des`。

## MJLab 逐项对照

本机已有带 torch 的 `env_isaaclab` 可运行源码级对照脚本，无需安装 MJLab 或启动仿真/训练。

```powershell
& D:/anaconda3/envs/env_isaaclab/python.exe -m l20_sim2real.compare_mjlab --mjlab output/l20_sim2real/mjlab_641c836 --log output/l20_sim2real/my_05_001.jsonl
```

该脚本从交接提交 `641c836` 的本机源码归档读取 `commands.py::SingleHandTrackingReader._read_trajectory` 和 `SingleHandTrackingCommand.command`、`observations.py` 的笔轴点和世界点转换，并执行 `actions.py::SingleHandResidualEMAAction.process_actions`。它还执行服务器已安装 MJLab 依赖源码中的 `generated_commands`、`joint_pos_rel`、`joint_vel_rel`、`last_action`。通过相同日志的 21 关节、22 link、16 主动关节和逐帧 raw，按零 encoder bias、禁用训练 action mask、lead_frames=0 的 play 条件逐段比较 157 维观测、EMA 和目标。源方法在本机 CPU Torch 上独立执行；完整 MJLab 仿真环境中的 rollout golden trace 是下一项模拟验证。

| 观测索引 | 内容 | 对照来源 |
|---|---|---|
| 0–20 | qref21 | command 的关节参考 |
| 21–26 | 参考笔轴点 | `bounded_object_pose_to_points_wrist_local`、±0.10 m、0.15 tanh |
| 27–92 | 22×3 link 腕局部位置 | `world_points_to_wrist_local` |
| 93–113 | q−default_q | `joint_pos_rel` 配置 |
| 114–134 | 0.25×速度 | `joint_vel_rel`、scale 0.25 |
| 135–140 | 实时笔腕局部轴点 | `ObjectPoseCameraModel` 的有界几何 |
| 141–156 | 上一步 raw16 | `last_action` 与 `process_actions` 的 raw 缓存 |

## 视觉及 CAN 诊断

两个终端分别运行（无需实际设备）。

```powershell
& $py -m l20_sim2real.observer --source synthetic --port 15555 --frames 240 --log output/l20_sim2real/my_camera.jsonl
& $py -m l20_sim2real.probe --port 15555 --seconds 8 --log output/l20_sim2real/my_camera_probe.jsonl
```

视觉复用 MJLab `PenPoseEstimator`、custom tag layout、固定腕 AprilTag 检测与相机参数读取。使用 host `perf_counter_ns` 的取帧返回时间及发布时刻、序号、tag 数、面数、重投影误差、标定 ID、坐标系；synthetic 数据标明模拟相机坐标系。真实 video/camera 源要求用户提供实际 YAML、tag layout 和标定 ID。软件记录的取帧返回时间不能直接作为曝光中点时间，实际曝光延迟需另测。

`pen_in_base` 使用经标定的 `T_base_tag` 和合同中的 source-Z→tracking-X 四元数。`--tag-in-base` JSON 格式为 `{"calibration_id":"实际标定编号","pose_wxyz":[x,y,z,w,qx,qy,qz]}`，数组位移单位 m。

SDK `9997c5d` 的 `process_response` / `get_current_status` 使用 0x01、0x02、0x03、0x06 四组五字节。`FeedbackGroups` 每组记录独立时间，拒绝不齐组或超出组间 skew 的 snapshot。`JointCalibration` 可根据实测的 16 轴 slot 和 code/radian 分段曲线转换，5 个 DIP 作为明确标注的模型估计；速度按新的采样时间差进行差分，同一缓存不会重复生成新的速度。校准 JSON 中 `axes` 以 contract 的主动关节名为键，各轴包含 `slot`、单调递增 `codes` 和对应 `radians`，另外包含 `calibration_id`。当前实物码位、曲线和故障语义仍待确认。

```powershell
# 已有的只读 CAN trace 文件
& $py -m l20_sim2real.sdk_readonly --trace output/l20_sim2real/synthetic_feedback.asc --can-id 0x28 --log output/l20_sim2real/my_trace_decoded.jsonl
```

该入口也提供 `--pcan-channel`、`--bitrate`、`--can-id`、`--seconds` 和可选 `--publish-port`，只在实际硬件、驱动、ID 及监听模式确认后启用。它读取 PCAN listen-only 状态并拒绝无法确认的监听模式。它不会发送 `get_state` 查询，故主动上传模式或已经存在的只读查询流量是获得完整反馈的条件。电流 0x06 API 与 TIP 冲突，温度/故障协议未确认，位置 snapshot 标为 `fault_status=unverified, valid=false`。已校准但缺健康状态的 snapshot 仍不能通过策略 gate。JSONL 保存原始所有帧及组级 skew、刷新间隔和响应码统计。

两条已校准且健康状态已验证的实时流可以经 `run --camera-port ... --hand-port ... --hand-calibration-id ... --tag-in-base ... --default-q ... --log ...` 接入 fake target sink。消费时检查每路时间戳、序号、40 ms freshness 阈值、笔质量、两路标定 ID、手映射/健康状态及 20 ms 策略 deadline。fault latch 结束运行并保存故障记录；恢复须开启新 run。loopback 合成流端到端测试无需真实设备：

```powershell
& $py -m l20_sim2real.bench --output output/l20_sim2real/my_bench --scenario healthy
& $py -m l20_sim2real.bench --output output/l20_sim2real/my_bench --scenario camera-stop
```

其他场景为 `camera-invalid`、`camera-stale`、`reorder`、`quality`、`hand-stop`、`hand-fault`。测试两组完整快照和部分组丢失、重复组、未来时间戳等。上述 synthetic stream 明确标识，且只有 bench 开启 synthetic gate。

SDK 软件查询耗时可以独立验证。下列脚本直接执行 `get_current_status` 与 `process_response` 的源码方法，用 mock 发送函数填充缓存及执行 SDK 指定的等待时间，无设备实例或总线。它测得的是软件等待下界。

```powershell
& $py -m l20_sim2real.sdk_compare --sdk D:/study/VScodes/linkerhand-python-sdk --log output/l20_sim2real/my_sdk_mock.jsonl
```

## 本轮验证记录（2026-12-17）

主机为 Windows 11 build 26300，Intel Core i9-13900HX，32 逻辑处理器。TopoRetarget `bde0a49`、SDK `9997c5d` 核对完成。MJLab 分支已从交接服务器获取到 `handoff/l20-sim2real-handoff`，完整提交 `641c836461957c1fd4e9361049c04a9145b8547f`。供本机对照的源码归档在 `output/l20_sim2real/mjlab_641c836`，原 MJLab 工作树为 `main@5bf954a`。

- 本机 125 项与服务器逐文件 SHA-256 一致，包括 40 NPZ、5 index、62 mesh、4 ONNX、4 sidecar、3 评估 summary、6 recipe 和 contract。3 份评估 summary 各含 40 段，`failures=[]`。服务器还有其他历史 checkpoint、单段 recipe 和消融 summary。索引和轨迹形状、有限性、四元数、mimic 关系通过检查，XML 引用文件均存在。对照清单 `server_compare.json`，原始服务器哈希清单 `server_sha256.txt`。
- 四个本地 ONNX 的 float32 `[1,157] → [1,16]` 与 sidecar 通过检查。单线程 CPU 联合 4000 的 1000 次零输入测试 P99 1.54 ms（`bundle_audit.txt`）。
- 联合 4000 的 04/006 和 05/001 从 1 s HOLD 运行至最后一帧，完成 498 和 544 个 fake target，全部可回放。执行 `641c836` 的 reader、command、动作、观测源码及训练环境通用观测函数，在 1042 个 tick 中最大绝对误差 6.33e-8，EMA 与 q_des 最大差异为 0。日志 `handoff_04_006.jsonl`、`handoff_05_001.jsonl`，逐项结果 `handoff_exact_04_006.txt`、`handoff_exact_05_001.txt`。
- 仿真范围检查如下。公式 q_des 可以超出训练模型关节范围，需要真实限位和速度包络后再定义实际安全目标。此统计使用参考代用反馈。

| clip | 残差饱和占比 | 超仿真范围目标分量占比 | 最大超出 rad | 最大目标速度 rad/s |
|---|---:|---:|---:|---:|
| 04/006 | 8.68% | 23.78% | 0.600 | 10.52 |
| 05/001 | 9.11% | 22.56% | 0.599 | 9.76 |

细分关节记录 `handoff_envelope_04_006.json`、`handoff_envelope_05_001.json`。所有日志均位于 `output/l20_sim2real/`。

### 本机计时及故障注入

并行运行真实 PnP 算法的合成图像 observer、50 Hz observer probe 以及使用独立模拟数据流的 50 Hz fake policy。500 tick、约 10 s 的策略压力测试完整运行，时间单位 ms。

| 指标 | P95 | P99 | 最大值 |
|---|---:|---:|---:|
| ORT 推理 | 1.53 | 1.99 | 3.46 |
| 合成笔样本消费 age | 15.91 | 17.06 | 20.95 |
| 合成手反馈 age | 16.93 | 18.06 | 23.55 |
| 合成笔发布→消费 | 15.90 | 17.05 | 20.95 |
| 合成手发布→消费 | 15.82 | 16.79 | 22.85 |
| 策略 deadline lateness | 0.95 | 1.52 | 1.78 |

对应 `handoff_10s/healthy.jsonl`。缓存失效、断流、旧时间戳、乱序、笔检测质量不合格、手反馈断流及健康故障共七种注入，均进入 `FAULT_LATCHED`，停止输出后续目标（`handoff_bench/`）。部分组、重复组、错误 CAN ID、超大组 skew 和未来时间戳的边界检查同时通过。

420 帧合成视觉经严格双面筛选，198 帧有效（47.1%）；有效帧中心误差 P95 3.77 mm，轴角 P95 0.27°，无轴翻转。取帧返回→发布 P95 29.11 ms，最大连续无有效帧约 3.71 s。同机 50 Hz probe 的 sample age P95 108.12 ms，P99 122.73 ms，fresh valid 10.3%，尚未达到计划门限。对应 `camera_10s.jsonl`、`camera_10s_probe.jsonl`。这条测试链含软件渲染和检测、线程竞争及消费者采样，实际曝光和相机通讯尚待测量。

另一次单面允许条件（180 帧）有效率 72.2%，中心 P95 5.39 mm、轴角 P95 0.59°，最大无有效帧 1.37 s；无轴翻转。策略 gate 仍采用双面质量阈值。对应 `camera_one_face.jsonl`。

SDK 源码 mock 查询 30 次全部与原始反馈解码相符，P95 查询耗时 45.72 ms，P95 四组 skew 34.16 ms；已超过 20 ms 策略周期，且不包含真实总线响应耗时。合成 CAN 录制解析 10 帧得到 2 个完整快照并拒绝剩余部分组。对应 `sdk_fake_query.jsonl`、`handoff_feedback_trace.jsonl`。

### 实物信息待确认

- 本机测试脚本静态值为左 L20、PCAN_USBBUS1、1 Mbps、0x28。请确认实际适配器、连接模式、硬件版本和固件版本，确认主动上传、无 payload 位置查询、故障/温度/电流的准确语义。需要位置和故障的真实只读 trace，0x06 位置/电流冲突需厂家协议澄清。
- 16 主动关节与 20 SDK 槽位的实测映射、码值方向、零位、范围及往返曲线，5 被动 DIP 的耦合实测，真机内缩关节限位和速度/加速度/电流限制。
- 相机型号、镜头、帧率、分辨率、接口、曝光/硬件时钟以及实际内参、畸变、ROI、腕 tag 安装方式、`T_base_tag` 外参和标定视频；笔的实际 tag layout、尺寸、重量、质心与杆表面信息。
- 固定掌夹具、掌相对重力的方向、有保护的掉笔接盘/围挡、物理急停/断能线路、复位及失电状态、现场操作员。真机未连接，实际相机和 CAN 延迟、反馈新鲜度、健康状态以及急停均尚待现场测量。

## 真机 L20 单手联调（2026-12-17，第二轮）

用户已连接手部，现场监督并授权单轴小幅辨识。相机暂未连接。厂家 `L20_V10_V11-控制协议（对外)_V1.0.6.xlsx` 的指令说明和指令表明确单字节功能码为查询，并联位置返回功能码加五个手指当前值。实际直接查询 PCAN_USBBUS1、1 Mbps、0x28，确认硬件 V4.0.1、固件 V1.0.10、结构 V11.1.0。

注意 SDK 输入与反馈的排序区别。`finger_move` / GUI 的顺序是 ROOT1、YAW、ROLL、TIP；`get_current_status` 与 `FeedbackGroups` 的顺序是 ROLL、YAW、ROOT1、TIP。两种顺序每组均以拇指、食指、中指、无名指、小指排列。对同一静止姿态实际查询了 `0x41`–`0x45` 五个串联位置和 `0x01/02/03/06` 四组并联位置，16 个主动位置码逐一一致，最大差异 0 counts。`l20_v11_left_provisional_calibration.json` 分别保存反馈 slot、GUI slot、用户给出的方向、仿真关节端点和协议实际范围。对角度的转换暂使用模型限位内的线性估计，拇指根部/尖部的方向按其他屈曲关节暂定，实际角度、回差与被动 DIP 关系待测量。仅食指末端方向在本轮微动中由现场用户目视确认。

### 实际只读反馈

```powershell
& $py -m l20_sim2real.sdk_query --channel PCAN_USBBUS1 --can-id 0x28 --bitrate 1000000 --cycles 250 --period-ms 20 --verify-serial --include-current --contract output/p5_l20_clip/contract.json --calibration l20_sim2real/l20_v11_left_provisional_calibration.json --log output/l20_sim2real/my_live_read.jsonl
```

新的 `sdk_query` 只允许厂家协议中的单字节单播查询。它直接使用 PCAN，避免 SDK 初始化的隐式副作用及 `get_current_status()` 的固定等待。`0x19/1A/1B/1E` 查询各组故障，`0x21/22/23/26` 查询温度，`0x11/12/13/16` 查询电流原始码。`0x06` 是 TIP 位置功能码，单字节查询位置；SDK 的旧 `get_current()` / `get_fault()` / `get_temperature()` 发送的码与此版本协议不匹配，故使用新查询表。本轮初末各组主动关节故障码均为 0，最后保持静止时拇指 ROLL 温度回报 48 °C，其余主动关节约 35–47 °C。当前原始电流码拇指 ROLL=24、YAW=5，其他主动关节=0。

250 个 50 Hz 目标周期的读取与随后 400 周期的发布/消费联调均完成。计时单位 ms，均使用本机 host 时钟。

| 指标 | 250 周期 P95 | 400 周期（含 ZMQ probe）P95/P99 |
|---|---:|---:|
| 单条位置请求 RTT | 1.73 | 3.59 / 4.66 |
| 四组位置查询周期 | 7.63 | 14.03 / 17.21 |
| 四组时间 skew | 5.49 | 10.12 / 13.91 |
| 快照生成时最老反馈 age | 5.88 | 10.99 / 14.29 |
| 快照间隔 | 21.46 | 22.52 / 25.94 |

400 周期中最大快照间隔 48.01 ms，值得后续继续测量调度尾延迟。50 Hz loopback probe 收到 248/250 个采样（236 次新消息），已收样本最老反馈 age P95 30.06 ms、P99 35.93 ms，均在 40 ms 内；均含已映射关节及零故障健康状态。因为角度映射尚为 provisional，消息的 `valid` 保持 false，防止进入真实策略观测。

对应日志 `l20_live_read_initial.jsonl`、`l20_live_mapped_5s.jsonl`、`l20_live_stream.jsonl`、`l20_live_stream_probe.jsonl`、`l20_live_serial_check.jsonl`、`l20_live_current_check.jsonl`。

### 食指末端往返微步测试

受控测试独立入口 `sdk_axis_probe` 只针对左手 `index_pip`，通过 `0x42` 串联命令以当前串联反馈为基准，仅改变 TIP 字节，并恢复测得的初始码。每次同时验证其他主动槽位、故障码、温度、设备身份及 50 Hz 位置返回，测试过程遇异常即停止后续位置写入。用户在场监督两次微步，第二次确认食指末端向掌心弯曲后返回。当前无相机和实际测角器材，记录的是编码器码位响应。

| 指标 | 5-count 阶跃 | 12-count 阶跃 |
|---|---:|---:|
| 起始码 / 下发目标 | 254 / 249 | 253 / 241 |
| 稳定反馈 / 恢复反馈 | 248 / 253 | 240 / 252 |
| 首次到达下发目标 | 89.0 ms | 108.9 ms |
| 恢复至起点相差 1 count | 88.4 ms | 129.1 ms |
| 其他主动槽最大反馈变化 | 1 count | 1 count |
| 故障检查 | 0 | 0 |

每次恢复比实测起始位置低 1 count，食指根部也改变 1 count；两次试验后与首次基线相比，食指末端和根部均低 2 counts。此现象需要后续从码位死区、机械耦合及实测角度分析。两次共发送四条单指位置帧，真实 PenSpin 策略未运行。最终健康查询通过。

日志 `l20_index_tip_probe.jsonl`、`l20_index_tip_visible_probe.jsonl`，往返曲线 `l20_index_tip_response.csv` 和 `l20_index_tip_response.png`。这些文件位于 `output/l20_sim2real/`。

## RealSense D415 接入与检查（2026-12-17）

### 环境与驱动兼容性

`env_isaaclab` 中已有 `pyrealsense2 2.57.7.10387`、NumPy 1.26.0、OpenCV 4.11、PyYAML，能直接枚举并打开 D415 彩色/深度传感器；该环境没有 `pyzmq`。为不污染 `env_isaaclab`，新建独立虚拟环境 `output/realsense_env`（以 `env_isaaclab` 的 Python 3.11 创建 `venv --system-site-packages`，只读复用已有包），并在其中单独安装 `pyzmq 27.3.0`。探针和 observer 使用 `output/realsense_env/Scripts/python.exe`，原 `output/.venv-l20` 未安装 RealSense 依赖。

```powershell
& D:/anaconda3/envs/env_isaaclab/python.exe -m venv --system-site-packages output/realsense_env
& output/realsense_env/Scripts/python.exe -m pip install pyzmq
```

### 当前设备与链路状态

- 已枚举：`Intel RealSense D415`，序列号 `123122063240`，产品 ID `0AD3`，固件 `5.12.7.150`，SDK 推荐固件 `5.17.0.10`，ASIC 序列号 `123423028168`。
- **当前 USB 描述符为 `2.1`，即经 USB 2.x 链路连接，不是 USB 3 SuperSpeed**；PnP 中设备本身显示 OK。该链路下 D415 的可用 profile 被限制为彩色最大 `640x480@30` 或 `1280x720@15`、深度最大 `640x480@30` 或 `256x144@90` 等，无法达到 PenSpin 视觉标称 90 Hz，也明显低于普通 USB 3 使用条件。
- 排查时发现遗留的 `realsense-viewer.exe`（v2.57.7，PID 20396）占用相机；已结束该进程。早期在 Viewer 后台占用期间及软件 `hardware_reset()` 后的试探多次出现 `Frame didn't arrive`、超时、重复帧号或跳帧，不能把首次出帧当作流正常。相关探索日志保留在 `output/l20_sim2real/realsense_d415_probe*`，状态为未验收。
- **拔插后复测（19:20 之后）**：设备仍以 `usb_type_descriptor=2.1` 枚举；`pyrealsense2`（`env_isaaclab` 的 2.57.7.10387，以及 `C:\Users\24586\Documents\RealSense SDK 2.0\bin\x64` 下的已安装 SDK 2.57.7）能静态读取 profile/内参/外选项，但彩色单流和深度单流均 0 帧/超时。debug 日志显示彩色走 Media Foundation `mf-uvc`；期间等待并让 Windows `FrameServer` 处于 Running、以及临时设置 `global_time_enabled=0` 都未恢复 pyrealsense2 出帧（测试后已恢复 `global_time_enabled=1`）。因此当前阻塞点不是 USB 物理链路或 D415 彩色硬件，而是本机 Windows Media Foundation/librealsense 流路径。
- **可用的临时 RGB 路径**：OpenCV DirectShow 能正常打开 D415 RGB（本机当前为 `device index 2`，`--camera-backend dshow`），MSMF/DirectShow 均不能打开 D415 深度接口。DirectShow 640x480@30 实测：165 帧/5.5 s（约 29.8 fps）；用现有 L20 observer 走 `--source camera --device 2 --camera-backend dshow --no-world-tag` 实测 360 帧/12.06 s，实际 29.76 fps，帧到达间隔 P50 33.61 ms / P95 34.35 ms / P99 34.51 ms / 最大 35.77 ms，无 >40 ms 间隔；`cap.read` 阻塞 P50 26.35 ms；捕获返回到发布 P50 7.09 ms / P95 13.5 ms / P99 14.74 ms；50 Hz ZMQ consumer probe 收到消息的采样 age（消费者 20 ms 节拍，主机帧返回时间戳）P50 25.16 ms / P95 39.93 ms / P99 44.03 ms / 最大 47.86 ms。探针启动时 observer 尚未出帧造成 112 个 early missing samples；当前画面没有笔 tag，`valid=0`，未验证真实 PnP/双面质量门。该年龄不含真实曝光时间与 USB/驱动延迟，不能替代曝光到策略延迟验收。
- **深度流尚未验证**：OpenCV 不能读取 D415 深度，pyrealsense2 MF 路径又无帧；任务 1 的深度流正常性、任务 3 的设备硬件时间戳以及基于 pyrealsense2 的 8 s RGB+深度探针仍需解决 MF 路径或换 USB3/固件后再测。

### 已保存的实际配置、内参、畸变与设备内部外参

设备枚举、profile 和标定数据读取正常，已保存：

- `output/l20_sim2real/realsense_d415_profiles/profiles.json`：D415 全部 62 个 profile（50 个彩色、12 个深度）及每个唯一 `stream:WxH@FPS` 的实际内参/畸变模型与系数、传感器可读选项。
- 设备当前（USB 2.1）实际支持的唯一 profile：
  - 彩色：`1280x720` @ 6/10/15 fps；`640x480` @ 6/15/30 fps；`424x240` @ 6/15/30/60 fps；上报格式 `rgb8/bgr8/rgba8/bgra8/yuyv`（适配器只选 `bgr8`/`rgb8`）。
  - 深度：`1280x720` @ 6 fps；`848x480` @ 6/10 fps；`640x480` @ 6/15/30 fps；`640x360` @ 30 fps；`480x270` @ 6/15/30/60 fps；`256x144` @ 90 fps；格式 `z16`。
- 关键实际内参（未做任何复制或编造）：

| 传感器/分辨率 | fx | fy | cx | cy | 畸变模型 | 系数 |
|---|---:|---:|---:|---:|---|---|
| Color 1280×720 | 908.8693 | 908.3445 | 649.0363 | 361.2034 | inverse_brown_conrady | `[0,0,0,0,0]` |
| Color 640×480 | 605.9129 | 605.5630 | 326.0242 | 240.8023 | inverse_brown_conrady | `[0,0,0,0,0]` |
| Color 424×240 | 302.9564 | 302.7815 | 215.0121 | 120.4011 | inverse_brown_conrady | `[0,0,0,0,0]` |
| Depth 1280×720 | 896.4776 | 896.4776 | 645.9825 | 365.5362 | brown_conrady | `[0,0,0,0,0]` |
| Depth 848×480 | 597.6517 | 597.6517 | 427.9883 | 243.6908 | brown_conrady | `[0,0,0,0,0]` |
| Depth 640×480 | 597.6517 | 597.6517 | 323.9883 | 243.6908 | brown_conrady | `[0,0,0,0,0]` |
| Depth 640×360 | 448.2388 | 448.2388 | 322.9912 | 182.7681 | brown_conrady | `[0,0,0,0,0]` |
| Depth 480×270 | 336.1791 | 336.1791 | 242.2434 | 137.0761 | brown_conrady | `[0,0,0,0,0]` |
| Depth 256×144 | 896.4776 | 896.4776 | 133.9825 | 77.5362 | brown_conrady | `[0,0,0,0,0]` |

设备报告的畸变系数全为 0（模型名 inverse_brown_conrady / brown_conrady），在当前 OpenCV 5 参数模型下等价于无畸变针孔；代码只对系数全零或明确可映射的模型生成 OpenCV YAML，若将来遇到非零 inverse_brown_conrady 会拒绝静默套用并要求先做图像校正。

- 深度单位：`depth_scale = 0.001000000047 m/unit`（约 1 mm/count）。
- 设备内部 `depth → color` 外参（`640x480@30` 对应 profile，保存于 `output/l20_sim2real/realsense_d415_probe_640x480_30/selected.json`）：旋转接近单位阵（非对角项约 `0.00213`、`0.00623`），平移 `[0.0149298, 4.12e-5, 5.7e-8] m`；`color → depth` 反向平移 `[-0.014930, -4.19e-5, 3.15e-5] m`。这是深度传感器到 RGB 传感器的设备内部标定，**不是**相机到手/腕 tag 的外参，不能用于 L20 的 `T_base_tag`。
- 采集选项（枚举时读取）：color `exposure=156, gain=64, enable_auto_exposure=1, enable_auto_white_balance=1, global_time_enabled=1, frames_queue_size=16`；depth `exposure=33000, gain=16, enable_auto_exposure=1, emitter_enabled=1, laser_power=150, visual_preset=0, global_time_enabled=1, frames_queue_size=16`。这些是相机当前选项，不是固定曝光标定；正式标定建议锁定曝光/增益。

### RealSense 采集适配与消息约定

已新增实现：

- `l20_sim2real/realsense_source.py`：`RealSenseCapture` 独占一个 `rs.pipeline`；默认按 USB 链路选择匹配的彩色/深度 profile（自动选择时保持同分辨率、同 FPS，USB2 链路先选保守组合），支持显式 `WxH@FPS`；读取 `bgr8/rgb8` 彩色与 `z16` 深度，记录 host `perf_counter_ns` 到 `wait_for_frames` 返回的时刻、主机 wall clock、设备 `timestamp_ms` 与时间戳域、`frame_number`、当前支持的 frame metadata、深度有效率与深度单位，并计算帧间隔、帧号缺口、设备时间戳到 host 的拟合斜率/残差。`stamp_ns` 明确是 **host wait 返回时间上界**，不冒充曝光/硬件时钟。
- `l20_sim2real/realsense_probe.py`：枚举/保存全部 profile、内参、畸变、设备内部外参、选项；短时采集并写出 `probe.json`、`profiles.json`、`selected.json`、`frames.jsonl`、`summary.json`、可选样本 `frame_*_color.png`/`depth.npy`/`depth_vis.png` 及 `camera_<W>x<H>@<fps>.yaml`。状态检查覆盖出帧、平坦帧、帧号连续性、目标 FPS、到达间隔 P95、深度有效率、超时。`--profiles-only` 可在不出流时仅保存静态配置（本轮已使用）。
- `l20_sim2real/observer.py --source realsense`：复用 MJLab `PenPoseEstimator`、`PenTagLayout`、`WorldFrame`、笔 tag PnP、双面筛选（`reproj_px <= 4`）和现有 ZMQ camera 消息字段（`type, seq, stamp_ns, capture_start_ns, frame, basis="source_z", calibration_id, valid, tags, faces, reproj_px, publish_ns`）。RealSense 额外字段包括 `source, device_serial, device_timestamp_ms/domain/frame_number/metadata, realsense_wait_ms`，开启 `--realsense-depth` 时还记录深度时间戳/帧号/有效率。`frame` 在带腕 tag 模式下保持 `wrist_tag`；`--no-world-tag` 仅作台架模式，输出 `frame="camera"`，`feedback.pen_in_base` 会明确拒绝这种帧，不会绕过 L20 policy 的 `wrist_tag` 校验。RealSense 帧按 camera config 的 `sensor.full_width/full_height` 校验并裁剪 ROI。
- `l20_sim2real/test_realsense.py`：离线单元测试已通过 8 项（`output/.venv-l20/Scripts/python.exe -m unittest -v l20_sim2real.test_realsense`）；重构后的 `observer --source synthetic` 冒烟也通过。

使用命令（`--camera-backend dshow` 为当前 Windows MF 路径故障时的 RGB 临时台架路径；device index 需按本机枚举确认，目前 D415 RGB 是 2）：

```powershell
& output/realsense_env/Scripts/python.exe -m l20_sim2real.realsense_probe `
  --output-dir output/l20_sim2real/realsense_d415_probe `
  --color-spec 640x480@15 --depth-spec 640x480@15 --seconds 8 --save-frames 2

& output/realsense_env/Scripts/python.exe -m l20_sim2real.observer `
  --source camera --device 2 --camera-backend dshow --no-world-tag `
  --camera-config output/l20_sim2real/realsense_d415_probe_color_640x480_30/camera_640x480@30.yaml `
  --tag-layout output/l20_sim2real/mjlab_641c836/deploy/pen_spin/config/pen_tags.json `
  --calibration-id <实际相机/台架标定编号> --frames 240 `
  --log output/l20_sim2real/realsense_uvc_bench.jsonl

# pyrealsense2 路径（修复 MF 后端或换到可用链路后再用）
& output/realsense_env/Scripts/python.exe -m l20_sim2real.observer `
  --source realsense --camera-config output/l20_sim2real/realsense_d415_probe/camera_640x480@15.yaml `
  --tag-layout output/l20_sim2real/mjlab_641c836/deploy/pen_spin/config/pen_tags.json `
  --calibration-id <实际相机/台架标定编号> --realsense-color 640x480@15 `
  --realsense-depth --no-world-tag --frames 240 --log output/l20_sim2real/realsense_bench.jsonl
```

时间戳现状：已获得的 pyrealsense2 少量帧中，彩色与深度 `timestamp_domain` 均为 `system_time`（Unix epoch 毫秒），不是 `hardware_clock`；`global_time_enabled` 虽为 1，仍按该域上报。已观察到 `backend_timestamp`、`time_of_arrival`、`actual_fps` metadata；未观察到 `actual_exposure` metadata。主机 wall 时间与 `system_time` 的差值只能作为“时间戳→host 收到”的交付延迟诊断，不能替代外部 LED/硬件触发来测曝光中点/曝光到 host 的真实延迟。无可用的 pyrealsense2 帧时，`--source camera --camera-backend dshow` 只有主机 `perf_counter_ns` 读取返回时间；DirectShow 不提供设备硬件时间戳。

### 待相机稳定后必须补齐的标定材料

1. **链路与后端**：当前 USB2.1 下 D415 RGB 已通过 DirectShow 稳定 29.76 fps（640x480），但 pyrealsense2 MF 路径仍无帧、深度流未验证。可先继续用 DSHOW RGB 做 RGB 台架/标定采集；要完成深度验证、硬件时间戳和最终 50Hz 策略闭环，仍需排查 Windows MF/librealsense（可尝试更新至 SDK 推荐固件 `5.17.0.10` 或换 USB3 线/端口；固件更新需征得同意并在稳定链路下操作）。当前不能声称已完成深度流、硬件时间戳或最终时延验收。
2. **相机内参与工作配置**：从 probe 保存的 factory intrinsics 生成/复核 `camera_640x480@30.yaml`（已保存），并在实际工作距离/姿态下确认 OpenCV 畸变模型和 ROI；相机标定文件需带实际 `calibration_id`。
3. **笔标志物**：确认现场笔就是 `output/l20_sim2real/mjlab_641c836/deploy/pen_spin/config/pen_tags.json` 对应的 250 mm 笔（约 178 mm 露出杆、双端盒、18 个 `SOURCE_1X2_18` 自定义 tag，至少 2 个非共面面）；若替换了实物笔或贴标，需要实际尺寸/面位并重新生成 layout 与 `pen_tags.json`、A_top/A_bottom 身份与标志纹理校验。当前画面中未检测到笔 tag（`tags=0`, `valid=0`）。
4. **腕基准 tag 与外参**：在 L20 左手 `hand_base_link`/腕部夹具上刚性安装标准 AprilTag36h11 ID0（黑边 50.4 mm，或说明实际尺寸并同步修改 `WORLD_TAG_ID/SIZE`），采集安装位姿与 `T_base_tag` 标定数据（多姿态视觉+已知点/CAD/第二视角），生成 `--tag-in-base` JSON（`{"calibration_id": "...", "pose_wxyz": [x,y,z,w,qx,qy,qz]}`，位移 m），与相机内参组成一致的 `calibration_id`。当前没有 L20 腕 tag，也没有相机相对手/掌的外参，故不能发布可用于策略的 `wrist_tag` 世界系位姿。
5. **曝光/时延基准**：用外部 LED 闪光、硬件触发或高速视频测曝光中点到 host 接收/策略采样延迟；仅凭主机返回时间和设备时间戳不能完成 ≤30 ms P95 / ≤40 ms P99 的视觉门限验收。现有 DSHOW RGB 640x480@30 的消费 age P95 已约 39.9 ms（且无有效笔 pose），不能作为最终达标结论；补测后再进行真实笔 tag 检测、双面筛选、PnP 重投影、断流/遮挡/翻转与连续 10 min 台架压力测试。

## 逐轴小幅辨识（2026-12-17，第三轮）

`sdk_axis_probe` 已从食指末端专用扩展为 16 主动轴逐一可选。映射显式保存在 `l20_sim2real/axis_map.py`：每个轴给出 feedback slot、并联反馈组、串口命令 0x41–0x45、串口字节（yaw/roll/root1/tip）及已验证张开基线窗口/目标边界；运行时与 `l20_v11_left_provisional_calibration.json` 核对 slot，并要求串口与并联反馈一致。每次调用都重新验证设备 ID/硬件/固件、活动故障、温度、电流、初始静止、基线窗口和安全包络；只写一个 7 字节串口位置帧且只改变目标字段，默认 1–12 counts，异常即停止后续写入并记录。

```powershell
$py = 'output/.venv-l20/Scripts/python.exe'
# 每次单独调用；必须有人现场监督
& $py -m l20_sim2real.sdk_axis_probe --channel PCAN_USBBUS1 --can-id 0x28 `
  --bitrate 1000000 --supervised --axis index_pip --counts 5 --sign -1 `
  --observe-seconds 1.0 --log output/l20_sim2real/axis_probe/l20_probe_index_pip_5.jsonl

# 汇总多次日志，生成带 provenance 的 JSON 与 Markdown 报告
$logs = (Get-ChildItem output/l20_sim2real/axis_probe/l20_probe_*_5.jsonl).FullName
& $py -m l20_sim2real.axis_report --logs @logs `
  --out-json l20_sim2real/l20_v11_left_axis_identification.json `
  --out-md reports/l20_axis_identification_report.md

# 离线测试（无需设备）
& $py -m unittest -v l20_sim2real.test_axis_identification
```

本轮受监督测试记录：

- 15/16 主动轴完成单次 5-count 往返（`index_pip`、`middle_pip`、`ring_pip`、`pinky_pip`、四指根部/侧摆及拇指 yaw/roll/pitch）；`thumb_mcp` 因拇指三轴出现慢响应/回程残余与累计漂移而保持只读，未写入。
- 所有已测轴命令码值方向与反馈方向一致（`consistent`）。反馈首次变化约 43–64 ms、到达目标约 64–104 ms（20 ms 采样分辨率；拇指根部 `thumb_cmc_pitch` 约 0.7 s 后才开始明显变化，可能为低速/自锁/摩擦特性，需进一步核对）。
- 四指幅度/稳态：命令 −5 counts 时四指 yaw 侧摆 `-5`、pitch/pip 稳态 `-3..-6` counts；单次稳态误差多为 −1..0 counts；多次测试间存在同指其他字段 −1 count 的耦合残余累计（最终四指 pitch/pip 多轴相对初始 −3 counts）。拇指 `thumb_cmc_yaw` 回程偏移 −4 counts（`RESTORE_ERROR`），`thumb_cmc_roll` −2 counts，`thumb_cmc_pitch` 回程未在 1 s 观察窗内完成（`RESTORE_ERROR`）。
- 活动故障码全程为 0；最大活动关节温度在 49–53 °C 范围（软件门限 65 °C，非厂家额定值）；单次测试内其他主动槽最大耦合变化 1 count。
- 详细映射、时序、稳态、回程、耦合和累计漂移见 `reports/l20_axis_identification_report.md` 与 `l20_sim2real/l20_v11_left_axis_identification.json`。该 JSON 分开展示 `manufacturer_nominal`、`user_confirmed`、`simulation_estimate`、`measured_code_response` 和 `code_rad_calibration`；`actual_angles_measured=false`，标定状态保持 `provisional_linear_sim_range`。
- 真实 code↔rad 曲线仍待外部角度测量；D415/标志/量角器/旋转编码器方案与精度验收见 `l20_sim2real/angle_measurement_plan.md`。

## 拇指轴异常确认与基线归零（2026-12-17，第四轮）

针对拇指三轴的回程异常和上一轮累计基线漂移，已完成现场监督诊断与归零：

- 拇指异常根因是**位置环稳态误差/机械回差**，不是通信或活动故障。30 Hz 重复发送同一目标 3 s 不改变稳态残余；四指 pitch/pip 用基线 +1 指令可精确回到原反馈基线；拇指在指令上限 255 时稳态只能达到 yaw=250、roll=254、pitch=252（最初原始反馈为 251/255/255）。
- `l20_sim2real/l20_v11_left_verified_open_baseline.json` 已升级为 schema v2，明确区分 `original_feedback_codes20`、`command_codes20`、`expected_feedback_codes20` 和 `serial_frames_by_finger`；补偿后的指令目标仍在已验证张开窗口/安全目标边界内。
- 新增 `l20_sim2real/sdk_baseline_restore.py`：`--supervised` 逐指顺序基线恢复，支持 `--dry-run`、可选 `--resend-hz`，每次重新验证身份/故障/温度/电流/静止/保留槽/串口帧/安全包络；按可达预期反馈判定残差，异常即停止写入。
- 最终补偿归零 `COMPLETE`：16 个主动轴稳态全部达到 `expected_feedback_codes20`；最终码位 `[250,0,0,0,0,254,100,101,100,100,252,252,254,254,254,254,252,254,254,255]`，相对最初原始基线仅拇指 yaw −1、roll −1、pitch −3 counts。归零后只读复查串口/并联最大差 0、故障位全 0、最高活动温度 54 °C。
- 日志与完整说明：`output/l20_sim2real/axis_probe/l20_baseline_compensated_restore_20261217.jsonl`、`output/l20_sim2real/axis_probe/l20_post_baseline_restore_readonly.jsonl`、`reports/l20_thumb_axis_and_baseline_restore.md`。后续测试应使用补偿后的指令/预期反馈基线，并按轴记录回差；`thumb_mcp` 仍未做微步辨识，暂不追加拇指重复动作。

```powershell
# 先只读核对计划，再执行补偿基线归零（必须有人现场监督）
& $py -m l20_sim2real.sdk_baseline_restore --channel PCAN_USBBUS1 --can-id 0x28 `
  --bitrate 1000000 --supervised --finger all --dry-run `
  --log output/l20_sim2real/axis_probe/l20_baseline_dryrun.jsonl
& $py -m l20_sim2real.sdk_baseline_restore --channel PCAN_USBBUS1 --can-id 0x28 `
  --bitrate 1000000 --supervised --finger all --observe-seconds 3.0 `
  --log output/l20_sim2real/axis_probe/l20_baseline_restore.jsonl
```
