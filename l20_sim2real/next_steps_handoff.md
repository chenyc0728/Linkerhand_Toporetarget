# L20 本机 Sim2Real 后续交接（2026-12-17）

## 当前基线

- Windows 11，i9-13900HX；TopoRetarget 工作区 `D:\study\VScodes\Linkerhand_Toporetarget`，基准 `bde0a49`。MJLab 仓库 `D:\study\VScodes\Linkerhand_mjlab`，交接分支 `handoff/l20-sim2real-handoff` 已从服务器取得（`641c836461957c1fd4e9361049c04a9145b8547f`）；本地工作树仍在 `main@5bf954a`。指定交接源码已归档至 TopoRetarget 的 `output/l20_sim2real/mjlab_641c836`。
- SDK `D:\study\VScodes\linkerhand-python-sdk`，`9997c5d`，现有 conda 环境 `linkerhand` 已验证。独立离线 Python 环境 `output/.venv-l20/Scripts/python.exe` 已建立，有 NumPy、ONNX Runtime、OpenCV contrib、pyzmq、python-can 等依赖。`env_isaaclab` 已有 Torch，用户说曾安装 RealSense D435 驱动/依赖；D415 兼容性尚待检查。使用现有环境前先核对依赖，新增依赖优先放独立环境。
- 125 个手动同步文件已经与服务器 SHA-256 核对一致，包括 40 轨迹、5 index、62 mesh、4 ONNX、4 sidecar、3 评估 summary、6 recipe 与合同。`l20_sim2real/bundle/contract.json`（已随仓库跟踪，服务器运行副本仍在 `output/p5_l20_clip/contract.json`）是关节、link 和 active 轴顺序的唯一依据。
- 独立运行器 `l20_sim2real/core.py`、`__main__.py`、`feedback.py` 等已实现 157→16 ONNX、动作 scale 0.5、clip ±0.6、EMA α=0.5、参考帧、fake target sink、JSONL 日志和 replay。联合 4000 的 04/006、05/001 分别完成 498、544 tick，指定交接源码级逐项对照的观测最大误差 6.33e-8，EMA/目标差异 0。两段约 23% 目标分量超仿真关节范围，故策略目标还不能直接作为真机安全目标。
- 500 tick 50 Hz 合成并发测试完成，推理 P99 1.99 ms，合成反馈 age P99 约 18 ms。七种断流/故障注入均锁定停止。合成图像真实 PnP 在并发时仅 47.1% 帧通过双面筛选，视觉消费 age P95 108.12 ms。实际相机质量与曝光延迟待测。
- 实机已连接：左 L20，PCAN_USBBUS1 / 1 Mbps / 0x28，真实硬件 V4.0.1、固件 V1.0.10、结构 V11.1.0。厂家协议在 `l20_sim2real/L20_V10_V11-控制协议（对外)_V1.0.6.xlsx`。`sdk_query.py` 只发送确认过的单字节查询，250 次 50 Hz 位置反馈完整，单帧 RTT P95 1.73 ms、四组周期 P95 7.63 ms；含 400 次 ZMQ 发布/消费时四组周期 P95 14.03 ms、P99 17.21 ms，接收端 age P95 30.06 ms、P99 35.93 ms，最大快照间隔 48.01 ms。所有主动故障码均为 0。最后读回拇指 ROLL 温度 48 ℃，其余主动关节约 35–47 ℃，电流原始码只读有记录。设备目前姿态接近张开，后续试验必须重新读基线。
- SDK GUI 下发顺序 ROOT1/YAW/ROLL/TIP，反馈顺序 ROLL/YAW/ROOT1/TIP。每组依次为拇指、食指、中指、无名指、小指。真实串联 `0x41`–`0x45` 与并联 `0x01/02/03/06` 的 16 个主动位置码交叉验证最大差异 0。`l20_sim2real/l20_v11_left_provisional_calibration.json` 已记录 16 轴的 GUI slot、反馈 slot、用户提供的端点方向、仿真限位、厂家角度范围；全量实际角度曲线仍未标定，状态为 provisional。
- 用户授权有人现场监督的单轴小幅辨识。食指末端 5 counts 和 12 counts 两次测试分别为指令 254→249→254 和 253→241→253，稳定反馈 254→248→253 和 253→240→252；另一个主动关节最大变化 1 count，主动故障码全为 0。12-count 动作由用户现场目视确认减码向掌心弯曲、增码返回。第一次到达目标约 89/109 ms，恢复至差 1 count 约 88/129 ms；每次恢复存在 1 count 偏差，食指根部及末端两次试验后相对首次基线均低 2 counts。
- 现在用户已接上 RealSense D415，相机外参尚未标定。下一步分两条独立任务，视觉只读调研及 L20 逐轴辨识。不要并行使用同一个 CAN 接口；视觉对话无需访问 CAN。在真实外参、完整关节映射、安全包络和联调完成前，不启动真机 PenSpin 策略、不启动训练。

## 文档阅读索引

首先读仓库根目录 `hand_off.md` 全文。它是原始计划，早先缺失文件/设备未连接等历史状态已被后续工作更新。以 `l20_sim2real/README.md` 的“本轮验证记录（2026-12-17）”及“真机 L20 单手联调（2026-12-17，第二轮）”为当前进度。

`reports/l20_sim2real_plan.md` 涉及相机重点读 §3、§4.2、§5、§7.3–7.4、§9 阶段1/2、§10；涉及关节辨识重点读 §4.1、§6.1、§7.4、§8/8.1、§9 阶段2/3、§10。完整 Sim2Real 目标见 §1–2、§11。

## 实现与现有产物入口

视觉：`l20_sim2real/observer.py` 复用指定 MJLab 交接源码的笔 tag PnP、固定腕坐标转换和相机配置读取；`probe.py` 为 50 Hz consumer probe；`feedback.py::pen_in_base` 正确处理腕 tag → L20 base 与 source-z → tracking-x。原 observer 支持 synthetic/video/OpenCV camera，但 RealSense D415 是否能直接用 pyrealsense2 和如何输出 color 帧尚未验证。相关原始代码在 `output/l20_sim2real/mjlab_641c836/deploy/pen_spin/scripts/pen_world_observer.py`、`lib/pen_pose.py`、`lib/camera_config.py`、`config/pen_tags.json`。实际相机不能照抄旧 Hand2 腕外参，且需区分设备原生坐标、host monotonic 与硬件时间戳。

真机反馈及辨识：`l20_sim2real/sdk_query.py` 是直接 query-only PCAN 适配器；`sdk_axis_probe.py` 是有现场监督的食指末端专用 1–12 counts 微步工具；`feedback.py::JointCalibration` 做明确轴映射、分段曲线及被动 DIP 模型估计；`l20_sim2real/l20_v11_left_provisional_calibration.json` 为现有映射。厂家协议表中的“指令说明”“指令表”“实际参数和设定参数对应表”“故障码”，以及 SDK `example/gui_control/config/constants.py` 的 `L20` 配置、`LinkerHand/core/can/linker_hand_l20_can.py` 的 `pose_slice`、`set_joint_positions`、`get_current_status` 和 `process_response` 是主要依据。模型限位在 `linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml`。注意 `0x06` 为 TIP 位置，原 SDK `get_current` 等部分接口不符合此厂家协议，真实反馈用新查询适配器。

实测日志均位于忽略目录 `output/l20_sim2real/`。重要文件为 `l20_live_mapped_5s.jsonl`、`l20_live_stream.jsonl`、`l20_live_stream_probe.jsonl`、`l20_live_serial_check.jsonl`、`l20_live_current_check.jsonl`、`l20_index_tip_probe.jsonl`、`l20_index_tip_visible_probe.jsonl`、`l20_index_tip_response.csv`、`l20_index_tip_response.png`。离线对照日志为 `handoff_04_006.jsonl`、`handoff_05_001.jsonl`、`handoff_exact_04_006.txt` 和 `handoff_exact_05_001.txt`。

## 分支任务 A：RealSense D415

先核查 `env_isaaclab` 的 Python/RealSense 依赖、设备枚举及流 profile，读取实际序列对应设备支持的 RGB 和 depth 配置及 intrinsics、畸变模型/系数，可同时查设备内部 depth-to-color extrinsics（与腕 tag 或 L20 base 的安装外参是不同概念）。若现有环境适配直接使用；若不兼容，创建独立环境或先明确必要的安装变更。采集短段图像，记录 SDK 硬件时间戳及 host monotonic 到达、实际 FPS/丢帧，并测试观察到笔 tag 时的检测、PnP 和质量。若没有标志笔和腕 tag，先完成相机采集/内参，报告缺失的标定素材与外参，不伪造标定值。保留已有 observer 的 timestamp、quality、frame/basis 和 ZMQ 合同，提出并实现可复用的 RealSense 采集入口，避免修改 Hand2 原部署。无 CAN 操作、无策略动作。

## 分支任务 B：L20 逐轴小幅辨识

复用实机只读适配器，每次启动重新验证 device ID/firmware、健康、温度、当前姿态及稳定性。在用户现场监督的约束下，将现有仅食指末端的微步工具扩展为逐一选择 16 主动轴的经核对安全入口，每次仅改变一个目标字段，记录全部 20 slot 反馈、阶跃、回程、稳态误差、响应延迟、耦合和故障，人体未确认在场或异常则停留只读。首先确认小步范围及碰撞包络，以已验证的张开基线、单轴小幅、回到基线为顺序，不盲扫 0/255、不重复累计反馈偏差。需要实测角度或可验证的量角器/视觉/FK 标定才能拟合真实 code↔rad 曲线；当前 D415 外参未标定，不能靠编码器命令/回读自行证明实际角度或被动 DIP。输出可追踪的校准记录，区分厂商标称、用户端点、实测和模型估计；仅当经过验证时才升级 provisional 映射。所有真实运动保持在授权的有人现场单轴微步范围，暂不使用 ONNX 对真机输出，不运行 Hand2 示例/训练。若需要更大幅度、碰撞风险较高的多轴或姿态测试，先由操作者确认范围和物理急停/夹具。

### 第三轮进展（2026-12-17，已执行）

- 新增 `l20_sim2real/axis_map.py`（16 轴显式映射：feedback slot、并联组、0x41–0x45 串口命令与 yaw/roll/root1/tip 字节、张开基线窗口）、`axis_metrics.py`（编码器级指标解析）、`axis_report.py`（报告/校准 provenance 生成）、`test_axis_identification.py`（6 项离线测试通过）。
- `sdk_axis_probe.py` 已支持 16 轴逐一选择，保留原单字段写入逻辑；每次调用重新验证身份/故障/温度/电流/静止/串口-并联一致/安全包络，异常停止后续写入，记录完整 20 slot。默认 1–12 counts，`--sign` 控制增减方向。
- 完成 15/16 主动轴单次 5-count 受监督往返（日志 `output/l20_sim2real/axis_probe/l20_probe_*_5.jsonl`）。全部已测轴命令与反馈码值方向一致；四指 yaw 与 pitch/pip 均 `COMPLETE`，反馈首次变化约 43–64 ms、到达目标约 64–104 ms（20 ms 采样分辨率）。活动故障码全程 0，最高活动温度 49–53 °C，单次测试内最大耦合 1 count。
- 异常与漂移：`thumb_cmc_yaw` 251→245→247（回程 −4 counts，`RESTORE_ERROR`）；`thumb_cmc_roll` 回程 −2 counts（容差内）；`thumb_cmc_pitch` 约 0.7 s 后才开始变化、1 s 内未回程（`RESTORE_ERROR`）；同指其他字段每次约 −1 count 耦合残余，连续测试累计漂移（拇指 yaw 相对初始 −5，四指 pitch/pip 多轴 −3）。按异常停写原则未测 `thumb_mcp`，后续不得无重新归零/角度验证继续累计微步。
- 生成 `l20_sim2real/l20_v11_left_axis_identification.json` 与 `reports/l20_axis_identification_report.md`：显式区分厂家标称、用户确认端点、仿真估计、实测码位响应；`actual_angles_measured=false`，`l20_v11_left_provisional_calibration.json` 状态仍为 `provisional_linear_sim_range`。
- 新增 `l20_sim2real/angle_measurement_plan.md`：D415 当前仅 DSHOW RGB 30 fps 可用、深度/pyrealsense2 未验收；提出每指节 AprilTag/ArUco 相对位姿为主、量角器/外部编码器交叉验证，分阶段静态小幅 code↔rad、被动 DIP 耦合与外部同步动态时延方案。下一步需操作者确认拇指轴异常处理、基线归零及标志/夹具准备后再继续真实角度标定。

### 第四轮进展（2026-12-17，拇指异常确认与补偿基线归零）

- 确认拇指异常为位置环稳态误差/机械回差而非故障：30 Hz 重发同目标 3 s 残余不变；四指 pitch/pip 以基线 +1 指令可精确回到原反馈；拇指指令上限 255 时可达稳态 yaw=250、roll=254、pitch=252（原始反馈 251/255/255）。
- `l20_v11_left_verified_open_baseline.json` 升级 schema v2：区分 `original_feedback_codes20`、`command_codes20`、`expected_feedback_codes20`、`serial_frames_by_finger`；新增 `sdk_baseline_restore.py`（`--supervised`、`--dry-run`、逐指顺序、安全包络、预期反馈残差、可选 `--resend-hz`）。
- 已执行补偿归零 `COMPLETE`：最终码位 `[250,0,0,0,0,254,100,101,100,100,252,252,254,254,254,254,252,254,254,255]`，16 主动轴全部达到预期反馈，相对最初原始基线仅拇指 yaw −1、roll −1、pitch −3 counts。归零后只读：串口/并联最大差 0、活动故障全 0、最高温 54 °C、电流原始码 ROLL=30/YAW=8。
- 证据日志：`output/l20_sim2real/axis_probe/l20_baseline_compensated_restore_20261217.jsonl`、`l20_post_baseline_restore_readonly.jsonl`、`l20_thumb_baseline_resend30.jsonl`、`l20_index_offset_plus1.jsonl`、`l20_thumb_cmd255_offset.jsonl`；报告 `reports/l20_thumb_axis_and_baseline_restore.md`。`thumb_mcp` 仍未做微步辨识，后续使用补偿基线并记录各轴方向回差，真实 code↔rad 仍默认线性 provisional 待外部测角。
