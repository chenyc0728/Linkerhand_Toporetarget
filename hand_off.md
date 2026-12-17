# L20 左手 PenSpin 本机 Codex 交接

## 任务与边界

用户将在连接 LinkerHand L20 左手的本地电脑继续 Sim2Real 实施。先完成离线推理、视觉观测、只读手部反馈及安全空跑。实机小幅动作要等关节码映射、反馈时序、急停和夹具都在本地验证后，由用户在场操作。不要把现有 Wuji Hand2 右手 `pen-policy` 当作 L20 控制程序。先阅读 [完整调研计划](reports/l20_sim2real_plan.md)，尤其第 3–7、9–11 节。

训练和大规模评估已完成。本机 Codex 的第一项软件交付是独立 L20 离线运行器，读取 157 维观测、推理 16 维 ONNX、计算残差/EMA/安全目标，使用 fake target sink 记录结果；随后对接相机 observer 与只读 L20 反馈。不要修改训练 checkpoint 或重新训练。初期不向真机发送目标，也不运行 README 中的运动/示教脚本。用户会在本地提供 OS、SDK、CAN、相机和急停配置。

## 仓库与依赖

- TopoRetarget `/home/chenyc/codes/toporetarget`，交接前 HEAD `3073a56`，本次交接 commit 由用户拉取。报告和离线评估脚本在此仓库。
- Wuji-MJLab `/home/chenyc/codes/wuji-mjlab`，交接前 HEAD `7e0a3ad`（v2026.10.22 基础）。L20 task 配置在 `src/wuji_mjlab/tasks/pen_spin/config/linkerhand_l20_left/env_cfgs.py`，原 Hand2 部署参照在 `deploy/pen_spin/`。当前 task 的 `TOPO_ROOT` 通过相邻 `../toporetarget` 路径计算，本机最好让两仓库同处一个父目录，或明确调整路径后检查。
- SDK 副本 `/home/chenyc/codes/Linkerhand_L20_SDK` 是独立 Git 仓库，HEAD `9997c5d`。用户本机已有可控制 L20 的 SDK，务必对比本机使用版本；SDK 副本的 README 和 `LinkerHand/core/can/linker_hand_l20_can.py` 是代码证据。

## 已有契约与选用的产物

- `output/p5_l20_clip/contract.json` 给出 21 个状态关节、16 个主动关节、22 个 link 的**名称顺序**。5 个 DIP 为被动 mimic，不能用 SDK 20 byte slots 或 MJCF actuator XML 顺序代替 contract 顺序。
- L20 actor obs 157，action 16；`motion(21+6+66) + q(21) + 0.25*qd(21) + live_pen_axis_points(6) + previous_raw_action(16)`。critic 310 不用于实机推理。参考帧间隔 20 ms，物理仿真 5 ms×4。笔 source-z→tracking-x 的 quat 是 `[sqrt(1/2),0,-sqrt(1/2),0]`；参考世界 pose 每帧转到 `hand_base_link`，真实腕标志到 L20 base 的外参必须重新标定。
- 动作 `raw=ONNX(obs)`、`residual=clip(0.5*raw,±0.6)`、`ema=0.5*residual+0.5*ema_prev`、`q_des=reference_qpos[active]+ema`。上一动作观测用 raw。ONNX 图已内置输入 normalizer；不要重复归一化。HOLD→RUN 延续滤波状态。按同一 applied frame 记录参考和真实误差。
- 首个单组 group05 候选 `l20_policy_iter9999.onnx`，全组 7/7 段最大误差≤50 mm。跨组选 `l20_policy_allgroups10k_iter4000.onnx`，全 40 段 29/40 ≤50 mm，group05 7/7。联合 9999 是对照，26/40，group03 0/9，group05 6/7。完整 1 s hold/全长评估 JSON 在 `output/p5_l20_clip/eval_full/`。优先复核联合 4000 的 04/clip_006 与 05/clip_001，并在真机前重新检查目标动作安全包络。
- ONNX 三模型都为 float32 `[1,157]→[1,16]`；服务器 i9-14900K 上 CPU 单线程 P99 约 0.06–0.08 ms。当前本地 PC 延迟未知，必须用相机和反馈进程并发实测。

## 已知适配风险

1. 上游 `deploy/pen_spin` 是 Hand2 右手 20 动作、155 观测，ONNX loader、clip reader、Hand2 5×4 限位、1 kHz servo、固定腕 tag 外参都不能直接用于 L20。原 `pen-policy` 会控制真实手且在 headless 情况自动进入 POLICY。新 L20 程序须默认无硬件写通路，并通过独立 arm 状态开放动作。
2. `Linkerhand_L20_SDK` 的 `get_state()` 对四组位置发查询且每组 sleep 10 ms，至少约 40 ms；`finger_move()` 发送四帧且每帧默认 sleep 2 ms，至少约 8 ms。串行读写不满足 20 ms 控制周期。后台接收缓存没有组级时间戳/一致性标志。先测只读反馈真实刷新率，设计独占 CAN worker 和最新有效 snapshot。
3. SDK 的 `get_current()` 使用 `0x06`，修复版也将 `0x06` 用于 TIP 位置；`process_response` 有两个 `elif frame_type == 0x06`，后者不可达。先核对本机固件协议，切勿把该 API 输出当可信电流反馈。`get_speed()` 返回每指设定速度的可能性需要确认。故障、温度、触觉接口需验证语义与更新率。
4. SDK 的 20 byte slots（ROLL 仅拇指、YAW/ROOT1/TIP 各 5）与仿真 16 主动弧度轴**未标定**，尤其 TIP 可能表示联动角。要记录每轴码范围/方向/零点/曲线和被动 DIP 对应关系，再启用任何动作命令。SDK 副本左手 CAN ID 示例为 `0x28`，本机实际值待核。
5. 上游视觉 observer 以 Hikrobot MVS、custom `SOURCE_1X2_18` 笔 tag 和腕 AprilTag36h11 ID0 为例，默认 ZMQ `tcp://*:5555`。其消息没有采集时间戳/序号/质量字段，接收端保留最近有效 pose。原运行时启动检查后继续消费旧姿态。L20 须新增 age/质量/断流 watchdog；相机型号、标定、笔标签、L20 腕外参待用户提供。
6. 当前仿真为 22 mesh 碰撞体，质量 1.2 kg，5 条 DIP equality；接触、摩擦、驱动与实物有差距。粗略 capsule 零样本失配，不能替换碰撞代理后沿用现有策略。长 clip 后段掉落仍明显，group03 连续多轴暂缓。

## 本机工作顺序

1. 核对两个 Git 仓库的 commit、SDK 实际版本，以及下面手动拷贝的依赖。检查 `contract.json`、所有选用的 ONNX/sidecar、clip/index/recipe 哈希。计划第 9 节有可直接运行的 CPU 只读检查。
2. 以 L20 contract 编写独立 clip reader/obs157/action16/fake adapter；与 MJLab `commands.py`、`actions.py`、`observations.py` 的生成结果做 golden 对照。默认只写日志，绝不使用 Hand2 `pen-policy` 作为 L20 空跑入口。
3. 用 `pen_world_observer.py --source synthetic` 和标定后的视频/相机建立视觉数据流；先测多 tag 面数、翻转、有效率、最大断流和采集到策略的 age。加新的消息字段与安全 gate。新相机若非 MVS，适配抓帧源。
4. 仅用安全确认的只读接口验证 L20 反馈、码位、故障、温度与时间戳。命令 sink 继续指向 fake；做 50 Hz 并发 CPU/相机/CAN 只读压力测试与断流注入。
5. 把本机 OS/驱动/相机/夹具/急停信息填到独立本地配置。用户确认现场保护后才计划小幅单轴系统辨识及固定腕静态抓握，随后短前缀、完整 clip。

## Git 不包含、需手动同步的文件

Git 已跟踪 TopoRetarget `linkerhand_l20/left/*.xml`，但其 `file="meshes/collisions/*.STL"` 指向未跟踪目录。**必须拷贝**整个 `linkerhand_l20/left/meshes/`（约 22 MiB，含 `collisions/`、`contacts/` 和顶层视觉 STL）到本机同一路径。只拷贝 XML 会导致模型加载失败。

`output/` 被 `.gitignore` 忽略，**必须拷贝**以下文件到 TopoRetarget 对应路径：

- `output/p5_l20_clip/contract.json` 与 `output/p5_l20_clip/clips/`（5 组共 40 NPZ+每组 `index.json`，约 11 MiB）。若只做 group04/05，可先拷相应两组，但 `recipe_all_groups.json` 的 40 段 hash 检查需要全量 clips。
- `output/p5_l20_clip/recipe_all_groups.json`、`recipe_05_multi_axis_two_rotations.json`、`recipe_04_stable_grasp_rotation.json`。其他组按需从服务器对应路径拷贝。训练配置曾使用服务器绝对路径，本机重建运行配置时要指向本地文件。
- `output/p5_l20_clip/l20_policy_allgroups10k_iter4000.onnx` 及同名 `.config.json`。建议同时拷 `l20_policy_iter9999.onnx`/`.config.json` 与 `l20_policy_allgroups10k_iter9999.onnx`/`.config.json` 作为单组与阶段对照。ONNX 各约 3.2 MiB。
- 为复核原有数字，拷 `output/p5_l20_clip/eval_full/{iter9999_full,allgroups10k_iter4000_full,allgroups10k_iter9999_full}.summary.json`（每个约 0.2 MiB）。完整 `eval_full/` 约 714 MiB，初期只需这三个 summary。

SDK 副本是第三个独立仓库，可从其 Git remote 取得或与本机已验证的副本逐文件对比；不是 TopoRetarget/Wuji-MJLab 的跟踪内容。`linkerhand_l20/right/`、`reports/bowl_coacd_trials/`、`reports/bowl_shell_trials/` 是未跟踪的右手/碗试验数据，当前 L20 左手 pen-spin 任务不依赖。`reports/l20_reset_state.py` 与两个修改过的评估脚本在本次 TopoRetarget commit 中纳入，随 `git pull` 到本机。

## 阅读入口

- `reports/l20_sim2real_plan.md` 细化感知、协议、安全状态、离线命令和验收门。
- `reports/linkerhand_l20_migration_research.md` §14–21、38–41、45–60 记录硬件/动力学审计与训练结果。
- Wuji `src/wuji_mjlab/tasks/pen_spin/docs/{setup,deploy,train}.md` 与 `deploy/pen_spin/{runtime,lib,scripts,config}/` 是 Hand2 参考；L20 task 在 `config/linkerhand_l20_left/env_cfgs.py`。
