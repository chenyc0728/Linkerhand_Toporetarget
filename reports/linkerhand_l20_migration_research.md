# TopoRetarget 迁移到 LinkerHand L20：可行性调研与技术方案

日期：2026-12-11。报告持续追加；**当前 MJCF 文件状态以第 18 节为准**，前述章节保留历史试验记录。范围：源码、URDF、网格统计和无渲染 MuJoCo 数值检查；未训练、未改原 URDF/网格。证据等级：**确认**为代码或程序输出，**推断**为基于这些证据的工程判断，**待验证**为尚无测试。

## 1. Executive Summary

**P4 最新决策（2026-12-14）：离线重定向目标通过，允许进入 P5 的 L20 MJLab Task 工程验证；不直接进入 P6 PPO 训练。** 左 L20 对 5 组 40 段转笔镜像数据的全长离线求解覆盖 25,847/25,847 帧，用户已人工检查若干片段并认为基本满足离线轨迹用途。平均指尖关键点误差约 12.00 mm，mimic 误差、关节限位违反和 QP 停滞帧均为 0。`03/clip_003` 与 `03/clip_004` 的局部中指末节—笔穿透 >3 mm，部分关节速度尖峰及缺失的硬件驱动规格须在动力学和数据筛选阶段处理。完整决策及准入条件见第 36 节；以下早期研究结论保留为历史背景。

**建议先走路线 A：在左手 L20 上重新配置 TopoRetarget 的机器人运动学和几何，直接求解人手轨迹；通过数值 PoC 评估质量，再决定是否进入 MJLab PPO。** TopoRetarget 本身没有神经网络和权重，它用 MuJoCo 运动学、交互网格和逐帧 QP 求解。所谓“复用现有模型”实际是复用优化器、参数与数据链路，不能直接复用 Wuji 的关节轨迹。MJLab 的 pen_spin PPO 是另一个独立策略，20 维 Wuji 控制接口与 L20 的 21 个转动关节/16 个候选独立驱动关节不一致，权重不可能原样接入。证据：`README.md:29,93`、`toporetarget/solver/run.py:75`、`src/wuji_mjlab/tasks/pen_spin/config/wuji_hand2/env_cfgs.py:413`。

**主要阻塞是碰撞配置和任务接口，而非 URDF 语法。** L20 左手 URDF 能由当前 MuJoCo 编译（21 joints、22 geoms、0 actuators）；5 个 DIP 带 mimic，表示 16 个候选独立驱动关节。碰撞 STL 在合并重合顶点后均为闭合凸体，并非完全不可用，但面数高，且零位姿有多处指根/拇指基座重叠。需先建立可控制的浮动/固定腕模型和合理碰撞排除/代理，再做定量验证。详细更正和数值证据见第 14 节。

## 2. 当前环境与资源

| 项目 | 核查结果 |
|---|---|
| TopoRetarget | `/home/chenyc/codes/toporetarget`，branch `main`；起始仅 `?? linkerhand_l20/`（用户已有） |
| Wuji-MJLab | `/home/chenyc/codes/wuji-mjlab`，`git describe --tags --always` 为 `v2026.10.22`；起始 status 空；`.pixi/envs/default` 存在 |
| Conda | `toporetarget`、`pixi` 环境均存在；未安装依赖 |
| 数据 | MANO_LEFT.pkl、`data/grab/motions`、`/home/chenyc/Documents/grab` 均存在；此前 Demo 已由用户验证，本轮未重复运行 |
| L20 | 左右 URDF 位于 `linkerhand_l20/{left,right}/`；本报告仅深入检查左手 |

依赖定义见 `environment.yml`、`pyproject.toml`、`wuji-mjlab/pixi.toml`、`pixi.lock`。未运行 Task：避免误触训练、输出或下载；静态代码足以定位接口。

## 3. TopoRetarget 架构和数据流

1. `toporetarget/cli.py` 分发 `import-hoi`、`run`、`batch`；`pipeline.py` 合并默认配置及机器人配置并调用 solver。Demo 和 batch 共用 solver，区别主要是入口、片段选择、输出/展示；没有单独的 TopoRetarget 训练路径。
2. GRAB 原始读取：`datasets/readers/grab.py:22` 从 `grab/*/*.npz` 读取 24 维 MANO PCA、双手 pose/translation、物体 pose，`load_mesh` 读取 `tools/object_meshes/contact_meshes/*.ply`。`datasets/import_hoi.py:79,257,423` 用 MANO 将原始轨迹转换为规范数据，计算接触/片段窗口并写入 canonical motions/assets；`dataset.py:17` 提供 clip 索引。
3. MANO：`datasets/mano_model.py:93,127,173` 用 NumPy 加载左右 MANO pickle，展开 PCA 和形状参数，前向得到 joints/vertices，再映射到 21 个 MediaPipe 风格关键点。`solver/landmarks.py` 定义五指链及腕坐标系；`solver/clip.py` 将世界关键点及物体 pose 转到掌局部坐标。
4. `solver/run.py:75` 的 `solve_clip` 建立 `FrameSolver`，每帧输入 21×3 手关键点、物体 pose/mesh 采样，输出长度 `6 + finger_dof` 的 qpos 及指标。`solver/session.py:112,173,189` 管理相邻帧求解状态，`solver/model.py:428` 用 MuJoCo FK/Jacobian。`solver/retargeter.py:43` 的 `PointMapper` 把人体 21 点映射到机器人 body/site，并取 Jacobian。
5. 目标：`solver/retargeter.py` 构造手点与物体表面样本的 Delaunay/skeleton 交互拓扑和距离加权 Laplacian；`solver/qp.py` 的 `WarmupProgram` 先对齐骨方向，`MeshSqpProgram` 再最小化交互 Laplacian/姿态先验/时间平滑/腕偏移等成本，同时施加关节步长、上下限和物体非穿透约束。默认参数见 `defaults.json`：50 个物体样点、Laplacian 权重 500、平滑权重 2.5、穿透容差 0.001 m、接触 margin 0.002 m。`solver/selfcol.py:508` 在滑动窗口以手指代理和物体约束后处理。故物体几何、接触拓扑不是可略去的先验。
6. 结果是机器人 qpos、物体 pose、各 link/末端运动与指标，不是训练出来的网络预测。GRAB 属于人手/物体源数据，并不直接含 L20 关节监督目标。

### 机器人依赖表

| 模块 | Wuji 依赖 | L20 适配 | 难度 | 依据 |
|---|---|---|---|---|
| GRAB/MANO 导入 | 无 | 原样复用 | 低 | `datasets/readers/grab.py`、`mano_model.py` |
| 21 点、交互拓扑、QP 算法 | 算法通用，但固定五指、21 点 | 参数/映射校准 | 中 | `solver/landmarks.py`、`retargeter.py:43`、`qp.py` |
| HandSpec | 五指和按 MJCF 顺序列全关节；默认四 link 索引 `(0,2,3)` | 新 JSON、针对 L20 设置 keypoint_links | 中 | `solver/hand.py:30,57,97,140,150` |
| 场景和 FK | 现有场景 attach Wuji、特定 wrist/body/site | 新 MJCF 与 scene，末端 site | 高 | `assets/scenes/single_hand_obj_left.xml`、`solver/model.py:55,81,428` |
| 物体碰撞和自碰撞 | Wuji 排除 link/selfcol 链 | 重定碰撞代理和排除关系 | 高 | `solver/model.py:410`、`solver/selfcol.py:73,150` |
| 默认机器人选择 | Wuji JSON/场景路径 | 显式 L20 config | 低 | `config.py:19`、`robots/wujihand2_left.json` |
| MJLab clip 转换 | 仅 Wuji 右手、单笔、50Hz | 新适配器/任务数据 | 高 | `examples/wuji_mjlab/convert_to_wuji_mjlab_pen_spin.py:151` |

注意：`HandSpec.check_hand_model()` 要求 MJCF joint 列表与配置完全同序，`check_scene_model()` 要求 6 个虚拟腕关节加手指关节；L20 的 21 个转动关节不能简单替换原 XML 路径。`PointMapper` 默认把每指的 4 个关节点映射到预设 link 索引，L20 拇指有 5 DOF/6 段，需要显式改 `keypoint_links`，并核查近节代理是否代表真实 CMC。

## 4. Wuji-MJLab 架构与 TopoRetarget 接口

`wuji-mjlab/src/wuji_mjlab/tasks/` 包含 `pen_spin`、`reorient` 等任务；**与 TopoRetarget 结果直接衔接的只有 `pen_spin`**，见 TopoRetarget `examples/wuji_mjlab/README.md` 和转换脚本。`config/wuji_hand2/__init__.py:20` 用 `register_mjlab_task` 注册 `WujiHand2_PenSpin`，环境由 `pen_spin_env_cfg.py:74` 通用骨架 + `config/wuji_hand2/env_cfgs.py:427` 专属覆盖构成；机器人 Asset 经 `hand2_constants.py:453,461` 的 `get_pen_spin_hand2_cfg()`/MJCF spec_fn 加载并加碰撞 overlay。可复用的是 MJLab manager 框架、pen asset、命令读取、PPO runner 等，非 Wuji 的实体名/动力学常量。

- **输入**：`mdp/commands.py:24` 的 `TrajectoryGroup` 含 frame_dt、joint_pos/vel、wrist_pose_w、object_pose、link_pos；recipe/clip 校验在 `tooling/recipe.py` 和 `clip_store.py`。`pen_spin_env_cfg.py:74` policy 观测为 motion command、关节位置/速度、物体相对腕的带噪 pose、上一动作；critic 另含 link 位置及误差。固定腕名初值 `right_palm_link`，Wuji 覆盖将具体 joint/link 列表注入。
- **动作**：`SingleHandResidualEMAActionCfg`；`env_cfgs.py:413` 明确使用 20 个 `RIGHT_FINGER_JOINT_NAMES`，actuator 正则 `right_finger.*_joint.*`。L20 URDF 有 21 个转动关节、5 个 mimic、0 actuator，必须重做控制接口、驱动参数与排序。
- **奖励/终止**：`env_cfgs.py:274,354,478` 配置跟踪、物体/手指相关奖励及 finger collision penalty；终止含 time_out、numerical instability、物体位置阈值 0.05m、方向 60°、reference_end。Wuji link、tip 和接触 geom 名参与奖励/扰动，必须逐项映射。
- **Reset/DR**：`pen_spin_env_cfg.py:163` reset_to_reference_state；`env_cfgs.py:74-254,399` 配置物体质量/尺寸、关节与接触属性随机化、指尖扰动力、初始笔沿轴平移/滚转及课程。L20 的惯性、驱动和自碰撞改变这些分布的有效性。
- **算法/保存**：`config/wuji_hand2/rsl_rl/ppo.py` 定义 RSL-RL PPO，actor MLP `(1024,512,256)`、critic `(1024,1024,512,256)`，默认 4096 env、每 env 40 step、约 10000 iter、500 iter 保存。`scripts/train/train_rsl_rl.py` 建 `ManagerBasedRlEnv` 和 `WujiOnPolicyRunner`，支持 resume PT；`tasks/pen_spin/docs/train.md` 指出 `logs/rsl_rl/wuji_pen_spin_hand2/.../model_*.pt`，导出 ONNX `policy.onnx` 及 `config.json`。`scripts/play/play_rsl_rl.py`/deploy 加载策略；Wuji 接口与硬件配置在 `deploy/pen_spin/config/pen_spin_policy.json`。L20 的 PPO 输出层和输入层维度均会变化，旧权重至多部分隐层候选复用，且行为迁移效果待验证。

本轮未启动 Task，也未开始训练或下载；`wuji-mjlab` 已有 default pixi 环境，但运行条件（GPU、recipe、asset placement）需下一阶段检查。

## 5. L20 左手 URDF 结构和 Wuji 对比

解析 `linkerhand_l20/left/linkerhand_l20.urdf`：23 links、22 joints（21 revolute + `fixed_to_root`）、5 个末端 `thumb_distal/index_distal/middle_distal/ring_distal/pinky_distal`。根 `root_link → hand_base_link` 固定变换 `xyz=(-0.03,0,-0.1)`。五条链均从 hand_base_link 发出；**5 个 DIP 有 mimic 标签**，见第 14 节。全部转轴/原点/范围以 URDF 中对应 `<joint>` 为权威；以下为完整关节摘要（轴、origin 的 xyz/rpy 如未列出为 `0 0 0`；每个转动关节 effort=velocity=1）。

| 手指 | 顺序、child、axis、range(rad) | 关键 origin xyz(m) |
|---|---|---|
| pinky | mcp_roll→metacarpals, X, ±0.17；mcp_pitch→proximal, Y, 0..1.4；pip→middle, Y, 0..1.57；dip→distal, Y, 0..1.4 | 根 `(-.02867,.03810,.15031)`；后续 `( .01677,0,0)`, `(-.00419,0,.04482)`, `(.00276,0,.03170)` |
| ring | 同 pinky，根 `(-.03229,.01650,.15931)` | 其余同上 |
| middle | 同 pinky，根 `(-.03460,-.00510,.16380)` | 其余同上 |
| index | 同 pinky，根 `(-.02987,-.02670,.15931)` | 其余同上 |
| thumb | cmc_yaw→metacarpals_base2, -X, 0..1.40；cmc_roll→base1, Y, 0..1.22；cmc_pitch→metacarpals, Y, 0..0.79；mcp→proximal, Y, 0..1.05；dip→distal, Y, 0..1.22 | `(-.00092,-.00508,.05739)`；`(.02451,-.00286,.00351), rpy=(2.0706,0,0)`；`(-.00115,-.00049,.03080), rpy=(0,.49978,1.5708)`；`(.00645,0,.05586)`；`(.00535,0,.03449)` |

以上名称省略了手指前缀，例如 `index_mcp_roll`；原点数值四舍五入，迁移时从 URDF 读取原精度。所有非拇指指链均为 `hand_base_link → *_metacarpals → *_proximal → *_middle → *_distal`；拇指多两段 metacarpals_base。

| 特征 | Wuji Hand 2 左手 | L20 左手 | 迁移影响 |
|---|---|---|---|
| 指数 | 5 | 5 | 人手 21 点拓扑可复用 |
| 手指关节 / 独立驱动候选 | 20（5×4） | 21 个 revolute，5 个 DIP mimic；约 16 个独立驱动候选，实物待核 | solver 若保留全部关节 qpos 26→27；PPO 动作维度需按实际驱动确定 |
| 手指 link 布局 | 每指 4 个配置 link、tip site | 四指 4 段，拇指额外 base 段；URDF 无 tip site | 需重新映射与新增 site |
| 模型 | 已备 MJCF、scene、actuators/碰撞 overlay | 只有 URDF；编译结果 0 actuator | 新建 MJCF/scene、驱动、排除规则 |
| 控制/方向 | Wuji 右手 pen_spin Task | 上游左手 | Task 需左手镜像或新配置，不能直接用右手策略 |

Wuji 20 关节依据 `robots/wujihand2_left.json` 五指各四个以及 MJLab `env_cfgs.py:413`；具体关节角符号/行程须以对应 MJCF 为准，不能仅凭名字建立数值映射。

## 6. 几何、碰撞、惯性和 MuJoCo 兼容性

**数值检查**：22 个 collision 均为 STL mesh，路径全部存在；22 个 visual 均存在。`trimesh.load(...,process=False)` 对 22 个 collision 的 `is_watertight` 和 `is_convex` 均返回 False，**但这是 STL 重复顶点导致的假阴性**；在内存中 `merge_vertices()` 后 22/22 均为单连通、闭合、绕序一致、凸体，凸包体积与网格体积相同。原文件未修改。最大复杂度：thumb_distal 23,946 原始 vertices/7,982 faces，合并后 3,993 vertices；thumb_metacarpals 21,990/7,330，合并后 3,667；hand_base_link 11,562/3,854，合并后 1,929。四指 distal 约 6,900 faces，偏高。手掌包围盒约 `(0.0694,0.1062,0.1689)m`；各指 proximal 约 `(0.0218,0.017,0.0528)m`。无显式 mesh scale，URDF 原点和网格按 m 处理。网格**可用于 MuJoCo 编译及初步碰撞查询**，但接触稳定性/性能仍待验证；详见第 14 节。

**零位姿 MuJoCo 检查**：`MjModel.from_xml_path()` 成功，`nbody=22,njnt=21,nq=nv=21,ngeom=22,nu=0`。`mj_forward` 得 `ncon=35`；`thumb_metacarpals_base2 ↔ thumb_metacarpals` 两点穿透 `-5.72/-5.73mm`，是跨一段 base1 的非相邻链风险。其余 33 个记录的 body1 为 `world`，最深到 thumb_metacarpals_base2 `-24.18mm`；它们包括手掌邻近指根，但因固定根合并及默认 MuJoCo 过滤，**不能把这些记录直接认定为应当禁止的自碰撞**。必须在新 scene 里按真实运动链、接触法线和工作位姿小规模复核 `hand_base_link` 对各 `*_proximal`、`thumb_metacarpals_base*`、相邻指、同指近邻的间距。按物理邻接选择 exclude 或代理形状，不能一律排除，以免失去抓握碰撞。

URDF 22 个有碰撞 link 均有 inertial，mass 在 `0.0008767..0.1010844 kg`；joint 无 `<dynamics>`，即未提供 damping/friction。MuJoCo 编译后 `body_mass.sum()≈0.07946kg`，比 URDF 质量和 `0.18054kg` 少 `hand_base_link` 的 `0.10108kg`，因固定根合并入 world；**不能用编译后求和直接当整手质量**。22 个惯量正定且主惯量满足三角不等式，质心均在碰撞网格 AABB 内；真实质量尺度和驱动增益仍待标定（见第 14 节）。训练前必需建立执行器、阻尼、接触摩擦、碰撞屏蔽及合理固定腕高度；当前 URDF 单独能编译不代表能直接用于 MJLab。

## 7. 路线 A：直接迁移 TopoRetarget 求解器

**可原样复用**：GRAB/MANO importer、canonical schema、21 点人体拓扑、物体采样、交互 Laplacian/QP 求解框架、结果格式和多数日志；没有“TopoRetarget 网络权重”需要迁移。**必须新增/修改（下一阶段）**：左手 L20 MJCF、场景 attach 和 6D 虚拟腕、`robot` JSON（关节顺序/四指与拇指 link、keypoint_links、tip sites、排除与 selfcol）、L20 特有碰撞代理/关节范围、必要时 robot-specific point mapping 参数。保留原 Wuji 配置，另增 L20 文件。原 solver 动态支持 `finger_dof=21`，但默认四 link 关键点映射要重新指定；任何隐藏的长度=20 假设需在 PoC 数值运行和测试中排查。

**性能风险**：拇指多一转动关节且 CMC 基架构不同、各指长度与关节符号/可达域不同、PIP/DIP 的 URDF mimic 耦合与硬件实现待核、碰撞 STL 复杂且初始穿透。映射和权重可解决名称/坐标/限制；末端不可达、接触几何不可靠及真实机械耦合不能靠线性关节映射掩盖。PoC 以左手短 GRAB clip，记录关键点 RMS/末端误差、关节限位占用、最小物体/自碰撞距离、QP 失败率、逐帧耗时；所有评价基于数值。若碰撞无法稳定、手指持续越界/触及限位、关键点接触误差明显高于 Wuji 基线，则先处理模型/映射；仍无法达到任务容差再考虑更换优化目标或重新训练策略。

**特别区分**：若目标是把已有 *Wuji pen_spin PPO checkpoint* 直接用于 L20，则路线 A 不成立：输入维度和动作输出将随 21 个转动关节/16 个候选独立驱动关节而变化，link 及控制语义也不同。可研究输入/输出适配层和中间层权重复用，但需要训练/微调，且不属于本轮。

## 8. 路线 B：L20 上重新训练 MJLab 策略

先完成路线 A 的有效 L20 参考轨迹，再谈 PPO。`GRAB` 是人手与物体数据，不能作为 L20 的 joint_pos/link_pos 监督。使用 TopoRetarget 生成 L20 qpos、FK link_pos，校验时间采样、腕/物体坐标系；若目标为 pen_spin，需有对应原始笔旋转数据（GRAB 常规片段不自动等于 pen_spin），再将 L20 结果写成 task clip/recipe。现有 adapter 只接受右 Wuji 手、单笔、50Hz，不能直接复用其输出。

下一阶段变更清单：① 建左 L20 MJCF（从 URDF 转换作起点，手工补 site、position actuators、接触代理、排除、固定腕、home keyframe、驱动/阻尼）；② 另建 Robot Asset cfg 与碰撞 overlay；③ 另注册 `LinkerHandL20_PenSpin` 或等效 Task，复用 `make_pen_spin_env_cfg`；④ 重新定义 21 关节和 link 名序、左腕坐标、动作正则及尺度、观测和参考命令；⑤ 重标定 reward/termination、reset、质量/摩擦/扰动/相机 DR；⑥ 从 L20 retarget 轨迹建立 clip/index/recipe，核查每列维度；⑦ 训练新的 PPO actor/critic，原 Wuji checkpoint 只作为部分层初始化实验候选；⑧ 按真实 L20 驱动/传感器重新做 deploy。所需资源包括可用 GPU、pen-spin 原始轨迹、L20 标定参数及物理/控制限值。`train.md` 默认 4096 env、约 10000 iter、500 iter 一次 checkpoint；实际 GPU 时长/显存待硬件与可编译模型验证，不能在此给可靠小时数。

## 9. 路线比较及决策

| 比较维度 | A：直接迁移求解器 | B：重新训练 PPO |
|---|---|---|
| 网络权重复用 | 不涉及 TopoRetarget 权重；QP 全复用 | Wuji PPO 维度变化，仅中间层或许可迁 |
| 机器人模型适配 | 新 MJCF/scene/JSON/碰撞 | 先做 A，另加 MJLab Asset/控制 |
| 代码修改量 | 低至中，主要新增配置与模型 | 高，Task、clip、部署均需改 |
| 数据准备 | 现有 GRAB 直接作为源 | 需 L20 参考 clip；pen_spin 要专门轨迹 |
| 训练需求 | 无 | 大规模 PPO，约 10000 iter 为原任务建议 |
| 实现难度 | 中，碰撞模型是难点 | 高，物理、接口、DR、策略均耦合 |
| 主要风险 | 参考目标不可达、碰撞不稳 | 策略收敛/仿真偏差/实机接口 |
| 预期效果 | 先获得可量化 L20 retarget 轨迹 | 针对接触任务可学反馈控制，效果待测 |
| 验证成本 | 短 clip 的数值指标 | 模型、Task、GPU 训练和策略评估 |

**推荐**：先做 A 的小规模 PoC。路线 A 失败的判据不能是“观感不好”，应是已定义任务容差下的不可达、持续接触穿透、限位饱和或 QP 失败；先排除模型/映射错误。若目标只是离线人手到 L20 轨迹，B 并非必需。若目标为 L20 自主 pen-spin、需要闭环接触反馈，且 A 已提供合格监督轨迹，则进入 B。若 A 的离线轨迹达不到任务接触目标，应先改 retarget 目标/数据或机械模型，不直接投入 PPO。

## 10. 分阶段实施计划（初始规划；最新状态见第 36 节）

| 阶段 | 前置条件 | 具体文件/内容 | 验证与成功标准 | 失败处理 |
|---|---|---|---|---|
| P0 模型审计 | 现有 URDF | 在 `linkerhand_l20/` 新增分析脚本/报告；逐 mesh 检测拓扑/惯性/碰撞距离 | 全 mesh 存在、质量惯量有效、初始穿透逐对解释 | 对问题 mesh 重建低复杂度代理，保留原件 |
| P1 MuJoCo 模型 | P0 | 新增 `linkerhand_l20/left/*.xml` 与独立 scene；加 tip sites、actuator、碰撞排除、腕部 | 编译，候选 16 个驱动关节与 actuator 一一对应、5 个 mimic 约束有效；无非预期初始深穿透 | 改代理/排除及零姿态 |
| P2 求解配置 | P1 | 新增 `toporetarget/robots/linkerhand_l20_left.json`，必要时独立映射配置；不覆盖 Wuji | HandSpec 校验通过；21 点 Jacobian 有效、qpos 长 27 | 调整 link/site 映射和掌对齐 |
| P3 小规模 PoC | P2 | 输出放 `output/linkerhand_l20_poc/`，短 GRAB clip | 统计关键点、末端、碰撞、限位、QP 耗时/失败率，并与同 clip Wuji 基线比较；具体阈值由任务设定 | 分离模型误差和优化目标误差 |
| P4 决策门 | P3 | 更新本报告的度量和决策 | 2026-12-14 已通过离线目标；允许进入 P5 Task 工程验证，详见第 36 节 | 两个深穿透片段暂不进入初始参考库 |
| P5 MJLab Task | P4 | `wuji-mjlab/src/wuji_mjlab/assets/`、`tasks/pen_spin/config/linkerhand_l20/`、clip adapter、recipe | 单 env 无渲染数值启动；维度、reset、有限 reward/动作通过 | 重调驱动、奖励、DR |
| P6 PPO | P5 + 用户单独授权 | 新 Task/日志目录 | 训练曲线、tracking、接触/安全指标；保存 PT/ONNX | 收敛问题回到任务物理与奖励 |

## 11. 风险与尚未解决的问题

| 风险/问题 | 等级 | 证据与待办 |
|---|---|---|
| 原始 STL 重复顶点且高面数 | 中 | 合并顶点后 22/22 为闭合凸体；不需以“不水密”为由重建，仍建议降低代理面数 |
| 拇指 base2 与 metacarpals 初始穿透 | 高 | MuJoCo `-5.7mm`；评估正常邻接/包络，决定代理或 exclude |
| hand_base 与各 proximal 及 thumb base 碰撞 | 高 | 零位姿 body1 被编为 world，现有 contact 不足以下结论；新 scene 下复核 |
| 惯性、阻尼、驱动不匹配 | 高 | URDF 未给 dynamics，0 actuator；需硬件规格/系统辨识 |
| PPO 输入/输出/手性不匹配 | 高 | 20 vs 21；MJLab 固定右腕/右掌/右指名 |
| Mesh 数值几何和视觉网格质量 | 中 | visual 未做拓扑统计；本轮禁止图像检查，后续数值审计 |
| L20 实物 DIP 耦合/软组织限制 | 高 | URDF 有 5 个 mimic；需硬件控制文档和标定，不可假设 21 独立驱动 |
| 原资产包/现成 checkpoint 和 pen-spin 轨迹是否齐全 | 待验证 | 本轮未清点大文件内容；MJLab 训练前核查 |
| 时长/资源估算 | 待验证 | 取决于 GPU、接触模型和数据量；不编造数值 |

## 12. 用户人工视觉检查（下一阶段，由用户执行）

按用户要求，本轮未打开任何渲染画面、图片或视频。完成 P1/P3 数值门槛后，用户可自行在 MuJoCo viewer 检查：手掌/五指视觉与碰撞代理是否重合、关节方向是否符合左手实物、指根和拇指基座是否穿插、逐帧接触点与目标物体是否合理。完成 PPO 后，再由用户人工检查抓持/旋转的连续性和是否抖动；本报告不据视觉效果作结论。

## 13. 本轮执行记录与 Git 状态

执行了 `git branch/status/describe`、Conda env/路径检查、源码及配置阅读、在 `toporetarget` 环境中用只读 Python 解析 URDF/mesh、MuJoCo 编译与一次零位姿 `mj_forward`。未安装依赖，未执行 Demo/Task/训练，未生成图像，未改原 URDF、mesh、源码或训练配置。仅新增本报告；执行后的 Git status 见报告提交前的终检记录。报告存放于允许的 TopoRetarget 工作区；本轮没有对 Wuji-MJLab 工作区作任何文件修改。

终检：TopoRetarget `git status --short` 为 `?? linkerhand_l20/`（原有用户文件）及 `?? reports/`（本轮新增报告）；Wuji-MJLab `git status --short` 为空。没有观察到其他工作区改动；本轮未创建工作区外文件。

## 14. 左手 L20 碰撞网格、惯性与关节驱动模型审计（2026-12-11 追加）

### 14.1 审计方法和对前版的更正

使用 `toporetarget` Conda 环境中的 Python，仅读取左手 URDF 与 STL；用 `xml.etree.ElementTree`、`trimesh`、`numpy.linalg.eigvalsh`、`mujoco.MjModel.from_xml_path`/`mj_forward`/`mj_geomDistance`。没有执行 `mj_step`、训练、渲染或编辑模型。`trimesh.merge_vertices()` 仅作用于内存副本，文件未写回。

**重要更正**：前版报告第 5 节曾称“无 mimic”，第 6/11 节曾把原始 STL 的 `is_watertight=False,is_convex=False` 当作网格缺陷。这两点经本次深入审计被推翻：URDF 有 **5 组 mimic**；STL 使用每个三角面独立顶点存储，在内存焊接相同顶点后 **22/22 均为闭合、单连通、绕序一致、凸体**。本报告相应段落已更正。原始文件不是“完全不可用”，没有理由直接重建全部碰撞网格。

### 14.2 碰撞网格逐类检查

22/22 collision mesh 路径存在且可解析；无显式 scale。下表以每指相近几何合并表达，每一项均检查了实际左手文件。`F` 为 STL 面数，`V` 为焊接后顶点数；所有项的 `watertight/winding_consistent/is_convex` 均为 True，连通分量数均为 1，焊接后 mesh volume 与 convex hull volume 在显示精度内一致。

| Link/组 | 文件数 | 每文件 F | 每文件 V（焊接后） | 包围盒尺寸 m | 审计结论 |
|---|---:|---:|---:|---|---|
| `hand_base_link` | 1 | 3854 | 1929 | .0694×.1062×.1689 | 闭合凸体，面数偏高 |
| 四指 `*_metacarpals` | 4 | 444 | 224 | .0198×.0170×.0133 | 闭合凸体 |
| 四指 `*_proximal` | 4 | 1022–1028 | 513–516 | .0218×.0170×.0528 | 闭合凸体 |
| 四指 `*_middle` | 4 | 2184–2198 | 1094–1101 | .0193×.0164×.0367 | 闭合凸体，面数偏高 |
| 四指 `*_distal` | 4 | 6902–6904 | 3453–3454 | .0213×.0154×.0345 | 闭合凸体，面数明显偏高 |
| `thumb_metacarpals_base2/base1` | 2 | 1048 / 812 | 526 / 408 | .0208×.0510×.0582 / .0235×.0277×.0438 | 闭合凸体，基座相互重叠需处理 |
| `thumb_metacarpals/proximal/distal` | 3 | 7330 / 4196 / 7982 | 3667 / 2100 / 3993 | .0348×.0309×.0738 / .0245×.0191×.0429 / .0211×.0182×.0379 | 闭合凸体，面数明显偏高 |

**适用性结论（已确认）**：现有网格满足 MuJoCo 编译和距离查询的最低几何要求，不属于完全不可用。**性能判断（待验证）**：高面数和接触凸包形状可能增加大量并行环境的编译、内存与接触成本；是否必须简化，要以单环境和小批量无渲染接触性能为证据。若下游选择重新做碰撞代理，应为每个 link 提供与 URDF 当前局部坐标/米单位一致的单一闭合凸体，或明确分解为有限个闭合凸块；保持指腹、侧面和关节附近接触包络，避免包住空腔或扩张到邻 link；建议优先控制每个凸块的顶点/面数到数百量级，以目标误差和性能实测决定最终预算。交付时附每个 mesh 的闭合性、绕序、凸性、体积、包围盒、面数和关联 link 的静态/关节范围碰撞检查。**不应在没有接触精度对比时仅为追求低面数任意缩小指腹。**

### 14.3 零位姿碰撞距离与排除风险

URDF 单独编译得到 `ngeom=22,nexclude=0`；所有 geom 的 `contype=conaffinity=1`。零位姿 `mj_forward` 记录 35 个接触点。用 `mj_geomDistance` 主动查询（可返回默认接触过滤掉的邻接对）得到：

| 组合 | 零位姿最小距离 | 解释 |
|---|---:|---|
| `hand_base_link` 几何 ↔ 四指 metacarpals | −7.96 至 −10.28 mm | 掌部包络与指根重叠；是否设计内邻接由下游判定 |
| `hand_base_link` 几何 ↔ 四指 proximal | −4.96 至 −7.79 mm | 用户特别关心的组合确实存在几何重叠；需决定排除或改代理 |
| `hand_base_link` 几何 ↔ `thumb_metacarpals_base2/base1/metacarpals` | −24.18 / −15.74 / −6.61 mm | 拇指基座与掌部重叠显著；直接用于接触训练风险高 |
| 四指 metacarpals ↔ 本指 proximal | 各约 −13.87 mm | 相邻运动链的包络重叠，通常考虑显式排除；不能删掉所有跨指接触 |
| `thumb_metacarpals_base2 ↔ base1 ↔ metacarpals` | −14.30 / −9.11 mm | 邻接段重叠 |
| `thumb_metacarpals_base2 ↔ thumb_metacarpals` | −5.73 mm | **隔一段的非直接邻接对**，已在 `mj_forward` 出现实际接触；应优先审计其全行程 |
| `thumb_metacarpals ↔ thumb_proximal` | −14.41 mm | 邻接段重叠 |
| 相邻指根/近节 | 多数约 +4.6 至 +5.0 mm | 零位姿有正间隙；不能据此保证全关节范围无碰撞 |

`hand_base_link` 在无 freejoint 的单独 URDF 编译时被合并到 `world`，所以接触日志显示 `world ↔ 指根`；**这不是地面碰撞**，上述主动查询确认是掌部网格与指根/拇指基座的距离。下游应在最终浮动/固定腕场景里显式列出掌部—指根、同指近邻排除规则，只排除由结构包络重叠造成且无物理意义的对；对跨指、指腹—掌等真实可接触对保留碰撞。没有做全范围采样，转动后碰撞结论仍待验证。

### 14.4 惯性参数审计

22 个带碰撞的 link 均有 `<inertial>`；`root_link` 为无几何固定根，无 inertial。每个惯量张量根据 `ixx,ixy,ixz,iyy,iyz,izz` 组装为对称矩阵后：**22/22 质量为正、特征值全为正、主惯量满足三角不等式**；每个惯性质心在该 link 的碰撞网格局部 AABB 内。示例：`hand_base_link` mass `0.101084 kg`、主惯量约 `(9.93e-5,1.87e-4,2.73e-4) kg·m²`；四指 metacarpals mass 各 `0.000876741 kg`、最小主惯量约 `2.69e-8 kg·m²`；`thumb_metacarpals` mass `0.0229652 kg`、主惯量约 `(2.32e-6,8.09e-6,9.56e-6) kg·m²`。URDF 全部 link mass 合计 `0.180544 kg`。

单独 URDF 编译后 `body_mass.sum()=0.0794593 kg`，比 URDF 总质量少的 `0.1010844 kg` 正好等于 `hand_base_link` 质量：固定根/掌部并入 world，MuJoCo world body 质量不计入动力学求和。这个差值已解释，不是质量丢失或负质量错误。**结论**：惯性在基础数学条件上可用；尚不能判定是否贴近实物，也不能凭 COM 位于 AABB 内推断真正位于实体内。下游需以 CAD/称重/摆动标定核实总质量、各指质量和惯量，并在最终腕部场景重新检查 mass matrix 条件数与仿真能量。

### 14.5 关节耦合与驱动审计

URDF 有 21 个 revolute，但 **5 个 DIP 是 mimic 从属关节**：四指 `*_dip = 0.8917 × *_pip`；`thumb_dip = 1.1619 × thumb_mcp`，offset 均为 0。四指 PIP 上限 1.57 rad 对应 DIP 约 1.4000 rad，拇指 MCP 上限 1.05 rad 对应 DIP 约 1.2200 rad，与从属 DIP 上限吻合。MuJoCo URDF 编译结果 `neq=5` 且 `eq_type` 为 joint equality，`eq_data` 系数对应上述比值，说明耦合没有在转换时被忽略。理论上剩下 **16 个非 mimic 转动关节**可作为独立控制候选（每指 3 或 4 个）；**真实硬件独立驱动数仍需用户提供控制接口证据**。

URDF 不含 `<transmission>`、`<gazebo>`、`<dynamics>`；MuJoCo 编译 `nu=0`、所有 DOF 的 damping、frictionloss、armature 均为 0。每个转动 joint 的 effort=1、velocity=1，但这只是 URDF 限值字段，**不等于已定义电机扭矩、减速器、PD 增益或速度闭环**。因此模型可用于运动学分析，却不能凭原样用于 MJLab 的 residual joint position action 或稳定接触训练。下游建模要求：保留 5 组耦合约束；只对经硬件核实的独立关节加 actuator；记录关节正方向、零位、软件/机械限位、传动比、扭矩/速度上限、PD/阻尼/摩擦/armature；对比实物命令与回读，尤其核实 DIP 比值在载荷下是否恒定。若是柔性连杆或非线性耦合，需以实测关系替代 URDF 的线性 mimic。

### 14.6 审计结论和下一项工作

**碰撞网格没有完全不可用，本轮不交付“全量重建”要求。** 当前优先级是：① 用完整左手场景确定掌部—指根/拇指基座排除矩阵及是否存在真正不合理的凸包重叠；② 确认硬件的 16 个候选独立关节、5 组 DIP 耦合和驱动参数；③ 在得到排除/驱动规格后，才决定是否对高面数碰撞代理局部简化。下一阶段第一项具体工作是建立**只读的最终场景碰撞对表和硬件关节驱动规格表**；需用户提供 L20 电机/控制接口规格，或将未知项明确标为待实测。本轮未修改 STL、URDF、MJCF 或训练配置。

## 15. 最终场景碰撞对策略候选与硬件驱动规格表（2026-12-11 追加）

本节是**只读碰撞对数据表**；后续已基于该策略创建独立试验场景，见第 16、18 节。`reports/linkerhand_l20_left_collision_pairs.csv` 枚举左手 22 个 collision geom 的全部 **231 个无序对**，给出 `zero/mid/near_limit/spread_mid` 四个静态构型的 MuJoCo 最小几何距离（米）及建议策略。距离由原 URDF 编译模型的 `mj_geomDistance` 计算，包含 MuJoCo 默认不生成 contact 的结构邻接对；负值代表凸几何重叠。四个构型不是工作空间覆盖或动力学验证：零位为全零；mid 为非 mimic 关节区间中点；near_limit 为区间 80%；spread_mid 为中点屈曲、四指 MCP roll 向正负端约 80% 展开；每个构型都按 URDF mimic 公式同步 5 个被动 DIP。CSV 的 `min_sampled_m` 仅是这四个点的最小值。

### 15.1 碰撞对表的策略与数量

| CSV 策略 | 对数 | 下一阶段场景处理建议 | 依据和保留条件 |
|---|---:|---|---|
| `KEEP_DISTAL_DISTAL` | **10** | **必须保留接触**，不得用 exclude/contype 使其失效 | 用户确认不同 `*_distal` 互碰属正常接触；包括拇指与每个手指、四指彼此 |
| `EXCLUDE_PALM_ROOT` | 16 | 候选排除 | 掌部与非 distal 多处静态穿透，主要是手内根部包络；若某对承担真实抓握则改为 review |
| `EXCLUDE_SAME_FINGER_NEAR` | 16 | 候选排除 | 同一运动链相邻 link 大量设计性穿透；先按实际连杆邻接核实 |
| `EXCLUDE_CROSS_FINGER_NON_DISTAL` | 102 | 候选排除 | 根据用户“其余大都可忽略”作初版策略；若有实物可发生的指侧/掌侧接触应改为 keep |
| `KEEP_DISTAL_OTHER` | **80** | **必须保留接触** | 用户确认 distal 除本指直接相邻段外，对其他 link 的真实接触不可忽略；包括 palm、他指 proximal、同指非邻接段 |
| `REVIEW_SAME_FINGER_FAR` | 6 | 暂不定，默认保留至核实 | 不涉及 distal 的非相邻同指 link；拇指 base2↔metacarpals 已单独划入内部结构排除 |

另有 `EXCLUDE_THUMB_BASE_INTERNAL` 1 对：`thumb_metacarpals_base2 ↔ thumb_metacarpals`，零位约 −5.73 mm，试验场景中单独排除。合计 231 对。`EXCLUDE_*` 是**候选**，不是已生效规则；最终编译后的 scene 应逐对检查 active collision mask/exclude，特别确认 10 个 `KEEP_DISTAL_DISTAL` 始终可产生 contact。对于 `REVIEW_*`，优先保留物理接触直到硬件或运动范围证据显示只属网格重叠。此方案满足用户进一步明确的规则：distal 仅排除本指直接相邻的 middle（拇指为 proximal），其余 90 个涉及 distal 的对全部保留。

必须保留的 10 对及四构型最小距离：pinky–ring `+6.395mm`、pinky–middle `+28.301mm`、pinky–index `+49.536mm`、pinky–thumb `−14.336mm`；ring–middle `+6.284mm`、ring–index `+27.825mm`、ring–thumb `−0.568mm`；middle–index `+6.335mm`、middle–thumb `+16.466mm`；index–thumb `+3.158mm`。两个负值来自小规模极端/中间构型，不直接说明实际任务异常；训练时应让真实指尖接触存在，并检查该接触是否伴随过深非物理穿透。

### 15.2 已知硬件规格、URDF 证据与建模含义

以下产品参数来自用户提供的信息，不是从厂商原始文件独立核实：**16 自由度、21 关节（16 主动+5 被动）、连杆传动、CAN/RS485、通信 500Hz、重量约 1200g、负载 20kg、24–48V、静态 0.3A、空载运动平均 0.4A、最大电流 1.8A、重复定位精度 ±0.2mm、开合 0.9s；拇指指尖力 18N、四指各 20N、总抓握力 100N**。压敏阵列 6×12、受力区域 9.6×14.4mm、触发力约 5g、量程 20N、寿命 10 万次、200FPS。通信 500Hz 不等于政策/物理仿真必须跑 500Hz；触觉 200FPS 也不等于每个政策步都有新样本，需明确同步/延迟。

**质量矛盾需保留**：用户给出的产品重量约 **1.2kg**，左手 URDF 全 link 质量仅 **0.18054kg**，约为产品重量的 15%。这可能因 URDF 未包含电机、手背驱动、外壳或额外安装件；没有 CAD/实测资料不能断言哪一项漏算。对于以指尖碰撞和策略训练为目的的 MJLab，必须在独立机器人模型中补足质量分布后再调参数；不能直接把差额全塞进 palm 而不核实重心及惯量。20kg 最大负载是产品能力表述，也不能直接转为单关节 20kg 或扭矩上限。

`reports/linkerhand_l20_left_joint_drive_specs.csv` 逐行列出 **全部 21 个 URDF 转动关节**：轴、URDF rad/deg 上下限、16 个主动候选与 5 个 mimic 从属、候选用户接口通道、电流码上限、速度证据及仅供初始仿真的估计增益/扭矩范围。5 个被动关节为 `index/middle/ring/pinky_dip = 0.8917 × 对应 pip`、`thumb_dip = 1.1619 × thumb_mcp`，无独立 actuator。URDF 的四指 `mcp_roll` 为 ±9.74°、`mcp_pitch` 0..80.21°、`pip` 0..89.95°、`dip` 0..80.19°；拇指 `cmc_yaw` 0..80.21°、`cmc_roll` 0..69.90°、`cmc_pitch` 0..45.26°、`mcp` 0..60.16°、`dip` 0..69.90°。用户表中的 `ROLL/YAW/TOOT1/TIP` 与 URDF 关节名称**不能逐列无歧义对应**：四指产品表 YAW 0..30°、TOOT1/TIP 0..75°与 URDF 的 MCP/PIP 范围不完全相同；拇指产品 TIP 0..155.7°与 URDF `mcp+dip` 最多约 130°也不等。CSV 中通道名尾部 `?` 明确表示**候选映射，不可用于实机命令**；位置码 0..255 的方向、零位、线性与否也未获证实。

用户表的“力矩参数 0..255”实际给出的单位是电流 mA：拇指 ROLL/YAW 700mA、TOOT1/TIP 1024mA；四指 YAW/TOOT1/TIP 1000mA。这些是**电流命令范围**，不是 Nm；缺少电机扭矩常数、减速比、连杆几何和效率，**不能从 1000mA 换算真实关节扭矩**。产品最大电流 1.8A 可能是整手、单电机或峰值条件，语义待核。指尖力可给全手能力的量级约束，却不能可靠反推出每个关节的恒定力矩，因为力臂随姿态和接触点变化。

### 15.3 仅用于仿真调试的估计参数，不用于实机

在厂商驱动资料缺失时，建议下游在**独立 MJCF 配置**中以保守范围做数值启动，而不是将估计当硬件额定值：主动屈曲关节 actuator 力矩帽候选 `0.3–1.5 N·m`，外展/侧摆关节 `0.1–0.5 N·m`；位置 PD `kp=0.5–3 N·m/rad`、`kd=0.01–0.08 N·m·s/rad`；关节被动阻尼可从 `0.001–0.01 N·m·s/rad` 的量级开始敏感性检查，摩擦和 armature 待辨识。上述都是**高不确定性的模型初值范围**，不是电机能力或安全限值；还必须按质量模型和仿真时间步做稳定性检查。速度上，URDF 每个关节 `velocity=1 rad/s`，而产品开合时间 0.9s；全手开合并非所有关节各自走满量程，两者不可直接互相验证。建议先以 URDF 的 1 rad/s 作为仿真限速初值，再结合 500Hz 原始位置/速度回读测真实最大速度、延迟和跟踪误差。

触觉阵列可以作为后续政策观测，但先核实每指是否均有阵列、帧时钟/量化、传感器标定及加载方向；当前任务的动作与接触训练不要假装已具备 200FPS 的仿真触觉数据。通信层无需在 MJCF 中实现 CAN/RS485；需在部署接口另做关节排序、字节码标定、限幅和故障处理。

### 15.4 后续验证门槛

1. **碰撞**：用最终 MJCF（含腕部、执行器、排除表）重新导出 231 对 active mask；必须保留 10 个跨指 distal–distal 对，且在选定构型可生成 contact。对每个 `REVIEW_*` 给出最终保留/排除理由。
2. **驱动**：确认 16 个主动控制通道的顺序、方向、0/255 对应角度及五组被动实际耦合；若拿不到厂商资料，用小幅低速实机阶跃和回读建立标定，但本轮不做实机试验。
3. **动力学**：解释产品 1.2kg 与 URDF 0.18054kg 的差额，测或估重心/惯量；在无渲染单环境里检查数值稳定、力矩饱和和真实指尖力的一致性，才考虑并行 Task。
4. **本轮状态**：只生成两个报告附件 CSV 并追加本文；没有修改 URDF、网格、MJCF、核心代码或训练配置，也没有运行训练。

## 16. 左手 L20 独立 MJCF 试验场景与数值效果（2026-12-11 追加）

本轮新增 `linkerhand_l20/left/linkerhand_l20_left_trial_scene.xml`，与原 URDF 和 STL 同目录；原始 URDF、网格、TopoRetarget solver、Wuji-MJLab 配置均未改。场景来自 MuJoCo 对左手 URDF 的解析结果，并显式补回 `hand_base_link` 的惯性、固定腕座（z=0.5m）、不参与接触的地面、16 个位置 actuator、5 个 DIP equality、每个 joint 的初始阻尼 `0.005 N·m·s/rad` 和 armature `1e-5 kg·m²`、5 个仅供检查的末端 site。仿真时间步 `0.002s`，位置增益 `kp=1 N·m/rad`、速度项 `kv=0.03 N·m·s/rad`，屈曲 actuator 力矩限制 ±1.0 N·m，侧摆 ±0.3 N·m；均为前述估算范围内的**试验值，非真实电机规格**。原 URDF effort=1 的 joint-level force limit 未复制，以免误把它当实机额定限制。固定腕座和 site 的位置属于试验设置；site `pos="0 0 0.02"` 未按真实指尖几何标定，不能用于精确 retarget keypoint。

碰撞策略按第 15 节 CSV 分类：原 134 个候选排除对，加上拇指 `base2 ↔ metacarpals` 的内部结构重叠 1 对，合计 **135 条 `<exclude>`**；全部 10 个跨指 distal–distal 对继续保留。其余 `REVIEW_*` 默认保留。CSV 已同步将上述拇指内部对改标 `EXCLUDE_THUMB_BASE_INTERNAL`；这条规则是试验场景选择，不等于最终机器人标定。

**无渲染编译/数值结果**：MuJoCo 4.1.0 编译得到 `nbody=24, njnt=21, nq=21, nu=16, ngeom=23`（含不碰撞地面）、`neq=5, nexclude=135`，动态 body 质量和约 `0.1805437kg`，与原 URDF 质量和一致。`mj_forward` 零位 `ncon=0`；中点构型 `ncon=0`；全部主动关节屈曲到约 80% 行程的静态构型 `ncon=19`，包含 `thumb_distal ↔ pinky_distal` 和 `thumb_distal ↔ ring_distal`，证明末节间接触未被屏蔽。该构型最深接触约 **−14.33mm**，是需要避免或重调几何/参考姿态的深穿透；这一人为同步屈曲姿态不能代表实际抓握效果。中点位置命令下运行 100 个 `mj_step`（0.2s）后 qpos/qvel 有限、MuJoCo warning 均为 0、末节耦合最大误差约 `0.000465rad`。未运行完整任务或长时间稳定性/性能测试。

**约束调节证据**：由 URDF 自动转换的 equality 默认 `solref` 在 0.2s 驱动试验中产生约 `0.03266rad` 的 DIP–PIP 关系误差；对 5 条 equality 使用 `solref="0.005 1"` 后误差降到 `0.000465rad`，无 warning。这个更紧的软约束仍需在高接触力和实际连杆柔度下验证，不应当作实物刚性耦合事实。

**当前限制**：场景是独立固定腕、无物体的试验场景，尚非 TopoRetarget 可直接加载的 6-DOF 虚拟腕 scene，也不是可直接用于 MJLab 的 Entity Asset。质量与产品约 1.2kg 差异、驱动通道映射、实际 fingertip site、接触摩擦/软材料、长时控制稳定性仍待解决。由于前轮用户明确限制视觉检查，本轮“效果”仅以编译、接触与短时数值给出；真实外观和抓取动作需要用户人工视觉检查。下一步应先对 14mm 末节穿透和质量差异作模型/工作姿态复核，再考虑接入 retarget 或任务。

## 17. 深穿透与产品质量差异复核（2026-12-11 追加）

本节仅用现有 `linkerhand_l20_left_trial_scene.xml` 做无渲染静态 FK/接触查询和惯性合计；没有修改场景、URDF、STL 或驱动参数。`mj_forward` 的强制 qpos 姿态是几何探针，不是驱动可达性或实际运动轨迹证明。

### 17.1 约 14.33 mm 穿透的来源

全五指主动关节设为各 URDF 行程 80%（四指 MCP roll 保持 0，五个 DIP 按 mimic 更新）时，19 个 contact 来自以下 5 个 link 对：

| link 对 | contact 点数 | 最深穿透 mm | 最深点世界坐标 m（固定腕座 z=0.5） |
|---|---:|---:|---|
| `pinky_distal ↔ thumb_distal` | 4 | **−14.333** | `(0.0188, 0.0374, 0.5437)` |
| `pinky_middle ↔ thumb_distal` | 4 | −6.146 | `(0.0166, 0.0334, 0.5497)` |
| `pinky_distal ↔ thumb_proximal` | 3 | −0.662 | `(0.0262, 0.0327, 0.5323)` |
| `ring_distal ↔ thumb_distal` | 4 | −0.568 | `(0.0195, 0.0231, 0.5417)` |
| `ring_distal ↔ thumb_proximal` | 4 | −6.889 | `(0.0198, 0.0184, 0.5346)` |

最深对是**需要保留的跨指 distal–distal 接触**，不能为消除这个数值而 exclude。其接触法线约 `(-0.585,-0.811,0.002)`；另有小指中节与拇指末节的 −6.15mm 重叠。四指之间没有产生接触。该组合由关节姿态导致，并非原先掌部—指根那类默认零位结构重叠。

为分离姿态因素，保持其他手指零位，仅改变拇指/小指共同屈曲系数，得到 `thumb/pinky=(0.8,0.0)`、`(0.8,0.5)`、`(0.5,0.8)`、`(0.0,0.8)` 均无 contact；`(0.7,0.8)` 开始出现约 **−0.731mm** 的末节重叠；`(0.8,0.7)` 约 **−2.138mm**；`(0.8,0.8)` 为 **−14.333mm**。这是小规模离散探针，不能解释为精确碰撞阈值或全工作空间结论。

**判断**：当前证据不支持“碰撞网格完全不可用”或“必须修改 distal 网格”。80% 同步弯曲是人为强制且两指占据同一空间；实际受力仿真应通过保留碰撞使其分离，retarget/QP 应利用自碰撞约束避免产生这种目标姿态。也不能据此保证现有凸包在所有正常抓握姿态都精确；需要对真实轨迹做小规模自碰撞距离与接触力检查。若一条合理参考轨迹在保持接触约束后仍持续出现毫米级以上深穿透，再区分运动学目标不可达、代理包络过大、接触材料/solver 参数问题。**不建议为消除本例直接屏蔽 distal–distal 对。**

### 17.2 质量差额的精确核对与影响

| 质量项 | 数值 kg | 证据 |
|---|---:|---|
| URDF 22 个有 inertial link 合计 | **0.18054375** | 逐 link `<mass>` 相加 |
| 试验 MJCF 编译后动态 body 合计 | **0.18054373** | `MjModel.body_mass.sum()`；与 URDF 差约 `1.8e-8kg`，源于 XML 数值文本截断 |
| 用户给的产品重量 | **约 1.2** | 产品参数，尚未称量具体左手组件 |
| 需解释差额 | **约 1.01945625** | `1.2 − 0.18054375`；产品标称为约数 |
| 比值 | **约 6.65 倍** | `1.2 / 0.18054375` |

URDF/MJCF 分组质量：掌部 `0.101084kg`（模型总质量的 56.0%）；四指每指 `0.010413kg`、合计 `0.041650kg`；拇指 `0.037809kg`；固定腕座自身 `0kg`。试验场景零位全模型 COM 相对固定腕座约 `(-0.03628,-0.01154,+0.00736)m`，这是当前轻量 URDF 的质心，**不能外推到 1.2kg 实物**。原始 URDF 直接编译曾只报告约 0.07946kg，是 `hand_base_link` 被并入 world 所致；试验场景显式保留掌部 body/inertia 后没有这一遗漏。故本次 1.02kg 差额是**URDF 模型对产品标称重量的差额**，不是 MJCF 转换丢失质量。

产品资料没有说明“约 1200g”是否包含电机/驱动板、腕部壳体、安装件或线缆，也没有各指实测质量。候选解释包括驱动系统集中在手背/掌部、未建模外壳与安装部件、URDF 仅给运动学/轻量碰撞代理惯性，或不同硬件版本；均为**推断**。不能把 1.019kg 均匀乘到所有 link，亦不能无证据全部加到 palm：前者会显著改变指关节的等效惯量，后者会改变腕部 COM/惯量。对于当前**固定腕**场景，掌部额外固定质量不会直接改变手指重力力矩，但对自由腕、物体碰撞冲量、机械臂负载及 Sim-to-Real 均重要；若缺失质量在运动手指或驱动连杆上，指关节动力学和所需驱动力会直接变化。

**可执行的下一步验收**：先称左手完整实物及可拆部件，记录是否包含腕座/控制盒；若能获得 CAD BOM，分配到掌部、拇指、四指和安装件，再据质心/形状重估惯量；没有实物数据时，至少做“额外质量主要在固定掌部”与“部分质量随手指运动”两种情景的动力学敏感性分析，并把结果标为假设。质量补偿应在独立模型副本中进行，原 URDF 不作覆盖。对接真实硬件前不能把当前 0.1805kg 模型称为已标定动力学模型。

## 18. 按用户确认的质量比例与末节碰撞规则更新试验场景（2026-12-11，当前版本）

**用户确认**：当前 MJCF 外观检查无明显问题；无法拆分称量各 link，采用原 URDF 相对质量比例，将标称整手 1.2kg 分配到 22 个有惯性的 link。碰撞规则明确为：每个 `*_distal` 只对本指**直接相邻**的 `*_middle` 不产生自碰撞（拇指结构中相邻段为 `thumb_proximal`）；对其余所有手部 link 保留接触。特别保留 `ring_distal ↔ thumb_proximal` 与 `pinky_distal ↔ thumb_proximal`，以及所有跨指 distal–distal 对。这里“不应该碰撞”按防止物理穿透的接触检测理解，而非设置排除。

### 18.1 质量与惯量调整

仅修改独立文件 `linkerhand_l20/left/linkerhand_l20_left_trial_scene.xml`。对每个 link 从**原 URDF mass** 重新计算 `mass_new = mass_URDF × (1.2 / 0.18054375194101582)`，统一比例系数 **6.6465883593**；同一 link 的 `diaginertia` 或 `fullinertia` 各分量乘同系数，惯性质心及主轴方向不变。以质量和惯量同时缩放保持原模型的惯性形状比例；没有按 mesh 体积重新估算。质量比逐 link 的最大相对数值误差约 `3.3e-15`；新场景 MuJoCo 编译后的 `body_mass.sum()=1.200000kg`，原 URDF 仍为 `0.180544kg`。原产品重量是约数，此 1.2kg 是**归一化建模假设**，不是每 link 实测质量。

质量分组当前约：掌部 `0.67184kg`，每个非拇指 `0.06921kg`，拇指 `0.25129kg`；四指合计约 `0.27684kg`。此分配依用户指示，保持原相对 COM；若真实电机与控制板质量集中于掌部，关节等效惯量仍可能偏大。后续 Sim-to-Real 需用整手 COM、摆动或驱动响应修正。

### 18.2 碰撞规则逐对核查

`reports/linkerhand_l20_left_collision_pairs.csv` 已同步重标：`KEEP_DISTAL_DISTAL=10`、`KEEP_DISTAL_OTHER=80`、`EXCLUDE_SAME_FINGER_NEAR=16`（其中与 distal 相关恰好 5 对）、`EXCLUDE_PALM_ROOT=16`、`EXCLUDE_CROSS_FINGER_NON_DISTAL=102`、`EXCLUDE_THUMB_BASE_INTERNAL=1`、`REVIEW_SAME_FINGER_FAR=6`，合计 231 对。静态解析当前 MJCF 的全部 `<exclude>` 得到：**涉及 distal 的排除仅 5 对**：`pinky/ring/middle/index_middle ↔ 对应 *_distal`，以及 `thumb_proximal ↔ thumb_distal`；无其他 distal 排除，也无任何跨指 distal–distal 排除。其他 90 个涉及 distal 的手部 pair 均为接触可检测；排除数仍为 135。`contype=conaffinity=1` 对所有手部 mesh 不变。

在 80% 同步屈曲静态构型下，MuJoCo 实际 contact 包含 `ring_distal ↔ thumb_proximal`（最深约 **−6.889mm**）及 `pinky_distal ↔ thumb_proximal`（约 **−0.662mm**），证明这两对未被过滤。该强制姿态仍有 `pinky_distal ↔ thumb_distal` 最深约 −14.33mm；这是两指共享空间的姿态碰撞，保留检测并由后续轨迹规划/接触求解避免，不能通过排除掩盖。

### 18.3 更新后数值复测和边界

MuJoCo 4.1.0 编译：`nbody=24,njnt=21,nu=16,neq=5,nexclude=135`；零位 `ncon=0`。给 16 个主动关节下达各自行程中点命令，在 0.002s 时间步下运行 100 步（0.2s）：qpos/qvel 均有限、MuJoCo warning 全零、最大 DIP mimic 误差约 `0.000488rad`、最终接触数 0、最终无 actuator 力矩帽饱和。这个**短时、无物体**试验表明比例缩放后场景仍可数值运行，不证明 1.2kg 分布、驱动扭矩上限或接触任务已校准。增益/力矩帽沿用试验值，后续需在有物体和真实参考轨迹下复核。

**变更边界**：本轮仅改试验 MJCF、碰撞对 CSV 和本报告；未修改原 URDF、STL、TopoRetarget 核心代码或 Wuji-MJLab，未训练。第 16、17 节记录的是更新前 0.18054kg 场景的历史试验，第 18 节为当前文件状态。

## 19. P2：TopoRetarget 左手 L20 求解配置（2026-12-11）

本节在用户明确要求下执行；**提交点 `75fc738` 先于 P2**，仅包含此前的试验场景、左 URDF 与审计报告/CSV，没有提交任何 mesh、MANO、GRAB 或 checkpoint。P2 新文件当前尚未提交。Wuji JSON、MJCF、场景和核心 solver 源码均未覆盖。

### 新增文件与设计

| 文件 | 用途 |
|---|---|
| `toporetarget/robots/linkerhand_l20_left.json` | 独立 robot 配置；包含五指 link/joint 顺序、`keypoint_links`、tip sites、selfcol links 和 L20 特有 point mapping |
| `linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml` | 从已验证 1.2kg 试验场景派生；保留 16 个主动驱动、5 个 equality、135 个碰撞排除、凸包引用；将直属掌部的五指 body 顺序改为 thumb→index→middle→ring→pinky，以满足 `HandSpec.check_hand_model` |
| `linkerhand_l20/left/linkerhand_l20_left_solver_scene.xml` | 独立求解 scene：将 hand attach 到 `l20_wrist`；TopoRetarget 在运行时由 `solver/model.py:64,115` 注入 6 个虚拟腕关节；无碰撞地面；不含物体，物体仍由 solver 运行时注入 |

机器人 JSON 的 `scene/xml` 用相对于 `toporetarget/robots/` 的路径，不需要改全局 Wuji 默认选择。`hand.root_body=hand_base_link`，`wrist_body=l20_wrist`。拇指按 5 link/5 joint 全列出，四指各 4 link/4 joint；`keypoint_links` 拇指 `[2,3,4]`、四指 `[1,2,3]`，使 MediaPipe 根/中/远点落在 metacarpal 或 proximal、中节、末节上。`hand_solver.point_mapping` 将 `mcp_surrogate` 和 `thumb_cmc_surrogate` 设为 `link1`，避免默认 `link2` 将 L20 根关键点移到与骨架定义不同的 link。tip site 从各 distal 碰撞 STL 的最远 z 顶部 0.5mm 顶点均值估计：四指近似 `(-0.01536,0.000054,0.02281)m`，拇指近似 `(-0.01378,-0.00110,0.03124)m`，比试验场景任意 `0 0 0.02` 更符合凸包末端；仍需实物/视觉人工检查，不是触觉接触中心标定。

`collision_excluded_links=[]` 表示手—物体查询不预先剔除任何 L20 link；手自身的 135 对排除仍由手 MJCF 控制。`selfcol_links` 取五指各 `proximal` 与 `distal` 两段，因此 proxy 可覆盖跨指 distal–distal、`ring/pinky_distal ↔ thumb_proximal` 等，但也会检查跨指 proximal–proximal；并不能完整表达第 18 节的逐对接触策略，后续需在 P3/优化环节核查误约束和漏约束。

### 已完成的只读接口验证

在 `toporetarget` Conda 环境内：独立手 MJCF 和独立 scene 均通过 MuJoCo 4.1.0 编译；手 MJCF 为 `21 joints/16 actuators/5 equality/135 exclude/1.2kg`，关节顺序确为 thumb→index→middle→ring→pinky。`load_config()`、`HandSpec.from_config()`、`build_hand_config()` 均成功；`MuJoCoFloatingHandModel` 的 scene 注入后为 `nq=njnt=27`、`nu=22`（16 手部驱动+6 虚拟腕）、`neq=5`，动态质量 `1.25kg`（手 1.2kg+虚拟腕 0.05kg）。`HandSpec.keypoint_targets()` 形成完整 0..20 映射，`index_tip` Jacobian 形状 `(3,27)`，五个 tip site 均可读。`FingerClearance` 成功建立 10 个 proxy，对应 5 指各 proximal/distal。运行时有 MuJoCo 关于空 attach prefix 的保存提示；编译成功，未触发保存，后续若需导出 scene 再处理。

### P2 验收边界与 P3 前置问题

**接口层 P2 已完成；物理一致的轨迹求解尚未完成。** `HandSpec` 和 QP 当前把 21 个手指转动关节当 21 个独立优化变量，仅使用 joint limits；MJCF 的 5 条 equality 在 `mj_forward` 时只影响动力学约束力，**不会直接改写给定 qpos**。因此直接跑 GRAB 求解可产生不满足 `DIP = ratio × PIP/MCP` 的离线关节轨迹。P3 前必须在求解器约束里显式加入 5 条线性耦合、以 16 独立变量参数化，或对已有求解器提供经过验证的等价映射；不能简单依赖 MJCF equality。当前 tip site 和 palm alignment 为几何初值，质量/驱动为用户确认的比例假设，真实接触目标和 solver 的 selfcol proxy 仍待小规模验证。**本轮未运行 GRAB 求解、训练或视觉检查。**

## 20. 五组 DIP 线性耦合的独立变量求解（2026-12-11，当前实现）

在用户明确要求下，已实现 `toporetarget/solver/coupling.py` 的 `JointCoupling`：读取手 MJCF 编译模型中启用的线性 joint equality（`eq_obj1id/eq_obj2id/eq_data`），自动构造仿射映射 `q_full = T q_independent + b`。对左手 L20，手部 `T` 为 **21×16**，含腕的 scene 为 **27×22**（6 腕 + 16 主动）；每个被动 DIP 的行严格等于 URDF/MJCF 的比例倍数。非线性、多驱动同一关节、循环 mimic 或非 hinge joint equality 会明确报错，避免静默忽略。Wuji MJCF 没有 joint equality，返回 `None`，保留原求解路径。

QP 在**独立变量**上求解，不是事后仅把 DIP 截断：将原二次目标 `(H,c)` 变换为 `(TᵀHT,Tᵀc)`，原不等式 `G dq≤h` 变换为 `(GT)du≤h`；每个全关节步长/极限（含 5 个 DIP）收缩成对应主动变量的硬上下界。由于被动关节步长/限位落实在 QP box bounds，即使物体穿透使用 hybrid slack，它们也不会被软化。求得 `du` 后按 `dq=Tdu` 还原，再投影到仿射关系，消除浮点截断误差。

接入点：`solver/retargeter.py` 的 `FrameOptimizer.run_qp_loop`，覆盖骨方向 warmup 与交互网格 SQP；`retarget_frame` 先投影输入上一帧；`solver/selfcol.py` 的 `optimize_window` 与 `optimize_clip_sliding` 使用逐帧块对角 `T` 做滑窗 QP，同时投影输入参考/初始/输出轨迹。Wuji 路径无映射时调用方式不变。**这解决了原报告第 19 节所述 P3 前置耦合问题**；第 19 节保留当时的历史状态。

### 数值验证

- 直接 QP 断言：手模型 `T.shape=(21,16)`；令目标只推动 `index_dip`，同时将被动 DIP 步上界设为 0.02rad，求得 `index_pip≈0.0224291rad`、`index_dip≈0.0200000rad`，严格满足 `dip=0.8917×pip` 与被动关节硬界。证明不是单纯事后覆盖输出。
- 两帧非零目标的无物体 `FrameSolver`：输出 `nq=27`，手指动作非零，逐帧 `max|q−project(q)|=0`，无结构不可行标志。空物体输入需临时在内存关闭物体 penetration；没有改默认配置。
- 有物体短片段：从现有 `data/grab` 加载左手 `s10_apple_pass_1__00` 的前 2 帧，调用 `solve_clip`（只读，不保存结果），得到 `(2,27)` qpos、1 个物体，五组 mimic 最大误差 **0**；不是重复运行完整 GRAB demo，也未训练。
- 自碰撞后处理：4 帧、80% 关节构型的 `optimize_trajectory`，2 次窗口迭代，输出 `(4,21)`，五组 mimic 最大误差 **0**；代理最小距离由约 −14.34mm 改善到 −5.99mm。迭代数被刻意限制，不能据此评价最终接触质量。
- Wuji 回归静态检查：现有 Wuji 左手 MJCF `neq=0`，`JointCoupling.from_model()` 返回 `None`。原 Wuji 测试套件未运行。

新增 `tests/test_joint_coupling.py`，覆盖被动硬界、非零帧输出和后处理保持耦合。当前 `toporetarget` Conda 环境未安装 `pytest`（`No module named pytest`），故没有用 pytest 执行该文件；上述同等关键断言由环境内独立只读 Python 脚本执行。未为运行测试安装依赖。尚待在可用 pytest 的 `toporetarget` 环境运行整个回归套件，并在后续真实参考轨迹上检查输出质量。当前变更未提交；原 URDF、Mesh、训练配置未改。

### pytest 可用后的回归（2026-12-11）

用户已在 `toporetarget` Conda 环境安装 `pytest`。本轮实际执行 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider ...`；禁用自动插件的原因是环境通过 ROS 路径自动加载 `launch_testing`，但缺少其依赖 `lark`，与本项目测试无关。针对性 `test_joint_coupling.py`、`test_frame_solver.py`、`test_selfcol.py` **4/4 通过**；完整 `tests/` 为 **24 通过、1 失败**。唯一失败是原有 `test_golden.py::test_pen_clip_matches_the_golden_solve`，Wuji 右手 pen clip 的 qpos 最大偏差 `5.183e-4rad`，超过保存的 golden 阈值 `1e-4rad`；独立复跑结果完全相同。源码条件分支确认该 Wuji 模型 `neq=0`、`JointCoupling.from_model=None`，逐帧及后处理调用原 QP 路径；这提示偏差可能与现有环境/黄金文件相关，但**尚未用旧提交独立复现，不能断言为既有失败**。本轮不改 golden 数据或放宽阈值；后续若需解决，应对比同环境旧提交基线与 MuJoCo/DAQP 版本。pytest 产生的临时结果均在允许工作区内，随后已删除。

## 21. P3：左手 L20 小规模 GRAB 数值 PoC（2026-12-11）

**执行范围**：在提交 P2 `f330917` 后，只用现有 GRAB canonical 数据做两组各 20 帧的无渲染离线求解；L20 与 Wuji 左手使用相同 clip/帧窗。脚本 `reports/run_linkerhand_l20_poc.py`、`reports/analyze_linkerhand_l20_poc.py`；结果、日志和机器可读 `metrics.json` 位于 `output/linkerhand_l20_poc/`。求解和后处理通过两个独立 tmux 会话运行，均退出码 0。未启动训练、长序列、批量搜索或视觉检查。

选择：`s10_apple_pass_1__00` 帧 `[0,20)` 为非接触接口窗口；其元数据的 contact 主要为右手，因此不能用于评价左手抓握。`s10_bowl_pass_1__00` 帧 `[70,90)` 为左手接触窗口；同一窗口的两种机器人结果均有 100% 手—物体接触帧。两个窗口各 0.4s，均为 50Hz。比较只用于定位本机实现差距，Wuji 与 L20 的机械可达性不同，不能把 Wuji 误差当统一硬件验收线。

| 指标 | 苹果无接触：L20 / Wuji | 碗接触：L20 / Wuji | 判读 |
|---|---:|---:|---|
| 求解 qpos 维度 | 27 / 26 | 27 / 26 | 6D 虚拟腕 + 21/20 手关节 |
| L20 mimic 最大误差 | 0 / 不适用 | 0 / 不适用 | **通过**，含后处理结果 |
| 关节限位越界数 | 0 / 0 | 0 / 0 | **通过** |
| 关节状态接近限位占比（距端点≤1% 行程） | 13.81% / 0% | **16.90% / 0.75%** | L20 多个 MCP roll 或小指 pitch 饱和，需映射/工作空间复核 |
| 指尖误差均值 mm | 29.11 / 35.84 | **17.52 / 7.89** | 接触窗口 L20 明显较高，不能视为目标质量通过 |
| 指尖误差最大值 mm | 46.30 / 47.16 | 28.60 / 21.35 | L20 最差点仍有厘米级偏差 |
| 手—物体接触帧率 | 0% / 0% | 100% / 100% | 接触发生；不代表接触点正确或稳定抓握 |
| 手—物体最大穿透 mm | 0 / 0 | 1.0009 / 1.0012 | 接近求解配置 1mm 容差，两者相近 |
| warmup+s2 停滞/收缩次数 | 0 / 0 | 0 / 0 | QP 在这些帧内无结构失败 |
| selfcol 日志最小代理距离 mm（后） | +4.27 / +6.19 | +4.07 / +2.47 | 仅代表配置的代理 link，不能代表全部保留碰撞对 |
| 求解耗时（日志总量） | 0.6s / 0.5s | 0.7s / 0.6s | 单机小样本，不可外推训练吞吐 |
| selfcol 窗口迭代 | 8 / 0 | 8 / 1 | L20 小样本触及本配置 `max_iters=8`，代理偏保守或目标冲突待核 |

碗接触 L20 的各指平均指尖误差约：拇指 6.47、食指 **27.13**、中指 17.12、无名指 13.96、小指 22.92mm。物体接触 link 计数：`index_middle`、`index_distal`、`middle_distal` 各 20 帧，`thumb_distal` 2 帧；Wuji 左手主要为食指中节/末节各 20 帧。L20 的 `index_mcp_roll` 和 `pinky_mcp_roll` 在碗窗口均 20/20 帧接近限位，`ring_mcp_roll` 15/20、`pinky_mcp_pitch` 16/20；这与固定的左手 URDF 行程/关键点映射相关，不足以单独判定硬件无法完成动作。

**重要碰撞漏检**：在两组 L20 输出的全部 90 个按第 18 节必须保留的 distal 相关 link 对上，用原始凸 mesh 的 `mj_geomDistance` 对每帧做小规模数值核查。苹果窗口最小距离 **+9.47mm**，无负距；碗窗口 `thumb_distal ↔ index_middle` 在 **18/20 帧**负距，最深 **−2.258mm**。该 pair 应按用户规则保留接触，不得被 exclude。当前 `robot.hand.selfcol_links` 只有每指 proximal/distal，**未包含 `index_middle`**，因此 `selfcol_phi_after_m≥0` 并不覆盖此处真实几何穿透。场景接触过滤本身没有忽略该 pair；问题在 solver 自碰撞代理与后处理的覆盖范围。未来需要使约束覆盖所有应保留的 distal–other pair，并避免非 distal 的过度约束，再对相同 20 帧复测。

**P3 结论**：**接口/可运行性门通过**：完整数据链、物体注入、QP、mimic、后处理、结果/诊断写出均可执行；**接触质量门未通过**：有 18/20 帧的应保留 distal–middle 几何重叠，加上碗窗口 L20 平均指尖误差约为 Wuji 的 2.22 倍且多关节限位占用。下一项优先任务是在独立 L20 配置/求解器中建立与第 18 节一致的 pair-specific 自碰撞约束，并复测碗窗口；随后校准 tip site/point mapping 与手掌对齐，分析高食指误差和 MCP roll 限位占用。此结论只适用于上述两段 20 帧，**不能外推所有 GRAB 动作或实机抓取**。本轮不据数值断言视觉/真实抓握效果；仍需用户人工视觉检查。

## 19. 末节非相邻碰撞约束与同窗口复测（后续更新）

用户人工检查指出 `thumb_distal ↔ index_middle` 轻微穿插。`HandSpec.distal_collision_pairs()` 现按五指链生成 90 个末节到非直接相邻 link 的保留对；同指直接相邻的 `*_middle ↔ *_distal` 跳过。`solver/selfcol.py` 的 `ExactDistalClearance` 读取真实凸网格的 `mj_geomDistance`，对接近的保留对建立距离 Jacobian 约束；`solver/retargeter.py:build_mesh_sqp_program()` 将它和原胶囊代理约束一起送入 S2。滑窗后处理仅在实际穿透超过 0.1 mm 时启动，且若任何真实网格对恶化超过 1 µm 就回退。Wuji 配置未启用这项特性。

同一 `s10_bowl_pass_1__00` 帧 `[70,90)`、20 帧、50 Hz 的无渲染复测：原 P3 的 `thumb_distal ↔ index_middle` 最深约 **2.258 mm**、18/20 帧；新增约束并将 L20 `selfcol.tol=0`、`penetration.tolerance=0.00055 m` 后，该对最深 **0.0185 mm**、7/20 帧。其余 89 对无负间距；手—物体最大穿透 **0.9671 mm**，未超过原 1 mm 验收尺度。指尖平均误差 **18.178 mm**（拇/食/中/无名/小指分别 7.00/27.11/18.84/13.96/23.98 mm）；S2 停滞 0/20，mimic 最大误差 0，关节限位越界 0。0.0185 mm 是数值残留，不能宣称严格零接触。诊断文件：`output/linkerhand_l20_poc/s10_bowl_pass_1__00_f70_90_linkerhand_l20_left_final_diagnostics.npz`。

物体约束权衡经同窗口只读参数复测确认：默认物体容差 1 mm 时最大物体穿透 1.382 mm；0.8 mm 时 1.212 mm；0.6 mm 时 1.013 mm；0.55 mm 时 0.967 mm。完全关闭 hybrid 时 20/20 帧 S2 停滞、指尖均误差 28.95 mm，因此未采用。只收紧 `linkerhand_l20_left.json` 的物体容差，不改 Wuji 默认。针对性 `pytest`（joint coupling、selfcol、frame solver，含 `thumb_distal ↔ index_middle` 等保留对覆盖测试）5/5 通过。

### 关键点映射与指尖位置数值校准

当前映射：拇指 `keypoint_links=[2,3,4]`，其余四指 `[1,2,3]`，MCP/CMC surrogate 为 `link1`；五个 tip site 取各末节凸包远端顶点均值。这符合当前拓扑且 site 位于末节几何附近。对同 20 帧把 GRAB 指尖经输入 wrist pose 反变换，再投影到各末节局部坐标；目标点相对当前 tip site 的中位偏移约为：拇指 `(3.0,1.4,5.3)` mm、食指 `(2.9,25.2,-8.9)` mm、中指 `(-10.0,11.4,10.8)` mm、无名指 `(4.8,-12.9,-0.8)` mm、小指 `(0.8,-14.6,-19.7)` mm。后三个较大的侧向/纵向偏移不能作为 site 修正量直接写入 MJCF：那会将 site 移离真实末节几何，把运动学/形态误差伪装成标定。保留现有几何 site 与拓扑映射，将食指等高误差列为待做的实物触觉中心/指尖测量、掌坐标对齐和跨动作验证；仅凭一个碗片段无法唯一辨识 site 与关节映射。用户已表示 roll 限位可暂缓，本次不调整关节限位。

### 论文能量项与 L20 优先级核对（2026-12-12）

用户明确将手—物交互保真置于骨架方向拟合之前，接受本窗口 0.967 mm 的最大穿透。代码中的对应关系如下：`E_bone` 在 warmup 由 `qp.py:build_bone_dir_cost()` 形成，S2 中作为 `pose_prior.bone_dir_weight=0.1` 的弱先验；`E_im` 在 `MeshSqpProgram.build_task()` 经 `build_laplacian_cost()` 形成，默认 `mesh.laplacian_weight=500`；`E_reg` 是 `build_temporal_smoothness_cost()`，默认权重 2.5；distance-aware weights 在 `retargeter.py:build_laplacian_topology()` 调用 `laplacian.py:calculate_laplacian_matrix()`，默认 `mode=exp, exp_decay_k=30`。因此四项已经存在，L20 继承的 S2 设置也已将交互项作为主要目标。不同项的残差和单位不同，**不能仅比较 500 与 0.1 的数值**来证明真实损失贡献；应增设逐帧分项能量和手—物相对几何误差诊断后再调权重。

关键概念修正：`E_bone` 是骨段**方向**余弦误差，指尖位置误差只能作整体运动学指标，不能直接当成 `E_bone`。distance-aware weights 根据源点距离衰减图边的影响，**不保证无穿透**；穿透由 `build_penetration_constraints()` 的几何不等式、hybrid slack 和独立碰撞指标控制。当前 0.967 mm 只是这个 20 帧碗片段的测量值，不能作为其他动作的自动保证。按用户的优先级，本轮保持 L20 `E_im`、`E_bone` 和距离权重不变，保留已验证的 0.55 mm 物体约束容差；下一轮调权重须同时报告交互网格残差、接触对/距离、最大穿透、自碰撞、指尖误差和停滞次数，防止只改善单一指标。

## 20. 跨 GRAB 动作的短片段复测（2026-12-12）

在当前 L20 左手配置上选取四种不同物体/动作。选择方法：对含左手的候选 GRAB clip，按左手五个指尖到物体中心的 20 帧平均最短距离筛选接触较近窗口；此距离只是窗口筛选指标，并非真实表面接触判断。每段仅取 20 帧、原始 50 Hz，无渲染、无训练；使用同一 `selfcol.tol=0`、`penetration.tolerance=0.00055 m` 配置。

| Clip / 帧区间 | 指尖均误差 | 手—物体最大穿透 | 90 个保留末节对最小间距 | S2 停滞 | 限位越界 |
|---|---:|---:|---:|---:|---:|
| `s1_cubemedium_lift__00` `[460,480)` | 18.73 mm | 0.921 mm | +9.02 mm | 0/20 | 0 |
| `s6_cubesmall_lift__00` `[320,340)` | 20.22 mm | 0.666 mm | +11.98 mm | 0/20 | 0 |
| `s10_phone_lift__00` `[470,490)` | 18.55 mm | 0.826 mm | +9.35 mm | 0/20 | 0 |
| `s10_cup_drink_2__00` `[260,280)` | 15.19 mm | 0.679 mm | +10.16 mm | 0/20 | 0 |

四段的 mimic 最大误差均为 0，保留末节对负间距帧数均为 0。逐帧 `link_object_contact` 的窗口比例均为 100%，但 `materialize.py:FloatingSceneFK` 给物体 geom 设置了 **2 mm contact margin**，该 mask 只表示 MuJoCo 接触候选，并不能证明真实抓握、受力闭合或任务成功。四段中 `index_mcp_roll` 在 1% 限位带内分别为 20/20、20/20、19/20、20/20 帧；`pinky_mcp_roll` 同样频繁贴限，符合此前待处理的拓扑/映射风险。当前仅能判断这四个短窗口的数值穿透均低于用户接受的碗窗口 0.967 mm；不代表整个 clip 都满足，也不能由接触标记推断交互成功。尚缺逐帧 `E_im` 残差、相对接触几何和实物触觉/视觉验证。

复现（在项目根目录，使用已有 `toporetarget` Conda Python；所有缓存与输出留在工作区内；运行超过预期时请放入 tmux）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
PY=/home/chenyc/.conda/envs/toporetarget/bin/python
$PY reports/run_linkerhand_l20_poc.py --clip s1_cubemedium_lift__00 --start 460 --frames 20 --robot linkerhand_l20_left --tag _multi
$PY reports/run_linkerhand_l20_poc.py --clip s6_cubesmall_lift__00 --start 320 --frames 20 --robot linkerhand_l20_left --tag _multi
$PY reports/run_linkerhand_l20_poc.py --clip s10_phone_lift__00 --start 470 --frames 20 --robot linkerhand_l20_left --tag _multi
$PY reports/run_linkerhand_l20_poc.py --clip s10_cup_drink_2__00 --start 260 --frames 20 --robot linkerhand_l20_left --tag _multi
$PY reports/analyze_linkerhand_l20_poc.py --tag _multi --output output/linkerhand_l20_poc/multiclip_metrics.json
```

用户人工视觉检查可运行以下命令（本轮仅用 `--dry-run` 验证四个结果可加载，未打开 viewer）：

```bash
$PY -m toporetarget view --viewer mujoco --data data/grab --result \
  output/linkerhand_l20_poc/s1_cubemedium_lift__00_f460_480_linkerhand_l20_left_multi.npz \
  output/linkerhand_l20_poc/s6_cubesmall_lift__00_f320_340_linkerhand_l20_left_multi.npz \
  output/linkerhand_l20_poc/s10_phone_lift__00_f470_490_linkerhand_l20_left_multi.npz \
  output/linkerhand_l20_poc/s10_cup_drink_2__00_f260_280_linkerhand_l20_left_multi.npz
```

统计文件：`output/linkerhand_l20_poc/multiclip_metrics.json`；每段另有 `*_multi.npz` 和 `*_multi_diagnostics.npz` 可供用户人工检查。`reports/analyze_linkerhand_l20_poc.py` 现从 `HandSpec` 生成的实际 90 对读取 MuJoCo 网格距离，并支持 `--tag` 只分析本组输出。原始 GRAB、URDF 和 Mesh 均未修改。

## 21. 用户视觉反馈后的接触与指尖复核（2026-12-12）

用户在 viser 中观察到小方块 lift、杯子 drink 有明显手—物脱离，提示上一节的 `link_object_contact` 100% 不能作抓握成功证据。`viewer.py:load_hand_result()` 从诊断侧车读取 `mediapipe_landmarks_w` 作为 `landmarks_w`；viser `scene.add_point_cloud("/world/source/.../keypoints")` 将其绘为蓝色。因此**蓝点是原始 GRAB/MANO 源手关键点，不是 L20 求解后的关键点**。蓝点与 L20 指尖间距反映源手与机器人之间的实际关键点误差。

使用同一四段 20 帧原样运行 `wujihand2_left`，与 L20 原设置相比，五指平均指尖误差如下：

Wuji 使用自身默认配置（含 1 mm 物体穿透容差），L20 使用独立配置；此表用于量级参照，不是仅改变机器人几何的受控消融。

| 窗口 | Wuji 左手 | L20 原设置 | L20 当前候选 |
|---|---:|---:|---:|
| 中方块 lift | 8.80 mm | 18.73 mm | 17.03 mm |
| 小方块 lift | 10.24 mm | 20.22 mm | 18.61 mm |
| 手机 lift | 9.60 mm | 18.55 mm | 14.05 mm |
| 杯子 drink | 6.52 mm | 15.19 mm | 13.18 mm |
| 碗 pass `[70,90)` | 旧对照见第 18 节 | 18.18 mm | 16.37 mm |

只将 S2 `pose_prior.bone_dir_weight` 从 0.1 降到 0，四段误差分别变为 19.13、20.75、18.79、15.29 mm；除杯子外均变差，故**不降低 `E_bone`**。只将 L20 胶囊代理 `selfcol.margin` 从 1 mm 降到 0，四段变为 16.91、18.62、13.94、13.10 mm，表明膨胀的胶囊代理确实过于保守。单独去掉膨胀在碗窗口使物体最大穿透升到 1.160 mm。经同窗口检查，将 L20 `penetration.tolerance` 收紧至 0.25 mm，并为 90 个真实凸网格距离约束设置 0.1 mm 的**数值目标间距**后，碗窗口最大物体穿透 0.960 mm、末节对最小间距 **+0.033 mm**、指尖误差 16.37 mm、S2 停滞 0。四个其他窗口的最大物体穿透分别 0.561、0.376、0.461、0.360 mm，末节对最小间距分别 +9.554、+13.180、+7.213、+9.626 mm，均无停滞或 mimic/限位越界。L20 JSON 现采用该候选值；Wuji JSON 与其默认求解权重未变。`selfcol.exact_clearance_m` 是补偿 SQP 有限收敛误差的几何间距目标，不代表硬件安全间距。

为核查真正的指尖接触，新增 `reports/analyze_fingertip_object_gap.py`：从保存的 scene qpos 计算**机器人 tip site 到物体碰撞几何的有符号距离**，并用同一物体几何计算源手蓝色指尖点的距离；另统计 distal 碰撞网格到物体的距离。判定近接触的阈值为 2 mm，不使用带 margin 的 MuJoCo contact mask。主要源指尖和求解后 site 的窗口中位距离如下：

| 窗口 / 主要源指尖 | 源蓝点→物体 | Wuji tip site→物体 | L20 原设置→物体 | L20 当前候选→物体 |
|---|---:|---:|---:|---:|
| 中方块 / 食指 | −6.3 mm | +3.0 mm | +1.3 mm | +1.8 mm |
| 小方块 / 拇指 | +2.8 mm | +0.9 mm | +1.3 mm | +1.2 mm |
| 手机 / 拇指 | −2.7 mm | +1.2 mm | +1.1 mm | +1.3 mm |
| 杯子 / 食指 | −1.7 mm | +2.9 mm | **+6.6 mm** | **+4.6 mm** |
| 碗 / 食指 | +0.5 mm | 待测 | +6.1 mm | **+5.8 mm** |

负源距离说明源关键点位于所用凸碰撞几何内部；绝对值不能解释为软组织压缩量。**杯子和碗的 L20 tip site 仍未贴到物体，当前候选不满足用户的视觉接触质量目标。** distal 凸网格可能接触物体，但 tip site 与网格接触区相距数毫米，因此“有末节几何接触”与“指尖接触”不能混同。局部接触 witness 复核：碗的食指凸网格接触点中位 `(-17.0,2.5,22.2)` mm，而现有 site `(-15.4,0.1,22.8)` mm；杯子的接触点约 `(-7.2,-5.1,18.2)` mm。同一个固定 site 无法同时对齐两种接触区域，不能凭单个 clip 直接移动 site。下一阶段应明确指腹接触面/触觉中心，再在源指尖确实靠近物体时增加显式的 tip-to-object 近接触目标，并以跨物体指尖表面距离和 E_im 残差验收。

复现命令（项目根目录；长时间运行建议 tmux；目前 L20 JSON 即候选参数）：

```bash
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
PY=/home/chenyc/.conda/envs/toporetarget/bin/python
$PY reports/run_linkerhand_l20_poc.py --clip s10_cup_drink_2__00 --start 260 --frames 20 --robot both --tag _current
$PY reports/analyze_fingertip_object_gap.py output/linkerhand_l20_poc/*_current.npz --output output/linkerhand_l20_poc/current_gap.json
$PY -m toporetarget view --viewer viser --data data/grab --result output/linkerhand_l20_poc/*_candidate.npz
```

复现四段 Wuji 对照时，逐条使用第 20 节的 `--clip`、`--start`、`--frames 20` 参数，将 `--robot` 改为 `wujihand2_left`、`--tag` 改为 `_wuji_compare`；L20 当前默认配置对应 `--robot linkerhand_l20_left --tag _candidate`。交互几何审计可对两组结果一起执行：

```bash
$PY reports/analyze_fingertip_object_gap.py \
  output/linkerhand_l20_poc/*_candidate.npz \
  output/linkerhand_l20_poc/*_wuji_compare.npz \
  --output output/linkerhand_l20_poc/fingertip_object_gap_compare.json
```

本轮四段 Wuji 结果后缀为 `_wuji_compare`；L20 候选结果后缀为 `_candidate`。上面的 viser 命令供用户人工检查；本轮只用 `--dry-run` 确认五个候选结果可加载，未打开 viewer。几何距离均基于凸碰撞网格，视觉网格与碰撞网格的表面差异也可能影响肉眼判断。若今后使用 MuJoCo viewer，可按用户偏好将 headlight ambient 设为 `[1,1,1]`；本轮未改渲染设置。针对性 pytest 6/6 通过。`git diff --check` 通过；Wuji-MJLab 仓库无改动，TopoRetarget 有本轮及前轮尚未提交的改动，未提交 checkpoint/MANO/GRAB/Mesh。以上结论只适用于五个短窗口，不代表完整序列成功。

## 22. 显式源指尖近接触目标与指腹接触区复核（2026-12-12，后续更新）

用户在 viser 复核后指出 Wuji 左手也有浮空，要求建立源指尖近接触时的显式指尖—物体目标。静态代码核对：`wujihand2_left.json`、`wujihand2_right.json` 都没有 `hand_solver` 覆盖块，均继承 `defaults.json` 的同一组求解权重；不能据此认定权重专为右手配置。左/右机器人模型、腕对齐和源手轨迹仍有差异，不能仅用权重排除其他左手特有问题。

同一碗 `[70,90)` 旧 Wuji 左手结果的食指 tip site 到物体碰撞表面中位距离为 **8.92 mm**（20 帧均不在 2 mm 内），也印证用户看到的左手浮空并非 L20 独有。此处原先对 L20 末节碰撞 witness 的 **22.86 mm** 结论使用了错误的 visual geom 距离查询；已在第 29 节纠正，不再据此比较两种机器人。

已新增可配置 `tip_contact` S2 目标，默认关闭、仅在 L20 左手 JSON 中启用。`model.py:MuJoCoFloatingHandModel` 在求解模型内加入不参与物理接触的五个源指尖 mocap 探针；每帧用 `mj_geomDistance` 测源指尖到物体碰撞表面的有符号距离。只有源指尖距离在 `[-10,+5] mm` 内才激活对应指尖。S2 新增权重 `10000` 的机器人 tip site 最近物体表面距离目标，期望距离 `+1 mm`；采用当前机器人 site 的最近表面与距离 Jacobian，避免固定追逐源手在物体上的 witness 点而跨越物体。现有 `E_im`、`E_bone`、平滑、手—物穿透和末节自碰撞约束仍保留。此项是接触吸引的**软目标**，不能替代硬件抓取稳定性验证。

最初用固定源 witness 的目标在杯子上缩小间距，但把碗窗口最大手—物穿透推到约 1.5–3 mm；完全硬化物体约束又导致 S2 20/20 帧停滞，因此两者均未采用。此处原先记录的碗食指 distal witness 到视觉表面 **22.86 mm** 是手动距离查询误纳入非碰撞 visual geom 的结果，见第 29 节更正。新增两层保守门槛：当前碰撞 witness 距视觉网格顶点不超过 **3 mm**；对一个物体的碰撞网格表面作固定种子面积采样，视觉顶点距离的 p95 不超过 **6 mm**。碗为 **8.03 mm**，自动不施加指尖接触目标；杯子 **4.31 mm**、手机 **3.41 mm**，可施加。这个顶点近邻检验是表面保真度的近似指标，不能代替精确三角面距离或实物测量。

同一五段 20 帧、50 Hz 的最终 L20 配置（`tip_contact.enabled=true`）与启用前候选结果比较：

| Clip | 启用前指尖均误差 | 启用后指尖均误差 | 启用后物体最大穿透 | 保留末节对最小间距 | 主要源接触指尖 tip site→碰撞表面中位距离（前→后） |
|---|---:|---:|---:|---:|---:|
| 碗 pass `[70,90)` | 16.37 mm | 16.37 mm | 0.960 mm | +0.033 mm | 食指 5.79→5.79 mm（门槛禁用） |
| 杯子 drink `[260,280)` | 13.18 mm | 12.75 mm | 0.533 mm | +9.599 mm | 食指 4.57→2.65 mm |
| 手机 lift `[470,490)` | 14.05 mm | 13.29 mm | 0.86 mm | +7.243 mm | 拇指 1.34→1.30 mm |
| 中方块 lift `[460,480)` | 17.03 mm | 17.25 mm | 0.65 mm | +9.578 mm | 食指 1.85→1.77 mm |
| 小方块 lift `[320,340)` | 18.61 mm | 18.66 mm | 0.27 mm | +13.186 mm | 拇指 1.25→1.03 mm |

五段 S2 停滞均为 0；mimic 与关节限位无越界。这里的表面距离基于物体**碰撞几何**；用户仍需在 viser 结合原始视觉网格判断任务可行性，尤其杯子 2.65 mm 仍有可见脱离风险。中/小方块的整体指尖均误差略变差，说明接触优先级与全手骨架拟合存在实际权衡。碗窗口接触改善的前置条件是修正或替换其不准确的碰撞侧车；不能靠调 `E_bone` 或继续提高接触目标权重解决。

指腹区域复核：当前 `index_tip` site 局部坐标约 `(-15.36,0.05,22.81) mm`。碗的食指 distal 碰撞 witness 局部中位 `(-17.04,2.48,22.19) mm`，杯子启用目标后的中位约 `(-9.58,-4.63,20.05) mm`；不同物体接触在末节表面不同区域，固定单点 site 无法同时代表整片指腹。**未移动 site、URDF 或 Mesh**。下一步若需进一步改善应在允许的工作区内建立多点指腹接触代理或实物触觉中心标定，再针对杯子、碗的视觉表面间距和力闭合验收。

可复现（项目根目录；长任务用 tmux，输出与缓存留在工作区）：

```bash
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
PY=/home/chenyc/.conda/envs/toporetarget/bin/python
$PY reports/run_linkerhand_l20_poc.py --clip s10_cup_drink_2__00 --start 260 --frames 20 --robot linkerhand_l20_left --tag _tipgate
$PY reports/run_linkerhand_l20_poc.py --clip s10_bowl_pass_1__00 --start 70 --frames 20 --robot linkerhand_l20_left --tag _tipgate
$PY reports/analyze_fingertip_object_gap.py output/linkerhand_l20_poc/*_tipgate.npz --output output/linkerhand_l20_poc/tipgate_gap.json
$PY -m toporetarget view --viewer viser --data data/grab --result output/linkerhand_l20_poc/*_tipgate.npz
```

`reports/analyze_fingertip_object_gap.py` 现在同时输出机器人 tip site、源指尖、distal 碰撞网格与物体的距离、末节局部接触 witness，以及物体碰撞 witness 到视觉顶点的距离。五段对应 `_tipgate` 结果在 `output/linkerhand_l20_poc/`；本轮只做数值和 viewer `--dry-run` 加载检查，不进行视觉判断。针对性测试 7/7 通过；本节为增量更新，前面章节中 0.55 mm/0.25 mm 及 tip_contact 关闭的结果均是历史阶段值。

完整 `tests/` 复测为 **27 通过、1 失败**。唯一失败仍是先前已记录的 Wuji 右手 golden 比对：最大 qpos 偏差 `5.183e-4 rad`，阈值 `1e-4 rad`；本轮未见新增失败，也未改 golden 文件。项目和报告改动尚未提交，Wuji-MJLab 工作区状态为空。

## 23. 多指近接触与替换杯子片段（2026-12-12，最新配置）

用户指出 `cup_drink` 源蓝点本身未形成预期握持，且两个方块窗口的中指相对蓝点/物体偏远。此处优先用逐帧几何核查，不把蓝点的 viser 点云视觉大小当真实接触。原五段 20 帧中，小方块源手中指指尖到方块碰撞表面中位 **8.62 mm**（范围 7.89–9.60 mm），中方块 **6.51 mm**（5.51–11.40 mm）；原 5 mm 启用门槛使中指大多不参与显式目标。L20 中指对应间距分别 **13.06 mm、19.89 mm**。四方块无独立碰撞侧车，使用其物体网格作 MuJoCo 凸几何；这些数值与用户视觉判断不完全等价，但明确表明原门槛排除了近物中指。

新策略只针对 L20 左手：`tip_contact.source_distance_m` 由 5 mm 扩至 **10 mm**；对源指尖在 1–10 mm 的情况，机器人 tip site 的目标间距保留源指尖原间距；对源指尖已在表面或内部的情况，仍以 **+1 mm** 为目标。`qp.py:build_tip_contact_cost()` 现在依据每指源距离构造该残差。这样不把仍有 8 mm 间距的源中指错误地强拉到物体表面。Wuji 配置与权重保持不变。相比前一节的 5 mm 版本，同一窗口结果：

| 窗口 | L20 中指 site→物体中位距离 | 中指位置均误差 | 全手指尖均误差 | 最大物体穿透 |
|---|---:|---:|---:|---:|
| 小方块 `[320,340)`，旧门槛 | 13.06 mm | 6.0 mm | 18.66 mm | 0.27 mm |
| 小方块 `[320,340)`，新门槛 | **9.0 mm** | **3.9 mm** | **17.76 mm** | 0.00 mm |
| 中方块 `[460,480)`，旧门槛 | 19.89 mm | 13.5 mm | 17.25 mm | 0.65 mm |
| 中方块 `[460,480)`，新门槛 | **8.1 mm** | **5.0 mm** | **15.66 mm** | 0.74 mm |

两段仍非中指真实接触（距离均超过 2 mm），但中指与源目标的偏差显著减小。中方块的食指均误差约 8.7→9.6 mm，说明存在手指间权衡；小指仍有较大残差，不能据此声称全手形态已匹配。碗窗口因物体碰撞表面质量门槛未激活目标，维持 16.37 mm 指尖均误差、0.96 mm 最大物体穿透与 +0.033 mm 最小末节对间距。其余五段最深物体穿透均不超过 0.77 mm；六段均无 S2 停滞、mimic 或关节限位越界，90 个保留末节对间距均为正。

替换杯子作为多指接触评估片段：`s5_cubelarge_inspect_1__00` 左手 `[90,110)`。选取依据是源左手蓝点到大方块视觉网格顶点的中位距离：拇/食/中/无名/小指约 **1.9/0.9/12.4/5.7/3.1 mm**，比杯子窗口更适合核对多指近物；选取过程未以 L20 求解结果筛选。该窗口的已保存几何审计以凸碰撞模型得到源中位距离约 **1.9/−0.3/12.4/5.6/2.9 mm**。Wuji 左手全手指尖均误差 **8.80 mm**；L20 5 mm 版本 **14.80 mm**，10 mm 版本 **14.60 mm**。L20 无名指 site→物体中位距离 **9.8→6.3 mm**，小指 **11.9→10.2 mm**；食指约 1.1→1.0 mm。Wuji 左手虽然全手指尖误差更低，其拇指、无名指 tip site 到物体表面中位仍约 7.8、12.2 mm，说明仅用全手指尖位置误差仍不足以评价多指交互。当前 L20 新版本物体最大穿透 0.51 mm、末节对最小间距 +9.05 mm、S2 停滞 0。

`linkerhand_l20_left.json` 现采用 10 mm 门槛和源间距保留目标。复现（项目根目录，已有 Conda Python；运行与缓存均在工作区）：

```bash
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
PY=/home/chenyc/.conda/envs/toporetarget/bin/python
$PY reports/run_linkerhand_l20_poc.py --clip s6_cubesmall_lift__00 --start 320 --frames 20 --robot linkerhand_l20_left --tag _near10
$PY reports/run_linkerhand_l20_poc.py --clip s1_cubemedium_lift__00 --start 460 --frames 20 --robot linkerhand_l20_left --tag _near10
$PY reports/run_linkerhand_l20_poc.py --clip s5_cubelarge_inspect_1__00 --start 90 --frames 20 --robot both --tag _near10
$PY reports/analyze_fingertip_object_gap.py output/linkerhand_l20_poc/*_near10.npz --output output/linkerhand_l20_poc/near10_gap.json
$PY -m toporetarget view --viewer viser --data data/grab --result output/linkerhand_l20_poc/*_near10.npz
```

注意：已有 Wuji 大方块对照输出后缀 `_wuji`，上述 `--robot both` 会另写一份同窗口 Wuji `_near10` 输出；Wuji 的 `tip_contact` 默认关闭，`--tag` 仅决定文件名。数值结果已经保存，未打开 viewer。针对性测试 **8/8 通过**；完整测试 **28 通过、1 项既有 Wuji golden 偏差失败**，与上一节同一偏差 `5.183e-4 rad`。

测试补充：已安装 pytest 的环境中运行针对性与相关回归为 4/4 通过；完整测试 24/25 通过，唯一 Wuji golden 比对差 `5.183e-4rad`、阈值 `1e-4rad`，详见第 20 节。PoC 之后未修改求解器核心或原 URDF/Mesh。Git 终检见本轮最终执行记录。

### P3 文件与 Git 终检

`linkerhand` 分支最新提交 `f330917`（P2 求解配置和精确 mimic 映射），满足用户要求的“先提交当前版本，再做 P3”。P3 之后仅报告被修改、两个 `reports/` PoC 脚本为新增未跟踪文件；`output/linkerhand_l20_poc/` 下数值结果和日志受现有忽略规则保护。起初就存在、未入库的 `linkerhand_l20/left/meshes/` 与 `linkerhand_l20/right/` 保持未跟踪，未修改/提交大文件。Wuji-MJLab Git status 为空。P3 的脚本和报告更新尚未提交，等待审阅。
## 24. GRAB 原始手指表面接触审计（2026-12-12）

**结论（已确认）：现有 `tip_contact` 的触发依据与接触区域不匹配。** `retargeter.py:setup_frame_points()` 只检查 21 关键点里的五个指尖；`qp.py:build_tip_contact_cost()` 再把机器人 tip site 到物体的目标距离设为 `max(1 mm, 源指尖距离)`。当 MANO 中指末节表面接近方块而指尖关键点仍离方块约 7–9 mm 时，中指不会被要求贴近表面。canonical `motions/*.npz` 只保留关键点，没有逐指接触标签；导入阶段 `import_hoi.py:hand_points()` 曾重建 778 顶点，但仅用于整手接触片段提取。

新增只读审计脚本 `reports/audit_grab_finger_contact.py`。它从原始 GRAB 录制重建左手 MANO 顶点，以 MANO skinning 最大权重把非掌部顶点归到五指，在物体局部坐标查询原始物体接触网格的 50,000 个固定表面采样与原始顶点。canonical 50 Hz 时间映射到最近的 120 Hz 原帧，最大时间量化误差约 4.2 ms；网格采样距离是表面距离的近似上界，**不是**有符号穿透深度。原始 GRAB 和 MANO 缓存没有修改。

| 窗口（20 帧） | MANO 拇指 ≤2/≤5 mm | MANO 食指 ≤2/≤5 mm | MANO 中指 ≤2/≤5 mm | L20 中指末节 ≤5 mm | 中指末节间距中位数 |
|---|---:|---:|---:|---:|---:|
| `s6_cubesmall_lift__00 [320,340)` | 20/20 | 0/0（最短 18.73 mm） | 0/16（4.12–5.55 mm） | 8/20 | 5.27 mm |
| `s1_cubemedium_lift__00 [460,480)` | 0/15 | 20/20 | 0/11（3.82–9.56 mm） | 1/20 | 6.15 mm |

两个窗口中，中指距离物体最近的 MANO 顶点均由中指远节骨骼（MANO joint 6）主导。故“中指指腹/远节近接触”是有数据依据的；但在所测原始网格上没有任何一帧进入 **2 mm**，不能把这 40 帧称为已证实的中指物理接触。小方块场景原始食指明显不参与，原始拇指贴近、中指约 4–5 mm；仅复制原始间距也不能保证 L20 形成力闭合。视觉上的贴合与源网格的 4–5 mm 数值差异需要人工核对原始网格、MANO 拟合与物体姿态。

**后续求解建议（待验证）：** 逐帧从 MANO 指腹/远节表面生成五指接触意图，而非只看指尖关键点。对持续多帧进入约 5 mm 且其它对指已贴近物体的中指，允许“抓取闭合”模式把 L20 **末节碰撞表面或标定指腹**目标压到约 +0.5–1 mm；其余手指继续追踪源间距。目标须使用实际碰撞/指腹 witness 的 Jacobian，不能直接把 tip site 强拉到表面（tip site 与指腹不重合，可能造成穿透）。保留手—物穿透上限、自碰撞非负间距和 16 变量 mimic 耦合，并逐帧报告源接触意图保留率、L20 中指间距、其它手指变化以及最深穿透。由于原始中指并未达到严格接触阈值，此闭合目标属于**为任务成功加入的抓取先验**，需要在配置中显式区分于原始接触复现。

复现只读审计：

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD /home/chenyc/.conda/envs/toporetarget/bin/python reports/audit_grab_finger_contact.py s6_cubesmall_lift__00 320
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD /home/chenyc/.conda/envs/toporetarget/bin/python reports/audit_grab_finger_contact.py s1_cubemedium_lift__00 460
```

## 25. 中指源表面近接触目标：同窗口无渲染对照（2026-12-12）

**实验范围：** 对第 24 节同一批两个 20 帧窗口，在 L20 左手 PoC 中读取原始 MANO 逐指表面距离。仅当中指远节相关表面距物体 ≤6 mm、且源拇指或食指距物体 ≤2 mm 时，把中指当前 S2 `tip_contact` 目标改为 +1 mm；其余手指的目标和权重保持原配置。小方块 20/20 帧激活，中方块 17/20 帧激活。此目标是**实验性闭合先验**，不是原始数据中已证实的中指物理接触。代码通过 `retarget_hand(..., source_surface_targets=...)` 显式传入，默认调用与 Wuji 均不变；PoC 开关在 `reports/run_linkerhand_l20_poc.py`。

| 窗口 / 指标 | 原配置 `_near10` | 近接触闭合 `_surfaceclose` |
|---|---:|---:|
| 小方块：L20 中指末节距物体中位数 | 5.272 mm | **0.055 mm** |
| 小方块：中指末节 ≤2 / ≤5 mm | 0 / 8 帧 | **17 / 20 帧** |
| 小方块：拇指末节 ≤2 / ≤5 mm | 18 / 20 帧 | 16 / 20 帧 |
| 小方块：拇指距离中位变化 / 最大增幅 | — | +0.026 / +0.035 mm |
| 小方块：最深手物穿透 | 0 mm（最小间距 +0.287 mm） | 0.252 mm |
| 中方块：L20 中指末节距物体中位数 | 6.152 mm | **1.313 mm** |
| 中方块：中指末节 ≤2 / ≤5 mm | 0 / 1 帧 | **15 / 17 帧** |
| 中方块：食指末节 ≤2 / ≤5 mm | 20 / 20 帧 | 20 / 20 帧 |
| 中方块：食指距离中位变化 / 最大增幅 | — | −0.005 / +0.003 mm |
| 中方块：最深手物穿透 | 0.744 mm | 0.744 mm |

两段实验日志中的末节自碰撞均为 0 mm 最大穿透，清理阶段均无需调整。小方块拇指 `≤2 mm` 帧数减少 2 帧，但每帧距离最大只增加 **0.035 mm**，是阈值边界跨越；其全部 20 帧仍在 5 mm 内。中方块食指 20/20 帧保留在 2 mm 内。L20 中指贴近物体的数值目标因此在这两个窗口中得到明显改善，其他主要接触的几何间距没有实质恶化。小方块出现 0.252 mm 穿透；它处于当前容差量级，但不能据此断言力闭合或真实硬件抓取成功。更保守的 +2 mm 目标使小方块中指中位间距变为 0.714 mm、中方块变为 2.188 mm，拇指 `≤2 mm` 帧数仍为 16；没有明显优势。

**限制及下一步：** 当前 QP 吸引的是机器人 tip site，评价的是末节碰撞网格；小方块 tip site 中位数为 2.058 mm，末节表面为 0.055 mm，说明两者不同位。此 PoC 仅证明“源远节近接触触发的中指闭合”可改善两段数值间距，尚未建立稳定的指腹接触区或力闭合。下一轮应把目标直接写在 L20 标定指腹/末节碰撞 witness 上，核对接触法向及可用关节力矩，并扩大到更多含中指接触的 clip；需要用户人工视觉检查指腹方向。此处不把实验开关写进 L20 默认 JSON。

复现命令（输出到 `output/linkerhand_l20_poc/`，无渲染）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s6_cubesmall_lift__00 --start 320 --frames 20 --robot linkerhand_l20_left --tag _surfaceclose --mano-middle-close
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s1_cubemedium_lift__00 --start 460 --frames 20 --robot linkerhand_l20_left --tag _surfaceclose --mano-middle-close
```

针对性 `tests/test_tip_contact.py tests/test_retarget_smoke.py`：**4/4 通过**。原始 GRAB、MANO 缓存、URDF、Mesh 均未修改；本实验没有训练。较长的重定向命令在 tmux 中运行，数值分析未打开任何画面。

## 26. L20 映射关键点可视化工具（2026-12-12）

新增 `reports/view_l20_keypoints.py`，在现有 viser 结果场景里同时显示原始 MANO 蓝色 21 点，以及求解器实际使用的 L20 21 个对应点：绿色为 `hand_base_link` body 原点，黄色为 15 个手指 body 原点，洋红色为五个 `*_tip` site。每个 L20 点附有 MediaPipe 序号和 body/site 名称；GUI 可分别切换源关键点、L20 点和标签。L20 的 `point_mapping` 在本配置为 `link1` 且 MCP 表面偏移为零，因此这些 body/site 坐标与 `PointMapper` 的实际位置一致。标记点并非 mesh 几何中心；五个 tip site 也尚未标定为触觉指腹中心。

脚本支持 `--dry-run --frame N` 输出全部 21 点的世界坐标而不启动 viser。已对小方块 `_surfaceclose` 结果进行此数值加载检查，并在 tmux 中完成 5 秒 viser 启动冒烟检查；未打开或观看画面。用户可用下列命令自行观察拇指 tip site、拇指末节网格及物体表面的关系：

后续按用户要求，同一脚本又加入**原始 MANO 左手 778 顶点网格**的半透明青色叠层，可在 GUI 中单独开关。脚本读取原始 GRAB 拟合参数，对原始 120 Hz MANO 顶点执行与 canonical 21 点相同的 50 Hz 线性重采样、坐标旋转和初始物体 XY 平移；逐帧网格对应蓝点。小方块与中方块两个窗口的重建 MANO 关键点相对已保存蓝点最大差均约 **0.0001 mm**，说明时间和坐标变换对齐。增加 MANO 网格后的 viser 启动亦通过 tmux 中的 5 秒冒烟检查，未查看画面。

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD /home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py --result output/linkerhand_l20_poc/s6_cubesmall_lift__00_f320_340_linkerhand_l20_left_surfaceclose.npz --port 8080
```

## 27. 人工视觉复核后重设接触评估基准（2026-12-12）

用户在同时显示原始 MANO 网格、蓝色关键点、L20 网格及映射点后给出以下**人工视觉检查结论**，优先于之前基于稀疏点距离作出的接触推断：`cubesmall_lift` 的源 MANO 本身未正常接触，`cup_drink` 的源拇指不接触，二者停止用于接触保留验收；`cubemedium_lift` 前半段仅食指接触，中指不接触，不能强制中指闭合；`phone_lift` 是拇指+食指接触的可用对照；`bowl_pass` 的 MANO 拇指在碗内、食指在碗外，但 L20 食指进入碗内、中指在碗外；`cubelarge_inspect` 的源四指在物体上，L20 小指部分帧脱离。用户还观察到 L20 手掌/拇指相对 MANO 更长，四指长度较近；`*_tip` site 的位置大致合理，先前拇指浮空主要受源数据影响。上述形态判断来自人工视觉，未由本代理通过图片验证或做量化尺寸标定。

**第 24–25 节的小方块“中指强制闭合”实验不再作为有效接触保留证据，也不进入默认配置。** `--mano-middle-close` 仍只是显式开启的历史 PoC 开关；本节及后续的正常 PoC 均不使用。下一阶段以原始 MANO **确有接触的指腹/关节区域**为优先目标，保留手物穿透抑制；几何明显不可达的源点不要求一一重合。微小浮空只在经过源接触确认后才考虑修复。

### 已有窗口：源指别接触与 L20 保留情况

源距离使用第 24 节原始 MANO 顶点到原始物体网格的近似表面距离；`≤2 mm` 仅作数值近接触指标，是否真实接触以用户人工视觉复核为准。L20 使用末节碰撞体到物体碰撞体的 MuJoCo 有符号距离；两种距离定义不同，不能把绝对值直接相减。

| 窗口（20 帧） | 源 MANO `≤2 mm` 帧数：拇/食/中/无/小 | L20 末节 `≤2 mm` 帧数：拇/食/中/无/小 | 主要观察 |
|---|---|---|---|
| `s10_bowl_pass_1__00 [70,90)` | 20/20/0/0/0 | 1/20/20/0/0 | 接触手指从食指外侧错配为中指外侧；食指进入碗内 |
| `s10_phone_lift__00 [470,490)` | 20/20/0/0/0 | 20/20/0/0/0 | 拇、食指接触手指集合保持；用户视觉评价良好 |
| `s5_cubelarge_inspect_1__00 [90,110)` | 20/20/20/20/20 | 20/20/20/20/1 | 小指丢失，L20 小指末节间距中位数 6.03 mm |

大方块小指 MCP roll 在该窗口多个帧处于下限 `−0.17 rad`，而 PIP 仅在行程约 49–64%，提示横向可达性比屈曲行程更值得检查；自碰撞清理阶段 `selfcol_phi_after_m` 最小约 +3.99 mm、零调整，**不支持**“是后处理自碰撞约束把小指推开”这一解释。卷入 QP 内部的接触约束是否限制其横移仍待单独验证。原始 MANO 拇指与大方块有穿透，用户认为其棱边抓握不适合作当前优先问题。

碗场景存在独立的物体碰撞代理误差：其 16 个凸部件相对视觉网格的面积采样 p95 偏差约 **8.03 mm**，超过当前 `tip_contact.visual_p95_max_m=6 mm`，因此 `robot_tip_surface_rows()` 对碗的 tip 接触目标会跳过。此处早先给出的 L20 食指末节 **−20 mm** 及物体 witness 视觉偏差 **22.86 mm** 是误纳入非碰撞 visual geom 的结果，已在第 29 节纠正。原始 MANO 食指接触碗沿的点由中节骨骼主导；用户人工观察仍确认 L20 食指进入碗内侧。碗应保留为有价值的**接触区域/内外侧**案例，但不能仅靠当前代理的最近表面距离优化。

### 新候选窗口：原始多指稳定近接触

对已有 GRAB clip 先按 metadata 左手接触计数筛选，再对 8 个不同对象的代表窗口做原始 MANO 顶点近接触扫描。其中两段原始多指近接触稳定，已用**未启用中指强制闭合**的当前 L20 配置做 20 帧无渲染 PoC：

| 窗口 | 源 MANO `≤2 mm`：拇/食/中/无/小 | L20 末节 `≤2 mm`：拇/食/中/无/小 | L20 末节 `≤5 mm`：拇/食/中/无/小 | 手物最大穿透 |
|---|---|---|---|---:|
| `s7_cubelarge_lift__00 [536,556)` | 20/20/20/20/7 | 1/20/20/10/11 | 13/20/20/19/17 | 0.513 mm |
| `s7_cylinderlarge_lift__00 [569,589)` | 20/20/20/20/0 | 10/18/16/20/0 | 20/20/20/20/14 | 0.310 mm |

两段 `selfcol_phi_after_m` 最小均约 +4.09 mm，没有自碰撞清理位移。`cylinderlarge_lift` 适合作多指接触保留的下一项人工视觉检查；`cubelarge_lift` 可检查拇指约 4.51 mm 中位浮空与小指接触。两段的 viser MANO 重建与蓝点最大误差分别约 0.0000、0.0001 mm。**尚未经用户人工视觉认可，不把数值近接触自动当作数据质量合格。** 其余抽样窗口中有仅单指接近或无近接触者，说明不能只凭 clip 名称或 metadata 的整手接触帧数选评估片段。

人工检查命令（使用第 26 节脚本，选择一个结果运行）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py --result output/linkerhand_l20_poc/s7_cylinderlarge_lift__00_f569_589_linkerhand_l20_left_contactaudit.npz --port 8080
/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py --result output/linkerhand_l20_poc/s7_cubelarge_lift__00_f536_556_linkerhand_l20_left_contactaudit.npz --port 8080
```

两个 viser 命令分别运行，前一个退出后再运行后一个，避免端口冲突。本轮没有根据画面作任何判断、没有训练，也没有修改 URDF、Mesh 或 L20 默认求解配置。

## 28. 接触区域与棱边保持 PoC；bowl 的 CoACD 复核（2026-12-12）

用户人工确认 `s7_cylinderlarge_lift__00 [569,589)` 原始交互合理：MANO 拇指在顶端、食指在侧面、中指和无名指在底边，小指从接触逐步脱离。用户指出 L20 指尖与物体有小间隙，并担忧抓棱边时接触滑到侧面。以下数值判断仅辅助其视觉检查。

### 原因定位

`reports/analyze_contact_patch.py` 在原始 GRAB 的 MANO 778 顶点中，按最大 skinning 权重分指，取每指距离物体视觉网格最近的表面 patch，并与 L20 distal 碰撞 witness 的物体局部坐标比较。同窗口 MANO 近接触（≤2 mm）为拇/食/中/无名各 20/20 帧，小指 0/20。第 579 帧四个接触的最近源顶点分别归属 MANO 远节骨骼 15/3/6/12。其接触 patch 在物体局部坐标中分别位于 z≈−60 mm、+17 mm、+60 mm、+59 mm，符合顶端、侧面、底边的分布。

但 MANO 的**五个指尖关键点**到物体的间距中位数为拇/食/中/无/小 **8.19/3.82/6.66/17.75/8.44 mm**。因此，源接触发生在远节指腹/侧面，而非指定 fingertip 顶点。原先只靠 `tip_contact` 把 L20 tip site 引向最近碰撞表面的策略，既可能漏掉真实接触，也不能锁定原始棱边 patch。E_im 的全局交互网格项仍有用，但在这段结果里没有单独保住接触位置：基线四指的源 patch 与 L20 最近接触 patch 距离中位分别约 **8.78/8.13/10.82/2.76 mm**。

### 可选接触 patch 目标

新增一个默认权重为 **0** 的可选 S2 二次项 `tip_contact.patch_weight`。仅当源 MANO 指别表面距物体视觉网格 ≤2 mm 时，`reports/audit_grab_finger_contact.py:source_finger_contact_patches()` 输出该帧**物体局部**的源接触位置。`run.py` 随物体位姿变换到掌坐标；`model.py:robot_distal_patch_rows()` 用 L20 distal 碰撞网格对该 patch 的最近 witness 和 MuJoCo 点 Jacobian 构造 3D 误差；`qp.py:build_contact_patch_cost()` 在原 E_im、E_bone、平滑和已有穿透/自碰撞约束上加软目标。该指原有稀疏 tip site 目标在同帧让位给表面 patch。求解仍通过已有 16 独立变量 mimic 映射。**不是**把没有源接触的小指或中指强行贴到物体上；未传入 patch 时所有默认路径不变。

| 20 帧窗口 / 指标 | 原配置 | patch 权重 1000，穿透容差 0.1 mm |
|---|---:|---:|
| cylinderlarge：L20 拇/食/中/无名 distal ≤2 mm 帧数 | 10/18/16/20 | **19/20/20/20** |
| cylinderlarge：四指接触 patch 偏移中位 mm | 8.78/8.13/10.82/2.76 | **8.34/6.25/10.31/2.81** |
| cylinderlarge：食指接触 patch 物体局部 z | +25.07 mm | **+22.64 mm**（源 +17.04 mm） |
| cylinderlarge：手物最大穿透 | 0.310 mm | **0.302 mm** |
| cylinderlarge：最小自碰撞余隙 | +4.09 mm | +4.10 mm |
| phone_lift：拇/食 distal ≤2 mm 帧数 | 20/20 | 20/20 |
| phone_lift：拇/食 patch 偏移中位 mm | 12.06/16.41 | **9.27/14.00** |
| phone_lift：手物最大穿透 | 0.767 mm | **0.421 mm** |

权重 500/1000/2000 和一次更严格穿透容差的**小范围诊断**表明：单独增大 patch 权重会把 cylinderlarge 最大穿透从 0.31 推到约 0.42–0.51 mm；权重 1000 加 `penetration.tolerance=0.0001` 后回到 0.302 mm。patch 位置偏移仍有约 6–10 mm，且无名指偏移略增 0.05 mm；不能宣称棱边接触已完全保住，也不能由几何贴近推断物理抓取稳定。当前实验配置不写入 L20 默认 JSON，待用户人工观察后再决定是否继续。针对性测试 `tests/test_tip_contact.py tests/test_retarget_smoke.py tests/test_joint_coupling.py` **7/7 通过**。

完整测试在本轮为 **41 通过、1 失败**：唯一失败仍是既有 Wuji pen golden 测试，最大 qpos 差 `5.183e-4 rad`，高于该测试 `1e-4 rad` 阈值；与第 23 节报告的失败数值相同。未为本次 PoC 改写 golden。所有实验输出、CoACD 试验资产与报告位于 TopoRetarget 工作区；Wuji-MJLab 仓库无改动。

可复现候选与 viser（分别运行）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s7_cylinderlarge_lift__00 --start 569 --frames 20 --robot linkerhand_l20_left --tag _patch1000_pen01 --mano-contact-patches --patch-weight 1000 --set penetration.tolerance=0.0001
/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py --result output/linkerhand_l20_poc/s7_cylinderlarge_lift__00_f569_589_linkerhand_l20_left_patch1000_pen01.npz --port 8080
```

### bowl 碰撞代理：已是 CoACD，增细分解试验未解决碗内假碰撞

`import_hoi.py` 默认 `collision=convex` 实际调用 `objects.py:fit_convex_sidecar()` 的 **CoACD**，而不是把整个 bowl 简单取单一凸包；已有 `data/grab/assets/bowl/collision.json` 含 16 个凸部件。原代理 collision→visual 表面 p95 偏差约 **8.03 mm**，高于 `tip_contact` 的 6 mm 保真度门槛。

在 `reports/bowl_coacd_trials/threshold002_parts64/` 隔离复制碗 mesh，并以 `threshold=0.02,max_parts=64` 重新分解，成功编译 64 个部件，p95 降至 **5.79 mm**。当时记录的食指 **−20.47 mm** 及 patch 偏差 **27.97 mm** 同样由非碰撞 visual geom 混入查询导致，已在第 29 节更正。该试验未覆盖原资产；需要以“空腔不被碰撞体填充、内外壁误差、MuJoCo 编译/运行成本”重新验收。

## 29. bowl 空腔与内外壁分层代理验收（2026-12-12）

### 提交与数值口径更正

处理 bowl 前先将上一阶段代码、测试和报告提交为 **`9c99bf4 Audit L20 contact patches and add optional contact guidance`**。22 MB 的未跟踪 L20 左手 Mesh、20 MB 右手目录、GRAB/MANO 和生成的 CoACD 资产均没有进入提交。此后 bowl 工作尚未提交。

发现 `materialize.py:FloatingSceneFK.object_geom_ids` 先前按物体 body 收集了所有 geom，包含 `contype=0`、只用于显示的 bowl visual mesh。显式调用 `mj_geomDistance` 时，MuJoCo 仍返回 visual mesh 的**凸包**距离，导致第 23/27/28 节部分离线诊断出现约 −20 mm“穿透”。求解器实际 `ObjectCollisionModel.obj_geom_ids` 只包含碰撞 geom，未使用这个 visual geom。已将 FK 距离查询过滤为 `OBJECT_CONTYPE_BIT`，并补针对性回归测试。重算同一旧轨迹：原 16 部件代理的 L20 食指 distal 中位 signed gap 为 **−0.683 mm**、源/机器人接触 patch 偏移 **17.00 mm**；64 部件 CoACD 对同轨迹为 **+1.837 mm / 14.26 mm**。之前的 −20.47 mm / 27.97 mm 和相应“视觉凸包幽灵接触”结论无效。用户人工观察的**食指跑进碗内**仍由物体局部接触位置和画面支持，需要单独解决。

### 候选代理与验收定义

原 GRAB bowl 可见网格非水密、上方开口，内外壁在相同 z 处有不同半径。已有 16 部件与隔离 64 部件均为 CoACD；前者总体 collision→visual p95 为 8.03 mm，后者 5.79 mm。更细 CoACD 仍无法满足下面的空腔与内壁标准。新增 `reports/build_bowl_shell_proxy.py`：把**同一**可见表面按方位角及高度划为窄区，每区对内外壁表面点取一个凸壳，底部区块覆盖实体碗底；所得几何保持开口和空腔。这是离线生成的复合凸代理，保存在 `reports/bowl_shell_trials/`，未修改 `data/grab/assets/bowl`。

`reports/audit_bowl_collision.py` 使用固定种子的 **1,280 个**空腔探针：8 个高度 × 5 个半径 × 32 个角度；最大半径按对应高度可见内壁第 5 百分位半径向内 2 mm 选取。对可见网格面法线的径向分量分层：向轴心的**内壁**和背离轴心的**外壁**分别取样，并以 4,000 个表面样本的最近碰撞边界距离报告中位/p95。MuJoCo 成本采用相同 L20 手模型与 bowl_pass 20 帧轨迹：完整场景编译时间，以及 5 个 distal 碰撞 geom 对全部物体碰撞部件的 20 帧距离查询（3 次中位）。这些都是有限样本数值验收，不能证明连续全空间无误差。

本阶段几何通过线：空腔探针 **0/1280 被填充**、内壁和外壁误差 p95 各 **≤2 mm**；成本通过线：完整场景编译 **≤0.2 s**、20 帧距离查询 **≤0.03 s**，且 20 帧求解 **≤4 s**（同机原代理约 1.10 s）。结果：

| 代理 | 凸部件 | 空腔误填 | 最小空腔余隙 | 内壁 p95 | 外壁 p95 | 场景编译 | 20 帧距离查询 | 20 帧求解 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| canonical CoACD | 16 | 303/1280 | −9.12 mm | 8.67 mm | 0.82 mm | 0.105 s | 0.007 s | 1.10 s |
| 更细 CoACD | 64 | 99/1280 | −2.65 mm | 4.51 mm | 0.82 mm | 0.110 s | 0.012 s | 未求解 |
| 分区碗壳 16×6 | **96** | **0/1280** | **+0.18 mm** | **1.81 mm** | **0.001 mm** | **0.108 s** | **0.013 s** | **3.44 s** |
| 分区碗壳 16×8 | 128 | 0/1280 | +0.82 mm | 1.45 mm | 0.001 mm | 0.089 s | 0.016 s | 6.04 s |

因此 **96 部件版本达到本轮三类几何/成本数值验收条件**；128 部件版本在内壁余量更宽，但超过本轮离线求解时间上限。96 部件最小空腔余隙仅 +0.18 mm，对边缘未采样姿态仍需保守看待。候选只在 `reports/bowl_shell_trials/sector16_slice6/` 与忽略的 `output/bowl_shell96_dataset/` 中存在；未覆盖默认 bowl。物体仅由可见网格数值重建，没有使用渲染判断。

### 与重定向的关系和剩余问题

用 96 部件候选重跑 bowl_pass `[70,90)`，最大手物穿透从原结果 **0.960 mm** 降至 **0.740 mm**，拇指 distal 中位间距从 **5.24 mm** 降至 **0.48 mm**。但食指仍未保住原始**外壁**接触：L20 食指 distal 与源接触 patch 的物体局部偏移从旧结果约 17.0 mm 变为 **36.3 mm**，最近代理的 signed gap 约 −10.0 mm。另试已有的源接触 patch 软目标后偏移约 **17.2 mm**、signed gap 约 −5.46 mm，仍没有可靠回到外壁。MANO 源食指最近接触位于食指中节骨骼（法线径向分量约 +0.995，为外壁），源拇指位于内壁（法线径向分量约 −0.986）；现有 patch 目标针对 L20 **distal**，并未匹配源食指的中节接触区。故**物体代理的几何验收通过不等于 bowl 抓取重定向通过**。需要后续单独把“源接触手指 + 手指节段 + 内/外壁标签 + 物体局部 patch”作为目标，优先映射到 L20 对应接触节段，同时保留穿透约束。此工作没有在本轮默认配置中启用。

为让“内/外壁”可复核，`reports/analyze_contact_patch.py` 已按最近可见网格三角面的法线径向分量给接触 patch 标注 `inner/outer/rim_or_base`。碗窗口 20 帧中，源食指 **20/20 外壁**，旧代理及 96 部件重解后的 L20 食指 distal 最近 patch 均 **20/20 内壁**；源拇指 14 帧内壁、6 帧碗沿，L20 拇指主要在内壁。这个标签来自最近表面的数值分类，深穿透时 witness 位置可能不稳定，仍应由用户人工视觉复核。96 部件候选改善碰撞几何，却没有自动纠正食指接触侧别，不能把它替换为默认生产资产。

可复现（已有 96 部件代理与隔离数据集；生成新副本时用不同 `--tag`，脚本拒绝覆盖）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/build_bowl_shell_proxy.py --tag sector16_slice6_rebuild --sectors 16 --slices 6
/home/chenyc/.conda/envs/toporetarget/bin/python reports/audit_bowl_collision.py data/grab/assets/bowl/mesh.stl reports/bowl_shell_trials/sector16_slice6/mesh.stl
/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py --data output/bowl_shell96_dataset --result output/linkerhand_l20_poc/s10_bowl_pass_1__00_f70_90_linkerhand_l20_left_shell96.npz --port 8080
```

针对性 `tests/test_tip_contact.py tests/test_retarget_smoke.py` **6/6 通过**；完整测试 **42 通过、1 失败**，唯一失败仍为既有 Wuji pen golden 偏差。`FloatingSceneFK` 的 visual geom 排除有新增回归测试。本轮没有观看渲染、没有训练、没有改原 bowl 资产；隔离资产和数值日志只写在 TopoRetarget 工作区。

## 30. 源接触手指、节段与物体表面侧别联合求解试验

**状态：实验功能，默认关闭；碗的侧别验收未通过。** `reports/audit_grab_finger_contact.py::source_finger_contact_patches(with_segments=True)` 对每帧最近的源 MANO 接触顶点记录手指、最大 skinning weight 对应的骨骼、该手指的近／中／远节序号、物体局部接触点与最近可见表面三角面的外法线。仅对 bowl 将法线径向分量标为 `inner`、`outer`、`rim`；普通物体保留节段、点和法线。触发阈值保持源表面距离 ≤2 mm，不把原本不接触的手指拉向物体。

`toporetarget/solver/contact_patch.py::ContactPatch` 承载这些字段。`solver/run.py::solve_clip()` 将局部点与法线转换到世界／掌坐标；`solver/model.py::robot_distal_patch_rows()` 根据 `FingerSpec.keypoint_links[segment]` 选择对应 L20 节段的碰撞体，查询其距离 patch 最近的表面 witness 和 Jacobian。`solver/qp.py::build_contact_patch_cost()` 保留 3D patch 软目标，并在 witness 沿源外法线越过源表面 0.5 mm 时增加同侧二次代价（系数为 patch weight 的 4 倍）。这只是局部线性化的软代价，**不是严格的同侧不等式约束**；标签本身保存在数据中，求解使用其对应法线。旧 `np.ndarray` patch 接口仍映射到 distal，原配置 `tip_contact.patch_weight=0` 不变。

使用隔离的 96 部件 bowl 代理，`s10_bowl_pass_1__00 [70,90)`、patch weight 1000 的 20 帧结果：源食指 **20/20 外壁**；L20 对应的食指中节最近接触点 **11/20 内壁、9/20 碗沿／底部、0/20 外壁**。食指源 patch 至机器人 witness 的中位偏移 **8.82 mm**，对应节段的最近碰撞 signed gap 中位 **−2.99 mm**；拇指偏移 **3.35 mm**、signed gap 中位 **+2.32 mm**。整手最大手物穿透 **0.88 mm**。所以此软目标虽然缩小源 patch 的位置偏差，**没有可靠保持内外壁标签，且在食指局部出现较深穿透**，不能推广为默认求解。原因尚未证实：可能包括中节几何／目标的可达性、单个最近 witness 在凹面附近切换、局部软代价与其它优化项竞争。下一步若继续研究，应先计算源 patch 对应的 L20 中节可达集和内外壁 signed-distance 区域，再考虑物体表面分层的显式区域约束及更合适的接触 patch 集合；不能只增加权重。

一般物体回归：`s7_cylinderlarge_lift__00 [569,589)` 的源拇／食／中／无名指各 **20/20** 帧近接触；新结果四指对应节段的中位 signed gap 分别为 **+1.63／−0.29／−0.33／−0.26 mm**，源 patch 中位偏移 **8.31／6.16／10.35／2.73 mm**，最大手物穿透 **0.44 mm**。此前 distal patch 试验同序数据为 **+1.63／−0.14／−0.18／−0.11 mm**；因此接触未明显丢失，但穿透有所加深。`s10_phone_lift__00 [470,490)` 源拇／食各 20/20 近接触，新结果对应节段中位 signed gap **−0.33／−0.39 mm**，最大整手穿透 **0.56 mm**；其余三指源均未触发近接触。以上只是相同小窗口数值验证，不代表所有物体、姿态和抓取任务。

复现：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s10_bowl_pass_1__00 --data output/bowl_shell96_dataset --start 70 --frames 20 --robot linkerhand_l20_left --mano-contact-patches --segmented-contact-patches --patch-weight 1000 --tag _shell96_segmented
/home/chenyc/.conda/envs/toporetarget/bin/python reports/analyze_contact_patch.py output/linkerhand_l20_poc/s10_bowl_pass_1__00_f70_90_linkerhand_l20_left_shell96_segmented.npz
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s7_cylinderlarge_lift__00 --start 569 --frames 20 --robot linkerhand_l20_left --mano-contact-patches --segmented-contact-patches --patch-weight 1000 --tag _segmented
/home/chenyc/.conda/envs/toporetarget/bin/python reports/run_linkerhand_l20_poc.py --clip s10_phone_lift__00 --start 470 --frames 20 --robot linkerhand_l20_left --mano-contact-patches --segmented-contact-patches --patch-weight 1000 --tag _segmented
```

本阶段未看渲染、未训练、未覆盖默认 bowl 资产或 L20 配置。`tests/test_tip_contact.py` 4/4 通过；报告和本阶段代码尚未提交。

## 31. bowl 食指从外壁转入内壁：终态优化项审计

针对 `s10_bowl_pass_1__00 [70,90)` 的隔离 96 部件碗壳、节段化接触 PoC（patch weight 1000），从已保存的 `qpos_solver`、原始 MANO 接触和同一组物体采样点重建 5 帧的**终态残差能量**。量纲是当前代码的二次代价值，分别按 `0.5 × weight × ||residual||²` 计算；它们不是每次 SQP 迭代的日志，也不是严谨的单项因果归因。`E_im` 来自 `qp.py::build_laplacian_cost()`，`E_bone` 是 Stage 2 的骨方向先验（Stage 1 warmup 不在表内），`E_reg` 为相邻帧平滑，`E_patch` 为两指表面点目标，`E_side` 为穿过源表面法线平面 0.5 mm 后的软代价。

| 帧 | E_im | E_bone | E_reg | E_patch | E_side | 食指 patch 偏移 | 食指沿源外法线偏移 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 70 | 2.632 | 0.152 | 0 | 0.010 | 0.018 | 4.16 mm | −3.46 mm |
| 75 | 2.205 | 0.121 | 0.006 | 0.026 | 0.027 | 5.94 mm | −4.16 mm |
| 80 | 2.165 | 0.112 | <0.001 | 0.025 | 0.024 | 6.26 mm | −3.93 mm |
| 85 | 2.150 | 0.111 | <0.001 | 0.029 | 0.023 | 6.47 mm | −3.85 mm |
| 89 | 2.144 | 0.111 | <0.001 | 0.029 | 0.022 | 6.58 mm | −3.82 mm |

**已确认的机制：** `solver/qp.py::MeshSqpProgram.build_task()` 把 `E_im`、骨方向先验、平滑、接触点软代价相加；`build_contact_patch_cost()` 的同侧条件也只是局部二次软代价。`build_penetration_constraints()` 阻止穿透，但没有“必须留在同一碗壁一侧”的拓扑约束。`solver/retargeter.py::FrameOptimizer.finish_frame()` 仅存停滞、收缩和最终穿透，不存逐项能量。本窗口 Stage 2 **0/20 帧停滞**，因此不是 QP 求解失败；终态最大穿透每帧约 0.48–0.88 mm，说明碰撞约束和代理也未严格实现无穿透。源食指接触骨骼是中节，已映射 L20 `index_middle`；源食指 20/20 帧外壁，机器人对应节段最近接触只有 0/20 帧在外壁。50 个 interaction-mesh 物体点经可见网格法线分类约为内壁 21、外壁 25、其余 4，并非完全没有外壁采样点。

**解释与边界：** 终态 `E_im` 约为 `E_patch + E_side` 的 40 倍，说明当前权重下整体交互网格形状与局部食指目标存在明显量级差异；但能量大小不能单独证明梯度竞争的方向。更直接的证据是食指外壁目标持续未满足，同时软同侧项仍允许负的法线偏移。食指 `index_mcp_roll` 在 20/20 帧达到 +0.17 rad 上限，可能限制可达姿态；然而帧 80 的**仅 patch＋同侧项**对该 roll 的局部导数约 **+0.704**，单独降低该代价倾向于**减小** roll。因此不能把 roll 饱和直接判定为食指转入内壁的主因。相邻指节、碰撞代理、其它目标和初始解的相互作用仍需进一步检查。

推荐的下一次诊断是：对帧 80 做受真实 mimic、关节界限和碰撞约束限制的 `index_middle` 外壁 patch 可达性最小化；记录 E_im 与 patch 的梯度投影和活跃约束；在碗内、外壁之间加入显式的 signed-region 路径／同侧不等式，再检查整个 20 帧窗口。此处不把软目标权重盲目调高，也不声称当前结果已保住外壁接触。

## 32. bowl 暂停与 pen_spin_029 全段数值 PoC

### bowl 待解决项

根据当前优先级，**暂时停止 bowl 调参和替换默认代理**。待解决：`bowl_pass [70,90)` 的源食指中节外壁接触，在 L20 中节仍转入内壁／碗沿；第 30–31 节的节段化软目标与同侧项未通过接触侧别验收，局部食指碰撞 signed gap 中位约 −2.99 mm。后续应先做外壁目标可达性和活跃约束诊断，再设计严格侧别约束。96 部件碗壳仍只在隔离数据集中；不作为默认资产。

### 数据与方法

`data/pen_spin/motions/pen_spin_029.meta.json`：**仅右手**、231 帧、50 Hz、单笔 `pen250`；不能直接用左手 L20 配置读取。`reports/prepare_pen_spin_left_mirror.py` 在 `output/pen_spin_left_mirror/` 生成隔离的左手镜像：世界 Y 反射关键点与平移，物体旋转按 `S R S` 变换；只复制笔的 32 KB 资产，不修改原数据。笔可见 STL 的反射顶点最近距离最大约 `2×10⁻¹⁸ m`，其三部件碰撞代理也关于局部 Y 对称。231 帧镜像后物体局部关键点与原始局部关键点的反射偏差最大约 `2.94×10⁻⁹ m`。**这是假定镜像动作可代表左手执行的反事实测试，不是原数据中真实左手示教。**

分别用当前默认配置求解**全 231 帧**：L20 左手镜像与原右手 Wuji。未启用 GRAB 专用 MANO contact patch，也未启用 Bowl 分层目标；pen_spin 包只有 21 个关键点、物体 pose 和网格，没有可重建的源 MANO 手表面。`reports/analyze_pen_spin_result.py` 通过 MuJoCo 几何距离统计各指任一手指 link 到笔碰撞代理的间距，并以笔可见网格 100,000 个固定种子采样点估计源关键点距表面；源关键点在手指内部，**关键点近距不能直接等同指腹接触**。结果中的笔运动是原数据给定的物体轨迹，retarget 没有动力学抓取或闭环转笔仿真。

| 指标 | L20 左手镜像 | Wuji 右手原数据 |
|---|---:|---:|
| 成功输出帧数 | 231/231 | 231/231 |
| 平均／最大指尖关键点误差 | 8.94／18.26 mm | 5.83／16.64 mm |
| 最大手物穿透（求解器报告） | 0.375 mm | 1.000 mm |
| Stage 2 停滞帧 | 0 | 0 |
| 任一指节距笔碰撞代理 ≤2 mm：拇／食／中／无名／小 | 134／192／128／193／167 帧 | 4／184／221／200／138 帧 |
| 任一指节距笔碰撞代理 ≤0.5 mm：拇／食／中／无名／小 | 123／131／83／181／154 帧 | 0／180／183／178／75 帧 |

两手穿透数值受各自默认容差影响：L20 `penetration.tolerance=0.25 mm`，Wuji 默认 `1 mm`，故不能直接据此断定 L20 动力学更好。L20 的 5 条 mimic 等式最大误差 **0 rad**，关节限位违反 **0**，单帧最大手指关节变化 **0.0634 rad**，保留的 distal 自碰撞对最小正间距 **0.072 mm**、负间距帧 **0**；但 `ring_mcp_roll` 有 **191/231** 帧处于关节限位 1% 带内，存在姿态适配风险。

接触时序值得优先人工检查：镜像源拇指**手指链关键点**距可见笔表面 ≤5 mm 的帧数，按 `[0,50),[50,100),[100,150),[150,200),[200,231)` 为 **1/50/42/18/12**；L20 拇指任一 link 距碰撞代理 ≤2 mm 分别为 **50/50/34/0/0**。后段源关键点仍偶尔近笔，L20 拇指却持续离开 2 mm 范围。Wuji 拇指在全段也仅 **4/231** 帧达到此门槛，说明默认方法本身未可靠保住拇指近接触，而非 L20 独有问题。中／无名／小指的源关键点到笔表面中位距离约 7–10 mm，几何中心偏移使源接触标签无法可靠从这些点推断；因此当前无法严格评价“接触模式是否保真”或“是否能形成持续力闭合”。

**结论：** 离线 L20 轨迹数值上可求解，mimic/关节界限/保留自碰撞约束均满足；其指尖关键点误差比 Wuji 参照大约 **3.11 mm**，后段拇指近接触中断。不能由碰撞近距、2 mm contact margin 或原物体轨迹宣称转笔任务成功。下一步可由用户用 viser 人工检查笔的逐段转动时，拇指离笔及其余手指接触位置；若要评价任务成功，需要在 L20 MJLab 动力学环境中用该参考轨迹驱动并测笔姿态追踪和接触力，属于后续阶段。

可复现的无渲染命令（均在 TopoRetarget 工作区内写入；已有镜像数据时脚本核对后复用）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/prepare_pen_spin_left_mirror.py
/home/chenyc/.conda/envs/toporetarget/bin/python -c 'from toporetarget.config import load_config; from toporetarget.solver.run import retarget_hand; retarget_hand(load_config("toporetarget/robots/linkerhand_l20_left.json"), data="output/pen_spin_left_mirror", clip_id="pen_spin_029", out="output/pen_spin_audit/pen_spin_029_l20_left_mirror.npz")'
/home/chenyc/.conda/envs/toporetarget/bin/python -c 'from toporetarget.config import load_config; from toporetarget.solver.run import retarget_hand; retarget_hand(load_config("toporetarget/robots/wujihand2_right.json"), data="data/pen_spin", clip_id="pen_spin_029", out="output/pen_spin_audit/pen_spin_029_wuji_right.npz")'
/home/chenyc/.conda/envs/toporetarget/bin/python reports/analyze_pen_spin_result.py output/pen_spin_audit/pen_spin_029_l20_left_mirror.npz toporetarget/robots/linkerhand_l20_left.json
/home/chenyc/.conda/envs/toporetarget/bin/python reports/analyze_pen_spin_result.py output/pen_spin_audit/pen_spin_029_wuji_right.npz toporetarget/robots/wujihand2_right.json
```

用户自行在 viser 中观察（本轮代理未开启 viewer，也未读取图片或视频）：

```bash
/home/chenyc/.conda/envs/toporetarget/bin/python -m toporetarget.viewer --result output/pen_spin_audit/pen_spin_029_l20_left_mirror.npz --data output/pen_spin_left_mirror --viewer viser --port 8080 --play
```

数值结果与日志保存在 `output/pen_spin_audit/`。Viewer 的 `--dry-run` 加载校验通过（231 帧、左 L20、pen250），没有打开画面。本轮未开始训练、未改 `data/pen_spin`，也未提交 Git commit。

## 33. toporetarget-assets 的 40 段转笔数据扩展测试

### 数据、镜像与覆盖范围

`data/toporetarget-assets/pen_spin/README.md` 和五个 `rawdata/<group>/index.json` 确认：5 组、40 段、均为**右手**，原始帧率 50 Hz；`01–03` 用长轴沿局部 X 的 `pen`，`04–05` 用长轴沿局部 Z 的 `pen250`。使用项目原 `import-capture` 将各组导入 `output/pen_spin_groups/original/`；经 `reports/mirror_canonical_pen_group.py` 在 `output/pen_spin_groups/left_mirror/` 建立隔离左手镜像。两种笔的可见网格顶点在局部 Y 反射下最近距离均为 0；40 段源／镜像物体局部关键点的反射偏差最大 `7.16×10⁻⁹ m`。**镜像是左 L20 可行性试验，不是原始左手采集，也未改变原始资产包。**

全数据导入后为 **25,847 帧**。`01` 的 10 段、`02` 的 4 段和 `04` 的 10 段全部跑完整片段。`03` 的 9 段与 `05` 的 7 段各取首、中、末三个 **150 帧**窗口；前者源片段 766–1191 帧，后者 495–872 帧。这样共覆盖 **40/40 段、72 个求解单元、18,952 帧（73.3%）**。所有窗口都从默认姿态独立初始化，所以中／末窗口的轨迹不等同连续整段解。曾尝试 `03/clip_001` 全长 969 帧：逐帧 QP 约 18 秒完成，随后的全段自碰撞后处理持续占用多核数分钟、尚未保存结果；终止该未完成运行后改用分布窗口。不能据此声称 `03` 和 `05` 的未采样帧已经通过。所有长任务在 tmux 内执行，未开启 Viewer 或训练。

### 数值结果

`reports/summarize_pen_spin_groups.py` 汇总已保存的结果侧车。平均指尖误差按实际测试帧数加权；“≥2 指近距”使用 MuJoCo `link_object_contact`，其中物体设有 **2 mm contact margin**，仅表示碰撞候选，不能证明稳定夹持、接触力或转笔成功。最大穿透由求解器的手物碰撞查询报告。

| 组 | 原片段数 | 测试单元／帧 | 平均指尖误差 | 单元均值范围 | 最大手物穿透 | ≥2 指近距帧比例 |
|---|---:|---:|---:|---:|---:|---:|
| 01 单轴 | 10 | 10／3,978，完整 | 10.85 mm | 9.62–12.35 mm | 0.777 mm | 98.3% |
| 02 连续单轴 | 4 | 4／3,429，完整 | 12.61 mm | 11.20–13.64 mm | 0.819 mm | 75.3% |
| 03 连续多轴 | 9 | 27／4,050，分布窗口 | 13.33 mm | 8.51–21.66 mm | **4.431 mm** | 96.9% |
| 04 稳定抓握旋转 | 10 | 10／4,345，完整 | 11.76 mm | 10.30–14.43 mm | 1.278 mm | 90.5% |
| 05 多轴两次旋转 | 7 | 21／3,150，分布窗口 | 13.39 mm | 9.76–19.24 mm | 0.840 mm | 91.3% |

全部测试帧加权平均指尖误差 **12.33 mm**；72 个单元中 **8 个最大穿透 >1 mm，2 个 >2 mm**。所有已测结果 Stage 2 停滞帧、关节限位违反和 5 条 mimic 约束的最大误差均为 **0**。局部关节速度 95 百分位的片段中位数约 0.87–1.15 rad/s，但最大单关节速度达 **15.05 rad/s**；18,880 个相邻帧间隔中，1,140 个至少一个模型关节超过 3 rad/s。这里包括被动关节及窗口起始后的瞬态，尚无厂商电机速度规格，不能判定硬件可执行性。`index_mcp_roll`、`pinky_mcp_roll` 等在多个组频繁贴近限位，需作为后续控制可行性风险。

优先调查的异常：

| 组／片段／窗口 | 最大穿透 | 平均指尖误差 | 说明 |
|---|---:|---:|---|
| `03/clip_001 [409,559)` | **4.431 mm** | 14.20 mm | 峰值在窗口第 36 帧，即原片段帧 445；不是仅起始帧问题 |
| `03/clip_004 [520,670)` | **2.782 mm** | 14.60 mm | 峰值在窗口第 105 帧，即原片段帧 625 |
| `03/clip_006 [822,972)` | 0.647 mm | **21.66 mm** | 已测窗口最高平均指尖误差 |
| `05/clip_001 [172,322)` | 0.840 mm | 19.24 mm | 多轴两次旋转组的误差高点 |

源采集只有 21 个关键点，没有 MANO 表面。以源手指链**关键点**距笔可见网格 ≤5 mm 为粗略近距线索，`03` 组测试帧中源拇指近距 925 帧，其中机器人拇指不在 2 mm contact margin 内 74 帧；源中指近距 960 帧，对应机器人不在 margin 内 197 帧。这些值受骨架点位于手指内部、可见网格与碰撞代理差异影响，不能当作真实指腹接触丢失的精确计数。`03` 的高穿透和大误差比近距候选比例更可靠地指出该组的当前 L20 结果不宜直接作为任务成功参考。

五组各取 `clip_001` 的 Wuji 右手原数据作为参照；`03/05` 只比较相同的起始 150 帧，其余比较完整段。平均指尖误差（L20 镜像／Wuji 原右手）依次为 **10.16／7.36、12.76／7.33、14.42／5.44、12.19／10.82、11.03／7.57 mm**。Wuji 默认穿透容差为 1 mm，L20 为 0.25 mm，因此两者穿透数值不作直接效果排名。这个比较显示 L20 在这些代表片段的关键点拟合通常较差，尤其连续多轴起始窗口；形态差异、镜像近似和配置差异都可能参与，不能只归因于单一损失项。

### 复现与人工检查

全部结果、逐段 `summary.json`、状态清单和日志均位于 `output/pen_spin_groups/`。原始右手导入、镜像、批量求解、汇总脚本均只写入 TopoRetarget 工作区。导入后的数据与结果已存在，重复执行求解会覆盖同名输出；若只复查已有数值，运行汇总脚本即可：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/summarize_pen_spin_groups.py
```

用户可在 viser 中人工检查深穿透异常及一个完整稳定抓握片段；以下命令已用 `--dry-run` 核对能加载，不含本轮代理视觉评价：

```bash
/home/chenyc/.conda/envs/toporetarget/bin/python -m toporetarget.viewer --result output/pen_spin_groups/results/03_continuous_multi_axis/clip_001_f409_559_l20_left.npz --data output/pen_spin_groups/left_mirror/03_continuous_multi_axis --viewer viser --port 8080 --play
/home/chenyc/.conda/envs/toporetarget/bin/python -m toporetarget.viewer --result output/pen_spin_groups/results/04_stable_grasp_rotation/clip_001_f0_493_l20_left.npz --data output/pen_spin_groups/left_mirror/04_stable_grasp_rotation --viewer viser --port 8080 --play
```

本阶段只完成离线运动学重定向与数值审计；物体姿态仍是源数据输入，不是仿真自由运动。没有运行 MJLab Task、训练或物理转笔成功率测试，也没有修改原始 `data/toporetarget-assets/pen_spin`。本阶段未提交 Git commit。

## 34. 转笔源手动作的可选 MANO 模板叠加层

用户已将左手镜像数据另存于 `data/toporetarget-assets/pen_spin/left_mirror/`，后续可用它作为 viewer 的 `--data` 根目录。该复制数据的 NPZ 仍只有 `mediapipe_landmarks_w`、`object_pose_w`、`fps`；没有 MANO 的 pose、shape 或逐帧顶点。因此**无法显示真实原始 MANO 网格**。现有基础 viewer 的蓝点和骨架线是原始采集关键点；它们能准确显示源手的关键点运动，但没有手指表面。

`reports/source_mano_proxy.py::ManoKeypointProxy` 新增一个仅供可视化的**估计表面**：从只读 `MANO_LEFT.pkl` 取中性模板、骨骼蒙皮权重和三角面；按每帧 21 个源关键点重建骨骼方向与掌面基准，沿骨长缩放并线性混合蒙皮。`reports/view_l20_keypoints.py` 新增 `--source-mano-proxy`，加载该估计表面并在 viser 中提供 `Show estimated MANO-template source surface` 开关。青色半透明手面为估计值，蓝点与骨架线始终是采集关键点；L20 手腕、关节和五个指尖点仍可单独开关。默认的 GRAB 路径继续使用原始 fitted MANO 网格，并未替换成代理。

数值自检：中性模板的零姿态重现误差最大约 `3.7×10⁻⁶ mm`；给模板关键点施加已知刚体变换后，重建网格与同一变换下的模板最大顶点偏差约 `1.7×10⁻⁵ mm`。在 `03/clip_001 [409,559)` 的 150 帧转笔窗口，估计表面的五个 MANO 模板指尖顶点距输入蓝色指尖点平均 **2.42 mm**、p95 **3.89 mm**，150 帧生成约 **0.13 s**。这些是代理几何的一致性检查，不能证明手掌厚度、指腹形状或真实接触表面准确。GRAB 原始网格路径的 `--dry-run` 也通过，原始 MANO 顶点与蓝色关键点最大对齐误差约 `0.0001 mm`。

用户使用复制后的左手数据查看深穿透窗口：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_l20_keypoints.py \
  --result output/pen_spin_groups/results/03_continuous_multi_axis/clip_001_f409_559_l20_left.npz \
  --data data/toporetarget-assets/pen_spin/left_mirror/03_continuous_multi_axis \
  --source-mano-proxy --port 8080
```

同一命令可将 `--result` 和 `--data` 同步改为其它组与窗口。只做了 `--dry-run` 数值加载验证，代理未开启或观看 viewer；最终形态和接触画面由用户人工检查。

## 35. 用户完成 40 段全长转笔后：数值复核（2026-12-14）

用户按上一轮提供的命令完成 `output/pen_spin_groups/full_results/` 的左 L20 镜像数据全长求解，并人工查看若干片段，反馈未见明显视觉问题。本节仅复核保存文件与数值，不重新求解、不看画面。40 个原片段各有结果 `.npz` 及 `_diagnostics.npz`，日志有 40 个 `[done]`，无缺失。`reports/summarize_pen_spin_groups.py` 现支持 `--results-dir`、`--data-dir`、`--output`，全长逐段结果在 `output/pen_spin_groups/full_results/summary.json`。

| 组 | 完成片段／帧 | 全长加权平均指尖误差 | 片段均值范围 | 最大手物穿透 | ≥2 指 2 mm margin 接触候选帧比例 |
|---|---:|---:|---:|---:|---:|
| 01 单轴 | 10／3,978 | 10.85 mm | 9.62–12.35 mm | 0.777 mm | 98.3% |
| 02 连续单轴 | 4／3,429 | 12.61 mm | 11.20–13.64 mm | 0.819 mm | 75.3% |
| 03 连续多轴 | 9／8,909 | 12.20 mm | 10.71–13.57 mm | **3.803 mm** | 95.9% |
| 04 稳定抓握旋转 | 10／4,345 | 11.76 mm | 10.30–14.43 mm | 1.278 mm | 90.5% |
| 05 多轴两次旋转 | 7／5,186 | 12.33 mm | 11.89–12.72 mm | 0.579 mm | 89.4% |

**全体 40/40 段、25,847/25,847 帧**：加权平均指尖误差约 **12.00 mm**；6 段最大穿透 >1 mm，2 段 >2 mm；mimic 最大误差 **0 rad**，关节限位违反 **0**，Stage 2 停滞帧 **0**。全体最大相邻帧模型关节速度约 **14.53 rad/s**；25,807 个相邻帧间隔中 1,748 个至少一条模型关节超过 3 rad/s。缺少厂商关节速度、主动／被动联动和控制器限速实测，不能据此确认硬件轨迹可直接执行。已测自碰撞后处理的最小 signed gap 约 **−0.181 mm**，属于小量负间距，仍应在控制阶段处理。

此前独立窗口与全长连续解**不是同一初始状态**，二者 settings digest 相同，但窗口中／末段每次从默认姿态重新开始。对相同采样帧，`03` 独立窗口平均指尖误差 13.33 mm，连续全长解为 **12.64 mm**；`05` 为 13.39 vs **12.99 mm**。`03/clip_001 [409,559)` 的最大穿透从独立窗口 4.431 mm 降为全长对应区间 **1.115 mm**，模型关节状态的平均欧氏差约 0.928 rad，说明窗口重置确实显著影响该片段。全长解仍有以下局部异常：

| 全长片段 | 峰值原片段帧 | 最大穿透 | >1 mm 帧数 | >2 mm 帧数 | 峰值帧平均指尖误差 |
|---|---:|---:|---:|---:|---:|
| `03/clip_003` | 597 | **3.046 mm** | 8 | 1 | 18.37 mm |
| `03/clip_004` | 676 | **3.803 mm** | 24 | 9 | 20.72 mm |
| `03/clip_001` | 582 | 1.347 mm | 21 | 0 | 24.29 mm |

`03/clip_003` 的 3.046 mm 峰值基本为单帧；`03/clip_004` 在峰值前后数帧连续达到约 2.35–3.80 mm。用 `FloatingSceneFK` 独立查询峰值帧、排除非碰撞显示 geom 后，两个 >3 mm 峰值都对应 **`middle_distal` ↔ `pen`**，距离分别为 −3.0457 和 −3.8028 mm，与求解诊断一致。`03` 的 `pen` 网格水密，体积约 38.815 cm³，凸包体积也是 38.815 cm³，因此这些数值不像碗那样由凸包填充空腔造成。用户已人工查看若干片段且未见明显问题；这两个局部数值异常仍需定位具体帧，由用户进一步检查，不以整体观感覆盖峰值证据。

五指全长平均指尖误差中，小指持续最高：各组约 **17.10／22.02／16.90／21.20／25.30 mm**。`index_mcp_roll`、`pinky_mcp_roll` 在多组有高比例的 1% 限位带帧；例如 `02` 组分别约 89.9% 和 99.9%。这说明目标手形与源手形存在持续的局部拟合压力，但不能单凭贴限断言转笔不成功。

源采集没有 MANO 真值表面；以关键点链距笔可见网格 ≤5 mm 作为粗略近距线索时，`03` 组全长源中指近距 1,662 帧，其中机器人中指未进入 2 mm contact margin 的有 235 帧。关键点中心和指腹表面不同、物体碰撞与可见几何也可能不同，故这些只是待人工核查的接触候选，**不能换算为任务成功率**。物体姿态仍来自数据集输入，尚无自由笔动力学仿真和接触力闭环验证。

全长汇总复现（仅读取已有结果，写入同工作区 JSON）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/.cache TMPDIR=$PWD
/home/chenyc/.conda/envs/toporetarget/bin/python reports/summarize_pen_spin_groups.py \
  --results-dir output/pen_spin_groups/full_results \
  --data-dir data/toporetarget-assets/pen_spin/left_mirror \
  --output output/pen_spin_groups/full_results/summary.json
```

本节未修改 URDF、Mesh、默认求解配置或数据集，未启动训练、viewer 或重定向求解。

## 36. P4 决策门：离线参考轨迹准入与 P5 边界（2026-12-14）

### 决策

**P4 对“生成可用的左 L20 离线转笔参考轨迹”判定为通过。** 依据为第 35 节的 40 段全长覆盖与数值检查，以及用户对若干片段的人工视觉反馈“离线轨迹已基本满足要求”。这是一项**用途限定的工程判定**，并非证明每帧接触精确、硬件能直接执行或自由笔动力学下转笔成功。TopoRetarget 路线 A 已提供下一阶段所需的左手 qpos、腕和物体 pose、link 位置与诊断侧车；无需为了获得第一版参考轨迹而重新设计求解器或直接转向 PPO。

**P5 准入结论：可以开始 L20 专属 MJLab Task 的 Asset、clip adapter、配置和单环境数值验证。** P5 要验证动力学模型与训练数据接口，不能直接复用 Wuji 右手 Task 的关节名、20 维控制或 checkpoint。此决策不包含 P6 大规模 PPO、微调、部署或真实硬件执行的授权；这些步骤需以 P5 的动态验证结果为依据。

| P4 核查项 | 实测或反馈 | 判定与限制 |
|---|---|---|
| 数据覆盖 | 5 组、40/40 段、25,847/25,847 帧；结果与诊断均存在 | 通过，已覆盖全长而非仅分布窗口 |
| 离线求解健壮性 | Stage 2 停滞 0；mimic 最大误差 0 rad；关节限位违反 0 | 通过；不代表实机控制器已验证 |
| 姿态拟合 | 加权平均指尖误差约 12.00 mm；组均值 10.85–12.33 mm；小指误差持续较大 | 用户认为基本满足当前离线用途；不设为物理任务成功标准 |
| 手物几何 | 34/40 段最大穿透 ≤1 mm，4 段在 1–2 mm，2 段 >2 mm；全组峰值 3.803 mm | 总体可作候选；异常片段须分级处理 |
| 自碰撞 | 已测最小后处理 signed gap 约 −0.181 mm | 小量残余风险；P5 模型须继续监测 |
| 速度与驱动 | 最大相邻帧模型关节速度 14.53 rad/s，1,748/25,807 间隔至少一关节 >3 rad/s；厂商速度／电流到关节力矩标定缺失 | 不满足“直接下发硬件”证据要求；P5 加速限／驱动检查 |
| 接触与任务 | 2 mm margin 的多指候选接触帧约 91.3%；笔 pose 是输入，用户只检查了若干片段 | 无法从离线结果推出力闭合或自由笔转动成功率 |

### 参考片段分级与 P5 数据入口

以**每段最大手物穿透**作暂行筛选，而非把它当作接触质量的唯一标准：34 段 ≤1 mm 可进入 P5 的**初始参考候选库**；`03/clip_001`、`03/clip_005`、`03/clip_007`、`04/clip_009` 为 1–2 mm，先保留但标记复核；`03/clip_003` 和 `03/clip_004` 的局部 `middle_distal`—`pen` 峰值为 3.046／3.803 mm，暂从初始动态参考库排除，直到逐帧碰撞原因和可接受性有结论。1 mm 是本阶段筛选阈值，参考此前用户可接受的约 0.967 mm 小穿透，**不是厂商安全阈值或训练通用标准**。P5 应使用逐帧 mask／clip 清单显式记录排除与恢复，不能默默丢弃源数据。

推荐 P5 的第一个具体任务是建立**左 L20 参考轨迹到 MJLab pen_spin clip 的字段与坐标契约**，并选择一段初始候选（建议 `04_stable_grasp_rotation/clip_001`，493 帧、pen250 复合碰撞代理、全长最大穿透约 0.451 mm）做单片段、单环境、无渲染的静态加载与 reset 检查。契约须列出 50 Hz 时间轴、左腕世界 pose、物体 mesh frame 与 MJLab pen frame 的变换、21 个模型关节／16 个独立驱动的顺序、5 条 mimic 关系、link_pos 顺序、速度与加速度的生成方式，以及如何屏蔽上述异常帧。当前 TopoRetarget 结果已具备数据字段，但原 Wuji adapter 只接受右 Wuji，**不能只替换文件路径**。

P5 的继续条件应在代码和日志中验证：① L20 MJCF/Asset 在 MJLab 单环境成功编译，16 个动作通道与 21 个关节状态及 mimic 关系一致；② clip/index/recipe 被 Task 读取且 reset 到参考帧后关节、腕、物体 pose 和 link 位置有限且次序正确；③ 以参考姿态驱动的短时无渲染动态 rollout 中，记录笔姿态追踪、真实接触对/力、最大手物穿透、自碰撞、关节限速/力矩饱和和 reward/termination；④ 对 `pen` 与 `pen250` 两类资产分别核对接触几何和坐标变换。没有这些证据之前，**P6 训练门保持关闭**。若动态 rollout 无法维持用户认为可用的接触，应先修 Asset、驱动模型、参考片段筛选或 Task 目标，再决定是否重做离线重定向。

本轮 P4 只更新报告与度量决策，没有创建 MJLab Task、转换训练 clip、启动环境或训练。下一阶段从上述字段与坐标契约开始，等待用户进一步指示后执行。

## 37. 当前 TopoRetarget 离线优化问题链路（P5 前记录）

**输入与顺序。** `toporetarget/solver/retargeter.py::retarget_frame()` 由源手 21 个关键点、物体姿态与采样点、上一帧关节状态构造当前帧目标，依次执行 Stage 1 骨方向预热和 Stage 2 交互网格优化。每帧以前一帧的解初始化；整段求解后，`toporetarget/solver/run.py` 调用 `toporetarget/solver/selfcol.py::optimize_trajectory()` 做跨帧自碰撞清理与平滑。后者是轨迹后处理，并非 Stage 2 的同一个损失项。

| 环节 | 优化目标 | 约束与说明 |
|---|---|---|
| Stage 1，`toporetarget/solver/qp.py::WarmupProgram.build_task()` | 骨方向余弦误差 `E_bone`、相邻帧平滑 `E_reg`、浮动腕回零软先验及数值稳定用的微小 PSD jitter | 关节限位与每步步长盒约束；配置启用时加入线性化手物非穿透约束 |
| Stage 2，`qp.py::MeshSqpProgram.build_task()` | 交互网格 Laplacian 误差 `E_im`（源固定拓扑，包含手点、物体采样点和距离相关边权）、`E_reg`、可选骨方向 pose prior、浮动腕先验及 PSD jitter | 同样的盒约束与手物非穿透约束，并加入手指间 proxy clearance、非相邻 distal 精确网格 clearance；近物体指尖表面软目标按源指尖近距和物体 visual fidelity 门控启用 |
| 可选接触扩展 | 源接触节段 patch 软目标 `build_contact_patch_cost()` | L20 配置 `tip_contact.patch_weight` 未设置，默认权重为 0；碗内外壁分层等 PoC 不属于当前 40 段全长转笔求解的默认目标 |

**参数化与算法。** `toporetarget/solver/coupling.py::JointCoupling` 根据 MJCF joint equality 以 `q = lift @ u + offset` 将 21 个手指关节约束为 16 个独立手指变量，并映射全部关节限位；浮动腕变量另计。`qp.py::build_step_bounds()` 将关节限位与单次步长（L20 为 0.1）取交集。`retargeter.py::FrameOptimizer.run_qp_loop()` 反复线性化目标和碰撞约束，形成 SQP 式局部迭代；每步 QP 由 `qp.py::solve_qp_task()` 调用 **DAQP** 求解，必要时缩小 trust region。手物非穿透约束采用 `phi(q + dq) >= -tolerance` 的线性化形式，L20 tolerance 为 0.25 mm；hybrid 模式可添加高惩罚 slack，因此不能将其理解为严格零穿透保证（第 35 节记录的局部峰值即为反例）。当前离线重定向不是神经网络或 PPO；MJLab 动态 Task 与 PPO 属于后续阶段。

## 38. P5 第一门：左 L20 到 MJLab pen_spin 的轨迹契约与单环境场景 reset（2026-12-14）

### 字段、顺序与坐标契约

输入为 `output/pen_spin_groups/full_results/04_stable_grasp_rotation/clip_001_l20_left_diagnostics.npz`，493 帧、50 Hz、`pen250`、左手。`reports/p5_l20_clip_smoke.py` 只生成一份隔离的任务格式样本：`output/p5_l20_clip/clips/04_stable_grasp_rotation/clip_001.npz`，同目录 `index.json`、`output/p5_l20_clip/` 下的 `recipe.json` 和 `contract.json`。源文件不改动。与 `wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/mdp/commands.py::SingleHandTrackingReader` 的字段契约如下：

| clip 字段 | 形状 | 来源、单位与坐标 |
|---|---:|---|
| `reference_qpos` | `(493,21)` | 诊断侧车同名字段，rad；顺序严格由侧车 `joint_names` 指定，包含 5 个被动 DIP，不可按 MuJoCo qpos 地址或 Wuji 20 关节顺序解释 |
| `wrist_pose_w` | `(493,7)` | 诊断侧车同名字段，m、`[qw,qx,qy,qz]`；这是 `hand_base_link` **手掌根体的世界 pose**，已含 solver 虚拟腕运动，不是源 MANO 腕，也不是固定安装座 `l20_wrist` |
| `object_pose_w` | `(493,7)` | 源 `pen250` 中心、局部 +Z mesh frame 的世界 pose，位置不变；姿态右乘 rawdata `asset.json:source_to_capture_rotation` 对应四元数，转为 MJLab `aruco_pen250` 局部 +X tracking frame |
| `link_pos_w` | `(493,22,3)` | 诊断侧车同名字段，m、世界坐标；第 0 项为 `hand_base_link`；MJLab reader 再用 `T_wrist^-1` 转为手掌局部坐标供 command/reward 使用 |

关节顺序：拇指 `thumb_cmc_yaw, thumb_cmc_roll, thumb_cmc_pitch, thumb_mcp, thumb_dip`；随后食指、中指、无名指、小指各为 `*_mcp_roll, *_mcp_pitch, *_pip, *_dip`。22 个 link 的精确顺序保存在生成的 `contract.json`，与诊断侧车 `link_names` 相同。16 个独立驱动为上述顺序移除 `thumb_dip` 和四个 `*_dip`；MJCF equality 指定 `thumb_dip = 1.1619 thumb_mcp`，四指 `*_dip = 0.8917 *_pip`。轨迹存储全部 21 个关节状态，MJCF 只有 16 个 position actuator；后续 Action 必须以 16 通道为准，Reset 则需写入 21 个状态并让 equality 保持一致。

任务 clip 时间间隔 `frame_dt=0.02 s`，与 MJLab pen_spin 配置 `timestep=0.005 s, decimation=4` 一致。`SingleHandTrackingReader` 从关节位置以相邻帧差分生成 `joint_vel`，从世界物体 pose 差分生成线速度和角速度；**原始轨迹没有关节速度／加速度观测**，加速度需在后续 Task 中按 50 Hz 有界差分及限幅约定生成，不能把离线差分视作硬件可达速度。此片段暂不加帧 mask；第 36 节的异常片段需另设显式排除清单。

旧 Wuji reader 在 `_read_trajectory()` 中硬编码 `(T,20)` 和 `(T,21,3)`。本轮只把读取器宽度改为由 command 的 `joint_names`/`link_names` 指定，独立调用时默认仍为 20/21；Wuji 配置、资产和训练逻辑不变。原 `examples/wuji_mjlab/convert_to_wuji_mjlab_pen_spin.py` 仅支持右 Wuji，不能用于 L20。

### 无渲染、单环境检查与边界

`reports/p5_l20_clip_smoke.py` 用 `resolve_recipe(..., verify_clip_hashes=True)` 和 `SingleHandTrackingReader(..., joint_count=21, link_count=22)` 读取生成的 clip，再用 **MJLab `Scene(num_envs=1)`** 附加 L20 solver hand 和 MJLab `aruco_pen250` 资产，编译 MuJoCo 模型。场景没有 viewer、训练或动态 rollout；脚本向 `MjData.qpos` 写入首帧手掌、21 个关节与笔的参考 pose 并调用 `mj_forward`，即场景级参考状态 reset。结果：493 帧读取成功，5 条 mimic 在整段内与 MJCF 系数相符，模型 `nq=35`（手根 freejoint 7 + 21 指关节 + 笔 freejoint 7）、`nu=16`；22 个手部 link 重建的最大位置差 `3.93e-8 m`，笔根位置与姿态差均为 `0`，状态均有限。记录在 `output/p5_l20_clip/smoke_result.json`。

复现命令（仅写 TopoRetarget 工作区内的 `output/p5_l20_clip`）：

```bash
cd /home/chenyc/codes/wuji-mjlab
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/home/chenyc/codes/toporetarget/.cache TMPDIR=/home/chenyc/codes/toporetarget \
  .pixi/envs/default/bin/python /home/chenyc/codes/toporetarget/reports/p5_l20_clip_smoke.py
```

**限制与下一门。** 这是 MJLab `Scene` 资产附加、clip 读取和单环境**场景级**状态写入/FK 检查；尚未构建 L20 的 `ManagerBasedRlEnv`，也未触发 `mdp.events.reset_to_reference_state()`、Action/Observation/Reward 或动态接触求解。`Scene` 附加 solver hand 时还提示其 integrator/iterations 与父场景不同，按 MJLab 父配置生效；正式 Task 应显式配置仿真参数。下一门需实现 L20 专属 Task 的 16 通道 Action 与 21 状态 Reset、固定腕 pose 约定，再运行真实事件 reset 和短时无渲染动力学检查。P6 训练门保持关闭。

## 39. P5 第二门：L20 Task 事件 reset 与短时无渲染动力学（2026-12-14）

**实现边界。** 新增 `wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/linkerhand_l20_left/env_cfgs.py`，独立构造单环境 L20 Task；Wuji Hand 2 配置及资产不覆盖。机器人 `EntityCfg` 读取左 L20 solver hand 的 16 个 XML position actuator；`L20ReferenceAction` 从 21 维 command 中取 16 个独立驱动关节，零动作对应当前参考主动关节位置，残差限制在 ±0.3 rad。原 `mdp.events.reset_to_reference_state()` 不改动，按 `motion.joint_names` 向仿真写入全部 21 个关节及差分速度、固定腕 mocap pose、笔的世界 pose 和速度。`SingleHandTrackingCommandCfg.clips_root` 新增可选字段以读取隔离 L20 catalog，默认仍使用 Wuji 原目录；reader 维度仍由关节和 link 配置决定。

**固定腕约定。** Task 取 `clip_001` 首帧 `hand_base_link` 世界 pose 作为固定腕 pose：平移约 `(-0.068957, 0.153813, 0.143695) m`，四元数 `(0.489099, 0.445472, -0.308915, 0.683307)`（wxyz）。Command 将轨迹物体 pose 通过 `T_world_object_fixed = T_world_palm_fixed · T_palm_object_source(t)` 重基；link 参考仍为手掌局部坐标。L20 solver hand XML 根体原本有 `(-0.03,0,-0.1) m` 的安装座偏移；专属 `spec_fn` 在 MJLab Entity 载入时仅将根体局部 pos 置零，使自动 mocap mount 与 clip 的 `hand_base_link` frame 重合，**未修改原 MJCF**。此外 `CommandManager.compute(dt=0)` 在事件 reset 后会把 frame index 前移，故本配置在 reset 时持有首帧一个 20 ms 控制周期，保证 reset 后 command 仍指向实际写入的 frame 0。

**复现。** `reports/p5_l20_task_smoke.py` 构建真实 `ManagerBasedRlEnv(num_envs=1, device="cpu", render_mode=None)`，调用 `env.reset()`，再给 16 维零动作运行 5 个控制步（0.1 s）；长启动放入 tmux，所有缓存、日志与结果定向到 `output/p5_l20_clip/`。命令：

```bash
cd /home/chenyc/codes/wuji-mjlab
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache
export TMPDIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip
export WARP_CACHE_PATH=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/warp
export TORCHINDUCTOR_CACHE_DIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/torch
export MPLCONFIGDIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/matplotlib
tmux new-session -d -s p5_l20_smoke '.pixi/envs/default/bin/python /home/chenyc/codes/toporetarget/reports/p5_l20_task_smoke.py > /home/chenyc/codes/toporetarget/output/p5_l20_clip/task_smoke.log 2>&1'
```

`output/p5_l20_clip/task_smoke_result.json` 的实测结果：真实 reset 后 21 个关节最大误差 `0 rad`，笔根位置误差 `0 m`，手掌位置误差 `0 m`，首帧索引为 0，Action 维度为 16。5 个控制步均能完成，关节及笔状态有限、无异常终止。相对**当前 command 帧**的最大关节位置误差约 `0.205 rad`，笔位置误差最大约 `13.38 mm`；笔相对 reset 位置的漂移在第 5 步约 `17.39 mm`。当前帧误差包含 command 在步末前移造成的一个参考帧差，不能直接解释为纯伺服误差。5 步内 MJCF 软 equality 的最大 mimic 残差约 `0.0307 rad`，表明动态耦合并非运动学意义上的精确连杆约束。

**判定。** 本门的接口与事件 reset 检查**通过**：固定腕坐标、21 状态、16 动作及实际无渲染步进均已数值验证。动态任务质量**待验证**：该 0.1 s 零残差测试未验证持续追踪、笔的真实接触对／力、穿透、关节力矩饱和或任务成功；目前未加入 L20 Reward/Termination，也未开始 PPO。下一步应先测量真实接触与驱动饱和，分析一帧命令时序和软 mimic 残差，决定是提高 equality 刚度还是采用显式 16 自由度机械耦合模型，再扩展片段和时间窗。MJLab 附加 L20 XML 时报告了 integrator/iterations 优先采用父场景设置、圆柱与 mesh 多点 CCD 降级；这些需要在正式 Task 参数中明确处理。

**回归检查。** Wuji 原 20／21 维读取器测试 `test_clip_readers_preserve_hand2_policy_frame` 通过（`1 passed`；运行时设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，避开系统 ROS pytest 插件依赖缺失）。本轮没有查看渲染结果、启动训练或修改原 URDF/Mesh。

## 40. P5 动力学审计：真实接触、驱动、命令时序与 mimic 决策（2026-12-14）

### 数值检查方法

新增 `reports/p5_l20_dynamics_audit.py`：在真实 `ManagerBasedRlEnv` 中以 16 维零残差 Action 从事件 reset 后逐步运行。每步读取 MJWarp `contact.geom/dist/type/efc_address`，只统计 `robot/` 与 `object/` 之间的有效接触约束，记录接触 link、signed gap，并按 MJWarp touch sensor 所用方法从 `efc.force` 汇总接触法向力；不把视觉接近判为真实接触。驱动力来自 `robot.data.actuator_force`，除以 `mj_model.actuator_forcerange` 对应正／负方向限值；`≥99%` 计为饱和。**这些限值是当前 MJCF 的估计值，不是厂商实测额定输出。** `active_error_to_applied_ref` 对比步进前 Action 实际读取的参考帧；`...current_ref` 对比步进后 command 已前移的帧，因而可分离一帧时序造成的表观误差。所有实验单环境、CPU、无渲染、不训练，运行日志和逐帧 JSON 在 `output/p5_l20_clip/`。

### 同一 50 帧窗口：软 equality 的原因与候选

| 物理步长 / 50 Hz decimation | equality `solref[0]` | 最大 mimic 残差 | 手笔接触帧 | 最深手笔 gap | 驱动力峰值／限值 | 单次运行时间* |
|---|---:|---:|---:|---:|---:|---:|
| 0.005 s / 4（原） | 0.005 s | 0.03066 rad | 49/50 | −1.413 mm | 20.6% | 1.90 s |
| 0.005 s / 4 | 0.002 s | **0.03066 rad，逐项与原设置相同** | 49/50 | −1.413 mm | 20.6% | 1.90 s |
| 0.002 s / 10 | 0.005 s | 0.00439 rad | 48/50 | −1.133 mm | 20.4% | 2.87 s |
| **0.001 s / 20** | **0.002 s** | **0.000666 rad** | 49/50 | −1.201 mm | 20.3% | 4.48 s |

*单环境 CPU、缓存已建立后的端到端脚本时间，仅供相对比较，不可外推到 GPU 批量训练吞吐。对应 `audit_baseline_50.json`、`audit_clamp_50.json`、`audit_fine_50.json`、`audit_finer_force_50.json`。同一物理步长仅缩短 `solref` 毫无变化，符合 MuJoCo 默认 `refsafe` 对过小时间常数按步长保护的行为；这是**高可信推断**，未单独关闭 `refsafe` 试错。把物理步长减至 1 ms 后，线性 mimic 动态误差降到约 0.038°，接触覆盖基本不变，50 帧峰值法向接触力约 0.409 N，驱动无饱和。

**决策：当前先保留 21 状态、16 驱动和 5 条 equality，将 L20 Task 默认设为 `timestep=0.001 s, decimation=20, solref=(0.002,1)`；本轮不重建显式 16 自由度机械耦合模型。** 依据是相同 50 帧接触与驱动力不恶化、扩展窗口 mimic 残差均低于 0.001 rad。此选择仅解决**数值耦合精度**，不是证明真实连杆传动的刚度或非线性关系已被辨识；GPU 多环境运行成本也待测。若后续更长窗口残差持续超过 0.001 rad、硬件联动关系并非这些固定比例，或 1 ms 物理步长训练成本不可接受，则重新评估显式 16 变量模型。

### 三段各 150 帧（3 s）的扩展结果

新增 `04_stable_grasp_rotation/clip_002` 与 `05_multi_axis_two_rotations/clip_001` 的隔离 MJLab clip/index/recipe；原始 TopoRetarget 结果和 Wuji Task 不变。三段均用上述 1 ms 候选、零残差 Action；下列误差对齐到**实际下发**的参考帧。

| 片段 | 手笔有效接触帧 | 最大主动关节误差 | 最大笔位置误差 | 最大 mimic 残差 | 最深手笔 gap | 法向接触力峰值 | 驱动力峰值／限值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `04/clip_001` | 149/150 | 0.223 rad | **49.0 mm** | 0.000666 rad | **−3.765 mm** | 3.73 N | 22.6% |
| `04/clip_002` | 147/150 | 0.276 rad | **54.2 mm** | 0.000860 rad | **−5.037 mm** | 4.97 N | 28.0% |
| `05/clip_001` | 150/150 | 0.134 rad | **57.6 mm** | 0.000991 rad | **−2.644 mm** | 1.09 N | 33.0% |

三段所有帧状态有限，**没有驱动力限饱和**，但这并不表示抓笔成功。接触分布还出现明显变化：`04/clip_001` 的 `thumb_distal` 到第 113 步才首次接触笔（全窗 24 次），主要接触在 `index_middle`／`middle_middle`／`ring_*`；`05/clip_001` 中 `hand_base_link` 与笔出现 97 次接触记录，说明不能只用总接触帧数评价抓握拓扑。各 JSON 的每帧接触对、gap 和力可追溯；这里的“次数”是接触记录，不等于独立接触帧或稳定力闭合。

**时序分析。** `ManagerBasedRlEnv.step()` 的 Action 读取步前参考帧，随后 command 更新到下一帧；原第 39 节的步后对照把控制滞后和轨迹帧差混在一起。候选设置的首步主动关节误差按实际下发 frame 0 为 `0.0184 rad`，按步后显示的 frame 1 却为 `0.2051 rad`；笔位置相应为 `0.243 mm` vs `10.60 mm`。首 50 帧主动关节最大误差以步后帧计算为 `0.205 rad`，按实际下发帧为 `0.128 rad`；笔位置误差两种对照均约 25 mm。扩展到 150 帧，笔的 49–58 mm 误差与 2.6–5.0 mm 穿透无法由单帧时序差解释。当前 1 ms 配置解决了 mimic 漂移，**没有解决动态接触追踪**。

### 门槛与下一步

本轮只通过了“真实接触和驱动可测量、mimic 数值精度可控”门；**动态参考跟踪门不通过，P6 训练门继续关闭**。接下来优先在这三段的峰值帧检查笔几何、接触力与接触节段切换，再分离主动关节 PD 参数／参考速度、笔摩擦／质量及源轨迹物体加速度的影响；应建立 150 帧内可接受的笔误差、穿透和接触拓扑标准后再调 Task。当前数据仅排除了“估计驱动力限饱和是首要原因”，不能断定具体是驱动增益、摩擦、笔质量还是参考动力学不一致。所有对画面的判断继续留给用户人工视觉检查。

复现核心命令（额外片段需先生成隔离 clip/index/recipe；以下命令均使用 `wuji-mjlab` 的 pixi Python）：

```bash
cd /home/chenyc/codes/wuji-mjlab
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache
export TMPDIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip
export WARP_CACHE_PATH=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/warp
export TORCHINDUCTOR_CACHE_DIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/torch
export MPLCONFIGDIR=/home/chenyc/codes/toporetarget/output/p5_l20_clip/cache/matplotlib
.pixi/envs/default/bin/python /home/chenyc/codes/toporetarget/reports/p5_l20_clip_smoke.py \
  --group 04_stable_grasp_rotation --clip clip_002 --convert-only
.pixi/envs/default/bin/python /home/chenyc/codes/toporetarget/reports/p5_l20_clip_smoke.py \
  --group 05_multi_axis_two_rotations --clip clip_001 --convert-only
.pixi/envs/default/bin/python /home/chenyc/codes/toporetarget/reports/p5_l20_dynamics_audit.py \
  --steps 150 --physics-dt 0.001 --mimic-solref 0.002 \
  --group 04_stable_grasp_rotation --clip clip_001 \
  --output /home/chenyc/codes/toporetarget/output/p5_l20_clip/audit_04_001_150.json
```

长窗口请置于 tmux 后台运行；替换 `--group/--clip/--output` 可复现另两段。本轮未观看画面、未开始训练、未修改原 URDF/Mesh 或 Wuji 手配置。

## 41. P5 三段峰值、因素分离与 150 帧动力学验收门（2026-12-14）

### 验收标准先行

以下是本阶段的**暂行工程门槛**，并非厂商规格或转笔成功率证明。每段从真实事件 reset 开始运行 150 个 20 ms 控制步；笔位置误差必须相对**实际下发的参考帧**计算，P95 ≤5 mm 且最大 ≤10 mm（笔杆半径 7.45 mm）；任何手笔有效接触的最深 signed gap ≥−1 mm；离线 L20 的 2 mm 近接触候选指别相对真实仿真接触的召回 ≥90%，离线参考有 ≥2 指候选的帧中仿真 ≥2 指接触比例 ≥95%，非预期掌笔接触为 0 帧。另要求状态有限、16 驱动力限使用率 <95%、最大 mimic 残差 <0.001 rad。接触指别参考只是离线碰撞代理，**不是源 MANO 真值标签**；最终应再核对源接触节段和笔局部接触位置。5/10 mm 门槛基于笔尺寸与避免明显浮空的目标，待硬件和任务成功数据校准。笔姿态另行记录但暂不设硬门槛，因为笔的轴向／两端几何对称性与任务标记方向尚待确认。

### 峰值帧的数值检查

读取 `output/p5_l20_clip/replay_*.json` 的 MJWarp 有效约束接触、gap、法向力和笔局部接触坐标；`reports/p5_l20_peak_analysis.py` 从源 clip 差分物体速度／加速度。三段最深穿透在 `04/clip_001` 第 110 步：`middle_middle`↔笔杆，−3.765 mm、3.69 N，笔局部轴向 +9.8 mm；第 108 步同节段为法向力峰值 3.73 N。`04/clip_002` 第 102 步：`middle_middle`↔笔杆 −5.037 mm、4.94 N，轴向 +3.7 mm；第 100 步该节段力峰值 4.97 N。`05/clip_001` 第 20 步：`hand_base_link`↔`A_top` −2.644 mm、0.19 N，轴向 +89.1 mm；力峰值在第 76 步，为 `index_proximal`↔笔杆 1.09 N。前两段深穿透发生在笔杆中段，并非端盖几何突然切换；第三段掌部接触具有不同的拓扑风险。

笔位置误差峰值分别为第 141 步 49.01 mm、第 149 步 54.17 mm、第 98 步 57.62 mm。峰值邻近 ±3 步的接触节段见 `peak_analysis.json:nearby_segments`：第一段第 110 步前后持续为 `index_middle/middle_middle/ring_distal`，第 113 步才加入 `thumb_distal`；第二段第 102→103 步失去 `index_middle`，其余中指／无名指接触仍在；第三段第 19→20 步由食指近节加入掌部，随后第 23 步掌部又退出，而第 98 步的拇指远节接触只短暂出现。**接触记录数不等于稳定抓握或力闭合**。原 `pen250/collision.json` 对照 MJLab `pen_tracking.xml`：笔杆半径 7.45 mm、半长 89 mm、端盒中心 ±107 mm、半尺寸 9/9/18 mm；经契约旋转后圆柱轴及端盒长轴对齐为 1，盒中心误差约 `2.4e−17 m`，故未发现静态笔碰撞代理的尺度／坐标错误。该检查未证明每个时刻的接触物理正确。

三段源物体最大线加速度约 1.60／0.99／2.18 m/s²，最大角加速度约 173.1／84.7／121.9 rad/s²；第二段笔误差峰值时的角加速度仅约 9.6 rad/s²，不能把长期漂移归因于某一帧高加速度。保存轨迹的笔完整姿态差 P95 分别约 127.4°／115.6°／179.7°；它们提示位置以外也存在明显分歧，但笔对称性与姿态契约要进一步核对，暂不用于本门判定。

### 同窗单因素对照与判定

除注明的片段外，均为 `04/clip_001` 150 帧；只改一项，其他设置相同。前馈是给笔施加诊断性 `m·a`，full 再施加 `I·α+ω×Iω`，**没有抵消重力**，不代表可部署控制器。

| 对照 | 笔位置 P95 / max | 最深 gap | 接触帧 | 拇指远节接触帧 | 掌部接触帧 | 驱动力限峰值 |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 44.96 / 49.01 mm | −3.77 mm | 149/150 | 24 | 0 | 22.6% |
| `kp,kv ×3` | 133.38 / 165.47 mm | −4.82 mm | 130/150 | 0 | 3 | 47.0% |
| 参考目标提前 1 帧 | 43.48 / 45.93 mm | −3.69 mm | 149/150 | 7 | 0 | 22.4% |
| 笔摩擦 ×2 | 72.83 / 74.79 mm | −14.25 mm | 150/150 | 39 | 36 | 22.9% |
| 笔质量 ×2（51 g） | 43.94 / 44.64 mm | −2.91 mm | 149/150 | 2 | 4 | 47.4% |
| 仅线加速度前馈 | 48.44 / 51.05 mm | −4.30 mm | 148/150 | 7 | 19 | 36.2% |
| 线＋角加速度前馈 | 50.27 / 51.40 mm | −3.33 mm | 148/150 | 0 | 0 | 22.3% |

同样的 full 前馈用于另两段：`04/clip_002` P95/max 为 47.88/51.31 mm、最深 −5.03 mm、接触 147/150、掌部 3 帧；`05/clip_001` 为 263.45/268.99 mm、最深 −9.73 mm、接触 96/150、掌部 77 帧。后者比基线明显恶化。该因素实验没有覆盖 PD 的独立 `kp`/`kv` 扫描，也未测硬件真实电机响应；只能说明当前几种单项改动不能同时改善轨迹和接触拓扑。特别是提前一帧与质量加倍虽略降位置误差，却使拇指接触明显减少；**不采纳为 Task 默认值**。三段基线笔位置 P95 为 44.96／50.24／56.35 mm，max 为 49.01／54.17／57.62 mm，最深 gap 为 −3.77／−5.04／−2.64 mm，均未过误差和穿透门。相对离线 L20 近接触指别召回约 90.5%／80.3%／57.6%，参考 ≥2 指帧的真实 ≥2 指比例约 96.0%／89.6%／76.8%，掌笔接触 0／4／96 帧；第一段仅接触代理指标通过，整体三段均不通过。mimic 均 <0.001 rad，驱动力峰值 22.6%／28.0%／33.0%，无饱和；因此目前不以提高 equality 刚度或驱动力限作为解决笔漂移的首要 Task 修改。

**决策。** 保持当前 L20 Task 参数与 P6 训练门关闭。下一轮先核对笔姿态／参考速度和源接触的时序、节段、笔局部坐标，尤其 `05` 的掌部接触；再做能同时保持拇指与多指接触的控制和接触物理校准。此轮未修改 Task 默认参数，未训练，未观看画面。

### 用户人工可视化

`reports/view_p5_l20_dynamics.py` 已对三段保存轨迹各做 `--dry-run`：`nq=35, nmocap=44`，FK 与几何编译通过，未打开 viewer。橙色实际笔、透明青色参考笔、黄色参考 L20 link 点、蓝色重基后的源 MANO 21 点。下例从第一段最深穿透第 110 步播放到第 150 步；将轨迹名与 `--start` 换为 `replay_04_002.npz`／`102` 或 `replay_05_001.npz`／`20` 可核对另两段。关闭窗口结束；只需看单帧时删除 `--end 150`。

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  /home/chenyc/.conda/envs/toporetarget/bin/python reports/view_p5_l20_dynamics.py \
  --trajectory output/p5_l20_clip/replay_04_001.npz --start 110 --end 150
```

数值源：`output/p5_l20_clip/{replay_*,factor_*}.json`、`peak_analysis.json`；本轮只新增／更新 TopoRetarget `reports/` 分析脚本和本报告，及工作区内 `output/` 结果。两个仓库已有其他未提交改动保留，不提交 commit。

## 42. 两支笔的来源与回放范围复核（2026-12-14）

用户人工观察到橙色实际笔在转、透明青色参考笔似乎停住，而且接触节段不同。数值复核结论如下。

1. **来源一致，状态不同。** `reports/p5_l20_clip_smoke.py:build_clip()` 从同一份 L20 诊断侧车的 `object_pose_w` 建立 MJLab clip；`source_to_capture_rotation` 只右乘固定的笔局部坐标变换。对三段全长逐帧检查，clip 与侧车物体中心位置误差均为 0，姿态换算误差最大 <`5e−6°`。`reports/p5_l20_dynamics_audit.py:pen_target()` 再用固定腕重基后的 `wrist_pose_w × object_pose` 得到青色目标；保存的青色 pose 由同源 clip 和手掌 pose 重建，三段前 151 帧最大中心误差 <`9e−8 m`、姿态误差 <`3.1e−5°`。橙色 pose 则是这份目标初始化、随后自由动力学推进的实际笔；第 0 帧两者完全重合，之后因接触力和重力而分离。两支笔接触的手指不同是当前动力学追踪失败的实际现象，不能用 viewer 中青色目标与手指接触来推断真实接触。
2. **青色笔并未数值冻结。** 三段保存轨迹的 `frame_ids` 都是连续的 0..150，151 帧有 151 个不同索引，青色姿态每步都有非零增量。原 clip 分别有 493／439／495 帧，而目前的动力学回放只运行了前 150 步、保存 0..150 帧。前述可视化命令从第 110 步播放到 150，仅覆盖 0.8 s；确实在完整转笔动作结束前被截断。原 viewer 到终点会自动循环到起点，也容易造成“卡住／跳回”的印象。现改为默认**停在末帧**，仅显式 `--loop` 才循环，并打印保存帧数与源片段总帧数。此修改仅涉及诊断 viewer，不改 Task 或回放数据。
3. **几何渲染坐标数值正确。** `view_p5_l20_dynamics.py:add_pen()` 对橙、青两支笔使用完全相同的圆柱与端盒尺寸、局部位置和 +X 长轴约定，仅颜色和透明度不同。通过 `mj_forward` 对三段第 0、1、20、110、150 帧检查：两支笔的编译后 body 世界中心与保存 pose 的误差均为 0；两支笔杆的世界长轴与各自 body +X 的内积绝对值均为 1（浮点精度内）。第 0 帧两支笔重叠；之后两个 pose 确实分离。该数值检查不能代替用户对透明效果的视觉确认，但未发现笔位置、轴向或帧索引的 viewer 映射错误。

可用第 0 帧开始观察目前**仅 3 秒**的动态窗口；若要核对完整源动作，须另行运行完整长度的动力学回放，不能把 150 帧回放当作全长片段。当前 `p5_l20_dynamics_audit.py` 明确限制 1..150 步，本次未扩展，P6 训练门保持关闭。

## 43. 笔长轴带符号角速度与接触力矩复核（2026-12-14）

**定义。** 笔局部 +X 是第 38、42 节确认的长轴。逐步用相邻四元数的最短旋转差计算世界角速度，再分别投影到该支笔上一步的世界 +X 轴：`ω_axial = log(R_t R_(t−1)^−1) · (R_(t−1) e_x) / 0.02 s`。青色和橙色各用自己的 +X；这测的是**绕笔自身长轴的扭转**，不是笔绕手指的轨道旋转。即使两笔 +X 已反向，该定义仍分别遵从各自标记端的方向。有效反向步定义为两者乘积 <0 且各自绝对值 >0.2 rad/s；另把连续 ≥5 步称为持续反向，以避开单帧低速噪声。方向和角速度均来自 `replay_*.npz` 保存姿态，没有看画面。

新增 `reports/p5_l20_spin_direction_audit.py`，在相同 L20 Task、1 ms 物理步长、20 个子步／控制步、零残差动作中重放三段各 150 步。它按 MJWarp 锥约束行解码法向与摩擦力，在世界系计算**作用在笔上的力**，将 `r×F + 接触直接力矩` 投影到笔 +X，并对每个 20 ms 控制周期的 20 个 1 ms 子步逐节段平均。此为接触约束力矩，不包括非接触外力或转动惯量耦合；净力矩和瞬时角速度不必同号。输出为 `output/p5_l20_clip/spin_substep_{04_001,04_002,05_001}.json`，`spin_substep_batch.exit=0`。重跑结果的两支笔角速度与原回放逐步**完全一致**。曾尝试调用 MJWarp 的 `contact_force()` CUDA helper，在当前 CPU 场景遇到 CUDA illegal memory access；改为根据其 `_decode_pyramid` 公式在 host 解码，没有修改 MJLab 或 MuJoCo 源码。记录的法向力与前一轮接触审计一致。

| 片段 | 150 步内有效反向步数 | 第一次有效反向 | 第一次连续 ≥5 步反向 | 150 步轴向有符号转角：橙／青 |
|---|---:|---|---|---:|
| `04/clip_001` | 42 | 第 6 步 | 第 69–76 步；另有 81–88、108–117 | +46.0°／+29.9° |
| `04/clip_002` | 40 | 第 13 步 | 第 44–50 步；另有 92–104 | −126.0°／−45.5° |
| `05/clip_001` | 38 | 第 2 步 | 第 99–103 步；另有第 22–25 步的 4 步反向 | +286.7°／+41.6° |

**关键结论：三段在 150 步的笔自身长轴净扭转符号均相同，并非整个窗口持续反向。** 用户看到的反向视觉运动可能同时包含笔绕手指的轨道旋转、瞬时扭转方向和轴向朝向变化；上述轴向指标不能代替轨道旋转判断。两笔 +X 世界轴的点积首次小于 0 分别在第 111／86／77 帧，之后仅用“世界视角的顺／逆时针”比较也容易混淆端点方向。

**第一段。** 第 3–4 步橙色轴向速度从 −10.05 到 −16.89 rad/s，主要是 `middle_middle` 负向接触力矩；第 5 步 `ring_distal` 子步平均 +0.804 mN·m，第 6 步 `ring_distal` +1.075、`index_distal` +0.233 mN·m，橙色由 −13.99 翻至 +14.86 rad/s，而青色仍为 −0.47 rad/s：这是最早的明确动力学反向突变。较持续的第 69–76 步，橙色约 −0.4 至 −0.5 rad/s、青色为正；第 69 步 `ring_middle` −0.397、`middle_middle` +0.295、`index_middle` +0.100 mN·m，强烈相消，净值约 −0.001 mN·m。第 107–110 步 `ring_distal` 约 −3.6 至 −4.0 mN·m，对抗 `middle_middle` 约 +3.1 至 +4.1 mN·m，橙色再次转负、青色为正；这组接触也对应前述中指深穿透。不能把净值接近零误读为没有显著接触力矩。

**第二段。** 第 13 步首次反向是青色轴向速度短暂变为 +1.20 rad/s，橙色保持 −0.71 rad/s；附近主要为 `middle_middle` 正向与 `ring_middle/index_middle` 负向力矩相消，**不能归因为橙色笔反向启动**。第 38–40 步橙色由 −7.03→−1.53→+0.72 rad/s，`ring_proximal` 子步均值约 +1.10／+1.28／+0.77 mN·m，对抗 `middle_proximal` −0.63／−1.12／−0.70 mN·m；参考在第 39–40 步本身也由正转负。首次持续反向第 44–50 步，橙色为正、青色为负；第 44 步 `ring_proximal` +1.104、`middle_proximal` −0.664、`index_middle` −0.430 mN·m。第 92–104 步另一段持续反向，`index_middle` 第 92 步 +6.812 mN·m 对抗 `middle_middle` −4.540 和 `middle_proximal` −1.924 mN·m；第 92 步橙色 +0.21、青色 −1.29 rad/s。此时两笔长轴已明显错向，第 92 帧长轴点积约 −0.10，不能把两者的自身轴向符号直接解释成同一世界轴上的顺逆转。

**第三段。** 第 1–2 步橙色轴向速度 +2.46/+4.68 rad/s、青色 −0.17/−0.64；`index_middle` 正向力矩约 +1.00/+0.90 mN·m，对抗 `thumb_distal` −0.78/−0.69，产生最早短暂反向。更明显的动力学翻向发生在第 19–22 步：第 19 步 `index_proximal` −0.650 mN·m；第 20 步新增 `hand_base_link`↔笔端接触，其子步平均 −0.961 mN·m，橙色轴向速度从第 19 步 +32.70 降至第 20 步 +19.27；第 21 步掌部 −0.584 mN·m，速度降至 +4.44；第 22 步掌部 −0.249 mN·m，速度变为 −0.28，青色仍 +0.73。第 23–24 步掌部退出、`index_proximal` 继续给负向力矩，橙色约 −2.98／−6.05，青色约 +2.38／+1.48。故这一段的**早期实质反向与掌部撞笔及食指近节接触转移相符**；第 99–103 步还有另一段 ≥5 步反向，但此时两笔长轴已反向（第 99 帧点积约 −0.32），应谨慎解释其视觉方向。

**因果边界与决策。** 子步平均力矩给出了哪些接触提供了正／负转矩和速度翻向的时间先后，足以排除“青色参考被冻结造成假反向”；仍不能单凭这些数据断言某个节段是唯一原因，因为同一子步多接触互相抵消，角动量还受转动惯量耦合和初始速度影响。尤其第二段第 13 步是**参考**自己换向。当前不据此改 Task 或接触过滤；如要验收真正的转笔方向，下一门应另外定义笔中心绕手指／掌心的带符号轨道角速度及笔两端标记朝向，而不是只看长轴自旋。

## 44. 笔中心轨道角速度与两端朝向的逐帧契约（2026-12-15）

**坐标、锚点和符号。** 对每支笔分别取其中心 `p(t)` 和对应手部锚点 `a(t)`。掌心锚点定义为 L20 食指／中指／无名指／小指四个 `*_metacarpals` body 原点的 FK 均值；当前模型零位的手掌局部坐标约 `(-0.03136, 0.00570, 0.15818) m`。五个手指锚点使用 XML 的 `thumb_tip`、`index_tip`、`middle_tip`、`ring_tip`、`pinky_tip` site，而非视觉 mesh 表面最近点。橙色锚点由保存的实际 21 关节状态 FK，青色锚点由同一帧 clip 的参考 21 关节状态 FK；两者共享保存的固定腕 `hand_base_link` pose。将 `p−a` 变换到该手掌根坐标，取局部 YZ 投影 `u=(r_y,r_z)`。相邻帧的带符号轨道角速度定义为

`ω_orbit(t;a) = atan2(u_(t−1),y·u_t,z − u_(t−1),z·u_t,y, u_(t−1)·u_t) / 0.02 s`。

正号遵从手掌局部 **+X** 的右手定则；零位四指横向 `index→pinky` 与掌根到中指基部的叉积与 +X 的点积约 `0.978`，所以 +X 是可复算的掌平面定向法线，但未经视觉或厂商证据标为“掌侧法线”。在手掌坐标计算会消除手整体平移与旋转，锚点运动仍会计入笔相对手指的轨道变化。任一相邻帧的投影半径 <10 mm 时指标为 `null`，避免接近旋转中心时角速度发散。两支笔只在**共同有效**步比较／积分；反向步仍用双方 `|ω|>0.2 rad/s` 且乘积 <0，连续 ≥5 步单独报告。这个指标描述笔中心绕指定锚点的运动，**不是**抓取成功、接触力或自旋力矩。

**两端标记朝向。** MJLab 笔体局部 +X 指向 `A_top`，−X 指向 `A_bottom`。对实际／参考各自姿态 `R`，在世界系定义 `d_top=R·e_x`、`d_bottom=−d_top`，端盒中心为 `p±0.107 d_top m`，外端面中心为 `p±0.125 d_top m`。用手掌根旋转逆变换得到 `d_top^palm`；其掌平面方位角为 `atan2(d_y,d_z)`，仰角为 `atan2(d_x,sqrt(d_y²+d_z²))`。当 `sqrt(d_y²+d_z²)<0.05` 时方位角无意义，输出 `null`。同时记录 `R·e_y` 作为虚拟径向朝向，可与两端纹理的滚转方向配合，但**尚未核对纹理图案与真实笔端印刷标记的相位**，不可把该虚拟 +Y 当作厂商标记方向。实际与参考端轴点积 `<0` 表示两个有标记的笔端已朝反向，不等于笔中心轨道角速度反向。

新增只读 `reports/p5_l20_orbit_marker_audit.py`，从三段已保存的 151 帧轨迹及对应原 clip FK 计算；输出 `output/p5_l20_clip/orbit_marker_{04_001,04_002,05_001}.json`，包含每步六种锚点的实际／参考角速度、有效半径、锚点世界坐标及两端位置／方向。简要结果如下（净角只在共同有效步上积分；跨不同锚点不可比较绝对数值）：

| 片段 | 掌心轨道有效步 | 橙／青掌心净轨道角 | 掌心反向步；连续 ≥5 步区间 | 两笔有标记长轴首次反向帧 |
|---|---:|---:|---|---:|
| `04/clip_001` | 150 | −1.7°／−27.9° | 9；无 | 111 |
| `04/clip_002` | 150 | −11.3°／−13.5° | 4；无 | 86 |
| `05/clip_001` | 150 | +44.9°／−7.2° | 24；15–21、80–84、98–103 | 77 |

可见前两段相对**掌心**的净轨道方向相同，而第三段相反；这与第 43 节“笔自身长轴自旋净方向三段均同号”并不矛盾，两个量描述不同运动。手指局部轨道另有差异：`04/clip_001` 相对中指尖在共同有效 92 步上为 +15.0°／+113.2°，第 94–105 与 107–118 步持续反向；`05/clip_001` 相对食指尖 150 步为 −6.8°／+7.0°，第 15–21 步持续反向。`05` 相对拇指尖仅 77 步共同有效，不能把其累计角与全窗掌心结果等量比较。上述结果仅限当前 150 帧，不外推至完整 439–495 帧 clip。

**验证与复现。** 合成固定手／笔、笔中心在掌 YZ 平面绕 +X 正转 90° 的测试返回正 `π/2÷0.02 rad/s`；笔端盒中心间距返回 0.214 m。三段生成的 JSON 可严格解析，第 0 帧橙／青端盒中心误差 ≤`5e−9 m`，长轴首次反向帧与第 43 节独立姿态计算一致。无渲染、未观看画面、未改变 Task 或原始资产。复现一段：

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  /home/chenyc/.conda/envs/toporetarget/bin/python reports/p5_l20_orbit_marker_audit.py \
  --trajectory output/p5_l20_clip/replay_04_001.npz \
  --output output/p5_l20_clip/orbit_marker_04_001.json
```

下一门若要把“绕某根接触手指转笔”作为任务指标，应先用逐子步接触节段确定当时的枢轴，并设置接触切换滞后与无接触帧策略；不能机械地选最近指尖作为枢轴。

## 45. `05/clip_001` 第 19–25 步：首速、掌部触笔与转向时序（2026-12-15）

新增只读诊断 `reports/p5_l20_early_contact_timing.py`，单环境 CPU、无渲染，沿用第 43 节的 L20 Task 与 MJWarp 接触力解码，重放前 25 个 20 ms 控制步；在第 17–25 步保存每个 1 ms 物理子步的实际笔轴向角速度、接触节段、笔 geom、法向力、signed gap 和轴向接触力矩。基线结果在 `output/p5_l20_clip/early_contact_05_001.json`，退出码 0。以下时间从 reset 完成后计时；第 1 控制步包含 1–20 ms，第 20 步包含 381–400 ms。

**初始速度与命令保持。** 第 0 帧笔 pose 与目标完全一致。clip 第 0 帧由相邻 pose 差分得到的世界线速度约 `(0.0892,−0.1322,−0.0400) m/s`、角速度 `(0.1350,0.4441,0.0860) rad/s`；但 reset 后实际自由关节 `qvel` 六维全零，`root_link_vel_w` 也全零。这不是派生速度缓存假象。事件函数 `mdp.events.apply_reference_state()` 确实向笔写入 `motion.object_linvel_w/angvel_w`，但 `SingleHandTrackingCommand._hold_first_frame()` 在事件时设置 `time_steps=-1`，`_current_velocity()` 对保持帧返回零，因此事件后所写 `qvel` 就是零。`env.reset()` 随后 `command_manager.compute(dt=0)` 令索引到 0，读取到的源速度变为上述非零值，已经写入的实际速度仍为零。该 20 ms 保持用于稳定首帧、不是随机扰动；它构成**参考速度与仿真初速的时序差**，需要在后续控制契约中明确。

**按 1 ms 的接触时序。** 食指中节与拇指远节从第 1 步第 1 子步已有接触；无名指远节于 48 ms 加入。第 17–18 步主要为 `index_middle`↔笔杆，橙色笔轴向平均速度约 +25.4／+33.1 rad/s，远大于这两步参考的量级。食指近节 `index_proximal` 于第 **19 步第 4 子步，364 ms** 首次碰笔杆；当步子步平均轴向力矩约 **−0.548 mN·m**，`index_middle` 接触在第 8 子步后退出。掌根 `hand_base_link` 于第 **20 步第 8 子步，388 ms** 首次接触笔的 `A_top` 端盒，较食指近节切换晚 **24 ms**；初次掌部接触法向力约 0.489 N、gap −0.267 mm、轴向力矩约 **−2.165 mN·m**。第 20 步掌部接触覆盖第 8–20 子步，最深约 −2.598 mm，20 子步平均轴向力矩约 −0.949 mN·m。第 21 步掌部持续 20/20 子步，最深约 −2.712 mm、平均 −0.582 mN·m。第 22 步掌部仍持续，笔轴向瞬时角速度在第 9 子步约 +0.29 rad/s、第 **10 子步（430 ms）变为 −0.04 rad/s**；此时 `hand_base_link`↔`A_top` 的力矩约 −0.329 mN·m，食指近节在第 8 子步后暂退。第 23 步掌部只有前 16 子步且法向约束力已归零，食指近节继续负向作用；第 24 步掌部不再接触。

| 控制步末 | 实际笔轴向角速度 | 笔中心误差（相对步后参考） | 关键状态 |
|---|---:|---:|---|
| 17 | +25.40 rad/s | 28.22 mm | `index_middle` 接触 |
| 18 | +33.06 rad/s | 35.18 mm | `index_middle` 接触 |
| 19 | +32.70 rad/s | 40.14 mm | `index_proximal` 于 364 ms 加入 |
| 20 | +19.27 rad/s | 41.37 mm | 掌部于 388 ms 接触 `A_top` |
| 21 | +4.44 rad/s | 40.80 mm | 掌部持续减速 |
| 22 | −0.28 rad/s | 41.75 mm | 430 ms 轴向瞬时速度过零 |
| 23 | −2.98 rad/s | 41.87 mm | 掌部力消退，食指近节继续接触 |
| 24 | −6.05 rad/s | 41.54 mm | 掌部已退出 |
| 25 | −5.15 rad/s | 42.25 mm | 食指／无名指近节接触 |

因此掌部撞笔是**局部减速与翻向的直接时间相关事件**，但不是此前轨迹漂移的起点：在它出现前的第 19 步，笔中心已偏离约 40 mm，轴向速度达 +32.7 rad/s；掌部触笔很可能是已漂移轨迹与手掌相遇的后果，并进一步改变方向。不能只删除掌部碰撞就认为任务已修复。

**隔离首速的反事实检查。** 同一 Task、随机种子与参考时序下，仅在 `env.reset()` 后一次性把笔自由关节速度改为源第 0 帧非零速度，其他设置不变；结果在 `early_contact_05_001_source_velocity.json`，退出码 0。这是诊断性注入，**并非可部署的 Task 修改**。食指近节首次接触提前到 344 ms，掌部首次触 `A_top` 提前到 **367 ms**；第 17／19／25 步笔中心误差约 **34.97／41.01／52.57 mm**，对比基线 **28.22／40.14／42.25 mm**。第 25 步橙色轴向角速度仍为正约 +10.91 rad/s，虽然没有在同一时刻翻负，但掌部接触没有消除，位置误差还扩大。单独把初速写成源值既不能恢复参考接触时序，也不能通过第 41 节误差门；首速差是需要处理的时序约定，**不是已证实的唯一根因**。

下一步优先审计第 1–18 步食指／拇指接触力矩与参考笔轨道速度的分叉，尤其第 17 步之前角速度已升到二十余 rad/s；然后再设计首帧速度与保持策略的成对变更。当前不改 L20 Task 参数、不触碰 Wuji 配置、不训练。

## 46. `05/clip_001` 第 1–18 步分叉与首速／保持配对方案（2026-12-15）

**数值方法与同窗依据。** 把 `reports/p5_l20_early_contact_timing.py` 的详细窗口扩至第 1–25 步，保存 500 个 1 ms 物理子步的接触对、法向力、轴向力矩和实际笔轴向速度；基线在 `output/p5_l20_clip/early_contact_05_001_full_substeps.json`。参考／实际笔绕 L20 掌心的带符号轨道速度取第 44 节 `orbit_marker_05_001.json` 中逐 20 ms 值，同一步末帧对齐。第 43 节 `spin_substep_05_001.json` 的四元数差分角速度也与本次回放逐步一致。所有实验单环境、CPU、无渲染、无训练。

| 步 | 橙／青笔自身长轴角速度 | 橙／青绕掌心轨道角速度 | 笔中心误差* | 实际接触与子步平均轴向力矩 |
|---|---:|---:|---:|---|
| 1 | +2.46／−0.17 rad/s | −0.75／−2.29 rad/s | 2.6 mm | `index_middle` +1.004、`thumb_distal` −0.789 mN·m；均覆盖 20/20 子步 |
| 3 | +10.97／+0.26 | −1.44／−1.03 | 5.1 mm | 食指中节 +0.459、拇指远节 −1.435、无名指远节 +1.134 mN·m |
| 10 | −2.34／−0.16 | −0.19／−0.48 | 10.1 mm | 拇指远节 −1.052 与食指中节 +0.428 mN·m |
| 13 | +0.17／0.00 | −0.37／−1.18 | 13.2 mm | 拇指远节仅 13/20 子步，−0.720 mN·m |
| 14 | +3.50／−0.32 | **+0.10／−1.16** | 15.1 mm | 拇指远节仅 3/20 子步，−0.097；食指中节 +0.312 mN·m |
| 15 | +10.91／+1.13 | **+0.84／−1.24** | 18.2 mm | 拇指远节 0/20；食指中节 20/20，+0.391 mN·m |
| 16 | +18.42／−0.10 | +1.70／−1.10 | 22.9 mm | 仅食指中节持续 +0.348 mN·m |
| 17 | +25.40／+0.35 | +2.59／−0.99 | 28.2 mm | 仅食指中节持续 +0.393 mN·m |
| 18 | +33.06／+0.92 | +3.28／−1.45 | 35.2 mm | 食指中节 16/20 子步，+0.416 mN·m |

*相对步后参考，命令实际下发帧比步后帧早一帧；此处为显示轨道速度时序而采用相同的步后参考。第 40–41 节的正式笔误差门仍应按实际下发帧计算。

**分叉判定。** 第 1 步实际笔自身长轴角速度已有 +2.46 rad/s，参考为 −0.17；食指中节的正向力矩被拇指远节部分抵消。第 10 步位置误差已越过暂行 10 mm 峰值门槛，说明问题早于掌部触笔。最清晰的**绕掌心轨道方向分叉**在第 14–15 步：拇指远节从第 13 步的 13/20 子步降至第 14 步 3/20、第 15 步 0/20，而食指中节维持 20/20 并继续给正向轴向力矩；实际轨道角速度由负转正，参考仍为负。离线 L20 `link_object_contact` 近接触候选在源帧 0–18 均包含 `thumb_distal`，第 11–18 帧甚至只列拇指远节；它是离线 2 mm margin 代理，**不是源 MANO 接触真值**，但与真实动力学失去拇指接触的差异明确。轴向力矩与掌心轨道角速度是不同轴上的量，不能把 +0.391 mN·m 直接当作轨道加速度方程；这里只依据接触消失、力矩变化、轨道反号和误差增长的时间顺序提出高可信机制。第 19 步食指近节切换和第 20 步掌部撞笔均发生在该分叉之后。

**成对更改候选 A：源初速 + 无保持但锁住 reset 帧。** 单纯在现有保持策略后补写第 0 帧源速度，虽把初速写对，却使掌部接触提前到 367 ms（第 45 节）。本轮还做了更严格的**配对诊断**：仅在独立脚本内令 `first_frame_hold_prob=0`，同时让 reset 的 `CommandManager.compute(dt=0)` 不推进刚写入的 frame 0；正常控制步仍每步推进一次。这样事件真正写入源第 0 帧线／角速度，reset 后 `qvel` 与源值一致，首步 Action 仍读 frame 0，步后 frame 1，避免“关保持却把参考提前一帧”。结果在 `early_contact_05_001_paired.json`，退出码 0：第 14 步拇指接触已为 0/20，笔误差 **18.7 mm**（基线 15.1）；第 17／18 步误差 **36.8／39.5 mm**（基线 28.2／35.2）；食指近节首次接触提前到 336 ms，掌部触端盖提前到 **378 ms**（基线 388）。**候选 A 在这个窗口不通过，不应改为 Task 默认值。** 这也表明零初速不是失去拇指接触和过快转笔的唯一原因。

**成对更改候选 B：真正的物理预备段 + 一致的零速参考。** 如果需要首帧稳定，建议把“保持”定义为真实仿真时间：先在 frame 0 保持关节目标与笔参考 pose **至少一个完整 20 ms 控制周期**，源参考速度字段在此段为零，实际笔也以零速开始；不要只用负 `time_steps` 在 reset 内锁索引。预备段结束后，关节／笔参考位置与速度用同一时间重参数化连续接入原 clip（例如 2–3 个控制周期的三次 Hermite 速度过渡），再从重参数化后的统一时间索引下发 Action、Reward 和诊断参考。笔仍保持自由动力学，不能在预备段结束时强行 teleport 或注入速度来制造好结果。**此候选尚未实现或测试。** 前置检查是预备段内实际笔是否因接触和重力已偏离 >1 mm；若是，先修复初态接触或重定向，不应靠延长保持掩盖。验收仍用同一 25／150 步窗口：第 14–18 步保住拇指远节接触，实际掌心轨道方向与参考一致，笔位置误差、穿透、掌部接触时刻和第 41 节拓扑门均不恶化；并保持 reset 后 `qvel`、参考速度与 Action 帧索引自洽。

**优先顺序。** 当前应先查为什么第 11–15 步动力学拇指远节脱离离线近接触目标，包括手指 PD 跟踪、局部接触几何和笔杆摩擦／质量的联合影响；首帧速度与保持方案应随此问题一同评估。未经这道接触门，不采纳候选 A，也不直接实施候选 B；P6 训练门保持关闭。本轮只更新独立诊断脚本和报告，未修改 Task、Wuji 配置、URDF 或 Mesh。

## 47. P5 动力学轨迹的 Viser 双手对比回放（2026-12-15）

新增 `reports/view_p5_l20_dynamics_viser.py`，只读取 `output/p5_l20_clip/replay_*.npz` 和对应 clip／侧车，不调用 MJLab step 或训练。单个 MuJoCo FK 模型包含两份相同的左 L20 solver hand：灰色实际手从保存的 21 关节状态读取，半透明绿色参考手从同一 `frame_ids` 的 clip `reference_qpos` 读取；两手共用保存的固定 `hand_base_link` pose。橙色实际笔与半透明青色参考笔使用完全相同的笔杆、两端盒几何，分别读取保存的实际／参考 pose；蓝色为重基后的源 MANO 21 关键点。实际／参考指尖 site 另以粉／绿色点显示。手表面采用**solver MJCF 的碰撞代理 mesh**，不是原始 URDF visual mesh 或真实外观。GUI 提供帧滑条、播放速度、循环及各层开关；默认到末帧停止。

**无画面验证。** 三段轨迹在 0／75／150 帧做 `--dry-run`，双手 FK、两笔 body pose 和所有指尖 site 均有限；两笔 body 世界中心与保存 pose 的位置误差 ≤`1e−7 m`。参考手 22 个 link 原点与已保存 `reference_link_pos_palm` 经手掌 pose 转世界后的最大误差分别为 `5.28e−8 / 3.46e−8 / 7.60e−8 m`。对 `05/clip_001` 的 `--smoke-server --port 0` 测试成功启动 Viser HTTP/WebSocket、创建全场景与 GUI、更新首末帧并退出，退出码 0；**未访问或观看画面**。当前保存回放仍仅 0..150 帧，源 clip 为 439–495 帧，viewer 会打印覆盖范围。

远端用 tmux 保持服务的示例（第三段，检查第 10–25 帧）：

```bash
cd /home/chenyc/codes/toporetarget
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache
export TMPDIR=$PWD/output/p5_l20_clip
tmux new-session -d -s p5_l20_viser \
  '/home/chenyc/.conda/envs/toporetarget/bin/python reports/view_p5_l20_dynamics_viser.py --trajectory output/p5_l20_clip/replay_05_001.npz --host 127.0.0.1 --port 8080 --start 10 --end 25'
```

在本机建立 SSH 端口转发 `ssh -L 8080:127.0.0.1:8080 chenyc@<远端主机>`，然后访问 `http://127.0.0.1:8080`。更换为 `replay_04_001.npz` 或 `replay_04_002.npz` 可检查另外两段；去掉 `--start/--end` 播放保存的完整 150 步窗口。服务日志／缓存由用户运行环境控制，应继续定向到允许的工作区内。本轮不改原 Task、URDF、Mesh 或训练配置。

## 48. 第三段早期掉笔与位置 PD 适用性（2026-12-15）

**用户视觉反馈。** `05_multi_axis_two_rotations/clip_001` 中拇指似乎先于中指、无名指移动，笔于第 10–25 帧掉向掌心，任务失败。以下判断仅用无渲染数值重放，未查看画面。

**数值证据。** 只读脚本 `reports/p5_l20_joint_tracking_audit.py` 重放前 25 步，输出 `output/p5_l20_clip/joint_tracking_05_001_25.json`。第 13–18 步拇指指尖相对参考偏差约 9.8、9.9、10.6、12.6、14.6、16.1 mm；中指约 1–2 mm、无名指约 2–4 mm。拇指 CMC roll／pitch／yaw 是主要关节误差来源，主动关节最大误差约 0.07–0.076 rad。第 17 步实际／参考拇指指尖速度约 0.17／0.06 m/s，中指实际约 0.04 m/s，无名指约 0.03 m/s。源参考的拇指本来较快，但实际约为参考的 2.8 倍。第 17／18 步拇指驱动力限使用率峰值仅约 22.4%／24.1%，没有饱和。现有 16 路位置执行器估计 `kp=1 N·m/rad`、`kv=0.03 N·m·s/rad`；零残差命令没有显式参考速度、加速度或接触力目标。此前统一将 `kp,kv` 放大三倍曾恶化另一片段的笔误差，故不宜直接统一提高增益。

第 13–15 步真实拇指远节接触由第 13 步的约 13/20 子步降至 3/20、0/20；食指中节继续推笔。第 14 步实际笔绕掌心轨道速度转正，参考仍为负；第 18 步笔位置误差约 35 mm，第 20 步才碰掌。离线近接触候选在源帧 11–18 仍列拇指远节，表明动力学接触拓扑提前偏离。笔杆第 18 步轴向角速度约 +33.1 rad/s，不能把“看起来不转”解释为角速度为零；任务所需的绕掌心轨道方向确实错误。Viser 两笔已增加 A_top／A_bottom 端点和离轴 +Y 标记以便人工区分，dry-run 与服务器 smoke 均通过，未查看画面。

**判断。** 优先怀疑拇指 CMC 跟踪／局部接触失配与持续食指中节推力共同造成轨道反向；掌部碰笔是后果。当前只给位置目标的 PD 配置不足以可靠保持这段接触，但执行器未饱和，尚不能证明 PD 控制律本身不可用。碰撞面、摩擦、笔惯量、首帧速度与命令时序仍是待验证因素。

**下一阶段计划（本轮不改 Task 或训练）。**

1. 对第 11–18 步逐子步核对参考与实际拇指指腹—笔间隙、接触法线、相对法向／切向速度、接触点，以及 CMC 误差对指腹位移的贡献；同时核对食指中节接触力矩。定位首次失去拇指夹持的具体子步。
2. 核对该处碰撞几何、摩擦、笔质量／惯量、reset 速度和命令索引；针对查出的失配提出最小修正。用相同 25 步窗口比较，不以延长保持掩盖初态问题。
3. 若几何与时序可信，少量比较**逐指** PD、目标插值、有界参考速度前馈，并保留原参数对照。短窗门槛：第 14–18 步保住拇指接触，掌心轨道方向与参考一致，无提前掌部碰笔，笔误差／穿透不恶化。
4. 短窗通过后扩至 150 帧和另两段，按第 41 节笔误差、穿透及接触拓扑门验收。仍失败才考虑 L20 专属接触感知 RL：观测关节／笔 pose、速度与接触，动作是有界残差或力矩辅助，奖励覆盖轨道方向、两端朝向、期望接触和穿透。P6 训练门保持关闭。

下一阶段第一项任务是第 11–18 步局部指腹接触几何／法线／相对速度审计。本轮未改 Task、URDF、Mesh 或训练配置。

## 49. 第 11–18 步拇指—笔距离分解与短窗控制／物性对照（2026-12-15）

**方法与可复现数据。** 新增独立只读脚本 `reports/p5_l20_thumb_gap_audit.py`：在同一 L20 Task、同一 reset、零残差、1 ms 物理步下，将 MJWarp 的每子步 `qpos` 拷贝到 MuJoCo host `MjData`，用 `mj_geomDistance` 测 `robot/col_thumb_distal` 到 `object/*` 最近带符号距离。每步开始另构造“参考手＋参考笔”“参考手＋实际笔”“实际手＋参考笔”三种反事实 FK；这些混合状态是几何诊断，**并非可实现的动力学轨迹**。输出 `output/p5_l20_clip/thumb_gap_05_001.json`，160 个物理子步，退出码 0。最近点差分的相对法向速度只在非穿透、最近点连续时可作近似；接触法线与材料点切向滑移仍需下一轮更精确审计。

| 控制步末 | 参考手＋参考笔 gap | 实际手＋实际笔 gap | 参考手＋实际笔 gap | 实际手＋参考笔 gap |
|---:|---:|---:|---:|---:|
| 11 | −0.35 mm | −0.33 mm | +7.82 mm | −7.09 mm |
| 13 | −0.35 mm | 0.00 mm | +9.18 mm | −7.74 mm |
| 14 | −0.35 mm | +0.26 mm | +9.87 mm | −8.27 mm |
| 15 | −0.34 mm | +0.94 mm | +11.21 mm | −9.53 mm |
| 17 | −0.33 mm | +5.15 mm | +16.02 mm | −12.71 mm |
| 18 | −0.31 mm | +10.60 mm | +20.92 mm | −11.64 mm |

第 11 步实际笔相对当前参考已有约 11.5 mm 中心位置误差（第 1、5、10 步为约 2.6、7.5、10.1 mm）；参考手放在实际笔旁会明显离开笔，而实际手反而朝偏移笔追近。故不能仅把第 15 步脱离归因于“拇指比其他手指动得快”：**笔轨迹的早期漂移先于接触丢失，手指跟踪误差与笔漂移共同决定最终 gap**。参考对本笔碰撞代理约 −0.3 mm 的轻微穿透是局部目标；它没有要求数毫米深穿透。第 14–18 步实际最近点分离速度中位数由约 +0.018 增至 +0.284 m/s；因最近点会切换，这些是几何差分速度，不能解释为严格的接触点滑移速度。

**单因素、无训练对照。** 在同一 25 步窗口运行 `reports/p5_l20_dynamics_audit.py`，只改一个诊断参数；逐指 PD 倍率只在脚本的临时 MjSpec 上生效，未写入 Task。输出 `output/p5_l20_clip/short_*.json`，各退出码 0。表内笔误差相对步后参考；正式验收另用实际下发参考。

| 扰动 | 第 18 步笔位置误差 | 第 25 步笔位置误差 | 接触拓扑结果 |
|---|---:|---:|---|
| 原参数 | 35.2 mm | 42.3 mm | 第 15 步起无拇指远节；第 20 步掌部触笔 |
| Action 提前 1 帧 | 55.0 mm | 60.7 mm | 第 13 步已掌部触笔，明显恶化 |
| 笔摩擦各分量 ×1.2 | 26.1 mm | 43.0 mm | 第 14 步失拇指，第 25 步无改善 |
| 笔摩擦各分量 ×1.5 | 13.6 mm | 18.0 mm | 前 25 步保住拇指远节、食指中节和无名指接触 |
| 笔质量 0.0255→0.0204 kg | 25.6 mm | 46.9 mm | 第 14 步左右失拇指，后段恶化 |
| 仅拇指 `kv×2` | 55.8 mm | 60.4 mm | 早期落掌，明显恶化 |
| 仅拇指 `kp×1.5` | 55.3 mm | 60.2 mm | 早期落掌，明显恶化 |

这些离散接触系统对参数敏感；单个倍率改善不能单独证明真实材料摩擦就是该值，也不能推出增益方向的全局单调性。Task 的笔模型来自 `wuji_mjlab/assets/objects/aruco_pen250/xmls/pen_tracking.xml`，笔杆为半径 7.45 mm、半长 89 mm 的圆柱，两端是盒；L20 Task 默认 `pen_mass_kg=0.0255`，`pen_friction_scale=1.0`。接触材料参数没有硬件标定。第 46 节已排除“直接补源初速／取消保持”作为单独修复。

**150 帧复验与决策。** 笔摩擦 ×1.5 在同一第三段重放 150 步：前 25 步保住拇指接触，第 50 步仍有拇指远节；第 100／150 步已变成掌部、食指近节等接触。相对实际下发参考的最大／P95 笔位置误差约 **59.0／57.1 mm**，最深手笔穿透 **−5.06 mm**；基线约 **57.6／56.4 mm**、**−2.64 mm**。不满足第 41 节 ≤10／5 mm 和 ≥−1 mm 门槛，**不得把摩擦 ×1.5 作为默认 Task 参数**，也不进入另两段验收或 P6 训练。诊断提示切向接触条件影响早期稳定性，但长期笔动力学与源参考仍不一致。因短窗与长窗均未过门，本轮停止参数对照，不进行大范围搜索。

**下一项具体工作。** 在第 1–18 步，优先测量拇指远节、食指中节、无名指与笔的接触法向／切向相对材料点速度、摩擦锥使用率及每子步接触冲量；核查笔圆柱／端盖与 L20 指腹 mesh 的接触点切换和法线跳变，并对照源笔线／角加速度所需的净力矩。确定是代理几何、摩擦模型还是参考不可实现性主导后，再提出局部、可标定的变更。此轮无 Task 默认值改动、无训练、未看画面。

## 50. `05/clip_001` 第 1–25 步接触切向速度、摩擦锥、冲量与法线连续性（2026-12-15）

**测量方法与数据。** `reports/p5_l20_contact_mechanics_audit.py` 在同一 L20 Task、reset、零残差、1 ms 物理步下运行 25 个 20 ms 控制步，保存 500 个物理子步的逐接触几何名、gap、世界系接触法线、接触点、材料点相对法向／切向速度、世界系法向／切向力、摩擦锥使用率和法向／切向冲量。基线 `pen_friction_scale=1.0` 输出为 `output/p5_l20_clip/contact_mech_05_001_mu1.0.json`，对照 `1.5` 为 `contact_mech_05_001_mu1.5.json`，均退出码 0。新增只读汇总脚本 `reports/p5_l20_contact_mechanics_analysis.py`，输出 `output/p5_l20_clip/contact_mech_summary.json`，包含逐节段、逐控制步拇指统计及参考净力／净力矩对照。

**速度字段核对。** clip 的 `object_pose_w` 是源世界系笔轨迹，而 Task 通过 `fixed_wrist_pose_w=clip 第 0 帧 wrist` 将笔重基为 `fixed_wrist × inv(source_wrist) × object_world`；运行时 `object_linvel_w`／`object_angvel_w` 是该重基目标姿态的差分，并非直接差分原始 clip `object_pose_w`。按此重基重建后，与第 1–25 步 `motion._frames` 保存的速度相比，线速度最大绝对误差 `2.6e−6 m/s`、角速度 `2.8e−5 rad/s`；因此此前“保存速度与逐帧 pose 差分不一致”是坐标/重基对象用错，不是数据自相矛盾。下文参考需求由该重基目标姿态和已存速度计算。

**摩擦锥与冲量的定义。** 求解器 `cone=pyramidal`。解码后的接触局部切向分量为 `f_t1,f_t2`，法向为 `f_n`；定义 `L1=(|f_t1|+|f_t2|)/(μ f_n)`、`L2=sqrt(f_t1²+f_t2²)/(μ f_n)`。该金字塔约束行等价于 `L1≤1`，所以 **L1 是求解器实际锥边界使用率**；物理圆库仑锥对应 `L2≤1`。970 个活跃接触中最大 L1 精确为 1.0，L1/L2 比值上界为 `√2`，与此定义一致。在切平面 45° 方位，金字塔边界半径仅为 `μ f_n/√2≈0.707 μ f_n`，即该方向可用摩擦比圆库仑锥少约 29%。表中 `Jn/Jt` 为整段 25 步积分冲量，法向取 `f_n`、切向取 `‖f_t‖`。

**各节段汇总（基线 μ=1.0，25 步 / 500 子步）。**

| 节段 | 子步数 | Jn (mN·s) | Jt (mN·s) | Jt/Jn | L1 中位／最大 | L1=1 子步比例 | L2 中位／最大 | 切向相对速度 中位／最大 (mm/s) | 最大法线跳变 (°) | 接触点最大位移 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `thumb_distal` | 240 | 83.94 | 54.28 | 0.65 | 0.91／1.00 | 0.40 | 0.66／1.00 | 25.3／200.9 | 3.32 | 0.21 |
| `index_middle` | 347 | 85.28 | 50.79 | 0.60 | 0.88／1.00 | 0.41 | 0.66／1.00 | 20.2／95.9 | 1.47 | 0.72 |
| `ring_distal` | 141 | 39.51 | 29.65 | 0.75 | 1.00／1.00 | 0.99 | 0.73／0.94 | 56.3／170.5 | 2.07 | 0.24 |
| `ring_middle` | 49 | 11.50 | 8.97 | 0.78 | 1.00／1.00 | 0.80 | 0.78／1.00 | 66.4／104.3 | 0.23 | 0.10 |
| `index_proximal`（第 19 步起） | 129 | 30.24 | 10.99 | 0.36 | 0.52／1.00 | 0.32 | 0.48／1.00 | 16.6／117.7 | 0.99 | 0.32 |
| `hand_base_link`（第 20 步起） | 69 | 7.80 | 4.77 | 0.61 | 1.00／1.00 | 0.59 | 0.85／1.00 | 22.1／199.7 | 0.02 | 0.28 |
| `ring_proximal`（第 25 步） | 20 | 2.74 | 1.33 | 0.49 | 0.79／1.00 | 0.25 | 0.56／0.71 | 6.9／16.7 | 0.03 | 0.07 |

对照 μ=1.5：拇指远节覆盖全部 25 步／500 子步，Jn=182.75、Jt=97.64 mN·s，L1=1 比例由 0.40 降至 0.15，L1 中位 0.45，切向速度中位 16.5 mm/s；`index_middle` L1=1 比例 0.23、`ring_distal` 0.49、`ring_middle` 0.11。μ=1.0 的其余节段在 25 步内全部发生接触切换，且大多数节段 L1 中位已接近或等于 1。

**拇指远节逐控制步（第 10–15 步，损失窗口）。**

| 步 | μ=1.0 子步数 | μ=1.0 Jn／Jt (mN·s) | μ=1.0 切向速度 均／最大 (mm/s) | μ=1.0 L1=1 比例；L2 最大 | μ=1.5 子步数 | μ=1.5 Jn／Jt (mN·s) | μ=1.5 切向速度 均／最大 (mm/s) | μ=1.5 L1=1 比例；L2 最大 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 5.04／3.58 | 23.3／35.3 | 0.70；0.84 | 20 | 7.69／3.42 | 14.8／15.3 | 0.00；0.31 |
| 11 | 20 | 5.98／3.97 | 27.3／34.9 | 0.05；0.72 | 20 | 6.87／3.28 | 14.3／14.4 | 0.00；0.34 |
| 12 | 20 | 4.34／3.05 | 34.0／50.2 | 0.80；0.85 | 20 | 5.71／3.82 | 15.3／16.4 | 0.00；0.53 |
| 13 | 13 | 3.16／2.26 | 47.9／50.9 | 1.00；0.72 | 20 | 4.03／3.92 | 20.7／24.4 | 0.20；0.85 |
| 14 | 3 | 0.49／0.37 | 126.1／130.3 | 1.00；0.77 | 20 | 3.53／3.78 | 28.7／36.1 | 0.75；0.89 |
| 15 | 0 | — | — | — | 20 | 3.31／3.65 | 41.9／55.6 | 1.00；0.86 |

μ=1.0 第 13 步子步 1–13 的 gap 由 `−0.156 mm` 单调升至 `−0.008 mm`，第 14 子步退出接触；第 14 步仅子步 2、3、5 短暂重现（gap `−0.009` 至 `−0.013 mm`），第 15 步起 0/20。第 13 步 L2 稳定在 `0.707–0.725`，即切向力恰落在金字塔 45° 弱方位边界，按圆库仑锥仅 0.71 利用率；同时平均切向滑移由第 12 步的 34 mm/s 升至第 13 步 48 mm/s、第 14 步 126 mm/s。

**法线连续性核查。** 对同一节段相邻物理子步（跨控制步也计入）比较单位法线夹角与接触点世界位移：全 25 步最大法线变化为 `thumb_distal 3.32°`（出现在第 3 步，远离损失窗口）、`ring_distal 2.07°`、`index_middle 1.47°`、`index_proximal 0.99°`、`ring_middle 0.23°`、`hand_base_link 0.02°`；第 11–14 步拇指最大仅 `1.13°`，接触点单子步最大移动 `0.20 mm`。拇指 240 个子步全部是 `robot/col_thumb_distal ↔ object/cube`（笔杆圆柱），接触点在笔局部 x 由约 6.5 mm 平滑移到 12.3 mm，径向距恒为 `7.1–7.6 mm`，与半径 7.45 mm 的圆柱一致；没有切到端盒 `A_top/A_bottom`，也没有法线翻转或接触点跳变。因此**法线跳变/几何代理离散切换不是第 13–15 步失去拇指接触的原因**。需保留的几何限制是日志中的 MULTICCD 警告：`CYLINDER–MESH` 对最多只生成 1 个接触点，因此当前代理粒没有有限接触斑、多点摩擦或扭转摩擦，这会影响接触力矩与滑移行为，但不会表现为法线不连续。

**参考轨迹净力／净力矩需求对照（基线，μ=1.0）。** 以笔质量 0.0255 kg、身体系惯量 `diag(9.95e−7, 1.654e−4, 1.654e−4) kg·m²`、重力 `−9.81 m/s²`，所需接触力／力矩 `F_req=m a_ref−m g`、`T_req=I_w α_ref+ω×I_w ω`；接触净力／力矩由子步接触解码在 20 ms 内平均。`T_req` 用保存源角速度的 `np.gradient` 原始值，并另列 3 帧滑动平均后的值，因为 50 Hz 源姿态二阶差分含明显单帧噪声。

| 步 | ‖F_req‖ (N) | ‖F_contact‖ (N) | cos(F) | ‖T_req‖ 原始／平滑 (mN·m) | ‖T_contact‖ (mN·m) | cos(T) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.281 | 0.154 | +0.81 | 6.04／5.17 | 7.72 | +0.06 |
| 10 | 0.278 | 0.220 | +0.97 | 1.99／2.81 | 3.93 | +0.78 |
| 12 | 0.221 | 0.203 | +0.99 | 1.93／1.41 | 5.21 | +0.31 |
| 13 | 0.223 | 0.244 | +0.94 | 5.43／2.74 | 1.38 | −0.63 |
| 14 | 0.227 | 0.178 | +0.95 | 3.35／2.59 | 5.71 | −0.87 |
| 15 | 0.262 | 0.223 | +0.95 | 0.29／0.75 | 6.12 | +0.24 |
| 18 | 0.236 | 0.168 | +0.89 | 5.80／1.75 | 4.11 | −0.66 |
| 20 | 0.283 | 0.376 | +0.87 | 11.53／4.24 | 18.04 | −0.23 |
| 24 | 0.216 | 0.251 | +0.96 | 13.84／2.87 | 2.38 | −0.51 |

第 1–18 步 `‖F_req‖` 由重力主导，约 `0.22–0.28 N`；实际接触净力 `0.15–0.32 N` 且方向余弦多在 `0.89–1.00`（第 1 步 0.81），说明法向／重量支撑在方向上基本被满足。所需净力矩第 1–18 步原始均值／最大约 `3.7/6.0 mN·m`，平滑后 `2.5/5.2 mN·m`；实际接触力矩幅值同量级（`1.4–7.7 mN·m`），但方向余弦在第 13–18 步多为负或很小（第 13 步 −0.63、第 14 步 −0.87、第 18 步 −0.66），即**实际接触力矩方向不满足参考所需方向**；第 20 步掌部撞笔后 `T_contact` 达 18 mN·m，也仍与所需方向余弦为 −0.23。第 20、24 步原始 `T_req` 的 11.5／13.8 mN·m 含二阶差分噪声，平滑后约 4.2／2.9 mN·m，不能当作精确硬约束。

**区分三类影响的判断。**

1. **几何代理／法线：不是法线跳变主导。** 拇指—笔接触法线在损失前后逐子步连续变化（第 11–14 步最大 1.13°，接触点位移 ≤0.21 mm），始终在圆柱 `object/cube` 上且径向恒为半径，未发生端盒切换或法线翻转；分离是 gap 连续增大到零的结果。代理几何仍影响接触斑（单接触点限制）和接触位置，后续若需有限接触斑／扭转摩擦应另建多点代理，但不能把本次损失归因于“法线跳变”。
2. **摩擦模型：是早期失去拇指接触的直接阈值。** 源参考从头就要求持续滑动接触：主要接触 `thumb_distal/index_middle/ring_distal/ring_middle` 的切向材料点速度中位分别约 25/20/56/66 mm/s，法向／切向冲量比约 0.60–0.78。在拇指脱离前后（第 13–14 步），金字塔求解器边界 L1 已满（13/13、3/3 子步）而圆库仑利用率仅约 0.71–0.77，切向速度骤升至 48／126 mm/s；即接触力被压在金字塔 45° 弱方位边界，可用摩擦较圆库仑锥低约 30%，随后 gap 打开、接触子步从 20 降到 13、3、0。把笔摩擦统一乘 1.5 后，边界容量增大，拇指 25 步全程保持，第 10–15 步切向速度明显降低；这与“摩擦容量是阈值”一致。但第 49 节已证明 ×1.5 的 150 步误差与穿透仍不过门，且 μ 没有硬件标定，所以这只是**摩擦模型的局部敏感性证据**，不能把 ×1.5 当作真实材料值或全局修复。
3. **参考轨迹需求：法向／重量需求可满足，但力矩方向和持续滑动需求未被满足。** `F_req` 仅约 0.22–0.28 N，而接触总法向力约 0.7–1.1 N，摩擦容量远大于所需重力支撑；参考的手—笔 gap 在离线表达中约 −0.35 mm，也没有要求不可实现的大穿透（第 49 节）。因此没有证据表明参考轨迹在力幅值上不可实现；但参考本身要求**持续切向滑移**，并在第 13–18 步要求约 3–5 mN·m、特定方向的净力矩，而现有接触（尤其拇指丢失后只靠食指中节）给出的接触力矩方向与 `T_req` 反号或近正交。由此早期失败是“持续滑动参考 + 未标定金字塔摩擦 + 拇指跟踪/笔漂移”共同作用，摩擦模型是直接阈值，参考需求决定了所需的持续滑移与力矩方向；单独修改几何法线或仅补初速都不足以修复。

**下一步（不改 Task 默认值、不训练）。** 先做同一 25 步的配对模型检查：仅把求解器 `cone` 从 `pyramidal` 切到 `elliptic`（其余不变），比较拇指 L1/L2、切向速度、第 13–15 步接触子步数和 150 步误差，以分离金字塔弱方位和真实滑动；同时按接触对测量指腹—笔摩擦标定需求，而不是统一乘 1.5；若椭圆锥仍失败，再评估多点接触代理／局部几何和逐指控制或接触力目标。任何改动仍以第 41 节 10/5 mm、−1 mm 门槛和第 46 节短窗接触门验收；P6 训练门保持关闭。复现命令：

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 /home/chenyc/.conda/envs/toporetarget/bin/python \
  reports/p5_l20_contact_mechanics_analysis.py \
  --output output/p5_l20_clip/contact_mech_summary.json
```

本轮只新增分析脚本和汇总 JSON、更新本报告；未改 Task、Wuji 配置、URDF、Mesh，未训练。

## 51. `pyramidal → elliptic` 配对、按接触对摩擦标定与多点接触斑代理（2026-12-15）

**诊断开关与可复现方法。** 仅在 `reports/p5_l20_contact_mechanics_audit.py` 和 `reports/p5_l20_dynamics_audit.py` 增加三个诊断 CLI，不改 Task 或任何资产：`--cone {pyramidal,elliptic}` 只写 `cfg.sim.mujoco.cone`；`--pair-friction-scale SEGMENT=SCALE` 对指定手部碰撞 geom（如 `ring_distal=1.5`）设置 `friction[0] *= SCALE` 且 `priority=1`，使该 geom 的摩擦覆盖笔的默认摩擦，实现按接触对（而不是全局笔摩擦）标定；`--pen-collision-mesh-segments N` 保留原笔质量、惯量、半径 7.45 mm、半长 89 mm、材质与摩擦，把 `object/cube` 的圆柱碰撞 geom 换为 N 边凸 mesh 几何，从而满足 MJWarp 的 mesh–mesh multicontact 路径。三组诊断均用同一 clip `05_multi_axis_two_rotations/clip_001`、同种子 7、同 1 ms 物理步和 20 ms 控制步；25 步接触审计保存 500 个子步，150 步动力学审计记录每控制步的接触、笔误差和穿透。所有新运行退出码 0；网格代理日志中 `CYLINDER–MESH` 的 MULTICCD 单接触警告消失。

**A. 同窗配对：`pyramidal` vs `elliptic`（μ=1.0）。**

25 步（500 子步）汇总如下；`L2sat` 仅对 `elliptic` 有意义（圆库仑锥，`L2>=0.999` 的比例），`pyramidal` 的 `L1sat` 对应其弱方位边界。基线数据为 `contact_mech_05_001_mu1.0.json`，椭圆数据为 `contact_mech_05_001_mu1.0_elliptic.json`，汇总在 `contact_mech_summary_mu1.0_vs_elliptic.json`。

| 节段 | 圆锥 | 接触子步数 | Jn／Jt (mN·s) | 切向速度 中位／最大 (mm/s) | 锥饱和比例 | 最大法线变化 (°) | 最大接触点移动 (mm) |
|---|---|---:|---:|---:|---:|---:|---:|
| `thumb_distal` | pyramidal | 240 | 83.94／54.28 | 25.3／200.9 | L1sat 0.40 | 3.32 | 0.21 |
| `thumb_distal` | elliptic | 468 | 211.24／108.57 | 7.9／193.0 | L2sat 0.17 | 2.43 | 0.26 |
| `index_middle` | pyramidal | 347 | 85.28／50.79 | 20.2／95.9 | L1sat 0.41 | 1.47 | 0.72 |
| `index_middle` | elliptic | 456 | 143.61／109.97 | 17.9／116.7 | L2sat 0.52 | 0.31 | 0.29 |
| `ring_distal` | pyramidal | 141 | 39.51／29.65 | 56.3／170.5 | L1sat 0.99 | 2.07 | 0.24 |
| `ring_distal` | elliptic | 208 | 56.36／55.91 | 48.4／163.4 | L2sat 0.88 | 179.21* | 0.34 |
| `ring_middle` | pyramidal | 49 | 11.50／8.97 | 66.4／104.3 | L1sat 0.80 | 0.23 | 0.10 |
| `ring_middle` | elliptic | 201 | 71.66／67.10 | 25.0／112.9 | L2sat 0.62 | 42.06* | 0.15 |

\* 椭圆算例的两个大法线变化是**孤立单子步近零 gap 异常**：`ring_distal` 在第 10 步子步 9→10 法线翻转约 `179°`（gap `−0.009 mm`，该子步 `f_n=0.05 N`、相邻子步约 `0.26 N`，接触点不动），`ring_middle` 第 16 步子步 10 变化 `42°`（gap `≈0.0 mm`，仅 1 次）；其余相邻子步变化均 `≤1.35°`。拇指和食指无此类翻转。也就是说，金字塔/椭圆切换后 `thumb/index` 法线仍连续；`ring` 的孤立翻转是近切触点的数值法线歧义，不是持续跳变。

拇指损失窗口（第 10–15 步）对比：

| 步 | pyramidal 子步数 | pyramidal Jn／Jt | pyramidal 切向速度 均／最大 | pyramidal L1sat；L2max | elliptic 子步数 | elliptic Jn／Jt | elliptic 切向速度 均／最大 | elliptic L2sat；L2max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 5.04／3.58 | 23.3／35.3 | 0.70；0.84 | 20 | 7.72／3.79 | 7.0／9.2 | 0.20；1.00 |
| 11 | 20 | 5.98／3.97 | 27.3／34.9 | 0.05；0.72 | 20 | 6.69／3.86 | 9.8／13.8 | 0.25；1.00 |
| 12 | 20 | 4.34／3.05 | 34.0／50.2 | 0.80；0.85 | 20 | 4.94／3.83 | 13.1／16.9 | 0.40；1.00 |
| 13 | 13 | 3.16／2.26 | 47.9／50.9 | 1.00；0.72 | 20 | 4.51／3.81 | 16.4／24.4 | 0.55；1.00 |
| 14 | 3 | 0.49／0.37 | 126.1／130.3 | 1.00；0.77 | 18 | 3.89／3.77 | 29.0／33.6 | 0.83；1.00 |
| 15 | 0 | — | — | — | 6 | 1.35／1.35 | 137.7／175.3 | 1.00；1.00 |

椭圆锥下拇指第 16–25 步恢复为每步 20/20 子步接触，第 14 步 18/20、第 15 步 6/20；切向速度在第 10–14 步显著低于金字塔算例（如第 13 步 `16.4 mm/s` 对 `47.9 mm/s`），但仍需用满圆库仑锥 `L2=1`。这证实金字塔 45° 弱方位是第 13–15 步提前失接触的直接阈值，椭圆锥解除该阈值后早期接触保持明显改善。

150 步汇总（误差相对实际下发参考；最大值/P95 单位 mm；`min_gap` 为全窗最负手—笔 gap；`max_fN` 为最大法向力；`无接触步` 为控制步末无手—笔接触的步号）：

| 工况 | 最大误差 | P95 | min_gap (mm) | max_fN (N) | 接触帧／无接触步 | 误差@13 / 25 / 75 / 100 / 150 (mm) |
|---|---:|---:|---:|---:|---|---|
| 基线 pyramidal，μ=1.0 | 57.6 | 56.4 | −2.64 | 1.09 | 150／无 | 13.3 / 41.1 / 37.5 / 57.1 / 46.4 |
| pyramidal，全局 μ×1.5 | 59.0 | 57.1 | −5.06 | 1.34 | 150／无 | 9.9 / 16.9 / 30.6 / 58.9 / 51.3 |
| **elliptic，μ=1.0** | **57.8** | **53.6** | **−2.55** | 2.03 | 148／14, 97 | **10.3 / 17.2 / 14.7** / 57.8 / 46.7 |
| elliptic + `ring_distal` μ×1.5 | 94.0 | 93.2 | −1.87 | 1.74 | 145／89, 94, 96, 99, 100 | 8.3 / 11.8 / 11.2 / 94.0 / 77.8 |
| elliptic + `ring_middle` μ×1.5 | 57.7 | 54.7 | −2.91 | 1.98 | 147／14, 95, 96 | 10.3 / 15.8 / 13.6 / 56.6 / 48.3 |
| elliptic + `index_middle` μ×1.5 | 62.5 | 62.3 | −2.46 | 1.26 | 150／无 | 13.4 / 47.8 / 60.4 / 56.6 / 58.2 |
| elliptic + `thumb_distal` μ×1.5 | 95.8 | 95.3 | −1.52 | 1.44 | 145／88, 94, 97, 98, 102 | 7.9 / 12.2 / 11.9 / 95.3 / 80.0 |
| pyramidal + 圆柱 mesh24 | 59.9 | 56.8 | −3.46 | 1.36 | 147／6, 10, 11 | 58.3 / 59.0 / 51.4 / 56.6 / 51.1 |
| elliptic + 圆柱 mesh24 | 62.8 | 62.2 | −2.84 | 2.16 | 150／无 | 10.6 / 18.0 / 14.5 / 46.3 / 59.5 |

**关键结论：** 椭圆锥把 25 步早期误差从第 25 步 `41.1 mm` 降到 `17.2 mm`，把第 75 步误差从 `37.5 mm` 降到 `14.7 mm`，并保住拇指第 13–14 步接触；但 150 步最大误差仍为 `57.8 mm`、P95 `53.6 mm`、最深穿透 `−2.55 mm`，在第 75→100 步之间再次发散到 `57.8 mm`（第 97 步出现一次无手—笔接触控制步末），远未达到第 41 节 10/5 mm、−1 mm 门槛。故金字塔弱方位是**早期掉拇指的重要瓶颈**，不是整段 150 步失败的充分原因；不能仅凭椭圆锥改善短窗就改 Task 默认。

**B. 按接触对摩擦标定。** 根据椭圆 25 步中切向饱和比例（`ring_distal` 0.88、`ring_middle` 0.62、`index_middle` 0.52，`thumb_distal` 0.17），逐对将手部该接触 geom 的滑动摩擦乘 1.5，其余保持 1.0，做同 150 步配对（输出 `elliptic_pair_*_1.5_150.json`）：

- 单对提高摩擦在**短窗**均可改善或维持第 13–18 步误差：`ring_distal+1.5` 为 `8.3/8.8/8.8/9.2 mm`（第 13/14/15/18 步，基线椭圆 `10.3/11.4/13.1/14.7`），`thumb_distal+1.5` 更早但误差亦低（`7.9/8.5/8.6/9.1`）；`ring_middle+1.5` 与原椭圆接近；`index_middle+1.5` 反而早期恶化（`13.4/17.5/22.2/39.8`）。
- 但全部在 **150 步长窗**不过门：`ring_distal+1.5` 和 `thumb_distal+1.5` 在第 100 步附近出现多步无接触并恶化到 `94.0/95.8 mm`；`index_middle+1.5` 全程变差到 `62.5/62.3 mm`；`ring_middle+1.5` 与椭圆基线同量级（`57.7/54.7 mm`）。短窗“拟合”会选出 `thumb_distal` 或 `ring_distal`，却在长窗严重失败，因此不能从局部的摩擦锥饱和或短窗误差推定真实材料 μ，也不采纳任何单对倍率作为 Task 默认。若要继续材料标定，需硬件/材料级实测并同时以 25 步接触门和 150 步误差／穿透门约束。

**C. 多点接触斑代理。** 把笔杆圆柱换成 24 边凸 mesh（`--pen-collision-mesh-segments 24`），保留质量／惯量／半径／材质／摩擦；25 步椭圆接触审计 `contact_mech_elliptic_mesh24.json` 验证代理确实生效：

| 节段 | 接触记录／有接触子步数 (mesh) | 每子步接触数 均／最大 (mesh) | 接触斑最大跨度 (mm) | 斑内法线夹角最大 (°) | 法线相邻子步最大变化 (mesh) | 切向速度中位 (mm/s) | L2sat | Jn／Jt (mN·s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `thumb_distal` | 529／459 | 1.15／3 | 0.63 | 0.0 | 2.27° | 7.7 | 0.19 | 206.59／112.05 |
| `index_middle` | 486／451 | 1.08／2 | 0.26 | 0.0 | 0.34° | 19.5 | 0.50 | 141.66／107.48 |
| `ring_distal` | 224／192 | 1.17／2 | 0.68 | 0.0 | 1.35° | 50.7 | 0.92 | 53.89／53.52 |
| `ring_middle` | 228／211 | 1.08／2 | 0.23 | 0.0 | 0.16° | 26.5 | 0.62 | 73.58／68.98 |

圆柱代理每对最多 1 个接触点；24 边 mesh 代理生成 1–3 个接触点（每对 `max 2`，拇指 `max 3`），但**有限接触斑只有 0.23–0.68 mm**，斑内法线夹角为 `0°`，接触切向速度、L2 饱和比例和冲量与圆柱椭圆基线几乎同量级。它消除了上一节的孤立近零 gap 法线翻转（`ring_distal 179.21°→1.35°`、`ring_middle 42.06°→0.16°`），并使椭圆算例 150 步接触帧由 148 增至 150；但在 150 步误差上反而略差：椭圆 `62.8/62.2 mm`、穿透 `−2.84 mm`（圆柱椭圆 `57.8/53.6 mm`、`−2.55 mm`），金字塔 `59.9/56.8 mm`、穿透 `−3.46 mm`（圆柱金字塔 `57.6/56.4 mm`、`−2.64 mm`）。故**多点接触斑代理提高了近切法线／接触连续性的数值稳健性，但当前指腹曲率下斑尺度不足以改变任务追踪，代理几何不是主导瓶颈**；不应为通过误差门而把笔换成 mesh 几何。

**阶段判断与下一步。** 1）金字塔弱方位摩擦模型确实主导第 13–15 步早期拇指接触丢失；椭圆锥解除该阈值并显著改善 25–75 步追踪，但 150 步仍失败。2）按接触对提高摩擦能在短窗改善误差，却造成长窗失稳，摩擦系数不是可用统一倍率“调好”的参数；真实材料标定必须配硬件试验并过双向门槛。3）圆柱→mesh 多点代理虽然实现 multicontact、消除孤立法线翻转，但接触斑仅 0.2–0.7 mm，误差未改善，几何代理不是长窗漂移主因。4）剩余主要矛盾回到参考轨迹的持续滑移与特定力矩方向、拇指—笔接触保持与位置 PD 控制：椭圆基线下第 13 步误差仍约 10 mm、第 99–100 步附近仍失去接触并发散（且第 150 步接触切换为掌部／食指近节／中指近节），后续应优先做**逐指跟踪／参考速度前馈与接触力目标**的配对诊断，并把同样的 25 步短窗与 150 步长窗作为联合门；仍不改 Task 默认、不训练，P6 训练门保持关闭。

复现示例（诊断输出位于 `output/p5_l20_clip/`，汇总由 `reports/p5_l20_contact_mechanics_analysis.py` 生成）：

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/p5_l20_contact_mechanics_audit.py --steps 25 --cone elliptic \
  --output output/p5_l20_clip/contact_mech_05_001_mu1.0_elliptic.json
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/p5_l20_dynamics_audit.py --group 05_multi_axis_two_rotations --clip clip_001 \
  --steps 150 --cone elliptic --output output/p5_l20_clip/dynamics_05_001_mu1.0_elliptic.json
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/p5_l20_dynamics_audit.py --group 05_multi_axis_two_rotations --clip clip_001 \
  --steps 150 --cone elliptic --pair-friction-scale ring_distal=1.5 \
  --output output/p5_l20_clip/elliptic_pair_ring_distal_1.5_150.json
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/p5_l20_contact_mechanics_audit.py --steps 25 --cone elliptic \
  --pen-collision-mesh-segments 24 --output output/p5_l20_clip/contact_mech_elliptic_mesh24.json
PYTHONDONTWRITEBYTECODE=1 /home/chenyc/.conda/envs/toporetarget/bin/python \
  reports/p5_l20_contact_mechanics_analysis.py \
  --baseline output/p5_l20_clip/contact_mech_05_001_mu1.0.json \
  --comparison output/p5_l20_clip/contact_mech_05_001_mu1.0_elliptic.json \
  --output output/p5_l20_clip/contact_mech_summary_mu1.0_vs_elliptic.json
```

本轮只更新诊断脚本、输出 JSON 与本报告；未改 Task 默认值、Wuji 配置、URDF、Mesh，未训练。

## 52. 仓库 Wuji Hand2 零残差动作实现与同段零残差对照（2026-12-15）

**问题与方法。** 在继续 L20 诊断前，核对仓库自带 `WujiHand2_PenSpin` 的零残差动作实现，并用其官方 play 配置在同一个 `05_multi_axis_two_rotations/clip_001` 上跑 150 步零残差（raw action 全零）。新增只读脚本 `reports/wuji_hand2_zero_residual_audit.py`，未改动 Wuji 仓库、任务配置或资产；输出 `output/p5_l20_clip/hand2_zero_play_hold1.0_150.json`（官方 play：hold 1.0 s）和 `hand2_zero_play_hold0.02_150.json`（仅把 hold 改为 0.02 s，等价 L20 的无效 hold）。两次运行退出码均 0。

**Wuji Hand2 零残差动作实现（源码核对）。** 基础配置 `pen_spin_env_cfg.py:192` 使用 `mdp.SingleHandResidualEMAActionCfg(entity_name="robot", actuator_names=())`，Hand2 在 `config/wuji_hand2/env_cfgs.py:415` 将动作绑定到全部 20 个 `right_finger.*_joint.*`；默认 `scale=0.5`、`residual_clip=(-0.6, 0.6)`、`alpha=0.5`、`mask_prob=0`（play；训练为 0.06、`mask_duration_max=5` 且随课程开启）。`mdp/actions.py:49–61` 的实际计算是：

- `residual = clamp(raw_action * scale, -0.6, 0.6)`；
- `processed = alpha * residual + (1 - alpha) * previous_processed`（EMA 状态跨控制步保留，reset 时清零）；
- `target = motion.joint_pos + processed - encoder_bias`（训练 DR 的 ±0.01 编码器偏置；play 无该事件故为零）；
- 仅当训练 `mask` 启用时，被 mask 的 DoF 目标保持上一执行值。

因此 **raw action 全零时 residual 与 processed 都精确为零，目标就是动作时刻的参考 `motion.joint_pos`**，没有额外的零残差偏移或初始偏置。部署侧 `deploy/pen_spin/runtime/loop.py:151–158` 的 `ActionMap` 使用同一公式 `target = ref_qpos + EMA(clip(raw * scale))`；`HOLD` 状态在 clip 首帧上运行策略且暂停 clip 时钟，`HOLD → POLICY` 保留 EMA 滤波器状态；发布 checkpoint 的 `config.json` 也写明 `control_mode=reference_residual`、`action_scale=0.5`、`action_residual_clip=[-0.6,0.6]`、`action_ema_alpha=0.5`、`action_dim=20`。测试 `test_action_boundary.py` 只检查 clip/EMA/reward/诊断边界，未把“零残差成功跟踪”作为门。

**Wuji Hand2 与当前 L20 实现的关键差异。**

| 项目 | 仓库 Wuji Hand2 | 当前 L20 诊断任务 |
|---|---|---|
| 动作类 | `SingleHandResidualEMAAction`；20 个指关节全部直接驱动 | 自定义 `L20ReferenceAction`；16 个主动关节，5 个 DIP 被动关节由 equality mimic（`mimic_solref_s=0.002`）跟随 |
| 非零残差处理 | `scale=0.5`，clip ±0.6 后 `alpha=0.5` EMA 平滑；训练有 ±0.01 encoder_bias 与动作 mask | `scale=0.5`，直接 `clamp(actions*scale, ±0.3)`；无 EMA、无 encoder_bias、无 mask |
| 零残差语义 | raw=0 ⇒ target=动作时刻 `motion.joint_pos` | raw=0 ⇒ target=动作时刻 `motion.joint_pos`（主动 16 维；被动由 mimic 跟随） |
| 初始化/保持 | 共享同一 `SingleHandTrackingCommand` 与 `reset_to_reference_state`；play `hold_prob=1.0`、`hold_s=(1.0,1.0)`；训练 `0.15`、`(0.5,3.0)` s | 共享同一命令/reset；`hold_prob=1.0`、`hold_s=(0.02,0.02)`，reset 后 `time_steps=0`、`holding_first_frame=False`（无有效保持） |
| reset 速度 | reset 事件写参考状态，但 hold 帧 `_current_velocity` 返回零；实际 `qvel=0` | 同源问题：reset 事件写零速度，reset 后源速度非零但实际 `qvel=0` |
| 物理/求解器 | `dt=5 ms`、decimation4（20 ms 控制）；`impratio=2.0`；cone 默认 pyramidal | `dt=1 ms`、decimation20（20 ms 控制）；`impratio` 默认 1.0；cone 默认 pyramidal（本轮用 `--cone` 诊断） |
| 接触参数 | 手部 `condim=4`、`priority=1`、`friction=(0.7,0.005,0.0001)`、`solref=(0.02,1.5)`、`solimp=(0.9,0.95,0.001,0.5,2.0)`；link1–4 碰撞 mesh 覆盖为 capsule，tip_sensor mesh 保留 | 手部 mesh `condim=3`、priority0、friction=(1,0.005,0.0001)、solref=(0.02,1)；无 torsional 摩擦；两者均出现 MULTICCD 单接触警告 |
| 笔质量/尺寸 | 0.030 kg；play `pin_pen_dimensions_to_hardware` 固定 250 mm/14.9 mm | 0.0255 kg；pen XML 半径 7.45 mm、半杆长 89 mm、两端盒；无 DR |
| 训练/策略 | 有 object/rot/link/joint/action_rate/torque/overcurrent/自碰撞奖励、域随机化、动作 mask 和已发布 residual checkpoint；文档要求按 tracking/grasp/reward 选 checkpoint | 当前 L20 env 无奖励/指标/终止/DR，尚无 L20 residual 策略；零残差是诊断基线 |

**同段零残差实测（Wuji Hand2 play，`05/clip_001`，150 步 / 20 ms 控制）。** 两次运行的 raw 与 processed action 最大绝对值均为 `0`，说明确实是零残差；`processed_action` 为零、目标在动作时刻等于参考。官方 play 首帧参考手—笔接触只有 `right_finger2_link3_col` 和 `right_finger2_link4_col` 两个 geom（每步最多 1 个接触），随后笔在自由动力学下立即下落，第 9 步起出现掌部接触。

| 工况 | reset `time_steps`／holding | reset 实际 qvel／源速度 | 帧从何时推进 | 误差@1 / 10 / 20 / 49 / 100 / 150 步 (mm) | 最大／P95 误差 (mm) | 最小 gap (mm) | 有接触帧数／150 | 末段状态 |
|---|---:|---|---|---:|---:|---:|---:|---|
| Wuji Hand2 play 官方 hold=1.0 s | −49／True | 实际 `(0,0,0,0,0,0)`；源 `(0,0,0)`（hold 期间零化） | 第 51 步起 frame>0（前 49 步保持 frame0） | 1.1 / 73.1 / 98.8 / 129.0 / 128.0 / 299.0 | 299.0 / 142.7 | −2.82 | 134 | 第 150 步无手—笔接触；此前主要为掌部与 `right_finger1/finger2` 的 link2/3 |
| Wuji Hand2 play hold=0.02 s（模拟 L20 无有效保持） | 0／False | 实际 `(0,0,0,0,0,0)`；源 `(0.0018,−0.0130,0.0130)` | 第 2 步起 frame>0 | 1.1 / 75.3 / 103.6 / 99.9 / 126.6 / 143.8 | 149.1 / 148.6 | −1.92 | 140 | 第 10 步起主要为掌部；第 150 步仍有掌部接触但无指腹夹持 |

**结论：上游 Wuji Hand2 也有我们的问题，而且其零残差比当前 L20 更差。**

1. **零残差动作公式没有隐藏修复。** Wuji Hand2 的零残差与 L20 一样，只是把 `motion.joint_pos` 原样作为位置目标；EMA、clip、encoder_bias、mask 在 raw=0 时全部退化为零。仓库里没有“零残差即可稳定跟踪”的保证；Hand2 的成功依赖训练出的 nonzero residual 策略（以及域随机化、奖励、动作 mask 和 1 s 策略热启动）。
2. **共享的 reset/hold 速度与自由笔动力学问题确实存在。** 两者共用 `SingleHandTrackingCommand` 与 `reset_to_reference_state`：hold 期间实际 `qvel=0`，reset 计算后立即读取非零源速度。Wuji Hand2 官方 play 的 1 s hold 更把问题放大——零残差在 frame0 保持约 0.98 s，笔自由下落约 129 mm，clip 到第 51 步才离开 frame0，因此末段误差达 299 mm；改为 L20 的无效 hold 后仍从第 10 步起下落到约 75–104 mm，最大误差 149 mm。**单纯把保持时间沿用到 L20 不能修复零残差，必须同时有残差策略修正、稳定接触初态或参考重参数化。**
3. **对 L20 后续的真差异在非零动作与策略侧，不在零残差目标本身。** L20 的 `L20ReferenceAction` 缺 EMA/±0.6 clip/encoder_bias/mask，且只有 16 主动关节、5 个被动 DIP 由 mimic 等约束驱动；这些在零残差时不影响目标，但会影响未来 P6 残差策略训练。若要与上游对齐，应优先在 L20 上补齐与 Hand2 一致的残差 EMA（alpha=0.5）、clip 范围（±0.6）、动作速率/力矩约束，并显式处理被动 DIP 与编码器偏置，而不是继续把零残差基线当作任务可行性门。当前结论支持继续做 L20 的逐指跟踪／参考前馈／接触力目标或 residual 策略诊断；仍不改 Task 默认、不训练，P6 训练门保持关闭。

复现：

```bash
cd /home/chenyc/codes/toporetarget
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  /home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python \
  reports/wuji_hand2_zero_residual_audit.py --steps 150 \
  --output output/p5_l20_clip/hand2_zero_play_hold1.0_150.json
# 仅将 hold 改为 0.02 s 的配对：
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  /home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python \
  reports/wuji_hand2_zero_residual_audit.py --steps 150 --hold-s 0.02 \
  --output output/p5_l20_clip/hand2_zero_play_hold0.02_150.json
```

本轮只新增只读 Wuji Hand2 零残差审计脚本与输出、更新本报告；未改 Wuji 仓库、Task 默认值、Wuji 配置、URDF、Mesh，未训练。

## 53. Wuji Hand2 PenSpin 的训练数据、训练思路与发布策略实测效果（2026-12-15）

**数据：是不是“在这样的数据上训练”。** 是。PenSpin 的 5 个动作组共 40 段 50 Hz 参考轨迹，组内轨迹数分别为 `01_single_axis=10`、`02_continuous_single_axis=4`、`03_continuous_multi_axis=9`、`04_stable_grasp_rotation=10`、`05_multi_axis_two_rotations=7`；每个动作组用一份 recipe 单独训练一个匹配 checkpoint，部署时也要求 policy 与 motion 来自同一组。Wuji Hand2 的 clip NPZ 包含 `reference_qpos (T,20)`、`wrist_pose_w (T,7)`、`object_pose_w (T,7)`、`link_pos_w (T,21,3)` 和 `mediapipe_landmarks_w`，即参考运动只提供**关节轨迹、腕姿态、笔世界位姿和 21 个手指关节点位置**，没有接触力、接触点、摩擦或力矩标签。训练时 `SingleHandTrackingCommand` 将关节参考、物体轨迹、link 位置和命令时序打包给策略；`fixed_wrist_pose_w` 固定腕部，源轨迹按 `fixed_wrist × inv(source_wrist) × object_world` 重基。训练用 adaptive 采样：将轨迹切成 0.5 s 的 bin，采样概率为 20% 均匀与 80% 按失败率比例混合（核衰减 0.8、EMA 0.99、更新间隔 40 步），reset 时随机抽轨迹/帧，并以 0.15 概率额外叠加首帧保持（0.5–3 s）及轴上滑动/绕轴滚转噪声。局部 `05/clip_001` 的 Wuji Hand2 数据在官方 play 首帧仅有单指两个 geom 接触且零残差会掉笔，说明**参考轨迹本身并没有保证力闭合抓握**；策略必须通过强化学习学会在参考运动周围主动建立、维持和调整接触。

**训练思路总览。** 这是“参考残差动作 + 大规模并行物理仿真 PPO + 观测/动力学域随机化”的 sim-to-real 训练，而不是从接触标签做监督模仿：

1. **动作层：学残差而不是绝对关节角。** Actor 输出 20 维 raw residual，经 `scale=0.5`、`clip=(-0.6,0.6)`、`alpha=0.5` EMA 后加到 `motion.joint_pos` 上得到位置目标，并减去 encoder_bias（训练 DR ±0.01；play 为零）。raw=0 时退化为零残差参考；训练中 policy 需要输出相当大的修正才能工作（见实测）。动作项还以概率 `0.06` 对随机 3 个关节冻结目标 1–5 步（随扰动课程 ramp），提高对执行器/关节丢步的鲁棒性。
2. **观测层：actor 只看可部署信息，critic 看特权信息。** Policy 观测 155 维：命令 89（参考关节 20 + 笔轴点 6 + link 位置 63）+ 实际关节 20 + 关节速度 20 + 相机模型观测的笔姿态 6 + last action 20；关节位置带 ±0.015 rad 噪声/偏置，关节速度带 ±0.05 噪声，笔观测用 `ObjectPoseCameraModel` 注入每回合 ±8 mm/±0.05 rad 偏差、每 tick ±2 mm/±0.015 rad 噪声、1 tick 延迟（20 ms）和约 12% tick 的 dropout 突发（平均 4.6 tick、上限 40 tick），模仿真机 AprilTag 相机链路。Critic 观测 301 维，在 actor 基础上再给参考 link 位置 63、关节误差 20、link 误差 63。Play 时关闭噪声/corruption，并用精确笔轴点替换相机模型，便于干净回放。
3. **奖励层：跟踪为主、平滑/能耗/自碰撞约束为辅，不含显式接触力或穿透惩罚。** 奖励是每步之和：`object_pos`（腕局部笔中心误差，σ=0.05 m，权重 2.0）、`object_rot`（±X 轴点误差，σ=0.04 m，权重 8.0，决定笔杆朝向，不直接管绕杆滚转）、`link_pos`（21 个手 link 位置误差，σ=0.025 m，权重 1.0）、`joint_pos`（按关节范围归一化的误差，σ=0.1，权重 1.0）、`action_rate`（raw action 一阶+二阶差平方，权重 −0.1）、`torque`（`Σ(torque/torque_limit)²`，权重 −1.0，不设阈值）、`overcurrent`（超过 0.8 额定持续 1 s、泄漏 2 s 的电荷惩罚，权重 −4.0）、`finger_self_collision`（手指—笔/掌自碰撞传感器计数，权重 −1.0）。训练还保留终止条件：笔中心误差 >50 mm、笔轴方向误差 >60°、数值不稳定和跑到 `reference_end`；play 移除位置/方向终止项。
4. **域随机化与扰动：主要解决 sim-to-real 和参考外偏离。** 训练开启：手部滑动摩擦 log-uniform 0.35–1.4、扭转摩擦 0.5–2.0×；接触 solref/solimp 时间常数/宽度随机；笔质量 0.4–1.6×（惯量同尺度）、笔径 14–16 mm、总长 205–265 mm（重算惯量）、COM 轴向 ±40 mm/径向 ±0.5 mm；PD 增益 kp 0.9–1.1、kd 0.8–1.1；编码器偏置 ±0.01 rad；手 link 伪惯量、armature 0.5–2×、关节摩擦 0.5–1.5×、力矩上限 0.7–1.05×；reset 时笔轴向滑动 ±20 mm、绕轴滚转 ±20°。扰动分两路：每回合 1 s 热启动后每隔 0.5–1.2 s 触发 0.2–0.4 s 的 6D 外力脉冲（线加速度 1–2 g 随机方向、角加速度峰值 375 rad/s²、指数衰减至 2%），以及 5 个指尖 link 的随机外力凸包（时长 0.1–0.3 s、冷却 0.5–1.5 s、拇指尺度更大）。所有扰动/动作 mask/reset 噪声由 `linear_step_curriculum` 控制：前 40k 训练步（1000 次 PPO 迭代，40 steps/iter）为 0，到 240k 训练步（6000 次迭代）线性升到全强度；之后保持全强度，不按成功率改变课程。
5. **优化与规模。** RSL-RL PPO：actor MLP `(1024,512,256)`、critic `(1024,1024,512,256)`、ELU、观测归一化；动作分布为 `SoftplusGaussianDistribution`（初始 std 0.5、最小 std 0.2）；学习率固定 `1e-4`、γ=0.99、λ=0.95、clip=0.2、entropy=0.001、value loss=0.5、无 value clipping、4 learning epochs、32 minibatches、max grad norm=1.0。每迭代每环境 40 步、4096 环境、建议 10,000 迭代 → 约 `4096×40×10000≈1.64e9` 个控制步样本（40 控制步/迭代的课程注释按此配置换算）；每 500 迭代保存。**注意：训练数据规模不是 40 段轨迹本身，而是从这些参考上每回合随机起点/hold/扰动反复采样的数十亿步交互。**
6. **发布与部署。** 文档建议训练约 10,000 次迭代，并按 tracking error 与回放是否“完成动作、保持抓握、无抖动/掉笔”选 checkpoint；资源包提供 5 组匹配 `model.pt/policy.onnx/config.json`。部署用 ONNX actor（含 obs normalizer，输入 155 维 obs、输出 20 维 raw residual），50 Hz 控制、1000 Hz 伺服；真机相机观测笔和腕 tag；状态机 FROZEN（操作者把笔放进手）→ HOLD（首帧上运行 policy、clip 时钟停住）→ POLICY（推进参考）；`ActionMap` 与训练同公式，HOLD→POLICY 保留 EMA；导出 sidecar 固定 action_scale/clip/alpha/ctrl_dt，sim 与真机同构。

**发布策略实测效果（用官方 play 环境 + 发布 ONNX，同 `05/clip_001` 等轨迹，前 150 控制步 = 3 s）。** 为量化“这样训练出来”的效果，扩展 `reports/wuji_hand2_zero_residual_audit.py` 支持 `--policy-onnx`；play 配置无噪声/无 DR/精确笔观测、hold 1 s，读数为相对实际下发参考的笔中心误差。这些是对该组训练集内轨迹的评估，不是未见动作泛化；只覆盖前 150 步（完整 clip 约 496 帧）。三次退出码均 0。

| 策略/轨迹 | 最大误差 (mm) | P95 (mm) | 最小手—笔 gap (mm) | 有接触帧/150 | 最大 raw／processed action | 平均每步最大 processed action |
|---|---:|---:|---:|---:|---:|---:|
| 零残差（官方 hold=1 s，clip001） | 299.0 | 142.7 | −2.82 | 134 | 0／0 | 0 |
| 零残差（hold=0.02 s，clip001） | 149.1 | 148.6 | −1.92 | 140 | 0／0 | 0 |
| **发布 05 策略，clip001** | **5.47** | **4.43** | −4.58 | **150** | 1.97／0.60 | 0.48 |
| **发布 05 策略，clip002** | **9.11** | **6.34** | −2.80 | **150** | 2.21／0.60 | 0.58 |
| **发布 05 策略，clip003** | **16.14** | **15.30** | −2.58 | **150** | 1.60／0.60 | 0.52 |

**效果解读。** 对同一 clip001、同一 play 起点和初始状态，零残差会把笔掉到 149–299 mm 并失去指腹夹持；训练出的残余策略把误差压到 **5.47 mm 最大 / 4.43 mm P95**，150 帧全程保持接触，说明**这套数据和这套 RL 思路确实能学出一个稳定的手内接触控制器**，而不是参考轨迹本身零残差可实现。策略在 hold 期间就会闭合抓握（首步后接触从参考的 2 个 geom 增加到 5 个 geom：`finger1_tip_sensor`、`finger2_link3/4`、`finger3_link4`、`finger4_tip_sensor`），之后持续修正，因此参考数据即使首帧力闭合不足，训练仍可成功。同时可量化的边界也清楚：① 三个同组轨迹中 clip001 很好、clip002 尚可、clip003 最大/P95 已到 `16.1/15.3 mm`，组内质量不齐；② policy 输出频繁顶到 `processed=0.6` clip 边界，平均最大分量 0.48–0.58，raw 最大 1.6–2.2，说明它依赖接近饱和的大残差修正，不能按“只学小幅补偿”设计动作接口；③ 接触允许 2.6–4.6 mm 的软接触穿透，上游奖励没有穿透惩罚、终止阈值是 50 mm/60°，文档靠跟踪误差与播放观感选 checkpoint；因此若用我们此前自设的 10/5 mm、`gap≥−1 mm` 门去卡，连上游发布策略的 clip003（P95 15.3 mm）和全部三段的 `−1 mm` 穿透门都会不通过——**这些门需要重新校准为与任务目标一致的分层指标，不能把上游当黄金标准直接照搬**；④ 动作残差不是可选项：把 raw action 置零即退化为第 52 节失败基线。

**对 L20 后续训练的直接启示。** 1）参考数据只需提供运动学参考与轨迹，RL 策略可以在没有接触力标签的情况下学习接触稳定与抗扰；L20 现有参考数据/接触瑕疵不必先在离线阶段“完美化”到零残差可跟踪，重点应转向让 sim 训练与部署一致、并给策略足够残差权限。2）L20 若要复现这条路径，需补齐与上游对齐的接口：20/21 主动关节和被动 mimic 处理方式、动作 EMA `alpha=0.5`、clip `±0.6`、encoder bias、动作 mask、观测噪声/相机模型、域随机化与扰动课程、并行 GPU 环境规模和奖励/终止设计；当前 `L20ReferenceAction` 的 clamp ±0.3、无 EMA、无 mask 与上游差异很大，应先做接口对齐而不是直接比较训练效果。3）上游的成功不是“零残差数据可跟踪”的证据，而是“大规模并行 PPO + 强域随机化 + 观测噪声 + 残差策略主动建抓握”的结果；这支持 L20 走 P6 残差策略路线，但应在训练前先量化 L20 自身与 Hand2 的接触/求解器/手模型差异（`condim4` 扭转摩擦、capsule、`dt=5 ms`、`impratio=2.0`、质量/惯量），并把评估分成 50 mm 级生存/抓握、10 mm 级跟踪、P95 与穿透分阶段门槛。

本轮只新增 Wuji Hand2 已发布策略的 ONNX 评估支持与 3 份输出 JSON、更新本报告；未改 Wuji 仓库、Task 默认值、Wuji 配置、URDF、Mesh，未启动训练。

## 54. L20 对齐 Wuji Hand2 接口、接触/求解器差异核对与残差 RL 训练启动（2026-12-15）

**按用户决策调整路线。** 不再要求参考轨迹离线“完美化到零残差可跟踪”；改为像 Wuji Hand2 一样把参考只当运动学轨迹，用残差动作 + 并行物理仿真 PPO 学习稳定接触。为此在本地 Wuji 工作树（未提交 commit）修改/新增：

- `src/wuji_mjlab/tasks/pen_spin/mdp/actions.py`：`SingleHandResidualEMAAction` 支持动作目标为命令参考关节的**唯一子集**并按名字映射参考列；新增可选 `lead_frames`（默认 0，仅保留旧诊断兼容）。Hand2 全关节路径行为不变；L20 的 16 个执行器从 21 状态参考中取对应列，5 个被动 DIP 仍由 equality mimic 跟随，不进入动作维度。
- `src/wuji_mjlab/tasks/pen_spin/config/linkerhand_l20_left/env_cfgs.py`：新增 `l20_pen_spin_train_env_cfg(play=...)`，完整复用上游 Hand2 的残差动作、观测、奖励、域随机化、扰动课程和终止设计；保留旧 `l20_pen_spin_env_cfg` 诊断接口（但动作改为上游 `SingleHandResidualEMAAction`、观测补齐 policy/critic 完整项；物理仍保持旧诊断默认 `dt=1 ms/impratio=1/condim3/μ=1` 以不破坏既有复现）。训练/播放的全部接触与求解器设定可显式开关。
- `src/wuji_mjlab/tasks/pen_spin/config/linkerhand_l20_left/__init__.py`：注册任务 `LinkerHand_L20_PenSpin`（env_cfg=`l20_pen_spin_train_env_cfg()`，play_env_cfg=play=True，PPO runner 复用 Hand2 结构，`experiment_name=wuji_pen_spin_l20_left`）。
- 数据侧：`output/p5_l20_clip/clips/05_multi_axis_two_rotations/` 补齐官方 7 段 L20 转换 clip 并生成 `recipe_05_multi_axis_two_rotations.json`；`04_stable_grasp_rotation` 10 段也已转换。`01/02/03` 三组的转换因缺 `data/toporetarget-assets/pen_spin/rawdata/<group>/assets/pen250/asset.json` 元数据而失败（待补源资产元数据后可用同一 `build_clip` 转换），本轮先按与 Hand2 同组对照的 `05_multi_axis_two_rotations` 7 段训练。
- 诊断侧新增 `reports/l20_hand2_interface_contact_audit.py`（输出 `output/p5_l20_clip/l20_hand2_interface_contact_audit.json`）、`reports/l20_train_eval.py`（支持零残差或 ONNX policy 的 headless play 评估，记录误差/接触/mimic/残差）。

**接口与接触/求解器差异核对（配置与编译模型实测，来自审计 JSON）。**

| 项目 | L20 对齐训练/play | L20 旧诊断 | Hand2 训练/play |
|---|---|---|---|
| 物理步／控制 | `dt=5 ms`，decimation4（20 ms） | `dt=1 ms`，decimation20（20 ms） | `dt=5 ms`，decimation4（20 ms） |
| 求解器 | `impratio=2.0`，cone pyramidal，`nconmax=192`，`njmax=4096` | `impratio=1.0`，cone pyramidal，`nconmax=192`，`njmax=4096` | `impratio=2.0`，cone pyramidal，`nconmax=192`，`njmax=4096` |
| 动作 | `SingleHandResidualEMAAction`，16 维（16 主动+5 被动 mimic），scale0.5，clip±0.6，alpha0.5，mask_prob 训练0.06/play0，mask 3 DoF、1–5 步 | 同动作类/参数，16 维，mask0；`L20ReferenceAction` 已停用，旧诊断脚本仍满足 `action_dim=16` | 同动作类/参数，20 维全关节；训练 mask 0.06/3 DoF/1–5 步，play0 |
| 观测 | policy 157（motion93：21 参考关节+6 笔轴点+66 22link；+21 biased 关节位置+21 关节速度+6 相机笔位姿+16 last_action）；critic 310（再加22 link 位置+21 关节误差+66 link 误差）；训练 corruption True，play False | 同157/310、同 policy/critic 项（play-like 无噪声） | policy 155（motion89：20+6+63；+20+20+6+20）；critic 301（再加21 link+20+63）；训练 corruption True，play False |
| 训练采样/保持 | adaptive（0.5 s bin，20% 均匀+80% 失败率比例），hold prob0.15/(0.5,3.0) s；play uniform，hold 1.0 s | 旧诊断 uniform、hold prob1.0/(0.02,0.02)（reset 后无有效保持） | 同 L20 训练；play uniform/hold1.0 s |
| 手部接触材料 | condim4、priority1、friction=(0.7,0.005,0.0001)、solref=(0.02,1.5)、solimp=(0.9,0.95,0.001,0.5,2.0)（全部22个 `col_*` mesh） | condim3、priority0、friction=(1.0,0.005,0.0001)、solref=(0.02,1.0) | condim4、priority1、friction=(0.7,0.005,0.0001)、solref=(0.02,1.5)、solimp 相同（21个接触 geom） |
| 手部碰撞代理 | 全部为 L20 原碰撞 mesh（22 个 mesh；未做 capsule overlay） | 同 mesh | 10 个 capsule + 11 个 mesh（link2/3 capsule，link4/tip_sensor/palm 等 mesh） |
| 手部关节/equality | 21 关节、16 actuator、5 个 `mjEQ_JOINT` DIP mimic（`solref=0.005`） | 同 21/16/5，mimic `solref=0.002` | 20 关节、20 actuator、0 equality |
| 手总质量 | 1.2 kg | 1.2 kg | 0.6878 kg |
| 笔 | 质量0.030 kg；condim3/priority0/friction=(1.0,0.005,0.0001)；训练质量/尺寸 DR，play `pin_pen_dimensions_to_hardware` | 质量0.0255 kg；其余同左 | 质量0.030 kg；同左（训练 DR/play pin 硬件） |
| 事件/奖励 | 与 Hand2 相同：object_com、robot/torsional friction、contact_params、object_mass、pd_gains、encoder_bias±0.01（21关节）、robot_link_inertial、dof_armature、joint_friction、effort_limits、object_disturbance、fingertip_random_force、pen_dimensions；8 项 reward、7 metrics、5 terminations、linear_step_curriculum（240k/40k） | 仅 reset 事件、无 reward/metrics/termination | 同 L20 训练/play；事件顺序仅 `fingertip_random_force` 与 `pen_dimensions` 相邻位置互换 |

**核对结论。** 动作公式、EMA/clip/encoder_bias/mask、观测维度构成、训练采样/保持、奖励/DR/课程、`dt=5 ms`、`impratio=2.0`、手部 `condim4/priority1/friction0.7/solref1.5/solimp` 已按 Hand2 对齐；L20 与 Hand2 的剩余结构性差异是：①L20 为 21 关节中 16 主动 + 5 被动 DIP mimic，动作16/观测157/310；②L20 碰撞仍是 22 个拟合 mesh，没有换成 Hand2 的 capsule overlay（capsule 拟合需要 L20 专属验证，本轮未凭空替换）；两者仍有 `CYLINDER–MESH` 单接触限制警告。这些差异在后续训练效果差时需要作为消融项。首次 GPU smoke 暴露训练配置未设模拟容量导致 `nefc overflow`（njmax 太小），已按 Hand2 设置 `nconmax=192, njmax=4096` 修复，重启后日志 0 次 overflow。

**对齐 play 的零残差基线（L20 group05 clip001，150 步 = 3 s，`l20_play_zero_aligned_clip001_150.json`）。** hold=1.0 s 时 reset `time_steps=-49`、实际笔 qvel 全零、源速度零化；首帧参考接触为 `thumb_distal`、`index_middle`；随后笔在自由动力学下下落，第 10 步误差 `49.9 mm`、第 20 步 `71.1 mm`、第 49 步（hold 结束前）`119.1 mm`；150 步最大/P95 误差 `127.1/125.1 mm`，最小 gap `−2.38 mm`，有接触 135/150，主动角加速度/行为使 `max_mimic_residual=0.0213 rad`；第 50–52 步后主要靠掌部/近节接触，失去参考指腹夹持。这个结果与第 52 节 Hand2 零残差（299 mm 最大）方向一致，确认 L20 参考数据同样是“可能掉笔、需 RL 主动建抓握”的数据，不能把零残差失败当作数据不可用。

**L20 残差 RL 训练与首批 checkpoint 效果。** 使用注册任务 `LinkerHand_L20_PenSpin`、`05_multi_axis_two_rotations` 全部 7 段 L20 clip、单张 RTX 5090（`device=cuda:0`）、4096 环境 ×40 steps/iteration、上限 10,000 iterations、`SingleHandResidualEMAAction`（16 维，alpha0.5，clip±0.6）、PPO Hand2 配置（actor 1024-512-256，critic 1024-1024-512-256，lr1e-4，4 epochs/32 minibatches），`--agent.logger tensorboard --agent.upload-model False`，`save_interval=100`。训练日志在 `output/p5_l20_clip/l20_train_05_aligned.log`，运行目录 `logs/rsl_rl/wuji_pen_spin_l20_left/2026-12-15_21-07-11_PenSpin_L20_05_aligned/`。修复 `nconmax=192/njmax=4096` 后无 `nefc overflow`，稳态约 `2.0 s/iteration`（约 `82k` 控制步/秒，10k 迭代预计约 5.5 h）；训练指标持续改善：iteration 0/72/144 的 `Mean reward` 分别约 `0.69/7.14/14.42`，`Mean action std` 从 `0.49` 降到 `0.23`，`value loss≈0.68`、无 NaN；episode `object_position_error` 终止比例从约 `248` 降到 `23`，`object_orientation_error` 从约 `39` 降到 `4.4`。`onnx_export` 已验证 L20 checkpoint 可导出（obs157→act16，sidecar `reference_residual/scale0.5/clip±0.6/alpha0.5/ctrl_dt0.02`）；`reports/l20_train_eval.py --policy-onnx` 对 checkpoint 做 150 步 play 评估（play 无噪声/无 DR/精确笔观测，和训练环境同 play 配置）：

| 策略／clip | 最大误差 (mm) | P95 (mm) | 最小 gap (mm) | 有接触帧/150 | 最大 raw／processed | 平均 processed | 最大 mimic 残差 (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 对齐零残差，clip001 | 127.1 | 125.1 | −2.38 | 135 | 0／0 | 0 | 0.0213 |
| L20 iter100，clip001 | 119.6 | 109.5 | −2.65 | 128 | 1.67／0.60 | 0.484 | 0.0584 |
| **L20 iter200，clip001** | **29.25** | **28.33** | −2.65 | **150** | 1.29／0.595 | 0.389 | 0.0782 |
| **L20 iter200，clip002** | **32.69** | **30.58** | −3.49 | **150** | 1.33／0.589 | 0.384 | 0.0768 |
| L20 iter200，clip003 | 126.0 | 125.7 | −2.49 | 130 | 2.43／0.600 | 0.572 | 0.0692 |
| **L20 iter500，clip001** | 35.66 | 32.85 | −4.54 | **150** | 1.31／0.600 | 0.478 | 0.0946 |
| **L20 iter500，clip002** | **29.68** | **29.02** | −2.66 | **149** | 1.64／0.600 | 0.524 | 0.0838 |
| **L20 iter500，clip003** | **42.73** | **42.43** | −2.41 | **150** | 1.22／0.573 | 0.497 | 0.0706 |
| **L20 iter1000，clip001** | 33.9 | 31.9 | −3.75 | **150** | 2.15／0.60 | 0.57 | 0.093 |
| **L20 iter1000，clip002** | 31.4 | 31.0 | −3.84 | **150** | 1.92／0.60 | 0.59 | 0.104 |
| **L20 iter1000，clip003** | 44.3 | 44.2 | −3.36 | **150** | 1.94／0.60 | 0.59 | 0.095 |
| **L20 iter1000，clip004** | 42.9 | 42.3 | −2.44 | 148 | 1.96／0.60 | 0.59 | 0.107 |
| **L20 iter1000，clip005** | 38.9 | 38.3 | −2.75 | 147 | 1.92／0.60 | 0.58 | 0.097 |
| **L20 iter1000，clip006** | 39.0 | 38.4 | −2.72 | 147 | 2.03／0.60 | 0.59 | 0.108 |
| **L20 iter1000，clip007** | 43.1 | 38.7 | −2.84 | **150** | 2.03／0.60 | 0.59 | 0.102 |
| 发布 Hand2 05 策略，clip001 | 5.47 | 4.43 | −4.58 | 150 | 1.97／0.600 | 0.480 | n/a |
| 发布 Hand2 05 策略，clip002 | 9.11 | 6.34 | −2.80 | 150 | 2.21／0.600 | 0.580 | n/a |
| 发布 Hand2 05 策略，clip003 | 16.14 | 15.30 | −2.58 | 150 | 1.60／0.600 | 0.520 | n/a |

**首批判断。** 到 iteration 200（约 8 分钟、训练预算 2%，且扰动/动作 mask/reset 噪声课程仍为 0，只有参数 DR 生效）L20 已从零残差在 clip001 上最大误差 `127→29.3 mm`、P95 `125→28.3 mm`、接触帧 `135→150`；clip002 同样 `32.7/30.6 mm` 且全程接触；clip003 仍是失败样本（`126 mm`，接触 130/150，75% 控制步 processed 顶到 0.6 clip 边界）。到 iteration 500（约 18 分钟、预算 5%，iteration 520 时 `object_pos_tracking_error_cm≈2.30`、`ETA≈5.5 h`、`1.9 s/iteration`），三段均不再掉笔：clip001 `35.7/32.9 mm`、clip002 `29.7/29.0 mm`、clip003 从 `126 mm` 大幅降到 `42.7/42.4 mm`，接触帧分别 `150/149/150`；把同一 iter500 checkpoint 在组内全部 7 段各跑 150 步，最大误差均值/中位 `39.5/40.8 mm`、P95 `38.7/40.2 mm`、最小 gap `−2.65/−2.38 mm`、接触帧合计 `1041/1050`（各段最大误差约 `29.7–46.9 mm`，其中 clip003/004/005 仍在 43–47 mm），说明策略已学会在整组参考上维持抓握但跟踪仍偏松、离 Hand2 发布策略的 `5–16 mm` 有明显差距；且 `processed` 平均 0.48–0.58、部分 clip 52–72% 控制步接近/顶到 0.6 clip 边界，说明当前残差修正幅度很大，策略仍在利用满权限学习抓握。iter500 的被动 DIP mimic 残差中位约 `0.012–0.031 rad`、最大 `0.071–0.099 rad`（约 4–5.7°），说明 5 个被动 DIP 的软 equality 在接触力下仍有非零偏差，是后续可与 `mimic_solref`/被动耦合建模一起消融的项。当前训练已先跑到 iteration 1000 checkpoint（停训时日志约 iteration 1028，约 34 分钟、训练预算约 10%；`model_1000.pt` 已保存且可继续 resume）。iter1000 训练指标继续改善：`Mean reward` 约 `59.1`（iter500 37.1）、episode `object_position_error` 终止约 `1.65`、`object_orientation_error` 约 `0.70`、`object_pos_tracking_error_cm≈1.96`、`object_ori_tracking_error_deg≈10.6`、`action std=0.20`、无 NaN；但 150 步 play 评估的全 7 段组均值最大/P95 误差约 `39.1/37.8 mm`（iter500 约 `39.5/38.7 mm`，仅小幅变化），接触帧 `1042/1050`，各段最大 `31.4–44.3 mm`；`processed` 均值升到 0.57–0.59，70–93% 控制步接近/顶到 ±0.6 clip 边界（raw 最大约 1.9–2.15），被动 DIP mimic 残差最大升到约 0.09–0.108 rad——后期训练仍在提高 reward/朝向/终止生存，但跟踪松弛度没有同步缩小，说明残差权限（clip 饱和）、被动 mimic/软 equality、mesh 接触代理或参考接触需求可能成为下一阶段瓶颈。停训是本次 pilot 评测范围决定，不代表已训练到 Hand2 推荐 10k；完整训练可从 `model_1000.pt` 继续（`--agent.resume`），后续应结合本节的组均值/分 clip 结果再决定是否放宽残差 clip、调整 mimic 刚度或换接触代理。

复现命令：

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
# 接口/接触审计
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/l20_hand2_interface_contact_audit.py
# 对齐 play 零残差基线
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/l20_train_eval.py --steps 150 \
  --clip-id 05_multi_axis_two_rotations/clip_001 \
  --output output/p5_l20_clip/l20_play_zero_aligned_clip001_150.json
# 训练（GPU）
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY /home/chenyc/codes/wuji-mjlab/scripts/train/train_rsl_rl.py \
  --task LinkerHand_L20_PenSpin --agent.logger tensorboard --agent.upload-model False \
  env.scene.num_envs=4096 agent.max_iterations=10000 \
  agent.run_name=PenSpin_L20_05_aligned agent.save_interval=100
```

本轮完成接口/接触对齐与 pilot 训练：训练到 iteration 1000 checkpoint（停训约 1028，未到 Hand2 推荐 10,000），已按零残差、Hand2 发布策略和 L20 100/200/500/1000 多组 checkpoint 评估并记录到本报告；`model_1000.pt` 保留可继续训练，后续若继续可重点消融残差 clip 饱和、被动 DIP mimic/equality 刚度、L20 mesh 与 Hand2 capsule 接触代理差异及更长训练/扰动课程后段效果。

## 55. 续训启动、group01–03 数据修复与全长度基线对照（2026-12-15/16）

### 续训状态复核与命令

复核结果与此前交接一致：无训练进程运行，`output/p5_l20_clip/l20_train_05_aligned.log` 结束在 iteration 1028、无 `.exit` 文件，`logs/rsl_rl/wuji_pen_spin_l20_left/2026-12-15_21-07-11_PenSpin_L20_05_aligned/` 有 `model_0.pt`…`model_1000.pt`（每 100 保存）。从 `model_1000.pt` 用 `--agent.resume True` 续训到总计 10,000 iterations。注意 `rsl_rl` 的 `OnPolicyRunner.learn(num_learning_iterations)` 是**再训练**该数值次，因此从 iteration 1000 续训时传入 `agent.max_iterations=9000`（不是 10000），日志会显示 `Learning iteration 1000/10000` 直到 `9999`。新运行目录为 `logs/rsl_rl/wuji_pen_spin_l20_left/2026-12-15_23-39-48_PenSpin_L20_05_aligned_resume/`，日志 `output/p5_l20_clip/l20_train_05_aligned_resume.log`，完成时写 `l20_train_05_aligned_resume.exit`。`MjlabOnPolicyRunner.load()` 会恢复 checkpoint 中的 `infos.env_state.common_step_counter`；实测续训首步课程进度为 `0.0003`（约 40,060 步），与全局 iteration 1000 的课程位置一致，之后线性 ramp，`0.20 @ iter2000`、`0.26 @ iter2300`、`1.0 @ iter6000`。稳态约 `1.9 s/iteration`（4096 env ×40 steps），预计剩余约 4.7 h。训练在 tmux 会话 `l20_train_resume` 中运行；自动 checkpoint 评估在 `l20_ckpt_sweep` 中运行（见下）。

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  WARP_CACHE_PATH=$PWD/output/p5_l20_clip/cache/warp \
  TORCHINDUCTOR_CACHE_DIR=$PWD/output/p5_l20_clip/cache/torch \
  MPLCONFIGDIR=$PWD/output/p5_l20_clip/cache/matplotlib \
  $PY /home/chenyc/codes/wuji-mjlab/scripts/train/train_rsl_rl.py \
  --task LinkerHand_L20_PenSpin --agent.logger tensorboard --agent.upload-model False \
  --agent.resume True \
  agent.load_run=2026-12-15_21-07-11_PenSpin_L20_05_aligned \
  agent.load_checkpoint=model_1000.pt env.scene.num_envs=4096 \
  agent.max_iterations=9000 agent.run_name=PenSpin_L20_05_aligned_resume agent.save_interval=100
```

续训期间训练指标缓慢改善：`Episode_Metrics/object_pos_tracking_error_cm` 从 `1.89 @ iter1000` 降至 `1.75 @ iter2300`，`object_ori_tracking_error_deg` 从 `10.6°` 降至 `10.2°`，`Episode_Termination/object_position_error` 约 `1.3–2.1`，`Mean action std` 维持 `0.20`（接近 `min_std`），`actuator_saturation_share` 约 `0.1–0.2%`（驱动力限仍未成为饱和瓶颈），无 NaN；课程扰动/mask/reset 噪声在 `0→0.26` 线性增强。这些是**训练分布 + DR/噪声/mask** 下的数字，不能替代下面的无噪声 play 全长度评估。

### group01–03 转换元数据修复与 40 段 clip

根因：group01–03 使用旧 `pen` 资产（STL 轴向为 +X、原点在中心，`assets/pen/asset.json` 只有 `mass_kg` 和 `mesh_sha256`），其诊断侧车把 `object_pose_w` 存为**已经是 wuji-mjlab +X 追踪系**的姿态，因此不需要 `source_to_capture_rotation`；group04–05 使用 `pen250`（捕捉系 +Z 轴向），`rawdata/<group>/assets/pen250/asset.json` 提供 `source_to_capture_rotation`。旧 `reports/p5_l20_clip_smoke.py:build_clip()` 硬编码了 `pen250` 元数据路径和旋转，且把全局 `contract.json` 的整份字典（含 `source_to_mjlab_quat_wxyz`）作为所有 group 的比较对象，导致 group01–03 转换时既找不到 `assets/pen250/asset.json`、也会因旋转四元数不同而被拒绝。

修复：

- `reports/p5_l20_clip_smoke.py`：从诊断侧车 `object_names` 读取实际对象名，读取 `rawdata/<group>/assets/<object_name>/asset.json`；有 `source_to_capture_rotation` 则使用，旧 `pen` 资产明确使用单位阵；`contract.json` 仅比较/校验 `joint_names`、`link_names`、`active_joint_names`，已有文件保持不覆盖（其 `source_to_mjlab_quat_wxyz` 是原 04/05 `pen250` 的转换参数，不再是全 catalog 的公共字段）。转换日志逐 clip 输出 object 名、帧数、旋转四元数。
- 新增 `reports/l20_convert_groups.py`：批量转换剩余 clip、生成每组多段 recipe `recipe_<group>.json`（已存在的单个 clip recipe 不覆盖），并用 `resolve_recipe(..., verify_clip_hashes=True)` + `SingleHandTrackingReader(joint_count=21, link_count=22)` 逐组校验 SHA-256、帧数和宽度。

结果：40 段全部转换并通过校验，记录在 `output/p5_l20_clip/l20_convert_groups_verify.log`：

| group | clip 数 | 各 clip 帧数（按 clip 序号） | 总帧数 |
|---|---:|---|---:|
| `01_single_axis` | 10 | 368, 451, 372, 390, 316, 396, 436, 342, 458, 449 | 3978 |
| `02_continuous_single_axis` | 4 | 959, 657, 968, 845 | 3429 |
| `03_continuous_multi_axis` | 9 | 969, 766, 1053, 1191, 959, 972, 1015, 995, 989 | 8909 |
| `04_stable_grasp_rotation` | 10 | 493, 439, 464, 455, 431, 449, 454, 381, 406, 373 | 4345 |
| `05_multi_axis_two_rotations` | 7 | 495, 688, 769, 738, 864, 760, 872 | 5186 |

对应新 recipe：`output/p5_l20_clip/recipe_01_single_axis.json`…`recipe_05_multi_axis_two_rotations.json`（05 原有文件未变）。**当前训练仍然只使用 group05 的 7 段**；01–03 和 04 只作为未见组评估与后续多组训练的入口。

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/l20_convert_groups.py \
  --groups 01_single_axis 02_continuous_single_axis 03_continuous_multi_axis --verify-all
```

### 全长度评估方法与和旧 150 步口径的一致性

新增评估工具（均不改 Task 默认值/资产）：

- `reports/l20_eval_full.py`：在 `l20_pen_spin_train_env_cfg(play=True)` 上用 seed 7、官方 play 首帧保持（默认 1.0 s）跑**整个 clip**。控制步数取 `hold_steps + T - 1`（例如 clip001 的 T=495 → 544 步），并设置 `cfg.auto_reset=False`，使最后一步 `reference_end` 终止时返回的是终止状态而不是 reset 状态；记录每个控制步在 `env.step` 前实际下发的参考帧误差（`pen_error_to_applied_ref_m`）、手—笔接触/穿透、processed/raw action、mimic 残差，以及首 150 步、hold 段、按 applied frame 分窗、>50 mm 帧数、无接触步数、动作饱和比例等汇总。支持配置级消融开关：`--residual-clip/--no-residual-clip/--action-scale/--alpha/--mimic-solref/--physics-dt/--pen-mass/--kp-scale/--kv-scale/--impratio/--cone/--hand-mass-scale/--capsule-proxy/--capsule-skip-metacarpals/--hold-s`。
- `reports/l20_eval_batch.py`：多 clip 并行（默认 4 进程）跑上述评估并按组聚合，输出 `{label}.summary.json` 与每 clip JSON；不覆盖已有结果（除非 `--force`）。
- `reports/l20_eval_analysis.py`：从每 clip JSON 的逐帧数据重算窗口统计并组合多个 label 比较；输出 `output/p5_l20_clip/eval_full/analysis_iter1000_vs_hand2.json`、`analysis_stages_1000_2000.json`。
- `reports/wuji_hand2_zero_residual_audit.py` 增加 `--full-clip`（同样 `auto_reset=False`、按 T 计算步数并记录 `steps_run/last_applied_frame/stop_reason/mean/median/error_at_step/饱和比例/接触段统计`）；新增 `reports/hand2_eval_batch.py` 用匹配的发布 checkpoint 对每个 group 各 clip 做全长度官方 play 评估；L20 零残差用 `l20_eval_batch.py` 不传 `--policy-onnx`。
- checkpoint 自动 sweep：`reports/l20_checkpoint_sweep.py` 监视运行目录，在 `model_<k>.pt` 出现后复制到临时目录导出 ONNX（`l20_policy_iter<k>.onnx`，不覆盖运行目录已有文件），再对 group04+05 调 `l20_eval_batch.py`（4000/6000/10000 可选全 5 组）。tmux `l20_ckpt_sweep` 正在监视 2000…10000；实验 `l20_ablate_clip12_long` 另有第二个 sweep 监视其 1500/2000/2500/3000（label 前缀 `ablclip12_iter`，评估时传 `--residual-clip -1.2 1.2` 以匹配其训练配置）。

**一致性验证**：全长度运行的首 150 步指标与旧 150 步脚本完全一致——iter1000 在 group05 全 7 段的 `first_150_max_mm` 均值 `39.10`、`first_150_p95_mm` 均值 `37.84`，对应第 54 节旧表 `39.1/37.8`；Hand2 发布 05 策略 clip001 全长度运行首 150 步 max `5.472` 也与旧 `hand2_policy05_play_hold1.0_150.json` 的 `5.472` 完全相同。因此下面所有旧 150 步口径的数字都可以从全长度结果的首 150 步窗口复现，同时新增了 clip 后段（150 步之后）的真实行为。

### 全长度基线：L20 iter1000、零残差与 Hand2 发布策略

group05（训练组，7 段）全长度汇总（误差单位为 mm；`f150max/f150p95` 对应旧 150 步口径；`>50` 为全 clip 最大误差超过 50 mm 的 clip 数；`≤10/≤50` 为最大误差分别 ≤10/≤50 mm 的 clip 数）：

| 策略／组 | max（组均） | P95（组均） | mean（组均） | f150max | f150p95 | holdmax | min gap | 无接触步 | 饱和步比例 | >50 clips | ≤10/≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L20 iter1000，group05 | 63.02 | 57.22 | 26.13 | 39.10 | 37.84 | 36.06 | −5.55 | 224/5529 | 0.37 | 1/7 | 0/6 |
| L20 零残差，group05 | 175.68 | 168.39 | 132.29 | 122.40 | 121.05 | 87.74 | −3.80 | 782/5529 | 0.00 | 7/7 | 0/0 |
| Hand2 发布 05，group05 | **16.59** | **13.88** | **7.22** | 12.13 | 10.60 | 6.32 | −5.36 | **0/5535** | n/a* | 0/7 | 0/7 |
| Hand2 零残差，group05 | 576.29 | 567.85 | 496.96 | 524.21 | 485.52 | 236.47 | −4.39 | 5040/5535 | 0.00 | 7/7 | 0/0 |

\* Hand2 动作同为 `residual_clip=±0.6`，其 `>0.599` 比例在 `hand2_05_release_full.summary.json` 中约 `0.45`；分析脚本因该配置字典不含 `residual_clip` 字段而显示 n/a。

Hand2 五个组各自的匹配发布策略全长度（`eval_hand2_full/hand2_release_allgroups_full.summary.json` 与 `hand2_05_release_full.summary.json`）：group01 meanMax `14.89`/mean `6.47`，group02 `16.79/7.80`，group03 `21.13/7.61`，group04 `13.49/6.00`，group05 `16.59/7.22`；所有组 contact 全帧（0 无接触步）、`min gap` 为 −3.22 到 −7.25 mm、全部 clip 最大误差 ≤50 mm、无 clip 最大误差 ≤10 mm。L20 iter1000 在未见组上：group01 meanMax `204.80`/mean `130.60`（无接触 `1676/4468` 步，`0/10` clip ≤50 mm），group02 `162.62/124.46`（`589/3625`，`0/4`），group03 `272.51/229.42`（`7824/9350`，`0/9`），group04 `84.48/51.67`（`561/4835`，`5/10`）。四个未见组中多数失败是 reset/hold 或早期就掉笔（见逐 clip JSON 的 `contact_segment_frame_counts` 与 `no_contact_steps`）。因此：**当前只训练 group05 的策略不能直接泛化到 01–03/04；上游 Hand2 也是每个 motion group 单独训练一个 checkpoint，若 L20 要覆盖全部 5 组，应按上游做法逐组或联合多组重训，而不是复用 05 策略。**

**关键观察（“39 mm 停滞”的口径）**：对 iter1000 在 group05，全长度 max 的组均 63.02 mm 明显大于旧 150 步口径的 39.10 mm，因为 7 段中 clip003 在全长中段掉落（最大 `207.5 mm @ applied frame 623`；自 applied frame 494 起接触间歇丢失、applied frame 571 后永久失去手—笔接触、首超 50 mm 在 frame 506 左右；其 150 步最大仅 44.3 mm，旧口径完全看不到后段失败）。其余 6 段全长度最大在 `33.9–43.1 mm`、均值误差在 `16–21 mm`；而 150 步窗口（1 s hold + 约 100 个 applied frame）的组均 `f150max=39.10` 几乎全部由 reset/hold/前 100 帧收敛过程贡献：hold 段最大误差组均 `36.06 mm`（Hand2 为 `6.32 mm`），首步误差只有 2–4 mm，随后在约 10–15 步内升到 30–40 mm，之后逐渐收敛。用 `--hold-s 0.02` 去掉 1 s 静态保持后，clip001 的 max 仍约 `33.93 mm`（均值 16.47→14.78、P95 30.91→28.89），说明**这不只是静态 hold 本身，而是从 reset 后 initial pen/finger 状态到策略跟踪平衡点的收敛瞬态**；但 150 步口径的“39 mm 停滞”确实主要量度的是这个瞬态，而不是全局稳态跟踪误差（后者组均约 16–18 mm）或长时程失败（clip003 类事件）。后续第 56 节将用 checkpoint 阶段与消融检验这个瞬态能否随训练/动作权限下降。

逐 clip、逐帧的完整数据在 `output/p5_l20_clip/eval_full/iter1000_full__<group>__<clip>.json`（含每个控制步的 applied/post frame、误差、接触 geom/gap/point、动作与 mimic 残差）；组级聚合在 `iter1000_full.summary.json`、`zero_iter0_full.summary.json`、`eval_hand2_full/*.summary.json`。复现一条完整评估：

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/l20_eval_batch.py --label iter1000_full \
  --policy-onnx output/p5_l20_clip/l20_policy_iter1000.onnx \
  --groups 01_single_axis 02_continuous_single_axis 03_continuous_multi_axis \
           04_stable_grasp_rotation 05_multi_axis_two_rotations --workers 4
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache TMPDIR=$PWD/output/p5_l20_clip \
  $PY reports/l20_eval_analysis.py \
  --summary output/p5_l20_clip/eval_full/iter1000_full.summary.json \
            output/p5_l20_clip/eval_full/zero_iter0_full.summary.json \
            output/p5_l20_clip/eval_hand2_full/hand2_05_release_full.summary.json \
            output/p5_l20_clip/eval_hand2_full/hand2_05_zero_full.summary.json \
  --output output/p5_l20_clip/eval_full/analysis_iter1000_vs_hand2.json
```

本轮新增脚本和结果均只写入 TopoRetarget 工作区；Wuji 仓库只保留此前未提交改动（另有本报告评估用到的只读 `hand2` 评估脚本位于 TopoRetarget）。未修改任何已有 checkpoint、Task 默认值、URDF/Mesh 或已有输出 JSON。

## 56. 阶段 checkpoint、eval-time 消融与训练期残差/接触代理消融（2026-12-16）

### 阶段 checkpoint 全长度对比（训练组 group05 与未见 group04）

下表全部为官方 play 配置（hold 1.0 s、无噪声、无 DR）下**整个 clip**的组均指标；`sat` 为 processed max 到达该 checkpoint 自身动作 `residual_clip` 上界的步比例（main 的 ±0.6 为 `>=0.599`；clip12 消融的 ±1.2 为相对 1.2 计算）。逐 clip 与逐帧数据在 `output/p5_l20_clip/eval_full/<label>__<group>__<clip>.json`，汇总在对应 `<label>.summary.json` 及 `analysis_stages_1000_2000.json`。

| 运行／全局 iteration | 组 | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | holdmax | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main 1000 | 05 | 63.02 | 57.22 | 26.13 | 39.10 | 37.84 | 36.06 | −5.55 | 224/5529 | 0.37 | 1/7 | 6/7 |
| main 1300 | 05 | 38.54 | 35.77 | 17.81 | 37.67 | 36.83 | 35.67 | −4.41 | 12/5529 | 0.59 | 0/7 | 7/7 |
| main 1400 | 05 | 77.69 | 73.45 | 28.34 | 40.07 | 37.79 | 38.54 | −3.84 | 193/5529 | 0.58 | 1/7 | 6/7 |
| main 2000 | 05 | 38.91 | 35.84 | 16.46 | 37.63 | 36.80 | 35.54 | −4.27 | 16/5529 | 0.69 | 0/7 | 7/7 |
| main 1000 | 04 未见 | 84.48 | 76.73 | 51.67 | 57.05 | 54.72 | 25.87 | −5.53 | 561/4835 | 0.32 | 5/10 | 5/10 |
| main 1500 | 04 未见 | 104.23 | 98.19 | 71.48 | 87.20 | 80.68 | 26.59 | −9.14 | 1277/4835 | 0.55 | 5/10 | 5/10 |
| main 2000 | 04 未见 | 125.76 | 120.32 | 91.62 | 115.23 | 113.03 | 52.78 | −5.19 | 1717/4835 | 0.69 | 5/10 | 5/10 |

要点：

1. **group05 全长度最差情况从 iter1000 的 63.0 mm 改善到 iter1300 的 38.5 mm，但之后到 iter2000 基本停在 38–39 mm**；同时旧 150 步/首 150 步口径的 `f150max/f150p95` 从 39.1/37.8 只变到 37.6/36.8，`holdmax` 组均 35.5–38.5 几乎不动。也就是说：iter1000→2000 的训练确实修掉了 clip003 的全长掉落与部分 clip 后段问题，但**没有压低 reset/hold 前 100 帧的瞬态误差，也没有把 P95 从 ~36 mm 拉向 10 mm 级**。iter2000 七个 clip 的最大误差为 34.9–43.7 mm（全部 ≤50 mm；没有 clip ≤10 mm），P95 27.1–42.2 mm，无接触步合计 16/5529（clip001/002/003/004/005/006/007 分别 1/1/2/3/3/5/1 步），min gap −2.54 至 −4.27 mm。
2. **动作饱和在 iter2000 上升到 69% 步触及 ±0.6**（iter1000 为 37%），而误差并未同步下降；训练日志 `object_pos_tracking_error_cm` 也从 1.89→1.75 缓慢改善，但 `Mean action std` 一直贴在 `0.20` 下界、驱动力饱和仅 ~0.1–0.2%。这更像策略在参考附近需要较大的残差目标来维持接触/姿态，而**不是**单纯 `clip` 上界或驱动力/PD 权限不足（见下面 eval-time 与 ±1.2 训练消融）。
3. **单 checkpoint 的全长最差 clip 会波动**：main iter1400 的 clip001 在 applied frame 322 起超 50 mm、frame 361 达 296.9 mm 并丢失接触（此前 iter1300 与之后 iter2000 都正常）；这说明单个 checkpoint 的“最差 clip”可能是一次长时程失手，需要结合前后 checkpoint 与多 clip 判断，不能只看一个迭代。
4. **未见 group04 没有随训练改善**：iter1000/1500/2000 的 `meanMax` 为 84.5→104.2→125.8 mm，虽然都有 5/10 个 clip 能保持 ≤50 mm，但失败的 5 个 clip 的失败时刻与严重程度在变（iter2000 中 clip001/003/007/010 在 hold 或早期即掉笔，clip009 早期误差 ~109 mm；clip002/004/005/006/008 全 clip 最大仅 21.7–29.2 mm、mean 9.4–14.2 mm）。因此当前**只训练 group05** 的策略在未见动作组上不稳定，不能据此认为 L20 跨组可复用；需要按 Hand2 的做法逐组或联合多组训练（见第 57 节）。

### eval-time 消融（固定策略，逐 clip 与单 clip 两套）

**(a) iter2000、group05 全 7 段（summary-only，`eval_full/abl_iter2000_*.summary.json`）：**

| 配置 | max 组均 | P95 组均 | mean 组均 | min gap | 无接触步 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 基线（±0.6） | 38.91 | 35.84 | 16.46 | −4.27 | 16/5529 | 对照 |
| eval 时放宽到 ±1.2 | 38.98 | 36.29 | 17.68 | **−8.09** | 16/5529 | 误差不变、穿透加深；sat 0.09（相对 1.2） |
| eval 时完全去掉 clip | 39.34 | 36.35 | 17.45 | **−9.24** | 16/5529 | 同上 |
| 手质量 ×0.733（匹配移动指节质量） | 38.65 | 35.88 | **15.89** | −6.06 | 13/5529 | mean 约改善 3.5%，max/gap 无明显改善 |
| 胶囊代理（零样本，21 个指节 geom 换成 PCA 胶囊） | **150.73** | **141.08** | **86.50** | −6.36 | **1289/5529** | 5/7 clip 掉笔；仅 clip004（29.7 mm）、clip007（25.2 mm）保持 ≤50 mm |

固定策略时，**把残差权限从 ±0.6 放到 ±1.2 或无限制不会降低 39 mm 量级的误差，反而把最深穿透从 −4.27 mm 拉到 −8/−9 mm**；手质量改变只有 ~3% 的 mean 差异；而接触代理从 mesh 改为胶囊（零样本）会让 5/7 clip 直接掉笔。胶囊是零样本跨物理评估（策略只在 mesh 接触上训练过），因此它的失败说明“mesh vs capsule 接触不是可忽略的细节、策略对接触几何敏感”，但**不能**据此断言 L20 不能使用胶囊——正确对照需要从相同起点在胶囊接触下重训（已排队做短程训练消融，见下）。

**(b) iter1000、clip001 单段全长度（每题只改一项；`abl_iter1000__05_multi_axis_two_rotations__clip_001__*.json`）：**

| 消融 | max | P95 | mean | min gap | 关键读数 |
|---|---:|---:|---:|---:|---|
| 基线 | 33.92 | 30.91 | 16.47 | −3.75 | mimic max 0.0930 rad，sat 0.267 |
| residual clip ±1.2 | 34.48 | 31.35 | 16.10 | −2.90 | 无改善 |
| 无 clip | 34.48 | 31.35 | 16.10 | −2.90 | 无改善 |
| alpha=1.0（关 EMA） | **211.20** | **206.63** | **80.40** | −10.56 | 失稳；EMA 是动作契约必需项 |
| mimic solref 0.002（dt=5 ms，refsafe 开） | 33.92 | 30.91 | 16.47 | −3.75 | 与基线逐项相同（refsafe 保护） |
| mimic solref 0.005 + 关 refsafe | 32.49 | 30.69 | 16.23 | −3.68 | mimic max 0.0298 rad（降 3×），跟踪基本不变 |
| mimic solref 0.001 + 关 refsafe | — | — | — | — | 第 1 步即数值不稳定终止，mimic 9.78 rad（5 ms 下过刚） |
| dt=0.001 s + mimic solref 0.002 | 31.84 | 30.09 | 17.32 | −2.82 | mimic max 0.0031 rad（降 30×），max 略好但 mean 略差 |
| cone=elliptic | 59.61 | 52.89 | 27.80 | −11.83 | 明显变差（策略在 pyramidal 上训练） |
| 笔质量 0.0255 kg | 33.85 | 31.02 | 16.06 | −3.71 | 与 0.030 kg 基本一致 |
| 手质量 ×0.733 | 32.25 | 31.21 | 16.29 | −2.80 | 基本一致 |
| kp×0.5 | 197.97 | 191.56 | 104.61 | −2.17 | 明显失稳（策略依赖训练时 PD 刚度） |
| kp×1.5 | 35.44 | 32.43 | 15.96 | −4.55 | mean 略降、max/gap 变差，无实质收益 |
| hold=0.02 s（去掉 1 s 静态保持） | 33.93 | 28.89 | 14.78 | −4.12 | mean/P95 下降约 1.7/2.0 mm，max 不变 |

**(c) 动作/观测噪声与 action mask 诊断（iter2000、group05）：** 用 `l20_eval_full.py --training-obs` 在训练配置下保留 policy 观测的 camera-model 噪声/dropout（±8 mm/±0.05 rad 回合偏置、每 tick ±2 mm/±0.015 rad、1 tick 延迟、突发 dropout）、关节位置 ±0.015 rad/速度 ±0.05 噪声与 ±0.01 rad 编码器偏置（本诊断中 reset 事件未加偏置，仅 startup 移除 DR 后为 0），并加常数 `mask_prob=0.06`（每步 6% 概率冻结随机 3 个 DoF 1–5 步；不随课程 ramp），同时去掉物体/指尖外力扰动 step 事件和所有 startup DR，其余 play 协议保持（1 env、uniform 单 clip、hold 1 s、无位置/朝向终止）。结果：group05 全 7 段 `max=39.05 / P95=36.33 / mean=15.78 mm、min gap −4.76 mm、无接触 13/5529`；对照干净 play 的 `38.91 / 35.84 / 16.46 mm / −4.27 mm / 16/5529`，几乎相同（iter2000 clip001 单段 `33.60/29.90/14.37 mm` 对干净 `34.92/29.82/14.70 mm`）。因此**相机/观测噪声与动作 mask 不是 play 中 39 mm 误差的原因，策略对这些训练侧扰动是稳健的**；尚未测试的是外力扰动课程（对象 6D 脉冲、指尖随机力）在 iter6000 满强度后的表现，这部分仍留给更长训练 checkpoint 的第 56.4/57 节。

这组单 clip 消融说明：**mimic 软约束的数值残差（0.09 rad → 0.003 rad）、笔/手质量、PD 刚度（在训练值附近）、pen 摩擦/质量问题、锥形摩擦模型都不是 39 mm 早期/全域误差的主因**；只有把 EMA 去掉或把 kp 降到 0.5 倍等直接改变动作/闭环行为的改动会显著恶化。去 hold 只让 mean/P95 小幅下降、max 不降，且 iter1000 的 clip001 在 hold 窗口本身误差均值约 30 mm（hold max 33.9 mm，见第 55 节），因此 39 mm 的早期误差主要是**从 reset 状态到跟踪平衡点的收敛瞬态**，而不是静态保持本身或某个求解器/材料参数单点错误。

### 训练期残差权限 ±1.2 消融（从 model_1000 续训，对照 main）

在 GPU1 上用同一任务/数据/4096 env/PPO 配置，仅把 `env.actions.joint_pos.residual_clip` 改为 `(-1.2,1.2)`，从原始 `model_1000.pt` 续训；两个连续段：`2026-12-15_23-51-37_PenSpin_L20_05_ablate_clip12`（iter 1000→1499，`max_iterations=500`）与 `2026-12-16_00-13-42_PenSpin_L20_05_ablate_clip12_long`（iter 1499→2999，`max_iterations=1500`，仍在跑）。评估该消融的 checkpoint 时必须同时传 `--residual-clip -1.2 1.2`（匹配训练动作契约），否则会错误地用 ±0.6 裁剪它的动作。相同全局 iteration 的 group05 全长度对照：

| 全局 iter | 运行 | max 组均 | P95 组均 | mean 组均 | f150max | holdmax | min gap | 无接触步 | sat（自身 clip） | >50 clips | ≤50 clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1300 | main ±0.6 | 38.54 | 35.77 | 17.81 | 37.67 | 35.67 | −4.41 | 12/5529 | 0.59 | 0/7 | 7/7 |
| 1300 | abl ±1.2 | 39.83 | 36.43 | 18.29 | 39.51 | 37.87 | −4.93 | 16/5529 | 0.02 | 0/7 | 7/7 |
| 1400 | main ±0.6 | 77.69 | 73.45 | 28.34 | 40.07 | 38.54 | −3.84 | 193/5529 | 0.58 | 1/7 | 6/7 |
| 1400 | abl ±1.2 | 39.64 | 36.79 | 18.29 | 39.15 | 36.33 | −4.19 | 15/5529 | 0.04 | 0/7 | 7/7 |
| 2000 | main ±0.6 | 38.91 | 35.84 | 16.46 | 37.63 | 35.54 | −4.27 | 16/5529 | 0.69 | 0/7 | 7/7 |
| 2000 | abl ±1.2 | 38.59 | 35.70 | 16.44 | 38.59 | 37.10 | −3.60 | 17/5529 | 0.09 | 0/7 | 7/7 |

未见 group04（只评估 group05 训练策略）：abl ±1.2 在 iter1500 为 meanMax `174.19`/mean `103.33`/无接触 `1422/4835`/`0/10` ≤50 mm；iter2000 为 `147.35`/`75.95`/`1323/4835`/`3/10` ≤50 mm。作为对照，main ±0.6 在 iter1500/2000 为 `104.23`/`71.48`/`1277/4835`/`5/10` 与 `125.76`/`91.62`/`1717/4835`/`5/10`。同期 abl 训练日志的 `object_pos_tracking_error_cm` 与 main 同量级（iter1300 1.85 vs 1.94；iter2000 附近 ~1.75–1.85），`Mean reward` 同量级，`actuator_saturation_share` 也 ~0.1–0.2%。

**判断：** 把残差权限加倍到 ±1.2 并没有降低 group05 的全长度误差或 39 mm 早期收敛瞬态（iter1300 甚至略差、iter2000 基本相同）；它的主要可见效果是动作分布变大（processed mean 约 0.7、sat 仅 ~5–9% 于 ±1.2）以及可能让训练单步更平滑地避开 iter1400 类的单 clip 失手，但在未见 group04 上表现更差（1500/2000 均不如 main）。因此**当前不建议把默认 residual_clip 从 ±0.6 放宽**；±0.6 上 69% 的饱和是“策略习惯性使用满残差”的表现，而不是 39 mm 误差的充分原因。主训练与 ±1.2 消融在 iter2500/3000 的结果将在完成第 56.4 节补充；当前证据已足以排除“单纯 clip 权限不足”作为主因。

**待完成（写作时仍在运行）**：main 3000+、abl ±1.2 的 2500/3000、以及由 `l20_capsule_train` 排队、待 clip12-long 结束后在 GPU1 自动启动的胶囊代理训练消融（从原始 `model_1000.pt` 续训 400 iter，`l20_ablation_train.py --capsule-proxy`，评估时需同样传 `--capsule-proxy`）。这些结果与后续结论将在本报告末尾继续追加，不覆盖以上任何已有输出。

### 56.4 iter2500/3000 更新：group05 平台持续，未见组继续退化

| 全局 iter | 运行 | 组 | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | holdmax | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2500 | main ±0.6 | 05 | 38.33 | 35.71 | 16.38 | 37.76 | 36.53 | 35.58 | −4.31 | 19/5529 | 0.70 | 0/7 | 7/7 |
| 2500 | abl ±1.2 | 05 | 38.25 | 35.39 | 16.96 | 38.25 | 36.85 | 36.63 | −4.90 | 21/5529 | 0.21 | 0/7 | 7/7 |
| 2500 | main ±0.6 | 04 未见 | 165.62 | 157.44 | 114.31 | 101.73 | 98.52 | 49.49 | −6.05 | 2053/4835 | 0.63 | 7/10 | 3/10 |
| 2500 | abl ±1.2 | 04 未见 | 114.51 | 108.97 | 78.97 | 82.16 | 78.47 | 49.15 | −6.96 | 1224/4835 | 0.44 | 5/10 | 5/10 |
| 3000 | main ±0.6 | 05 | 38.01 | 33.90 | 15.92 | 37.27 | 35.40 | 34.49 | −4.44 | 17/5529 | 0.75 | 0/7 | 7/7 |
| 3000 | main ±0.6 | 04 未见 | 194.50 | 189.04 | 142.14 | 147.20 | 141.01 | 73.11 | −5.93 | 2561/4835 | 0.88 | 9/10 | 1/10 |

（`output/p5_l20_clip/eval_full/iter3000_full.summary.json`、`ablclip12_iter2500_full.summary.json`、`main_iter2500_full.summary.json`、`analysis_2500_3000.json`。）

- group05 到 iter3000：max 仍 `38.0 mm`（逐 clip `30.7–42.7 mm`）、P95 从 iter2000 的 `35.8` 缓降到 `33.9 mm`、mean 从 `16.5` 降到 `15.9 mm`、holdmax 仍在 `34.5 mm`、`f150max` 仍 `37.3 mm`；动作饱和 `0.75`。**从 iter1300 到 3000 共 1700 次迭代（且课程扰动已从 0 升到 0.4）都没有改变 37–39 mm 的早期/全局最差量级**；改善主要是 P95/mean 的缓慢下降（~1–2 mm）和个别 clip 后段失败的修复/波动。这进一步支持“39 mm 主要是 reset→跟踪平衡点的早期收敛瞬态”的判断，并说明当前默认训练在 group05 上处于缓慢收敛的平台期，而不是线性继续下降。
- 未见 group04 的退化趋势更清楚：iter1000→1500→2000→2500→3000 的组均 max 为 `84.5 → 104.2 → 125.8 → 165.6 → 194.5 mm`，≤50 mm clip 数为 `5/10 → 5/10 → 5/10 → 3/10 → 1/10`；逐 clip 失败集合还在迭代间跳变（iter2000 的 clip002/004/005/006/008 很好，iter2500 的 clip004/006 也失败）。这符合“只在 group05 上自适应采样训练导致对 group05 过拟合、跨组未见能力没有建立”的解释，也说明第 57 节建议按 Hand2 方式逐组/多组训练的必要性。
- ±1.2 消融在 iter2500 的 group05 与 main 基本一致（max `38.25 vs 38.33`、mean `16.96 vs 16.38`）；未见 group04 在 iter2500 反而好于 main（`114.5 vs 165.6 mm`、`5/10 vs 3/10` ≤50），与 iter1500/2000 时更差的方向相反——这再次表明**跨组未见表现是噪声很大的单 checkpoint 现象**，不能从一两个 checkpoint 推断结构优劣；但两个运行在 group05 上的核心结论一致：放宽到 ±1.2 没有突破 38–39 mm 的早期平台（iter2500 的 `f150max` 38.25 vs 37.76、`holdmax` 36.63 vs 35.58）。
- 补充消融：iter2000 group05 用 `--hold-s 0.02` 去掉 1 s 保持后为 `max 38.68 / P95 35.18 / mean 15.40 mm、无接触 13/5186`，对干净 play 的 `38.91/35.84/16.46 mm、16/5529`——同样说明 hold 只解释约 1–2 mm 的 mean 差异，max 不变；`--training-obs --action-mask-prob 0.06` 的相机/观测噪声与 mask 消融为 `39.05/36.33/15.78 mm`（见 56.2(c)），说明这些训练侧扰动也不是平台期的原因。

**仍在运行／排队（不等待它们阻塞本轮结论）**：main 主训练继续向 10k 运行（tmux `l20_train_resume`，日志 `output/p5_l20_clip/l20_train_05_aligned_resume.log`；`l20_ckpt_sweep` 会在 4000/5000/…/10000 自动复制 ONNX 并评估 04+05、在 4000/6000/10000 评估全 40 段；按 1.9 s/iter 预计 4000 约在 01:30、6000 约 02:35、10000 约 05:35）；abl ±1.2 继续到 2999（`l20_ablate_clip12_long`，其 `ablclip12_ckpt_sweep` 将评估 3000）；`l20_capsule_train` 待 ±1.2 结束后启动胶囊代理训练消融（400 iter），`ablcapsule_ckpt_sweep` 将评估 1300/1399；`l20_allgroups_train` 待胶囊训练结束后启动全 40 段联合训练消融（从 `model_1000.pt` 续训 400 iter，使用新建的 `output/p5_l20_clip/recipe_all_groups.json`，40 clip 已验证可读取）。这些后续结果会落在 `output/p5_l20_clip/eval_full/ablcapsule_iter*`、`iter4000_full` 等新文件中，不会覆盖本报告已列出的任何文件。

### 56.5 ±1.2 消融最终 checkpoint 与胶囊代理训练消融结果

**±1.2 消融最终 checkpoint（`model_2998.pt`，全局 iter2998；评估传 `--residual-clip -1.2 1.2`，label `ablclip12_iter2998_full`；原 `ablclip12_ckpt_sweep` 等待的 `model_3000.pt` 不存在，因为 1500 次迭代从 1499 跑到 2998，最终保存为 2998）：**

| 运行／组 | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| abl ±1.2 iter2998，group05 | 70.21 | 67.27 | 26.31 | 37.19 | 35.95 | −4.45 | 317/5529 | 0.34 | 1/7 | 6/7 |
| main ±0.6 iter3000，group05 | 38.01 | 33.90 | 15.92 | 37.27 | 35.40 | −4.44 | 17/5529 | 0.75 | 0/7 | 7/7 |
| abl ±1.2 iter2998，group04 未见 | 148.43 | 142.45 | 88.10 | 84.25 | 81.59 | −7.19 | 1697/4835 | 0.43 | 7/10 | 3/10 |
| main ±0.6 iter3000，group04 未见 | 194.50 | 189.04 | 142.14 | 147.20 | 141.01 | −5.93 | 2561/4835 | 0.88 | 9/10 | 1/10 |

逐 clip 看，±1.2 在 group05 的 6 个 clip 上 max `29.7–42.4 mm`、mean `12.9–18.6 mm`，与 main 同级；唯一超 50 mm 的是 clip007 的后段掉落（max `268.05 mm`、mean `89.86 mm`、contact `623/921`）。因此 ±1.2 与 ±0.6 的差异仍是**同等量级的早期平台（f150max 37.19 vs 37.27）与随机/低频的单 clip 长时程失手**，前者在未见 group04 上略好（`148.4 vs 194.5 mm`，`3/10 vs 1/10` ≤50 mm），但没有 group05 跟踪收益；不建议为 39 mm 平台而改动默认 `residual_clip`。

**胶囊代理训练消融（`PenSpin_L20_05_ablate_capsule`，从原始 `model_1000.pt` 在胶囊碰撞体上续训 400 iter 到 model_1399；评估与训练同传 `--capsule-proxy`，另做 capsule→mesh 跨接触评估）：**

| 策略／评估碰撞体／组 | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capsule 训练 iter1300，胶囊评估，group05 | 47.91 | 42.66 | 18.15 | 35.64 | 32.32 | −5.15 | 6/5529 | 0.63 | 1/7 | 6/7 |
| capsule 训练 iter1399，胶囊评估，group05 | 75.15 | 68.98 | 27.57 | 36.32 | 33.83 | −7.55 | 248/5529 | 0.62 | 1/7 | 6/7 |
| capsule 训练 iter1399，**mesh 评估**，group05 | 113.30 | 108.43 | 49.58 | 47.09 | 46.16 | −6.22 | 419/5529 | 0.60 | 5/7 | 2/7 |
| capsule 训练 iter1399，胶囊评估，group04 未见 | 79.48 | 74.99 | 57.34 | 73.87 | 71.71 | −6.41 | 914/4835 | 0.55 | 3/10 | 7/10 |

逐 clip：capsule iter1399 在 group05 的 6 个 clip 上 max `33.7–42.0 mm`、mean `13.7–16.6 mm`（与 mesh 策略同量级），clip002 后段掉落（max `302.37 mm`、mean `103.19 mm`、contact `496/737`）；iter1300 时 clip002 已出现 `117.7 mm` 的偏差（contact 仅丢 2 步，说明是手内姿态/滑移偏差而非完全脱手）。训练日志也显示胶囊训练可正常学习（iter1300：`object_pos_tracking_error_cm=1.72`、`object_ori_tracking_error_deg=12.8°`、`finger_collision=-0.0045`，对比 main 同迭代 `1.94 cm / 10.5° / -0.0027`；无 NaN）。

**判断：** 接触代理从 L20 mesh 换成 21 个 PCA/包围盒宽度拟合的胶囊后，零样本策略在两个方向都显著失效（mesh 训练→胶囊评估在 iter2000 有 5/7 clip 掉笔、meanMax 150.7 mm；capsule 训练→mesh 评估 meanMax 113.3 mm、2/7 ≤50 mm），说明**接触几何/接触点数/曲率是策略分布的一部分，mesh 与 capsule 不可零样本互换**。但在胶囊接触下从同一 `model_1000.pt` 续训 300–400 iter 即可恢复到与 mesh 策略同级的 group05 跟踪（6/7 clip max 34–42 mm、mean 14–17 mm、早期 f150max 35.6–36.3 mm），并且**早期 35–39 mm 平台在两个接触代理下都存在且量级相同**——因此接触代理差异不是 39 mm 早期/平台误差的原因；它是影响接触力矩/穿透/长时程稳定和跨物理迁移的独立因素，且本次胶囊是粗略诊断拟合（半径按包围盒宽度均值，包含较大的掌部 metacarpal 胶囊，最小间隙最坏 −7.55 mm 比 mesh 的 −4.4 mm 更深），不能当作已验收的 Hand2 风格 capsule overlay；如要让 L20 接触模型更接近 Hand2，需要专门的 L20 capsule 拟合与验证并从头/充分重训。

## 57. 结论、验证门重估与后续工作（2026-12-16）

### 57.1 对“iter1000 后约 39 mm 停滞”的定位

综合第 55–56 节的全长度评估、阶段 checkpoint 和消融，可以把此前的“39 mm 停滞”拆成三件不同的事：

1. **旧 150 步口径的 39 mm 主要是 reset→跟踪平衡点的早期收敛瞬态，不是全 clip 稳态误差。** iter1000 在 group05 的旧 150 步组均 max/P95（39.10/37.84）可由全长度评估的首 150 步窗口严格复现；全长度 mean 误差只有 `26.1 mm`，iter1300/2000/2500/3000 的 mean 降到 `16–18 mm`、全 clip P95 约 `34–36 mm`、最大约 `38–39 mm`。前 100 个 applied frame 的误差从首步 2–4 mm 在约 10–15 步内升到 30–40 mm 后缓慢回落；holdmax 组均 `34–36 mm`，而 Hand2 发布 05 策略 holdmax 仅 `6.32 mm`、f150max `12.13 mm`。去 1 s hold（`--hold-s 0.02`）只降低 mean 约 1–2 mm、max 不变（iter2000 group05 `max 38.68 / P95 35.18 / mean 15.40 mm`），说明这是策略从 reset 状态开始的收敛速度/初始抓握建立问题，而非静态保持本身。
2. **长时程失败是另一件、更严重的事，旧 150 步口径看不到。** clip003 在 iter1000 的 150 步最大只有 `44.3 mm`，但全长度在 applied frame 494 起接触间歇丢失、571 后永久失去接触、最大 `207.5 mm`；main iter1400 的 clip001（`296.9 mm`）和 ±1.2 iter2998 的 clip007（`268.1 mm`）也是这一类单 clip 晚段掉落。它们在相邻 checkpoint 间随机出现/消失（iter1000 clip003 到 iter1300 已修好；iter1400 clip001 到 iter2000 也恢复），说明当前策略尚未获得稳健的长时程抓握，全长度最差 clip 与“>50 mm 帧数/无接触步”必须作为必报指标。
3. **39 mm 早期平台不是由残余动作权限、mimic 数值精度、质量/惯量、PD、锥形摩擦、观测噪声/mask 或接触代理单独造成的；训练仍在缓慢改善但尚未突破。** 逐项证据：
   - `residual_clip=±0.6` 在 iter2000/3000 有 `69–75%` 步触及边界，但 eval-time 放到 ±1.2/无限制误差不变且穿透加深（iter2000 group05 max `38.98/39.34` vs 基线 `38.91`，min gap `−8.09/−9.24` vs `−4.27`）；从 model_1000 起把训练 clip 改为 ±1.2 一直训练到 iter2998，group05 f150max 仍 `37.19`（main iter3000 `37.27`）、holdmax 同级、无接触步同级，未见 group05 收益。**±0.6 饱和是“策略使用大残差”的现象，不是 39 mm 的原因。**
   - 被动 DIP mimic：dt=5 ms 下 refsafe 使 solref 0.002 与 0.005 逐项相同；关 refsafe 用 solref 0.005 把 mimic 最大残差 0.093→0.0298 rad，跟踪不变（max 33.92→32.49、mean 16.47→16.23）；dt=1 ms + solref 0.002 把残差降到 0.0031 rad，max 31.84、mean 17.32；solref 0.001 在 5 ms 下数值失稳。数值耦合精度已足够，不是误差主因；尚未做的是显式 16 自由度刚性耦合/不同 mimic 比率的对照（属于硬件传动建模问题，现有 L20 固定比例来自源 URDF）。
   - 质量/惯量：笔质量 0.0255 vs 0.030 kg 跟踪基本不变；手总质量 1.2 kg 中 `hand_base_link` 固定掌体占 0.672 kg（对动力学不敏感），实际移动指节质量约 0.528 kg vs Hand2 约 0.387 kg（1.36×）；把移动质量统一 ×0.733 后 iter2000 group05 mean 16.46→15.89 mm（~3.5%），max 基本不变、min gap 变差；不是主因。
   - PD/驱动力：kp×0.5 明显失稳、kp×1.5 无收益；训练 `actuator_saturation_share` 仅 0.1–0.2%，驱动力限不是瓶颈；alpha=1（关 EMA）失稳，证明 EMA 过滤是学得的动作契约必需项。
   - 摩擦锥：pyramidal→elliptic 在 eval 时明显变差（max 59.6、min gap −11.8），策略是在 pyramidal 上训练的；此前零残差诊断的 elliptic 改善不能直接迁移到训练策略。
   - 观测噪声/动作 mask：训练配置的 camera-model 噪声/dropout + 关节噪声 + 6% mask 诊断在 iter2000 group05 得 `39.05/36.33/15.78 mm`，与干净 play `38.91/35.84/16.46 mm` 基本相同；策略对这些扰动稳健。外力扰动课程（对象脉冲、指尖力）尚未在该诊断中启用，留待 iter6000 满课程后评估。
   - 接触代理：零样本 mesh↔capsule 双向都不迁移（mesh 训练策略在胶囊上 5/7 clip 掉笔；capsule 训练策略在 mesh 上 meanMax 113.3 mm），但胶囊接触下续训 300–400 iter 即恢复到同级 group05 跟踪（6/7 clip max 34–42 mm、mean 14–17 mm，f150max 35.6–36.3 mm），**说明胶囊/网格是必须训练对齐的接触域差异，不是 39 mm 早期平台的成因。**
   - 训练进度与课程：截至 iter3000 只完成 30% 预算，`Mean action std` 贴 0.20 下界，训练 `object_pos_tracking_error_cm` 由 1.89 缓降到约 1.75–1.83；课程扰动/动作 mask/reset 噪声进度在 iter3000 约 0.4，iter6000 才到 1.0。**不能把当前 3000 次迭代的结果当作已充分训练结论**；但 1000→3000 的 group05 平台说明后续主要看更长训练/奖励与重置策略、以及逐组训练，而不是继续微调求解器常数。

### 57.2 候选原因消融汇总

| 候选原因 | 实验证据 | 判断 |
|---|---|---|
| 残差 ±0.6 权限不足 | eval 放宽 ±1.2/无限制误差不变；训练 ±1.2 到 2998 的 f150max 37.2 vs main 3000 37.3；仅动作均值变大、未见 group05 误差下降 | **不是 39 mm 平台主因**；饱和是策略使用满残差的表征；默认保持 ±0.6 |
| 被动 DIP mimic 刚度/数值耦合 | refsafe 关闭 solref 0.005 残差降 3×、跟踪不变；dt=1ms 残差降 30×、mean 略差；solref 0.001 失稳 | **数值精度不是主因**；显式 16-DoF 刚性耦合/传动标定未做，属后续建模项 |
| 质量/惯量差异 | 笔质量 ±17% 无影响；移动指节质量 ×0.733 仅 mean −3.5%、gap 变差 | **次要因素**；不是主因，可在 sim-to-real 域随机化覆盖内 |
| PD/驱动力限 | kp 0.5× 失稳、1.5× 无收益；驱动力饱和 0.1–0.2% | **不是主因**；当前 PD 已与策略耦合训练 |
| 摩擦锥/笔mesh代理 | cone elliptic eval 更差；此前 pen mesh24 诊断也未改善 | **不是当前策略跟踪主因**；训练摩擦标定仍需硬件数据 |
| 接触代理 mesh vs capsule | 零样本双向失效（150.7/113.3 mm），但胶囊续训恢复 6/7 clip 34–42 mm、f150 35.6–36.3 mm | **接触域差异真实、需训练对齐；不是早期平台主因**；粗略胶囊拟合穿透更深，正式对齐需专门拟合+充分重训 |
| 观测噪声/动作 mask/相机模型 | 训练观测+6% mask 得 39.05/15.78 mm，与干净 play 基本一致 | **不是 play 平台主因**；策略稳健；外力扰动课程待 iter6000 |
| 参考轨迹零残差不可跟踪 | L20/Hand2 零残差全长度 mean 132/497 mm、接触大量丢失；训练策略大幅改善 | **参考只作运动学目标、不能作为可行性门**；与第 52–54 节结论一致 |
| 只训练 group05 / 训练不足 | group05 在 1300–3000 维持 38 mm 早期平台且缓慢下降；未见 group04 的 meanMax 随训练从 84→194 mm 恶化；Hand2 按组训练各 13.5–21.1 mm | **当前最主要未解决项**：需要更长训练（≥6000 满课程、10k）和逐组/多组训练；同时早期 reset 收敛瞬态需新的训练/奖励或参考重参数化手段 |
| 长时程掉落（>50 mm、失接触） | main clip003@1000、clip001@1400；±1.2 clip007@2998；capsule clip002@1399；每 7 段约 1 段会随机出现 | **当前主要质量风险**：需全长度评估 + 长时程鲁棒性训练/排序选 checkpoint，不能只看 150 步或训练均值 |

### 57.3 验证门重估（50 mm 生存 / 10 mm 跟踪 / P95 / 穿透 / 接触 / 动作契约）

旧第 41 节暂行门（150 步 P95≤5、max≤10 mm、gap≥−1 mm、接触代理召回等）与第 53 节上游发布策略实测并不自洽：上游 Hand2 发布 05 策略同 150 步 max/P95 为 clip001 `5.47/4.43`、clip002 `9.11/6.34`、clip003 `16.14/15.30 mm`，全长度 7 段 max `11.99–23.24 mm`、P95 `9.80–20.80 mm`、min gap `−3.13 至 −5.36 mm`；它的 min gap 也全部不满足 `≥−1 mm`。因此建议按**分层、分口径**验收，不再用零残差作为唯一可行性门：

| 层级 | 指标（全部按实际下发参考帧） | 当前 L20 实测（iter2000–3000，group05） | Hand2 发布参考（全长度 group05） | 建议门槛 |
|---|---|---|---|---|
| A 生存/抓握 | 全 clip max ≤50 mm；无接触步比例 | 7/7 clip ≤50 mm；无接触 16–19/5529（0.3%）；iter1000 曾有 1/7 失败 | 7/7 ≤50；无接触 0/5535 | 全 clip max ≤50 mm 且接触缺失 <1%（逐 clip 统计）；**必须报告全 clip** |
| B 跟踪精度 | 全 clip P95、max；另报首 150 步/早期窗口 | P95 33.9–35.8、max 38.0–38.9 mm（iter2000–3000）；f150max 37.3–37.7；无 clip ≤10 mm | P95 9.8–20.8、max 12.0–23.2 mm（全 clip）；f150max 7 段范围 5.5–16.1（均值 12.1；旧 150 步口径 clip001–003 为 5.47/9.11/16.14） | 建议目标 P95≤10 mm、max≤20 mm（全 clip）为部署级；近上游级 P95≤20 mm、max≤30 mm 为过渡门；**L20 当前未过 10 mm 层**，早期收敛瞬态单独列为诊断项 |
| C 穿透/接触 | 全 clip min gap、gap 分布、接触段/帧比例 | min gap −2.4 至 −4.9 mm（iter2000 正常 clip）；胶囊粗略代理 −2.3 至 −7.6 mm | min gap −3.1 至 −5.4 mm（全组 −3.2 至 −7.3 mm） | 暂不以 `≥−1 mm` 硬卡（上游也不满足）；建议报告 min 与 P5/P95 并设 e.g. min ≥−6 mm（待摩擦/软接触标定），同时保持碰撞段不异常切换 |
| D 动作契约/数值 | processed 饱和比例、mimic 残差、驱动力饱和、无 NaN/失稳 | ±0.6 sat 0.69–0.75（策略依赖大残差）；mimic max 0.09–0.13 rad；驱动力饱和 0.1–0.2%；无 NaN | Hand2 sat 约 0.45、raw 最大 1.6–2.2；mimic n/a（20 主动） | 保留 ±0.6/scale0.5/alpha0.5/EMA 契约；不把高饱和当失败（上游同样依赖），但要求记录；mimic 数值门 <0.15 rad（当前可过，不参与跟踪判定） |
| E 未见泛化 | 逐组/逐 clip 全长度指标 | 当前仅训练 group05：group04 5/10→1/10 ≤50 mm 随训练变差；group01–03 大面积失败 | 每组单独策略：5 组 meanMax 13.5–21.1 mm、全部 ≤50 mm、接触全帧 | 部署到新动作组必须先在对应组数据上训练/验证；跨组零样本复用 L20 当前不达标 |

### 57.4 下一阶段工作建议

1. **完成主训练并评估完整课程：** 主运行 `PenSpin_L20_05_aligned_resume` 继续到 10,000（tmux `l20_train_resume`，日志 `output/p5_l20_clip/l20_train_05_aligned_resume.log`）；自动 sweep（`l20_ckpt_sweep`）会在 4000/5000/…/10000 保存 ONNX 并评估 group04+05，在 4000/6000/10000 评估全部 5 组（40 段）。重点看 6000 后满强度扰动/动作 mask/reset 噪声下的 group05 是否仍保持 ≤50 mm 生存与 38 mm 级早期平台，以及 10k 是否把早期收敛/P95 明显压低。
2. **逐组训练（优先）与联合多组训练（对照）：** 上游 Hand2 是 5 个 motion group 各一个 checkpoint；L20 的 group01–03 数据已修复、40 段 recipe 已就绪。短期用 `recipe_<group>.json` 从 `model_1000.pt` 续训 400 iter 的联合/逐组对照（已排队 `l20_allgroups_train`，使用 `recipe_all_groups.json`，结果见 57.5）；中长期按上游推荐预算对需要的组逐组训练 10k，并用同组 recipe 评估（不要再用 group05 策略跨组评估作为结论）。
3. **解决早期收敛与长时程掉落：** 当前两个主要行为问题是 reset/hold 后 100–150 帧的 30–40 mm 收敛瞬态，以及 1/7 clip 级的长时程滑移/掉落。建议下一轮小范围训练消融：提高 hold/reset 段采样与初始 150 帧奖励权重或增加首帧附近误差惩罚、训练更长的 episode/参考前缀、在奖励/终止里加入持续滑移或接触切换惩罚、按全长度最差 clip 做 adaptive sampling（当前 sampler 按 episode 失败率分 bin），并考虑参考重参数化/首帧无接触起始问题；同时保留全 clip 最差 clip 与无接触步作为选 checkpoint 指标。
4. **接触/耦合建模：** 若要以 Hand2 为对齐目标，先做经过 L20 专属验收的 capsule 拟合（当前粗略 21 胶囊已证可训练但穿透更深、跨物理不迁移），再与显式 16-DoF 刚性 DIP 耦合/硬件摩擦标定一起作为独立实验；在完成前保持 mesh + 5 条 mimic equality 的默认配置。
5. **评估工具与门：** 后续所有结论同时报告全 clip 与首 150 步口径、50 mm 生存、10 mm 跟踪、P95、min gap/接触连续性和动作饱和；不要在 150 步窗口或零残差基线上做“任务可行/不可行”的单点判断。

### 57.5 后续补充：main iter4000 全 40 段与联合多组训练消融（allgroups）

**main ±0.6 iter4000 全 40 段（自动 sweep，`iter4000_full.summary.json`；group05 平台未变，未见组继续恶化）：**

| 组 | n | max 组均 | P95 组均 | mean 组均 | f150max | holdmax | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_single_axis | 10 | 187.19 | 183.37 | 123.20 | 120.16 | 80.48 | −8.02 | 1345/4468 | 0.80 | 10/10 | 0/10 |
| 02_continuous_single_axis | 4 | 160.09 | 154.28 | 123.28 | 94.95 | 84.04 | −4.66 | 582/3625 | 0.85 | 3/4 | 1/4 |
| 03_continuous_multi_axis | 9 | 250.31 | 242.48 | 187.48 | 144.76 | 128.29 | −4.57 | 4531/9350 | 0.85 | 9/9 | 0/9 |
| 04_stable_grasp_rotation | 10 | 229.03 | 221.67 | 160.50 | 163.95 | 44.37 | −5.98 | 3438/4835 | 0.73 | 10/10 | 0/10 |
| 05_multi_axis_two_rotations | 7 | 38.94 | 33.47 | 15.49 | 38.47 | 34.70 | −5.32 | 21/5529 | 0.78 | 0/7 | 7/7 |

group05 per-clip max `31.4–44.7 mm`、mean `13.2–18.6 mm`；与 iter2000/2500/3000 相比仍没有突破 ~38–39 mm 平台，只有 P95 从 35.8→33.5 的缓慢下降。未见组 01–03 与 iter1000 相比基本持平或略差（204.8→187.2、162.6→160.1、272.5→250.3），group04 则从 84.5 恶化到 229.0 mm（5/10→0/10 ≤50 mm），说明只训练 group05 会让跨组未见能力持续退化。

**联合多组训练消融（从原始 `model_1000.pt` 在 `recipe_all_groups.json` 的 40 段上续训 400 iter，run dir `2026-12-16_01-24-05_PenSpin_L20_allgroups_ablate`；label `aballg_iter1300_full`/`aballg_iter1399_full`）：**

| 全局 iter | 组 | n | max 组均 | P95 组均 | mean 组均 | f150max | holdmax | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1300 | 04 | 10 | 65.89 | 60.25 | 36.50 | 36.30 | 27.42 | −8.88 | 345/4835 | 0.48 | 3/10 | 7/10 |
| 1300 | 05 | 7 | 36.78 | 31.84 | 17.31 | 33.94 | 28.76 | −4.00 | 10/5529 | 0.45 | 0/7 | 7/7 |
| 1399 | 01 | 10 | 117.63 | 114.00 | 65.96 | 38.61 | 25.24 | −4.74 | 717/4468 | 0.67 | 7/10 | 3/10 |
| 1399 | 02 | 4 | 196.07 | 191.25 | 130.58 | 94.48 | 23.76 | −5.62 | 1326/3625 | 0.67 | 4/4 | 0/4 |
| 1399 | 03 | 9 | 201.84 | 191.93 | 115.45 | 40.82 | 25.77 | −6.08 | 3413/9350 | 0.69 | 9/9 | 0/9 |
| 1399 | 04 | 10 | 72.72 | 65.89 | 37.50 | 30.59 | 23.43 | −3.43 | 470/4835 | 0.58 | 3/10 | 7/10 |
| 1399 | 05 | 7 | 37.04 | 33.11 | 17.50 | 36.51 | 29.19 | −3.82 | 9/5529 | 0.57 | 0/7 | 7/7 |

要点：

1. **联合多组训练（仅 400 iter、未增加任何预算）显著改善未见组的早期收敛与 group04 全 clip 跟踪，同时没有损害 group05。** group05 在同 iteration 与 main iter4000 相比：max `37.04 vs 38.94 mm`、P95 `33.11 vs 33.47`、mean `17.50 vs 15.49`（略高）、无接触 `9 vs 21`、min gap `−3.82 vs −5.32`、f150max `36.51 vs 38.47`、holdmax `29.19 vs 34.70`——早期瞬态和接触连续性、穿透都更好，mean 略差。group04 从 main 的 `229.0/160.5 mm`（0/10 ≤50）降到 `72.7/37.5 mm`（7/10 ≤50）、f150max 从 `163.95` 降到 `30.59`、holdmax 从 `44.37` 降到 `23.43`。group01/03 的早期指标也大幅改善（f150max `120.2→38.6`、`144.8→40.8`，holdmax `80.5→25.2`、`128.3→25.8`），全 clip meanMax 降至 `117.6/201.8`，但长时程仍多数 clip 失败（`3/10`、`0/9` ≤50 mm）。group02 最难，400 iter 后早期/全长仍 `196.1/130.6 mm`、`0/4` ≤50，需要更长训练和单独分析。
2. **主矛盾从“早期不收敛 + 未见组完全不泛化”转向“长时程抓握稳定 + 足够训练预算”：** 多组训练把 group01–04 的早期 30–40 mm 量级收敛建立起来（与 group05 同级），但长 clip 后段仍会失衡/掉落（组级 >50 mm 主要来自这些晚段事件）；group05 在 1000→4000 的 38–39 mm 平台也说明，早期 reset 收敛瞬态是跨接触代理、跨残差权限、跨质量/噪声都稳定存在的，需要在训练/重置/奖励层面继续处理，而不是继续调求解器常数。
3. **覆盖全部 5 组的建议路径：** 联合多组训练已显示可行性（同一 `LinkerHand_L20_PenSpin` 任务只需改 `env.commands.motion.recipe_path` 到 `recipe_all_groups.json`；所有 40 段已通过 SHA-256 和 21/22 维 reader 校验），且共享一个策略便于部署；若追求与上游 Hand2 对齐或进一步降低组间干扰，可按 `recipe_<group>.json` 逐组训练（需为其余 4 组各留训练预算）。当前主运行（只 group05、±0.6）保留作为对照并继续跑到 10k；其 `l20_ckpt_sweep` 会自动评估 5000/6000/…/10000 全组（4000 已完成），无需人工干预。

**当前运行/产物索引（截至本节整理时）：**

- 主训练：tmux `l20_train_resume`，`logs/rsl_rl/wuji_pen_spin_l20_left/2026-12-15_23-39-48_PenSpin_L20_05_aligned_resume/`，日志 `output/p5_l20_clip/l20_train_05_aligned_resume.log`；截至 2026-12-16 01:52 在 iter ~4400，预计 10k 约 05:30；自动 sweep tmux `l20_ckpt_sweep`（日志 `output/p5_l20_clip/checkpoint_sweep.log`）。
- ±1.2 消融：已完成到 model_2998（日志 `l20_train_05_ablate_clip12.log` + `l20_train_05_ablate_clip12_long.log`；评估 `ablclip12_iter*_full`）；`ablclip12_ckpt_sweep` 因等待不存在的 model_3000 已终止，最终结果用 `ablclip12_iter2998_full`（第 56.5 节）。
- 胶囊代理训练消融：完成到 model_1399（日志 `l20_train_05_ablate_capsule.log`，sweep `ablcapsule_ckpt_sweep` 已退出 0；结果 `ablcapsule_iter1300_full`/`ablcapsule_iter1399_full`、mesh 跨评估 `ablcapsule_mesheval_iter1399`，第 56.5 节）。
- 联合多组训练消融：完成到 model_1399（日志 `l20_train_05_ablate_allgroups.log`，sweep `aballg_ckpt_sweep` 已退出 0；结果 `aballg_iter1300_full`/`aballg_iter1399_full`，`analysis_4000_allgroups.json`）。
- 新脚本：`reports/l20_convert_groups.py`、`l20_eval_full.py`、`l20_eval_batch.py`、`l20_eval_analysis.py`、`hand2_eval_batch.py`、`l20_checkpoint_sweep.py`、`l20_ablation_train.py`；修改的既有 TopoRetarget 脚本：`reports/p5_l20_clip_smoke.py`（对象资产自动识别/缺旋转用单位阵/contract 只校验名称）、`reports/wuji_hand2_zero_residual_audit.py`（`--full-clip`）。
- 未修改任何已有 checkpoint、Task 默认值、URDF/Mesh、Wuji 仓库或先前输出 JSON；新结果均为追加文件。主训练、sweep 仍在运行，目标 10,000 iterations。

## 58. 主训练 10,000 iterations 完成与最终结果分析（2026-12-16 11:05）

### 58.1 完成状态、异常检查与新增评估

主续训 `2026-12-15_23-39-48_PenSpin_L20_05_aligned_resume` 于 `2026-12-16 05:24` 正常结束：`output/p5_l20_clip/l20_train_05_aligned_resume.exit` 内容为 `0`，日志 `l20_train_05_aligned_resume.log` 最后为 `Learning iteration 9999/10000`、`Time elapsed: 5:41:38`，运行目录有 91 个 checkpoint（`model_1000.pt`…`model_9900.pt` 每 100 个，加最终 `model_9999.pt`；`rsl_rl` 循环范围为 `1000..9999`，故**没有 `model_10000.pt`**）。自动 sweep 对 5000/6000/7000/8000/9000 的评估均完成；最后日志中的 `[timeout] waiting … model_10000.pt` 只是等待不存在文件名而退出（sweep exit 0），不是训练异常。

补做最终/近尾 checkpoint 全长度评估（均为新文件，不覆盖已有结果）：

- `model_9999.pt` → `output/p5_l20_clip/l20_policy_iter9999.onnx`；全 5 组 40 段评估 `output/p5_l20_clip/eval_full/iter9999_full.summary.json`（40 段全完成，exit 0）。
- `model_9900.pt` → `output/p5_l20_clip/l20_policy_iter9900.onnx`；group04+05 评估 `iter9900_full.summary.json`。
- 全阶段重算汇总 `output/p5_l20_clip/eval_full/analysis_iter1000_9999.json`（用 `reports/l20_eval_analysis.py` 对 1000…9000、9900、9999 的 per-clip 逐帧数据重算；验证了早期 150 步口径与旧表一致）。

**训练侧异常检查（不影响训练正常结束，但需记录）：** 日志无 Traceback/进程崩溃/NaN guard 触发；但课程 6000 满强度后出现偶发 RL 数值尖峰：223 个 iteration 的 `Mean value loss > 50`（5000–5999 有 70 个、9000–9999 有 69 个；极端如 iter5022 `5.46e9`、iter9159 `1.89e13`、iter9160 `9.67e12`），iter9372 有一次 `joint_acc_rms_rad_s2: nan` 与 `joint_vel_rms_rad_s: nan` 指标行；`Episode_Termination/unstable` 在 6000 后平均约 0.3%（最大单 iteration 约 10%，但 `unstable` 仅表示数值/状态异常终止，非 NaN guard 崩溃），`Mean action std` 由 0.20 略升到 0.22。尖峰后 checkpoint 仍可正常导出与评估（9900/9999 均健康且为最佳阶段），因此最终权重未被尖峰破坏；但训练指标在 6000 后没有继续改善：`object_pos_tracking_error_cm` 约 iter2000–3000 `1.8–1.9 cm` → 6500–9999 约 `1.92–2.10 cm`，`object_ori_tracking_error_deg` 从 `9.7–10.1°` 升到 `10.4–11.2°`，`Mean reward` 峰值约 iter2000–3000（`65–67`）→ 后期 `45–57`，`actuator_saturation_share` 仍仅 `0.1–0.4%`。

### 58.2 主训练阶段对比（group05 全 5 组里训练组；全长度、官方 play hold=1.0 s）

| checkpoint | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | holdmax | min gap | 无接触步 | sat | >50 clips | ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 63.02 | 57.22 | 26.13 | 39.10 | 37.84 | 36.06 | −5.55 | 224/5529 | 0.37 | 1/7 | 6/7 |
| 2000 | 38.91 | 35.84 | 16.46 | 37.63 | 36.80 | 35.54 | −4.27 | 16/5529 | 0.69 | 0/7 | 7/7 |
| 3000 | 38.01 | 33.90 | 15.92 | 37.27 | 35.40 | 34.49 | −4.44 | 17/5529 | 0.75 | 0/7 | 7/7 |
| 4000 | 38.94 | 33.47 | 15.49 | 38.47 | 36.24 | 34.70 | −5.32 | 21/5529 | 0.78 | 0/7 | 7/7 |
| 5000 | 39.51 | 33.74 | 16.28 | 39.05 | 37.13 | 36.06 | −5.10 | 25/5529 | 0.86 | 0/7 | 7/7 |
| 6000（课程满强度） | 100.52 | 95.07 | 50.90 | 33.61 | 32.46 | 30.10 | −6.03 | 830/5529 | 0.89 | 2/7 | 5/7 |
| 7000 | 38.62 | 33.30 | 15.72 | 37.47 | 35.79 | 34.51 | −4.70 | 16/5529 | 0.87 | 0/7 | 7/7 |
| 8000 | 38.22 | 31.98 | 15.91 | 36.39 | 34.43 | 31.95 | −5.99 | 11/5529 | 0.87 | 0/7 | 7/7 |
| 9000 | 62.24 | 56.10 | 23.35 | 36.55 | 35.07 | 32.22 | −5.49 | 300/5529 | 0.80 | 1/7 | 6/7 |
| 9900 | 36.40 | 30.65 | 15.19 | 34.98 | 33.15 | 29.44 | −6.73 | 10/5529 | 0.84 | 0/7 | 7/7 |
| **9999（最终）** | **35.69** | **29.26** | **15.34** | **34.43** | **32.56** | **26.92** | −5.39 | 13/5529 | 0.83 | 0/7 | 7/7 |

最终 `model_9999.pt` 逐 clip（group05）：max `27.7–42.4 mm`、P95 `23.0–38.3 mm`、mean `12.9–18.0 mm`，7/7 ≤50 mm，无 clip ≤10 mm；逐 clip max 为 clip001 `31.56`、002 `30.36`、003 `36.23`、004 `41.81`、005 `42.35`、006 `39.83`、007 `27.71 mm`，无接触步仅 13/5529（0.24%）。

**与 Hand2 发布 05 策略全长度参考对比**（同表第 55 节）：Hand2 max `16.59` / P95 `13.88` / mean `7.22 mm` / f150max `12.13` / holdmax `6.32` / min gap `−5.36`；L20 最终 9999 的 max/P95/mean 仍是 Hand2 的约 2.1–2.5×，但把 1000→9999 的 max 从 63.0 降到 35.7、P95 从 57.2 降到 29.3、mean 从 26.1 降到 15.3、f150max 从 39.1 降到 34.4、holdmax 从 36.1 降到 26.9。**结论：10k 训练带来的改善是真实但有限的，早期 reset/hold 收敛瞬态仍是主要误差来源（最终 clip 的 full max ≈ f150max ≈ 34–42 mm），且没有把 P95 拉到 10–15 mm 级；长时程 1/7 clip 级掉落在 6000/9000 仍随机出现，9999 恰好 7/7 通过 50 mm 生存。**

### 58.3 最终 checkpoint 在未见组（9999 全 40 段）与阶段 6000 对照

| 组 | 9999 max/P95/mean (mm) | 9999 f150max / holdmax | 9999 min gap | 9999 无接触步 | 9999 ≤50 clips | 6000 max/mean (mm) | 6000 ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01_single_axis | 204.60 / 189.77 / 111.95 | 93.73 / 58.30 | −7.50 | 1444/4468 | 0/10 | 185.51 / 121.20 | 1/10 |
| 02_continuous_single_axis | 195.29 / 187.23 / 135.82 | 94.73 / 77.09 | −7.48 | 597/3625 | 0/4 | 212.02 / 161.16 | 0/4 |
| 03_continuous_multi_axis | 218.88 / 210.78 / 175.17 | 153.38 / 141.27 | −11.52 | 5174/9350 | 0/9 | 233.04 / 187.88 | 0/9 |
| 04_stable_grasp_rotation | 124.81 / 121.02 / 88.51 | 85.86 / 66.91 | −5.83 | 1272/4835 | 5/10 | 211.12 / 166.19 | 1/10 |
| 05_multi_axis_two_rotations | **35.69 / 29.26 / 15.34** | **34.43 / 26.92** | −5.39 | **13/5529** | **7/7** | 100.52 / 50.90 | 5/7 |

- 只训练 group05 的主策略在未见组（01–03）到 9999 仍基本不可用（全组 0 clip ≤50 mm、无接触比例高、group03 min gap −11.5 mm）；group04 在 9999 为 5/10 clip ≤50 mm（`124.8/88.5 mm`），比 9000 好但与 1000 的 `84.5/51.7 mm` 也没有一致改善，说明**单组训练从未建立跨组泛化**。因此不应把 01–03 的失败解读为 Task 或零残差基线问题，而应按第 57.5 节的联合多组/逐组训练路线补齐数据覆盖。
- 6000 满课程阶段 group05 的 2 个 clip 掉落（clip001 255 mm、clip006 269 mm）在 7000/8000 又恢复，且早期 f150max 反而降到 `33.6 mm`；说明课程满强度的力脉冲/扰动会触发偶发长时程失手，但不代表早期收敛规律消失。最终 9999 已恢复 7/7 ≤50 mm。

### 58.4 产物与下一步

- 最终可用 checkpoint 排序建议（group05 全长度优先）：**`model_9999.pt` 最佳**（max 35.69、P95 29.26、f150 34.43、hold 26.92、7/7 生存）；`model_9900.pt` 接近（max 36.40、P95 30.65、mean 15.19、lost 仅 10/5529，但 min gap −6.73 更深）；`model_8000.pt` 第三（38.22/31.98/15.91，lost 11/5529，min gap −5.99）；**不建议 6000/9000**（各 1–2 个 clip 长时程掉落），2000–5000 为早期平台期。该排序仅针对 group05；未见组仍需按组训练/评估。
- 主训练与自动 sweep 已结束；ONNX 已导出 `output/p5_l20_clip/l20_policy_iter9999.onnx`（sidecar 显示 `reference_residual/scale0.5/clip±0.6/alpha0.5/ctrl_dt0.02`），评估汇总见 `iter9999_full.summary.json`、`iter9900_full.summary.json`、`analysis_iter1000_9999.json`（旧 5000–9000 summary 与 9900/9999 同时保留）。
- 后续优先级不变：① 逐组或联合多组训练（400 iter 联合消融已证明可行：group04 全 clip 从 `229→72.7 mm`、group05 不变、group01/03 早期 f150 `120/145→38.6/40.8 mm`）；② 针对早期 reset/hold 30–35 mm 瞬态和 1/7 clip 长时程掉落做重置/奖励/课程采样与更长训练；③ 接触代理（胶囊）与显式耦合只作为独立对齐实验，当前默认保持 mesh + ±0.6±mimic 默认。若未来需要继续超过 10k，可从 `model_9999.pt` 以 `agent.resume True`、`agent.load_run=2026-12-15_23-39-48_PenSpin_L20_05_aligned_resume`、`agent.load_checkpoint=model_9999.pt` 额外指定 `agent.max_iterations` 继续。*（注：本节为训练完成后补充，前文 57.5 节的“仍在运行”状态以此节为准。）*

## 59. 联合多组训练命令与最小验证（2026-12-16）

下一步采用同一 `LinkerHand_L20_PenSpin` 任务在全部 5 组 40 段上联合训练，使用 `output/p5_l20_clip/recipe_all_groups.json`（`resolve_recipe(..., verify_clip_hashes=True)` 复核为 40 clips、`frame_dt=0.02`）。做了两项最小验证：

- 从零启动 smoke：`env.scene.num_envs=64 agent.max_iterations=2`、无 resume、recipe override 为 `recipe_all_groups.json`，在 tmux 中 GPU 运行到完成，exit 0，日志出现 `Learning iteration 0/2`、`1/2`、`Iteration time ~2.7–3.9s`，无异常；测试目录/日志随后已删除。
- 此前 400 iter 联合消融 `2026-12-16_01-24-05_PenSpin_L20_allgroups_ablate` 使用相同 recipe override、4096 env、从 `model_1000.pt` 完整跑到 `model_1399.pt`，exit 0（第 57.5 节评估有效）。

后台训练的推荐命令（从零、全部 40 段、4096 env ×10,000 iter，每 100 保存；最终 checkpoint 为 `model_9999.pt`）：

```bash
cd /home/chenyc/codes/toporetarget
PY=/home/chenyc/codes/wuji-mjlab/.pixi/envs/default/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PWD/output/p5_l20_clip/cache
export TMPDIR=$PWD/output/p5_l20_clip
export WARP_CACHE_PATH=$PWD/output/p5_l20_clip/cache/warp
export TORCHINDUCTOR_CACHE_DIR=$PWD/output/p5_l20_clip/cache/torch
export MPLCONFIGDIR=$PWD/output/p5_l20_clip/cache/matplotlib
tmux new-session -d -s l20_allgroups_10k \
  "$PY /home/chenyc/codes/wuji-mjlab/scripts/train/train_rsl_rl.py \
   --task LinkerHand_L20_PenSpin --agent.logger tensorboard --agent.upload-model False \
   env.scene.num_envs=4096 agent.max_iterations=10000 \
   agent.run_name=PenSpin_L20_allgroups_10k agent.save_interval=100 \
   'env.commands.motion.recipe_path=/home/chenyc/codes/toporetarget/output/p5_l20_clip/recipe_all_groups.json' \
   > $PWD/output/p5_l20_clip/l20_train_allgroups_10k.log 2>&1"
```

日志 `output/p5_l20_clip/l20_train_allgroups_10k.log`，run 目录 `logs/rsl_rl/wuji_pen_spin_l20_left/<timestamp>_PenSpin_L20_allgroups_10k/`。若希望从已有 400 iter 联合消融热启动，可在同一命令上改为 `--agent.resume True agent.load_run=2026-12-16_01-24-05_PenSpin_L20_allgroups_ablate agent.load_checkpoint=model_1399.pt agent.max_iterations=8600 agent.run_name=PenSpin_L20_allgroups_continue`（其余参数、recipe override、4096 env 不变；其训练从全局 iter1399 继续到约 9998）。训练结束后可用 `reports/l20_eval_batch.py` / `reports/l20_eval_analysis.py` 按第 55–57 节同样的全长度口径评估全部 5 组 40 段。

## 60. 联合多组 10,000 iterations 训练结果分析（2026-12-16）

### 60.1 运行完成状态与训练日志检查

联合多组从零训练已完成：run 目录 `logs/rsl_rl/wuji_pen_spin_l20_left/2026-12-16_13-27-43_PenSpin_L20_allgroups_10k/`，日志 `output/p5_l20_clip/l20_train_allgroups_10k.log`（22.8 MB），迭代 `0..9999`、`Time elapsed: 6:31:41`、`Total steps: 1,638,400,000`，共 101 个 checkpoint（`model_0.pt`…`model_9900.pt` 每 100 个 + `model_9999.pt`）。由用户直接启动，未写 `.exit` 文件；日志正常结束在 iteration 9999、无 Traceback/崩溃、当前无残留训练进程，判定为**正常完成**。`params/env.yaml` 确认 `num_envs=4096`、`recipe_path=.../recipe_all_groups.json`、`residual_clip=±0.6`、`mask_prob=0.06`；`agent.yaml` 为 `max_iterations=10000`、`logger: tensorboard`。

训练指标与数值稳定性：课程在 iter2000/4000/6000 的进度为 0.2/0.6/1.0。`Mean reward` 在 iter3000 达到峰值 `30.51`，之后回落到 6000–8000 的 `18.5–21.7`，iter9000 处出现一次 `0.85`/`-24002` 尖峰，最终 iter9999 为 `25.15`；`object_pos_tracking_error_cm` 在 iter3000 最低 `2.308 cm`，iter9999 为 `2.421 cm`；`object_ori_tracking_error_deg` 由 `14.75°`（3000）升到 `15.01°`（9999）；`Mean episode length` 从 `253.5`（3000）降至 `214.2`（9999）；`Mean action std` 约 `0.20–0.22`；`actuator_saturation_share` 约 `0.1–0.4%`。和单组主训练类似，满课程后出现偶发 RL 数值尖峰：`Mean value loss > 50` 的 iteration 共 383 个（主要分布在 5xxx/7xxx/8xxx/9xxx，极端如 iter9251 `4.24e12`、iter9216 `1.13e11`、iter5192 `5.00e10`），iter9002 `Mean reward=-24002`，iter6614 有两条 `joint_acc_rms_rad_s2/joint_vel_rms_rad_s: nan` 指标行，`Episode_Termination/unstable` 在 2241 个 iteration 非零（平均约 3.2%，最大 12.5%）。同样无 NaN guard/进程崩溃；最终 iter9999 checkpoint 可正常导出与评估（见下）。

### 60.2 全 5 组 40 段全长度阶段评估

评估方式与第 55 节一致：官方 play 配置、hold 1.0 s、完整 clip、`auto_reset=False`、按实际下发参考帧计算误差。阶段 checkpoint 由 `reports/l20_checkpoint_sweep.py` 导出并评估（label `allgroups10k_iter<k>_full`，输出 `output/p5_l20_clip/eval_full/allgroups10k_iter*_full.summary.json` 与 `analysis_allgroups10k_stages.json`）。下表每格为 `max 组均 / mean 组均 (≤50 mm clip 数)`，另附组均无接触步；完整 P95/f150/hold/min gap 见 JSON：

| 全局 iter | 01_single_axis (10) | 02_continuous_single_axis (4) | 03_continuous_multi_axis (9) | 04_stable_grasp_rotation (10) | 05_multi_axis_two_rotations (7) | 全 40 段 min-max / mean-max |
|---:|---|---|---|---|---|---|
| 2000 | 96.2 / 51.0 (7/10) | 102.0 / 71.0 (2/4) | 237.4 / 112.2 (0/9) | 41.9 / 21.3 (8/10) | 153.6 / 55.8 (3/7) | 125.02 / 60.18，20/40 ≤50 |
| 4000 | 49.3 / 33.8 (9/10) | 120.3 / 47.6 (2/4) | 152.1 / 65.4 (3/9) | 58.0 / 28.9 (8/10) | **36.8 / 17.6 (7/7)** | **79.51 / 38.24，29/40 ≤50** |
| 6000（课程满） | 59.7 / 39.7 (9/10) | 122.7 / 48.2 (2/4) | 218.5 / 92.8 (0/9) | **39.8 / 21.9 (9/10)** | 39.6 / 19.9 (7/7) | 93.23 / 44.60，27/40 ≤50 |
| 8000 | 57.9 / 42.8 (9/10) | 99.6 / 66.6 (2/4) | 222.5 / 90.0 (0/9) | 53.7 / 24.4 (9/10) | 38.1 / 18.7 (7/7) | 94.57 / 46.98，27/40 ≤50 |
| **9999（最终）** | **34.0 / 21.2 (9/10)** | **88.7 / 44.3 (2/4)** | 222.9 / 99.7 (0/9) | 54.0 / 29.9 (9/10) | 65.0 / 28.4 (6/7) | 92.37 / 44.62，26/40 ≤50 |

最终 `model_9999.pt` 组级详细指标（全长度）：

| 组 | max 组均 | P95 组均 | mean 组均 | f150max | f150p95 | holdmax | min gap | 无接触步 | sat | ≤50 clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_single_axis | 34.03 | 31.11 | 21.21 | 31.25 | 28.46 | 26.75 | −7.32 | 20/4468 | 0.81 | 9/10 |
| 02_continuous_single_axis | 88.67 | 79.77 | 44.29 | 39.03 | 37.67 | 28.44 | −4.72 | 65/3625 | 0.79 | 2/4 |
| 03_continuous_multi_axis | 222.86 | 218.18 | 99.71 | 30.04 | 28.01 | 25.22 | −8.53 | 3758/9350 | 0.81 | 0/9 |
| 04_stable_grasp_rotation | 53.96 | 47.70 | 29.93 | 45.04 | 31.45 | 20.05 | −5.50 | 346/4835 | 0.84 | 9/10 |
| 05_multi_axis_two_rotations | 64.95 | 57.88 | 28.40 | 34.38 | 32.56 | 29.05 | −4.62 | 330/5529 | 0.86 | 6/7 |

### 60.3 结果解读

1. **联合多组训练显著解决了跨组未见问题中的“早期不收敛/完全不泛化”。** 与只训练 group05 的单组最终策略（第 58 节）相比，全 40 段的 `≤50 mm clip` 从 `12/40` 提升到最终 `26/40`（iter4000 为 `29/40`）；clip 加权的组均 max/mean 从约 `157/106 mm` 降到最终 `92.4/44.6 mm`（iter4000 为 `79.5/38.2 mm`）。逐组最大/均值改善非常明显：group01 `204.6/112.0 → 34.0/21.2`（9/10 达标）、group02 `195.3/135.8 → 88.7/44.3`（2/4）、group04 `124.8/88.5 → 54.0/29.9`（9/10）。早期 reset/hold 指标也在所有组显著下降：final 的 `f150max/holdmax` 为 group01 `31.3/26.8`、group02 `39.0/28.4`、group03 `30.0/25.2`、group04 `45.0/20.1`、group05 `34.4/29.1 mm`，对比单组最终策略的 group01–04 `85.9–153.4 / 58.3–141.3 mm`，说明联合训练确实让每个组都学会了 reset→跟踪平衡点的快速建立。
2. **主要剩余瓶颈变成“长时程抓握稳定”，尤其长 clip。** 最终 9 个失败 clip（>50 mm）中除 group01/clip_008（first >50 @ applied frame 99）和 group04/clip_009（@81）外，其余 7 个全部出现在长 clip 的中后段：group02 clip001（T=959，最大 @af=950）、clip004（T=845，@af=844）；group03 全部 9 段（T=766–1191）首次超 50 mm 在 af `416–759`、最大在 af `486–1069`；group05 clip005（T=864，最大 @af=650、first>50 @af=523）。group03 的早期 f150max 只有 `30.0 mm`，但组均 max `222.9 mm`、无接触 `3758/9350`（40% 步）——是典型的“开局正常、后段失衡/掉落”。group02 也是早期正常（f150 `39.0 mm`）但两个长 clip 后段失败。
3. **组间存在此消彼长的 checkpoint 波动，最终 9999 不是所有组的最佳。** group05 在单组训练最终为 `35.7/15.3 mm、7/7`，联合最终为 `65.0/28.4 mm、6/7`（除 clip005 外其余 6 个 clip max `34–40 mm`、mean `16–22 mm`，与单组接近；clip005 掉落拉高组均值）；联合训练的 group03 在 iter4000 最好（`152.1/65.4`，3/9），之后到 9999 反而变差（`222.9/99.7`，0/9）；group04 在 iter6000 最好（`39.8/21.9`，9/10）；group01/02 在 iter9999 最好（`34.0/21.2`、`88.7/44.3`）。因此：**若只用一个联合策略，综合最佳为 iter4000**（40 段 `29/40 ≤50`、clip 加权 max/mean `79.5/38.2`、full 训练无早期失败，group05 `36.8/17.6` 全部 7/7）；若按组选 checkpoint，group01/02 用 9999、group03/05 用 4000、group04 用 6000（但多 policy 部署需与 Hand2 按组部署方式对齐）。
4. **对标 Hand2 发布策略**（各组匹配策略全长度：group01–05 meanMax `14.89/16.79/21.13/13.49/16.59 mm`、mean `6.47/7.80/7.61/6.00/7.22 mm`、40/40 clip ≤50）：L20 联合最终在 group01 `34.0/21.2`、group04 `54.0/29.9` 已接近 2–3 倍差距；group02/03 仍远未达标（尤其 group03 的长 clip 后段）。与单组最终一样，全部组 min gap 仍为 −4.6 至 −8.5 mm（`≥−1 mm` 门依旧不适用）。
5. **训练/数值观察：** 联合训练在 6000 满课程后训练指标没有继续改善（reward 从 iter3000 峰值 30.5 回落到 18–25，termination object_position_error 从 6.8 升到约 10.9），并伴随 383 次 value loss 尖峰、1 次 reward 大跌、1 次 nan 指标行和频繁 `unstable` 终止；但最终/中间 checkpoint 评估均正常，没有崩溃或不可用权重。与单组 run 一样，后续若继续训练应关注满课程后的数值稳定（例如 value clipping/自适应 LR 或检查 NaN guard），并评估是否启用 `enable_nan_guard`。

### 60.4 产物与建议

- 评估产物：`output/p5_l20_clip/eval_full/allgroups10k_iter{2000,4000,6000,8000,9999}_full.summary.json`、逐 clip JSON、`analysis_allgroups10k_stages.json`；最终 ONNX `output/p5_l20_clip/l20_policy_allgroups10k_iter9999.onnx`，iter4000 ONNX `l20_policy_allgroups10k_iter4000.onnx`（以及 2000/6000/8000）；训练日志 `output/p5_l20_clip/l20_train_allgroups_10k.log`。
- 建议下一步：① 以 `allgroups10k_iter4000.pt` 或 `iter9999.pt` 为起点做**长时程稳定性专项**（重点 group03/02/05 长 clip 后段）：增大长 clip/晚段 bin 的采样权重、把失败 bin 的采样/课程与满课程扰动结合、增加 episode 最大长度/避免早停采样偏置、或加持续滑移/超时掉落惩罚；② 若需要部署单一策略，优先选 iter4000（综合最均衡且 group05 保持 7/7 ≤50 mm）；若需要最高 group01/02/04 精度再考虑 9999 或按组选 checkpoint；③ 继续跟踪价值函数尖峰与 `unstable` 终止，必要时加 NaN guard/梯度裁剪/降低学习率后期；④ 把长 clip 的全程回放用 `reports/l20_policy_replay.py --policy-onnx output/p5_l20_clip/l20_policy_allgroups10k_iter4000.onnx` 生成后用 Viser 人工核对失败时刻。
