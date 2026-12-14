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
