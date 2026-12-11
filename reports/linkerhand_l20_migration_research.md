# TopoRetarget 迁移到 LinkerHand L20：可行性调研与技术方案

日期：2026-12-11。报告持续追加；**当前 MJCF 文件状态以第 18 节为准**，前述章节保留历史试验记录。范围：源码、URDF、网格统计和无渲染 MuJoCo 数值检查；未训练、未改原 URDF/网格。证据等级：**确认**为代码或程序输出，**推断**为基于这些证据的工程判断，**待验证**为尚无测试。

## 1. Executive Summary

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

## 10. 分阶段实施计划（本轮均未执行）

| 阶段 | 前置条件 | 具体文件/内容 | 验证与成功标准 | 失败处理 |
|---|---|---|---|---|
| P0 模型审计 | 现有 URDF | 在 `linkerhand_l20/` 新增分析脚本/报告；逐 mesh 检测拓扑/惯性/碰撞距离 | 全 mesh 存在、质量惯量有效、初始穿透逐对解释 | 对问题 mesh 重建低复杂度代理，保留原件 |
| P1 MuJoCo 模型 | P0 | 新增 `linkerhand_l20/left/*.xml` 与独立 scene；加 tip sites、actuator、碰撞排除、腕部 | 编译，候选 16 个驱动关节与 actuator 一一对应、5 个 mimic 约束有效；无非预期初始深穿透 | 改代理/排除及零姿态 |
| P2 求解配置 | P1 | 新增 `toporetarget/robots/linkerhand_l20_left.json`，必要时独立映射配置；不覆盖 Wuji | HandSpec 校验通过；21 点 Jacobian 有效、qpos 长 27 | 调整 link/site 映射和掌对齐 |
| P3 小规模 PoC | P2 | 输出放 `output/linkerhand_l20_poc/`，短 GRAB clip | 统计关键点、末端、碰撞、限位、QP 耗时/失败率，并与同 clip Wuji 基线比较；具体阈值由任务设定 | 分离模型误差和优化目标误差 |
| P4 决策门 | P3 | 更新本报告的度量和决策 | 离线轨迹满足用途则停；需闭环 pen_spin 且有专门数据则进入 P5 | 若不可达，先修数据/目标 |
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
