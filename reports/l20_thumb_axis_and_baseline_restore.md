# L20 拇指轴异常确认与张开基线归零报告（2026-12-17）

## 1. 结论

- 拇指轴此前的“异常”不是通信错误或活动故障，而是**位置环稳态误差/机械回差（backlash/deadband）**：单轴往返或同指串口帧改变方向后，反馈码停在指令目标附近但仍差若干计数；持续/高频重发相同目标也不会消除静态残余。
- 已确认可重复的控制规律：
  - 四指 pitch/pip：从低码回到张开基线时，指令 252 稳态落在 251（−1）；改成指令 253 后稳态精确回到 252（原始基线），即 **+1 count 指令补偿**。
  - 拇指 yaw（反馈 slot 0 / 协议 ROLL）：指令 251 稳态 247（−4）；指令上限 255 稳态 250（更接近原始 251）。
  - 拇指 roll（反馈 slot 5 / 协议 YAW）：指令上限 255 稳态约 254（原始 255）。
  - 拇指 pitch（反馈 slot 10 / 协议 ROOT1）：指令上限 255 稳态 252（原始 255）；向屈曲方向运动很慢，约 0.7 s 后才明显变化。
- 残差表现为方向相关的回差：首次上电/运动前的原始张开反馈（拇指 yaw=251、roll=255、pitch=255）在经历单轴屈曲再返回后无法用 ≤255 的指令完全复现；当前可稳定达到的最好张开状态为拇指 yaw=250、roll=254、pitch=252。
- 已把“原始基线 / 指令目标 / 可达稳态反馈”分开写入 `l20_sim2real/l20_v11_left_verified_open_baseline.json`（schema v2），并实现受监督逐指基线归零工具 `l20_sim2real/sdk_baseline_restore.py`。最终归零结果为 `COMPLETE`，16 个主动轴稳态全部达到预期反馈；相对最初原始基线仅拇指 yaw −1、roll −1、pitch −3 counts，其余轴 0 counts。

## 2. 诊断过程与证据

所有日志位于 `output/l20_sim2real/axis_probe/`。

| 步骤 | 指令/动作 | 结果 | 日志 |
|---|---|---|---|
| 1. 初始状态复查 | 只读 | 故障位全 0；码位 `[246,0,0,0,0,253,100,101,100,100,252,249,251,251,251,254,249,251,251,255]` | `l20_pre_restore_readonly.jsonl` |
| 2. 首次串口基线恢复（逐指） | 各指发送原始基线帧（四指 +3，拇指 yaw+5/roll+2/pitch+3） | 四指全部残差 −1；拇指 yaw −4、roll −2、pitch −3；`BASELINE_RESIDUAL` | `l20_baseline_restore_20261217a.jsonl` |
| 3. 拇指 30 Hz 重发同目标 3 s | 同一基线串口帧 1 次 + 89 次续发 | 反馈仍 247/253/252，无收敛；说明不是发送次数不足 | `l20_thumb_baseline_resend30.jsonl` |
| 4. 只读查询速度/扭矩返回码 | 单字节查询 0x81 / 0x82 | 返回 `[0,2,2,2,2]` 与 `[9,0,0,0,0]`；仅作为诊断原始记录，未修改任何速度/扭矩参数 | 本次命令行只读输出 |
| 5. 食指指令偏移测试 | 食指 pitch/pip 指令 253（比基线 252 多 1） | 稳态反馈均精确到 252，验证 +1 指令补偿 | `l20_index_offset_plus1.jsonl` |
| 6. 拇指指令上限测试 | 拇指 yaw/roll/root1 指令 255，tip 254 | yaw 247→250，roll 约 254，pitch 252；3.5 s 内稳定/微幅跳动；故障位 0 | `l20_thumb_cmd255_offset.jsonl` |
| 7. 补偿基线归零（全手） | 四指 pitch/pip 指令 253/255，拇指 yaw/roll/pitch 指令 255 | `COMPLETE`，16 轴相对预期反馈残差全 0 | `l20_baseline_compensated_restore_20261217.jsonl` |
| 8. 归零后只读复查 | 只读 3 周期 + 串口交叉验证 | 最终码位 `[250,0,0,0,0,254,100,101,100,100,252,252,254,254,254,254,252,254,254,255]`；串口/并联最大差 0；故障位全 0；最高活动温度 54 °C；电流原始码 thumb ROLL=30、YAW=8 | `l20_post_baseline_restore_readonly.jsonl` |

SDK 文档也有相符描述：L20 位置环存在稳态误差和缓慢回弹；拇指 YAW/ROOT1/TIP 因机械减速比和最小扭矩限幅具有自锁/难推动特性；位置环往复可留下计数级偏差。因此处理原则是**指令补偿 + 可达稳态基线 + 回差记录**，而不是继续盲目加码或反复写同目标。

## 3. 基线数据与工具处理

`l20_sim2real/l20_v11_left_verified_open_baseline.json`（schema v2）现在明确区分：

- `original_feedback_codes20` / `active_axis_codes`：最初实测张开反馈（`[251,0,0,0,0,255,100,101,100,100,255,252,254,254,254,254,252,254,254,255]`）。
- `command_codes20` / `command_axis_codes`：为达到可达张开反馈而下发的指令（四指 pitch/pip 多 1，拇指 yaw/roll/pitch=255）。
- `expected_feedback_codes20` / `expected_feedback_axis_codes`：在上述指令下的可达稳态反馈（四指回到原始 252/254，拇指 250/254/252）。
- `serial_frames_by_finger`：由 `command_codes20` 生成的五条 0x41–0x45 串口帧。
- `restored_feedback_codes20`、`restoration_log`、`post_restore_readonly_log`：本次最终归零结果和日志路径。

`sdk_baseline_restore.py` 的安全行为：

- 需要 `--supervised`；每次启动做只读身份/硬件/固件、活动故障、温度、电流、静止、保留 slot=0、串口帧一致性检查。
- 支持 `--dry-run`，只读预检并记录计划帧，不发送位置写入。
- 默认逐指顺序 `index → middle → ring → pinky → thumb`，单指一帧，逐槽安全包络 `min(当前, 指令)−3 .. max(当前, 指令)+3`。
- 目标命令与预期反馈分离；残差按 `expected_feedback_codes20` 判定；异常立即锁定并停止后续写入。
- 支持 `--resend-hz` 用于诊断/验证，但不作为修复静态回差的默认手段。

## 4. 当前状态与后续

- 当前手处于补偿后的张开基线；四指已回到原始反馈基线，拇指处于当前可达的最张开稳态（相对最初反馈：yaw −1、roll −1、pitch −3 counts，约 0.2–0.6° 量级，需外部测角验证）。
- 全程故障位为 0，最高活动温度 54 °C（软件门限 65 °C，非厂家额定值），串口/并联反馈最大差 0。
- 后续单轴测试应使用补偿后的 `command_codes20` 作为目标下发，按 `expected_feedback_codes20` 判断回程；对于回程方向差异需按轴记录回差，不得继续用未补偿的原始 Cmd=反馈假设。
- `thumb_mcp` 仍未做微步辨识；在角度测量/操作者确认前不再对拇指追加重复动作。真实 code↔rad 仍保持默认线性 provisional，待外部角度标定后升级。
