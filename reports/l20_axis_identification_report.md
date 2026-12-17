# L20 V11 左手逐轴小幅辨识报告（编码器码位级）

- 生成时间：2026-12-17T20:05:15.219643+08:00
- 标定 ID / 状态：`l20-v11-left-user-endpoints-provisional` / `provisional_linear_sim_range`
- 已测轴数：15/16；测试次数：15
- 全部测试 COMPLETE：False；存在活动故障：False
- 活动关节最高温度范围：49–53 °C
- 实测真实角度：**否**。当前 code↔rad 曲线仍为 `provisional_linear_sim_range`，不能用本次编码器响应替代真实角度标定。

## 1. 关节映射与命令字段

| 轴 (contract) | 标签 | 契约索引 | 反馈 slot | 反馈组 | 串口命令 | 串口字节 | 厂家范围° | 现有 code→rad（provisional） | 用户确认端点 |
|---|---|---:|---:|---|---|---|---:|---|---|
| `thumb_cmc_yaw` | 拇指横摆 | 0 | 0 | 0x01 ROLL_POS | 0x41 (thumb) | 1 (roll) | 80 | 0..255 → 1.4..0 rad | 255 -> 0 |
| `thumb_cmc_roll` | 拇指侧摆 | 1 | 5 | 0x02 YAW_POS | 0x41 (thumb) | 0 (yaw) | 90 | 0..255 → 1.22..0 rad | 0 -> 1.22 |
| `thumb_cmc_pitch` | 拇指根部 | 2 | 10 | 0x03 ROOT1_POS | 0x41 (thumb) | 2 (root1) | 47.9 | 0..255 → 0.79..0 rad | 未确认 |
| `thumb_mcp` | 拇指尖部 | 3 | 15 | 0x06 TIP_POS | 0x41 (thumb) | 5 (tip) | 155.7 | 0..255 → 1.05..0 rad | 未确认 |
| `index_mcp_roll` | 食指侧摆 | 4 | 6 | 0x02 YAW_POS | 0x42 (index) | 0 (yaw) | 30 | 0..255 → -0.17..0.17 rad | 0 -> lower limit |
| `index_mcp_pitch` | 食指根部 | 5 | 11 | 0x03 ROOT1_POS | 0x42 (index) | 2 (root1) | 75 | 0..255 → 1.4..0 rad | 255 -> 0 |
| `index_pip` | 食指末端 | 6 | 16 | 0x06 TIP_POS | 0x42 (index) | 5 (tip) | 75 | 0..255 → 1.57..0 rad | 255 -> 0；12-count decrease visibly flexed toward palm; increase returned, confirmed by operator; actual radian slope still unmeasured |
| `middle_mcp_roll` | 中指侧摆 | 7 | 7 | 0x02 YAW_POS | 0x43 (middle) | 0 (yaw) | 30 | 0..255 → -0.17..0.17 rad | 0 -> lower limit |
| `middle_mcp_pitch` | 中指根部 | 8 | 12 | 0x03 ROOT1_POS | 0x43 (middle) | 2 (root1) | 75 | 0..255 → 1.4..0 rad | 255 -> 0 |
| `middle_pip` | 中指末端 | 9 | 17 | 0x06 TIP_POS | 0x43 (middle) | 5 (tip) | 75 | 0..255 → 1.57..0 rad | 255 -> 0 |
| `ring_mcp_roll` | 无名指侧摆 | 10 | 8 | 0x02 YAW_POS | 0x44 (ring) | 0 (yaw) | 30 | 0..255 → -0.17..0.17 rad | 0 -> lower limit |
| `ring_mcp_pitch` | 无名指根部 | 11 | 13 | 0x03 ROOT1_POS | 0x44 (ring) | 2 (root1) | 75 | 0..255 → 1.4..0 rad | 255 -> 0 |
| `ring_pip` | 无名指末端 | 12 | 18 | 0x06 TIP_POS | 0x44 (ring) | 5 (tip) | 75 | 0..255 → 1.57..0 rad | 255 -> 0 |
| `pinky_mcp_roll` | 小指侧摆 | 13 | 9 | 0x02 YAW_POS | 0x45 (little) | 0 (yaw) | 30 | 0..255 → -0.17..0.17 rad | 0 -> lower limit |
| `pinky_mcp_pitch` | 小指根部 | 14 | 14 | 0x03 ROOT1_POS | 0x45 (little) | 2 (root1) | 75 | 0..255 → 1.4..0 rad | 255 -> 0 |
| `pinky_pip` | 小指末端 | 15 | 19 | 0x06 TIP_POS | 0x45 (little) | 5 (tip) | 75 | 0..255 → 1.57..0 rad | 255 -> 0 |

说明：现有 provisional 标定中 `thumb_cmc_yaw` 对应协议 ROLL 组 `0x01`（串口字节 1），`thumb_cmc_roll` 对应协议 YAW 组 `0x02`（串口字节 0）；四指 `*_mcp_roll` 对应协议 YAW 组 `0x02`（串口字节 0）。本次工具完全沿用现有 slot 映射并逐次核对串口/并联反馈一致，不新增未经核验的轴对应。

## 2. 实测编码器响应

| 轴 | 次数 | 命令 Δ | 实测 Δ | 方向 | 稳态误差 step/restore (counts) | 回程偏移 (counts) | 首次变化 ms | 50% ms | 90% ms | 到达-1 ms | 稳定±1 ms | 最大耦合 | 最高温°C | 状态 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `thumb_cmc_yaw` | 1 | -5 | -6 | consistent | -1 / -4 | -4 | 63.7 | 63.7 | 124.1 | 104.0 | 124.1 | 0 | 53 | RESTORE_ERROR |
| `thumb_cmc_roll` | 1 | -5 | -5 | consistent | 0 / -2 | -2 | 43.8 | 63.6 | 123.7 | 84.3 | 84.3 | 1 | 53 | COMPLETE |
| `thumb_cmc_pitch` | 1 | -5 | -3 | consistent | 2 / -3 | -3 | 703.6 | 863.2 | n/a | n/a | 783.7 | 0 | 53 | RESTORE_ERROR |
| `index_mcp_roll` | 1 | -5 | -5 | consistent | 0 / 0 | 0 | 43.4 | 83.5 | 103.8 | 103.8 | 103.8 | 1 | 49 | COMPLETE |
| `index_mcp_pitch` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 63.9 | 63.9 | 103.4 | 63.9 | 103.4 | 1 | 49 | COMPLETE |
| `index_pip` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 43.4 | 63.4 | 83.5 | 83.5 | 83.5 | 1 | 49 | COMPLETE |
| `middle_mcp_roll` | 1 | -5 | -5 | consistent | 0 / 0 | 0 | 43.5 | 63.2 | 123.4 | 83.4 | 83.4 | 1 | 49 | COMPLETE |
| `middle_mcp_pitch` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 63.6 | 83.2 | 103.1 | 103.1 | 103.1 | 1 | 49 | COMPLETE |
| `middle_pip` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 44.3 | 64.2 | 83.8 | 64.2 | 83.8 | 1 | 49 | COMPLETE |
| `ring_mcp_roll` | 1 | -5 | -5 | consistent | 0 / 0 | 0 | 63.9 | 83.8 | 103.9 | 103.9 | 103.9 | 1 | 49 | COMPLETE |
| `ring_mcp_pitch` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 64.1 | 64.1 | 104.0 | 64.1 | 104.0 | 1 | 49 | COMPLETE |
| `ring_pip` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 43.4 | 63.4 | 83.3 | 63.4 | 83.3 | 1 | 49 | COMPLETE |
| `pinky_mcp_roll` | 1 | -5 | -5 | consistent | 0 / 0 | 0 | 63.6 | 83.7 | 103.3 | 83.7 | 83.7 | 1 | 49 | COMPLETE |
| `pinky_mcp_pitch` | 1 | -5 | -6 | consistent | -1 / -1 | -1 | 63.8 | 84.0 | 104.0 | 84.0 | 104.0 | 1 | 49 | COMPLETE |
| `pinky_pip` | 1 | -5 | -6 | consistent | -1 / 0 | 0 | 43.8 | 43.8 | 83.9 | 63.7 | 83.9 | 1 | 53 | COMPLETE |

回程恢复延迟与耦合明细（每个已测轴）：

| 轴 | restore 首次变化 ms | restore 50% ms | restore 到达-1 ms | restore 稳定±1 ms | 耦合到的活动轴及最大/最终偏差 (counts) |
|---|---:|---:|---:|---:|---|
| `thumb_cmc_yaw` | 63.7 | n/a | n/a | 63.7 | 无 |
| `thumb_cmc_roll` | 43.3 | 83.5 | n/a | 63.0 | `thumb_cmc_yaw` max -1, final -1 |
| `thumb_cmc_pitch` | n/a | n/a | n/a | 3.2 | 无 |
| `index_mcp_roll` | 43.7 | 63.2 | 103.5 | 103.5 | `index_mcp_pitch` max -1, final -1, `index_pip` max -1, final -1 |
| `index_mcp_pitch` | 43.4 | 83.0 | 103.2 | 83.0 | `index_mcp_roll` max +1, final +0, `index_pip` max -1, final -1 |
| `index_pip` | 43.7 | 63.5 | 83.7 | 83.7 | `index_mcp_roll` max +1, final +0, `index_mcp_pitch` max -1, final -1 |
| `middle_mcp_roll` | 44.1 | 83.5 | 83.5 | 83.5 | `middle_mcp_pitch` max -1, final -1, `middle_pip` max -1, final -1 |
| `middle_mcp_pitch` | 43.5 | 43.5 | 103.5 | 63.9 | `middle_pip` max -1, final -1 |
| `middle_pip` | 43.2 | 43.2 | 83.4 | 63.2 | `middle_mcp_pitch` max -1, final -1 |
| `ring_mcp_roll` | 63.3 | 63.3 | 83.6 | 83.6 | `ring_mcp_pitch` max -1, final -1, `ring_pip` max -1, final -1 |
| `ring_mcp_pitch` | 43.8 | 63.8 | 103.4 | 83.7 | `ring_mcp_roll` max +1, final +0, `ring_pip` max -1, final -1 |
| `ring_pip` | 43.3 | 43.3 | 103.7 | 63.3 | `ring_mcp_pitch` max -1, final -1, `pinky_mcp_roll` max +1, final +0 |
| `pinky_mcp_roll` | 63.8 | 63.8 | 103.5 | 103.5 | `pinky_mcp_pitch` max -1, final -1 |
| `pinky_mcp_pitch` | 43.8 | 84.0 | 104.1 | 84.0 | `pinky_mcp_roll` max +1, final +0 |
| `pinky_pip` | 44.1 | 63.8 | 83.6 | 83.6 | `pinky_mcp_pitch` max -1, final -1 |

## 3. 指标定义与限制

- **码值方向**：命令 Δ 与稳态反馈 Δ 同号记为 `consistent`，反号记为 `opposite`。物理屈曲方向只在 `index_pip` 有现场用户确认“减码向掌心弯曲”；其余轴的真实物理方向仍需角度/目视确认。
- **响应延迟**：以目标位置反馈组 `receive_ns - target.sent_ns` 计算，分辨率受 20 ms 采样周期限制；每次周期先查询目标反馈组以减小固定查询顺序偏差。
- **稳态误差**：取每阶段最后 200 ms（至少 3 个采样）码值中位数与下发目标的差。
- **回程偏移**：恢复到初始码后稳态反馈相对初始码的差；单次往返，是本实验中的回差/死区/漂移代理，不是完整双向回差标定。
- **耦合**：其他 15 个主动槽相对首次基线的最大绝对反馈变化及恢复后最终偏差。保留 slot 未纳入主动轴统计。
- 所有运动均为单轴 1–12 counts 小幅往返；每次写入只改变一个串口字段，其他 5 字段保持基线读回值。异常即锁定且不再写入。

健康与安全记录：

- 活动故障位是否全为 0：是
- 全实验最大单轴耦合变化：1 counts
- 每轴最高活动关节温度已在上表列出；温度上限为实验软件门限（默认 65 °C），不是厂家额定值。

## 4. 跨测试基线漂移检查

按主机 monotonic 时间顺序比较每次测试恢复稳态与最早日志首次基线（主动槽最大绝对差）：

| 日志 | 轴 | 目标轴漂移 counts | 全部主动槽最大漂移 counts | 状态 |
|---|---|---:|---:|---|
| l20_probe_pinky_pip_5.jsonl | `pinky_pip` | 0 | 1 | COMPLETE |
| l20_probe_thumb_cmc_yaw_5.jsonl | `thumb_cmc_yaw` | -4 | 4 | RESTORE_ERROR |
| l20_probe_thumb_cmc_roll_5.jsonl | `thumb_cmc_roll` | -2 | 5 | COMPLETE |
| l20_probe_thumb_cmc_pitch_5.jsonl | `thumb_cmc_pitch` | -3 | 5 | RESTORE_ERROR |
| l20_probe_index_mcp_roll_5.jsonl | `index_mcp_roll` | 0 | 5 | COMPLETE |
| l20_probe_index_mcp_pitch_5.jsonl | `index_mcp_pitch` | -2 | 5 | COMPLETE |
| l20_probe_index_pip_5.jsonl | `index_pip` | -3 | 5 | COMPLETE |
| l20_probe_middle_mcp_roll_5.jsonl | `middle_mcp_roll` | 0 | 5 | COMPLETE |
| l20_probe_middle_mcp_pitch_5.jsonl | `middle_mcp_pitch` | -2 | 5 | COMPLETE |
| l20_probe_middle_pip_5.jsonl | `middle_pip` | -3 | 5 | COMPLETE |
| l20_probe_ring_mcp_roll_5.jsonl | `ring_mcp_roll` | 0 | 5 | COMPLETE |
| l20_probe_ring_mcp_pitch_5.jsonl | `ring_mcp_pitch` | -2 | 5 | COMPLETE |
| l20_probe_ring_pip_5.jsonl | `ring_pip` | -3 | 5 | COMPLETE |
| l20_probe_pinky_mcp_roll_5.jsonl | `pinky_mcp_roll` | 0 | 5 | COMPLETE |
| l20_probe_pinky_mcp_pitch_5.jsonl | `pinky_mcp_pitch` | -3 | 5 | COMPLETE |

- 最后一次测试结束时相对首次日志基线的累计码位漂移：`thumb_cmc_yaw` -5，`thumb_cmc_roll` -2，`thumb_cmc_pitch` -3，`index_mcp_pitch` -3，`index_pip` -3，`middle_mcp_pitch` -3，`middle_pip` -3，`ring_mcp_pitch` -3，`ring_pip` -3，`pinky_mcp_pitch` -3。单次测试内其他轴常出现 −1 count 的耦合残余；同一手指连续测试会逐次累计，因此后续测试前必须重新评估基线或归零，不能重复累计微步偏差。

## 5. 真实角度验证入口

当前 D415 外参未标定、深度流未验收，且尚无独立测角标定；下一阶段真实 code↔rad 标定见 `l20_sim2real/angle_measurement_plan.md`。只有完成外部角度同步测量并覆盖实际工作范围后，才应将标定状态从 provisional 升级，且需同时验证被动 DIP 关系。

## 6. 结论

- 已完成 15 个主动轴的编码器级小幅往返辨识；未测轴：thumb_mcp。
- 本次输出仅证明码位响应方向、时序、稳态、回程偏移和反馈耦合，不提供真实弧度曲线。
- 现有 provisional 映射保持不变；未把模型线性插值或编码器命令当作真实角度。
