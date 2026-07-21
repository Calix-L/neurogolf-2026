# NeuroGolf 2026 — 项目笔记

> 持续更新。每次提交/LB 变化都追加到「提交历史」段。

## 0. 一句话总结

Google Brain / IJCAI-ECAI 2026 的比赛。**400 个 ARC-AGI 任务,每个任务交一个 ONNX 网络,把 30x30 input grid 变换成 output grid,所有 train+test+arc-gen 例子都要精确匹配**。每任务得分 `max(1, 25 - ln(memory + params))`,总分 = 所有任务之和。Top LB **7864.02**,公开最高 ~7120。

- 比赛: https://www.kaggle.com/competitions/neurogolf-2026
- 类型: Research,$50K,deadline 2026-07-15,已加入
- 2144 队,每天提交配额 5 次(待确认)
- 评分函数: `points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))`
  - memory (bytes) + params (count) 越小越好
  - 极限: cost=1 → 25 分; cost=e^5≈148 → 20 分; cost=e^10≈22026 → 15 分
  - Top LB 7864/400 ≈ 19.66 平均 → 平均 cost ≈ e^5.34 ≈ 208
- 公开最高 ~7120,平均 17.8 → cost ≈ e^7.2 ≈ 1340

## 1. 任务结构与约束

**数据**: `/kaggle/input/competitions/neurogolf-2026/taskNNN.json` (1..400),每个文件:
- `train`: 5 个 (input, output) grid 对
- `test`: 1 个 (input, output) grid 对 (hidden test 应类似)
- `arc-gen`: ~262 个 (input, output) grid 对 — 必须全部匹配

**Grid**: 最大 30x30,10 种颜色 (0-9),one-hot 编码为 `[1, 10, 30, 30]` float32。

**ONNX 约束** (`neurogolf_utils.py`):
- 单 input `input`, 单 output `output`,shape `[1, 10, 30, 30]` float32
- Opset 10,IR version 10
- 文件大小 ≤ 1.44 MB
- 禁止 op: LOOP, SCAN, NONZERO, UNIQUE, SCRIPT, FUNCTION, COMPRESS, 任何 Sequence*
- 禁止 functions/custom domains/subgraphs
- 禁止 tensor 名含 "kernel_time"
- 禁止 compress operators
- 所有 shape 必须静态推断 (dim_value > 0)
- Output `(x > 0.0).astype(float)` 二值化,所以输出只要 sign 正确即可
- 不允许多输入多输出
- 不允许 initializer 与 tensor 同名

**Memory 计算**: 每个 tensor 的最大 size 之和 (基于 ORT profiler 实际 shape + 静态推断),input/output tensor 不计。

**Params 计算**: 所有 initializer dims 之积 + Constant 节点的 value/value_floats/value_ints/value_strings 长度。

## 2. 公开生态(按 LB 排)

| LB | notebook | 作者 | 票数 | 类型 |
|---|---|---|---|---|
| 7116.66 | `franksunp/7116-66-lb-neurogolf-blend-variation-mark-i` | fsun | 39 | blend (seddik+kokinn) |
| 7116.65 | `kokinnwakashuu/neurogolf-7116-65-graph-surgeon-audit` | kokinn | 32 | graph surgeon |
| ~7115 | `biohack44/neurogolf-super-blend-best-public-score` | Emre Cirak | 36 | per-task max blend |
| ~7114 | `boo1112/neurogolf-cost-optimal-blend-of-public-bundles` | boo1112 | 0 | cheapest blend |
| 7114.66 | `kojimar/7114-66-lb-audited-neurogolf-onnx-overrides` | islet | 93 | audited blend |
| 7113.80 | `franksunp/7113-80-lb-compact-onnx-artifact-view` | fsun | 77 | compact artifact |
| 7116.18 | `kokinnwakashuu/neurogolf-7116-18-self-attrslice-on-index-surgery` | kokinn | 0 | self attrslice |
| ~7116 | `seddiktrk/neurogolf-2026-graph-surgeon` | seddik turki | 114 | onnxsim+onnxscript 优化 |
| ~7116 | `seddiktrk/neurogolf-2026-index-surgery` | seddik turki | 28 | index surgery |
| 7015 | `sajayr/neurogolf-7015` | SajayR | 42 | base |
| 6503 | `kokinnwakashuu/neurogolf-6503-44-task149-cost136` | kokinn | 9 | task149 cost136 |
| 6426 | `misakamikoto66/neurogolf-6426-3-lb` | Misaka | 3 | |
| 6425.76 | `vyankteshdwivedi/neurogolf-6425-76` | zoro | 112 | base bundle |
| 6042.85 | `octaviograu/6042-85-per-task-hand-built-onnx-solvers` | octaviograu | - | **手工 solver 起点** |
| 6029.09 | `jsrdcht/6029-09-lb-neurogolf-all-task-onnx-solution` | jsrdcht | - | all-task reference |

**上游 bundle 数据集**(Kaggle dataset,不是 notebook):
- `neurogolf-6425` (zoro)
- `neurogolf-audited-base-6304`
- `neurogolf-audited-merge-6332`
- `neurogolf-nb32-overrides`
- `neurogolf-6029-submission-bundle`

## 3. 公开策略分类

**A. 手工 ONNX solver** (起步必需,如 octaviograu 6042)
- 每个 ARC 任务写一个 ONNX: 用 Conv/Mul/Add/Reduce 等基本 op 实现 color mapping, dilation, erosion, tile, crop, pad 等。
- 难点: ARC 任务多样,有些(计数、规划、对称变换)用纯 conv 难做。

**B. Graph Surgeon** (seddiktrk)
- 用 `onnxsim.simplify` 做 47 个 graph rewrite (dead code elim, fusion, common subexpr)
- 用 `onnxscript.optimizer.optimize(num_iterations=32)` 做 IR-level 优化
- 不改变 output,只减小 memory/params
- 通常能从 base 提升 +50~+100 分

**C. Cost-Optimal Blend** (boo1112, franksunp, biohack44)
- 收集所有公开 submission.zip
- 每个任务取多个候选 ONNX,选 cost 最低的 (memory+params 最小且能匹配)
- 是当前公开最高策略

**D. Index/AttrSlice Surgery** (seddiktrk 第二个, kokinn)
- 在 ONNX graph 上做更激进的 surgery (slice index 重排, attr 合并)
- 进一步压缩 cost

## 4. 我的策略(目标: 超越 7120 → 冲 7864+)

### Phase 1: 复现公开最高 (~7116) — 当天完成
1. 下载所有公开 bundle (notebook output submission.zip + dataset)
2. 实现本地评分器 (mirror neurogolf_utils.score_network)
3. Per-task cheapest blend
4. 提交确认基线

### Phase 2: 突破 7120
- 对每个已解任务做更激进的 graph surgery (自定义 rewrite pass, e.g. 合并相邻 Conv、消除冗余 Constant)
- 对 cost 高的任务,看是否可以替换为更小的手工 solver
- 对未解任务 (公开 bundle 没覆盖的),手工写 solver

### Phase 3: 冲顶
- 调研 ARC-AGI 已发表的 solver 方法 (论文、开源)
- 对每个任务做 constant-folding: 如果某些 color channel 在所有 examples 中都不影响 output,直接 Constant 输出
- 探索 ONNX 算子组合的极限 (用 Transpose+Reshape+MatMul 替代 Conv)

## 5. 提交历史

| 日期 | 提交 | LB | 备注 |
|---|---|---|---|
| 2026-06-22 15:22 | kokinn v32 restore | **7145.42** | **当前最好!** 恢复最佳 |
| 2026-06-22 15:19 | kokinn v32 + 4 tony overrides | 7088.03 | Tony task hidden fail, -57 分! |
| 2026-06-22 14:54 | kokinn v32 direct | 7145.42 | kokinn v32 base |
| 2026-06-22 14:50 | best blend kokinn v32 + 16 old | 7136.41 | old task hidden fail, -9 分 |
| 2026-06-22 14:01 | kokinn v30 direct | 7144.77 | kokinn v30 base |
| 2026-06-22 03:26 | frank 7141.14 direct | 7141.14 | 旧基线 |

**关键发现 (2026-06-22)**:
1. **kokinn v32 = 7145.42** (直接提交 kokinnwakashuu/7145-42-lb-ver-32 的 submission.zip)
2. **本地评分器对齐**: ORT 1.24.4 + onnx 1.21.0 + numpy 2.4.4。用 `local_scorer.py` (来自 georgy survival kit)
3. **公开 bundle 天花板 = 7145.56 local / 7145.42 LB**: 所有近期 bundle (kokinn v30/v32, franksunp 7145, seddik, qinghchen, borealis27) 都到同一 ceiling
4. **Rate limit ~3-4次/30min**: 成功提交 3-4 次后,后续 400 Bad Request。等 10-15 min 重置
5. **文件必须命名 submission.zip**: 其他名字返回 400 "Submission files must be named submission.zip"
6. **旧 task hidden test 必定 fail**: frank 7141 时期的 task blend 降 9 分,Tony 2025-10 的 task 降 57 分。只能用近期 LB-verified bundle 的 task
7. **onnxsim/graph surgery 无增益**: 当前提交已无 dead code/Identity 可删,所有中间张量已是 bool/uint8
8. **榜首 7889 (Fritz & Tony)**, 公开 bundle 天花板 7145.42, 差距 744 分需私有 solver
9. **Fritz bucket 分数 (6/15)**: 总 7580, 现已到 7889。每个 bucket 我差 ~10-18 分

**v10 kernel (LLM 一体化)**: calixlin/neurogolf-blend-v10-llm
- 加载 seddik baseline + 对 top 20 expensive task 调 mimo-v2.5-pro 生成 ONNX
- 用 neurogolf_utils (ORT 1.24) verify
- 替换便宜的,输出 submission.zip

## 8. 并行 agent 策略 (2026-06-21)

用户建议开并行子 agent。当前 LB 7116.66 (seddik 原版),目标 7800,差 684。

**karnak_logic dataset** (`datasets/karnak_logic/arc_explanations.json`) 有每个 task 的规则描述。

**Top expensive tasks + 规则**:
| task | cost | 规则 |
|---|---|---|
| 286 | 78875 | adj to 8 fill pattern |
| 187 | 78309 | (无 fp16!) |
| 233 | 76063 | extract 9x17 grid |
| 018 | 71778 | (复杂) |
| 209 | 67887 | remove zero rows/cols |
| 205 | 56557 | |
| 118 | 50276 | adj 5 to 2 change |
| 255 | 45946 | |
| 191 | 45848 | copy 5x5 block |
| 002 | 43316 | (无 fp16!) enclosed regions fill 4 |

**并行 agent 任务**:
- Agent A: task286 solver
- Agent B: task002 solver
- Agent C: task209 solver
- Agent D: task191 solver
- Agent E: task173 solver
- Agent F: task118 solver
- Agent G: task158 solver
- Agent H: task367 solver

**Agent 结果 (2026-06-21)**:
| task | seddik cost | agent cost | verify | 用? |
|---|---|---|---|---|
| 286 | 78875 | 223954 | 通过但更贵 | 否 |
| 191 | 45848 | 360 | FAIL (规则简化不对) | 否 |
| 209 | 67887 | ~75967 (seddik+fp16) | 通过 +0.10 | 待集成 |
| 173 | 26861 | 434250 | FAIL | 否 |
| 118 | 50276 | 94643 (agent 用 biohackB baseline) | 更贵 | 否 |
| 158 | 35396 | 18090 | FAIL | 否 |
| 367 | 27671 | 24327 | 本地 262/262,Kaggle audit fail (QLinearConv/UINT8 Pad) | 否 |
| 002 | 43316 | 53240 | 268/268 但更贵 | 否 |

**结论**: 手工 ONNX solver 路径很难 — ARC 任务规则复杂,简化方案 verify fail (0 分),完整方案 cost 反而更高 (flood fill 迭代多)。即使 verify 通过的 (task367) 也因 Kaggle ORT 1.24 不支持 QLinearConv/UINT8 Pad 而 audit fail。

**memory_golf (crop+pad wrap)**: 本地估 +127,但 Kaggle kernel 在 audit_one 时 ORT segfault (不可 try/except)。v3 跳过 audit 但仍 crash。

**fp16 Cast wrap**: 0 improvement (Cast 加新 tensor,fast_cost 不降)。

**fp16 tensor 局部转换**: 本地估 +0.51 (只 1 task),Kaggle audit fail。

**aggressive fp16 全局转换**: cost 反而 +18000 (Cast input 加新 tensor)。

**所有公开 bundle 对比 seddik**: jonathan +0.12, octaviograu 0, sparse_builder 全更贵, kokinn_safe 0。都到 seddik ceiling。

**当前提交**: seddik 原版 LB **7116.66** (最好)。custom_solvers (task191 fail) LB 7116.18。

**距 7800 差 684 分,距榜首 7872 差 756 分**。

**根本结论**: seddik 7116.66 是公开 bundle ceiling。要到 7800+ 必须:
1. Tony Li 级长期手工 ONNX solver (他 2223 提交,2 个月)
2. 或实现 souldrive ARC DSL transpiler (复杂工程)
3. 单 session 几小时无法达到

**本次 session 尝试总结**:
- 8 个并行 agent 写 solver: 全部 fail (verify fail 或 cost 更高)
- memory_golf crop+pad: Kaggle ORT segfault
- fp16 Cast wrap/tensor/aggressive: 0 improvement 或 cost 增加
- QLinearConv/UINT8 Pad: Kaggle ORT 1.24 不支持

**aggressive_fp16 QLC rewrite (重要发现,待后续修复)**:
- seddik 有 41 个 task 含 QLinearConv
- agent rewrite 24 个为 fp16 Conv (Cast insert)
- 本地 build OK,但提交 ERROR (某 task rewrite 后 verify fail,可能 task367 int32 input to Conv type error)
- 潜在 +378 分如果修复
- **下次 session**: 修复 rewrite 逻辑,只保留 verify 通过的 task,其他用 seddik 原版

## 6. 环境与路径

- 项目根: `/home/share/user/lzx/kaggle/neurogolf-2026/`
- conda env: `/home/share/user/lzx/kaggle/.conda/envs/kaggle` (Python 3.11 + cu128 torch)
- 数据: `input/` (neurogolf_utils.py, task001.json, task002.json)
- 公开 notebook: `notebooks/` (5 个 top notebook 已 pull)
- 公开 bundle: `bundles/` (待下载)
- 本地评分器: `scorer.py` (待实现)
- 我的 solver pipeline: `solver/` (待实现)

## 7. 关键参考

- neurogolf_utils.py (官方评分器) — `input/neurogolf_utils.py`
- ARC-AGI original: https://github.com/fchollet/ARC
- ARC-GEN: 由 Google 生成的新任务集 (arc-gen 字段)
- onnxsim: https://github.com/daquexian/onnxsim
- onnxscript: https://github.com/microsoft/onnxscript
- IJCAI-ECAI 2026 paper (待找)
