# AIME 2024 轨迹认知测量与自进化实验计划

状态：待执行。AIME 2024 用于选基模和开发测量方法，AIME 2025 用于冻结方案后的整题评估。本计划中的样本量、预算和决策阈值都是设计值。

## 1　基模选择

**首选 `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` 作为 AIME 主轨迹生成器及后续微调起点。原来的 `Qwen/Qwen2.5-1.5B` 保留为同规模候选。** 原配置使用通用预训练权重，未加载适配器，采用贪心生成，输出上限 384 tokens，训练序列上限 1,024 tokens。这些设置针对 GSM8K。AIME 实验最需要确认的是，在可负担的推理和训练长度内，哪个模型能自行生成足够多条**答对、可局部编辑、且编辑效果可验证**的轨迹。[原实验配置](../configs/gsm8k_qwen25_1p5b_single_round.yaml) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B)

《Thinker》表 1 在同一评测下报告，两个起始检查点在 AIME 2024 上的 pass@1 分别为通用版 **0.00%**、蒸馏版 **17.50%**，每题采样 16 次估计单次成功率。DeepSeek 对蒸馏版另报 **28.9%**，其采样上限为 32,768 tokens，温度 0.6，top-p 0.95，每题 64 次估计 pass@1。蒸馏版源自 Qwen2.5-Math-1.5B，已经接受推理蒸馏。以上结果支持优先试用它，本地预算下的正确轨迹产出率仍须实测。[同条件对照，表 1](https://openreview.net/pdf/f23194e92e9932bef9aa81c91ed4d6aa1d835472.pdf#page=8) · [DeepSeek 权重来源与评测设置](https://huggingface.co/deepseek-ai/DeepSeek-R1)

选定后，同一个初始检查点负责生成原始轨迹并启动各实验组的 SFT。响应面板只负责续答测量。若蒸馏版入选，结论限定为“认知筛选对已蒸馏的 1.5B 模型自进化是否有增益”。若研究必须沿用原版通用基座，则固定原权重，在较容易的竞赛训练题上建立正确轨迹池，AIME 用作迁移评估。

## 2　先用 48 次生成选基模

1. 从 AIME 2024 I、II 卷各抽 6 题，各卷题号 1–5、6–10、11–15 各抽 2 题。冻结 12 个原题 ID 和种子。两模型作答完全相同的题，每题各独立生成 2 次，共 **12 × 2 × 2 = 48 次主轨迹生成**。不提示标准答案。AIME 每年两卷合计 30 题，终答可按 0–999 整数评分。[2024 数据](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) · [竞赛规则](https://maa.org/maa-invitational-competitions/)
2. 两者使用相同任务正文、输出要求、无工具条件和生成预算。通用 Base 用文本补全，蒸馏版用其原生对话封装，保存实际渲染文本。先取温度 0.6、top-p 0.95、关闭 top-k 截断、输出上限 8,192 tokens。逐条保留 token 数、结束原因、原始终答与解析状态。只提取明确提交的末答案，兼容前导零及常见数学包装，冲突或缺失答案单列。题目、前缀、训练提示均不能包含评分键。
3. 指标以每模型 24 次生成为分母，报告终答正确数、可编辑且能完整用于 SFT 的正确轨迹数、每条可用轨迹的生成 tokens 成本。另报产生可用轨迹的**不同原题数 / 12**。候选片段须可定位、可作非泄露对照、编辑后上下文可读，由两人复核。设定 SFT 可承受的总序列长度，按模型实际 tokenizer 计算“提示 + 完整轨迹 + EOS”。核对超长、格式失败、数学答错三类损失。
4. 建议最低开工线为一个模型覆盖 **至少 4 道不同原题且共得到至少 6 条可用轨迹**，足够开始小规模片段核查。两者都过线时，优先选覆盖原题较多者，再按每条可用轨迹的 token 成本选择。只有一个过线就选该模型。若任一模型至少 6/24 次达到长度上限且未提交答案，且较长轨迹能进入 SFT，可将两模型的同一先导设计在 16,384 tokens 上限下另批复测一次，最多另加 48 次，分批报告。两者均未过线且长度问题已排除，则换较易的训练题源。这个阈值只决定能否开始测量；12 题的结果保留原题聚类区间和逐题数据。

### 基模先导运行方式

从仓库根目录运行以下命令。默认按 [先导配置](../configs/aime2024_base_pilot.yaml) 的固定版本加载数据和模型。抽题在每档内跳过带 Asymptote 图形代码的题，结果保存在批次的 `problems.csv`。离线准备可用 `prepare --dataset-csv` 指定完整的 30 题 CSV，至少包含 `url`、`problem`、`answer` 三列。模型已缓存时，可把配置的 `local_files_only` 设为 `true` 后准备新批次。

~~~powershell
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 prepare --config configs/aime2024_base_pilot.yaml
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 generate
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 summarize
~~~

`generate` 在每次调用后保存一行，重跑时跳过已完成的调用并补做缺失或运行异常的调用。若进程被强制结束并遗留批次中的空 `.active` 目录，确认原进程已结束后移除该目录再重跑。默认 SFT 序列总上限是 8,192 tokens，超过上限的正确输出会单列。若验证了更长的序列可训练，可在新批次同时调整生成与 SFT 上限。保留相同的分层抽样设置和种子可复用题目与配对种子。

`summarize` 会写 `review_queue.csv`。两位审阅者各自复制一份，填写独立的 `reviewer_id`、`editable`（yes 或 no）与 `notes`。`editable` 为 yes 时，填写在 `raw_completion` 中从零起算、左闭右开的 `span_start` 与 `span_end`，并核查删除后前缀可读且没有泄露终答。若两人标注不一致，先保留为待定，复核后再提交更新的审阅。未完成审阅时，脚本会报告终答正确率和候选覆盖，基模决定显示 `pending_review`。

~~~powershell
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 summarize --reviews reviewer_a.csv --reviews reviewer_b.csv
~~~

## 3　从轨迹到可测的编辑

原始思路中的局部认知需求 L 描述一个子任务本身，剩余认知需求 R 描述读到当前前缀后继续答对整题的难度。本实验首先验证 **R**。每个测量输入均采用下面的正文，保持换行。起点 R₀ 的前缀字段留空；其他节点填入从开头到检查点的完整可见推理。每次调用重置对话。

```text
Question:
{原始题目}
Partial reasoning:
{截至当前 Block 的完整推理信息}
Continue the reasoning and provide
the final answer.
```

- **划界。** 先标出原文中最小可独立检查的动作，如引入假设、一次代入、重复计算、提出反例、撤回结论。保留字符偏移及原文，允许句内切分。例：一句话先试了错误的奇偶假设，随后否定它并换用同余式，可以分别标注“试探、撤回、新推导”。若只删试探会使“这个假设不成立”失去指代，则将试探与撤回合并成一次候选编辑。记录各轨迹实际边界数，允许零个候选，不预设每条三个节点。
- **配对。** 在候选之后选定同一检查点，构造“含原片段的完整前缀”和“仅移除该片段的完整前缀”。保留其余文字、题干和续答预算。后文依赖被删结论、泄露终答或无法判分时，记录原因。重写需另设编辑条件，保留逐字差异。另抽取经双审确认必要的有效推导作为阳性对照；对疑似延迟起效的片段，在后续一个未泄露检查点复核。
- **先导成本。** 从入选模型的可用轨迹中最多取 8 个候选，兼顾疑似干扰和有效推导，优先覆盖不同原题。四个能力档的响应模型各在两个版本续答一次，合计最多 **8 × 2 × 4 = 64 次**。选基模与配对小计最多 **112 次调用**（48 + 64）。若没有同配置的锚题响应，还需为四个响应模型各测 24 道共同锚题，共 96 次，此时首轮总计最多 **208 次**。锚题响应归入下一节的标定预算，可按键复用。若只有 6 个候选就测 6 个并报告缺口。日常筛选每条先查 1 个候选，即 8 次续答。每条最多检查 3 对，即 24 次；延期复核和重写对照也占此配额。证据不足时保留原文并标为待定。

## 4　怎样验证 2PL 确实测到了认知状态变化

**面板与题库。** 先导的四档按无前缀共同锚题上的实测表现选取。候选可覆盖通用小模型、数学指令模型、1.5B 推理蒸馏模型和较大推理模型。正式标定拟用 **8 个拟合检查点 + 2 个独立验证检查点**，纳入不同模型家族。留出不同家族的验证模型优先，冻结模型 ID、revision、锚题和温度。主轨迹生成器若参与响应，用独立上下文和种子，并另做剔除它的敏感性分析。

从独立竞赛开发池取 **24 道共同锚题**，另以 **48 道不同原题、每题一个候选编辑**作为标定目标。锚题覆盖强弱模型能拉开差距的区间，整题按题型及先导难度分层。AIME 2024 的先导用于开发。本阶段可从剔除留出题及其近重复后的 OpenMathReasoning 中选取题意完整、终答可核验的题，使用自己的生成器获得轨迹。记录为凑足 48 道可用原题实际尝试的原题数和成本。候选兼顾疑似无效与必要推导，记录抽样层；另报整个生成池中可构题的比例。[竞赛题训练池](https://huggingface.co/datasets/nvidia/OpenMathReasoning)

| 标定阶段预算 | 计划续答次数 |
|---|---:|
| 24 道无前缀锚题 × 10 个模型 | 240 |
| 48 个编辑 × 2 个版本 × 8 个拟合模型 | 768 |
| 同 48 个编辑 × 2 个版本 × 2 个独立验证模型 | 192 |
| 预抽 12 个编辑 × 2 个版本 × 8 个拟合模型，另换种子重测一次 | 192 |
| **整批合计** | **1,392** |

这是验证量尺的一次性预算，与逐条生产筛选分开记账。独立验证模型仅用锚题定位能力，遮蔽其编辑题作答直至预测冻结。开始大批采集前，按实测的成功率、模型跨度与缺失率模拟该设计，检验参数恢复；若跨度不足，调整面板或题域再冻结。

**联合估计与价值定义。** 对模型 m 和前缀版本 j 拟合 P(答对) = sigmoid[aⱼ(θₘ − bⱼ)]。θ 表示响应模型能力，b 表示剩余任务难度，a 表示该前缀对不同能力模型的区分度。以拟合面板的 θ 均值为 0、方差为 1 定标，约束 a > 0，对 log(a) 和 b 跨题部分池化。原版与删除版作为配对题项在同一量尺联合估计，保留参数协方差；同题相关用按原题重采样和模型×原题随机效应敏感性分析处理。

在 θ = −1、0、+1 及由共同锚题定位的目标基模能力点上，报告 **V(θ) = P(答对 | 保留, θ) − P(答对 | 删除, θ)** 及其区间。V 为正意味着该片段有助于这一能力档续答。若两条曲线交叉，按能力层给结论。相邻原始前缀也可按同一方法描述状态变化，编辑价值以同检查点的配对干预验证。四模型日常快筛只产生初筛信号，单条新轨迹是否可删仍须结合既有量尺、语义复核和不确定性。

**验收与删除规则。** 预登记模拟中 a、b 恢复相关各至少 0.70、标称 95% 区间覆盖率 90%–98% 作为逐项解释的目标。在真实独立响应上，以原题为单位比较 2PL 与 Rasch、平滑正确率的 Brier 和对数损失，报告原题聚类 95% 区间、重测方向一致率，以及全对、全错和区间过宽的比例。预设主要指标为相对最优简单对照的留出对数损失改善，其 95% 区间下界须大于零。任一关键条件未达到，逐节点 a 和编辑价值记为未验证，可报告原始配对数据。面板验证通过后，目标能力点 V 的 95% 区间完全位于 ±5 个百分点内才称近似等效；上界低于 −5 个百分点才列为有害候选。5 个百分点是待冻结的实际容忍度。优先保留有延迟贡献、提供必要依据、区间过宽或删后语义不连贯的片段。终答正确仅为轨迹入池条件，错误步骤及其修正须逐段核实。

## 5　下游训练与评估

冻结训练原题、生成器及原始轨迹池，按原题与近重复组隔离训练、标定和最终测评。用相同初始权重比较三组：AIME 适配的普通 STaR 原轨迹、从同池按等预算随机选取的原轨迹、认知筛选或重构组。先固定普通生成成功的候选池比较筛选作用。若引入给答案的 rationalization，三组统一开启并单独报告该来源。对通过审计的重构样本保留新旧文本、答案核查及父轨迹 ID。

各组匹配训练监督 tokens 与优化更新预算，记录覆盖原题数、额外筛选推理成本、每个配对种子的训练结果。训练序列上限依据先导长度及显存确定，整条保留最终推理和终答。使用至少 3 个配对训练种子。冻结后用 AIME 2025 全部 30 题评估各组相对同一未微调起点的 pass@1，报告逐题结果、答对题数和原题配对区间。可用 HMMT February 2025 个人赛作为跨题型验证，先单独验证分数、表达式等价判分和纯文本题干完整性。开发阶段若看过 2025 的逐题作答或据此调参，应更换最终留出集。公开题对已有权重的训练暴露可能未知，结论限于同起点的受控比较。[AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025) · [HMMT February 2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025)

## 6　实现边界与批次产物

现有 [protocol.json](../cognitive_measurement/protocol.json) 描述 GSM8K 实验，[worked_example.json](../cognitive_measurement/worked_example.json) 用一道题演示如何构造测量输入。[现有 IRT 求解器](../cognitive_measurement/irt.py) 实现 Rasch。AIME 基模先导的入口是 `cognitive_measurement.aime_base_pilot`，2PL 联合估计及编辑诊断待实现。

| 环节 | 可复用的现有接口 | 拟在独立认知模块完成 |
|---|---|---|
| 取题和冻结批次 | `pipeline.common.stable_seed`、`sha256_file`、`write_json_atomic`，`cognitive_measurement.batch.batch_directory`、`new_directory`、`write_csv` | `prepare_batch` 固定版本、分层题目、配置哈希与私有评分键 |
| 生成和判分 | `pipeline.generate.TransformersBackend.generate(prompt, seed, max_new_tokens)` 及停止规则接口 | `AimeBackend` 使用模型 EOS 或长度上限，并由 `score_answer` 评分明确提交的终答 |
| 基模决策 | 批次 I/O、稳定种子 | `summarize_batch` 汇总逐模型产出、按题配对区间、双人审阅及入选条件 |
| 标注、构题、采响应 | 批次 I/O、稳定种子、生成契约 | `build_edit_pairs` 留存偏移及配对版本，`collect_responses` 按模型、版本、重复编号采集 |
| 标定与决策 | `cognitive_measurement.irt.fit_rasch` 提供 1PL 对照 | 拟新增 `fit_2pl` 联合估计 θ、a、b，`estimate_edit_value` 输出能力分层的 V，`select_or_reconstruct` 输出审核结果 |
| 下游对照 | `pipeline.star_pool.pool_content_hash`、`pipeline.sft.tokenize_prompt_completion` 及 completion-only 训练机制 | AIME 单独配置训练提示、长序列和选择清单，普通 STaR 与认知筛选通过冻结池 ID 对接 |

测量输出根固定为 `outputs/cognitive_measurement/<batch_id>/`，不同阶段使用不同批次，例如 `aime24_basepilot_001`、`aime24_editpilot_001`、`contest_2pl_001`、`aime25_eval_001`。批次清单登记上游批次和文件哈希。改变权重、预算或判分规则时另建批次。STaR 的生成、训练权重与运行日志继续由其独立运行目录管理。

| 批次 | 实验数据与汇总文件 |
|---|---|
| 基模先导 | `manifest.json`、`problems.csv`、`generations.csv`、`review_queue.csv`、`generator_yield.csv`、`generator_decision.json` |
| 编辑先导 | `manifest.json`、`spans.csv`、`edit_pairs.csv`、`responses.csv`、`response_qc.json` |
| 2PL 标定 | `manifest.json`、`responses.csv`、`abilities.csv`、`item_parameters.csv`、`edit_value.csv`、`holdout_metrics.csv`、`recovery.json`、`decision.json` |
| 筛选与下游评估 | `manifest.json`、`selection.csv`、`edits.csv`、`per_problem_eval.csv`、`training_comparison.csv`、`costs.json` |

测量响应主键为 `batch_id, item_id, model_revision, repeat_id`，每条响应保留原题与轨迹 ID、编辑版本、原始文本、解析结果、正确性、种子、tokens 和结束状态。无可评分终答的生成计入端到端失败率，另报仅可判分响应上的结果。技术调用失败单列；重试按原键登记。评分键独立保存在批次的 `private/scoring_keys.json`。
