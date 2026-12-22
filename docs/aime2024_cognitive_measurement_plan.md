# AIME 2024 轨迹认知测量与自进化实验计划

状态：待执行。AIME 2024 用于选基模和开发测量方法，AIME 2025 用于冻结方案后的整题评估。本计划中的样本量、预算和决策阈值都是设计值。

## 1　基模选择

**首选 `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` 作为 AIME 主轨迹生成器及后续微调起点。原来的 `Qwen/Qwen2.5-1.5B` 保留为同规模候选。** 原配置使用通用预训练权重，未加载适配器，采用贪心生成，输出上限 384 tokens，训练序列上限 1,024 tokens。这些设置针对 GSM8K。AIME 实验最需要确认的是，在可负担的推理和训练长度内，哪个模型能自行生成足够多条**答对、可局部编辑、且编辑效果可验证**的轨迹。[原实验配置](../configs/gsm8k_qwen25_1p5b_single_round.yaml) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B)

《Thinker》表 1 在同一评测下报告，两个起始检查点在 AIME 2024 上的 pass@1 分别为通用版 **0.00%**、蒸馏版 **17.50%**，每题采样 16 次估计单次成功率。DeepSeek 对蒸馏版另报 **28.9%**，其采样上限为 32,768 tokens，温度 0.6，top-p 0.95，每题 64 次估计 pass@1。蒸馏版源自 Qwen2.5-Math-1.5B，已经接受推理蒸馏。以上结果支持优先试用它，本地预算下的正确轨迹产出率仍须实测。[同条件对照，表 1](https://openreview.net/pdf/f23194e92e9932bef9aa81c91ed4d6aa1d835472.pdf#page=8) · [DeepSeek 权重来源与评测设置](https://huggingface.co/deepseek-ai/DeepSeek-R1)

选定后，同一个初始检查点负责生成原始轨迹并启动各实验组的 SFT。响应面板只负责续答测量。若蒸馏版入选，结论限定为“认知筛选对已蒸馏的 1.5B 模型自进化是否有增益”。若研究必须沿用原版通用基座，则固定原权重，在较容易的竞赛训练题上建立正确轨迹池，AIME 用作迁移评估。

## 2　先用 48 次生成选基模

1. 从 AIME 2024 I、II 卷各抽 6 题，各卷题号 1–5、6–10、11–15 各抽 2 题。冻结 12 个原题 ID 和种子。两模型作答完全相同的题，每题各独立生成 2 次，共 **12 × 2 × 2 = 48 次主轨迹生成**。不提示标准答案。AIME 每年两卷合计 30 题，终答可按 0–999 整数评分。[2024 数据](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) · [竞赛规则](https://maa.org/maa-invitational-competitions/)
2. 两者使用相同任务正文、输出要求、无工具条件和生成预算。通用 Base 用文本补全，蒸馏版用其原生对话封装，保存实际渲染文本。先取温度 0.6、top-p 0.95、关闭 top-k 截断、输出上限 8,192 tokens。逐条保留 token 数、结束原因、原始终答与解析状态。只提取明确提交的末答案，兼容前导零及常见数学包装，冲突或缺失答案单列。题目、前缀、训练提示均不能包含评分键。
3. 指标以每模型 24 次生成为分母，报告终答正确数、通过 SFT 长度预算的候选轨迹数及每条候选的生成 tokens 成本。按模型实际 tokenizer 计算“提示 + 完整轨迹 + EOS”，另报候选覆盖的不同原题数和超长、格式失败、数学答错等损失。片段的编辑资格在构配对阶段由程序校验。
4. 建议最低开工线为 **至少 4 道不同原题且共得到至少 6 条候选轨迹**。两者都过线时，优先选覆盖原题较多者，再按每条候选轨迹的 token 成本选择。只有一个过线就选该模型。若任一模型至少 6/24 次达到长度上限且未提交答案，且较长轨迹能进入 SFT，可将两模型的同一先导设计在 16,384 tokens 上限下另批复测一次，最多另加 48 次，分批报告。两者均未过线且长度问题已排除，则换较易的训练题源。12 题的结果保留原题聚类区间和逐题数据。

### 基模先导运行方式

从仓库根目录运行以下命令。默认按 [先导配置](../configs/aime2024_base_pilot.yaml) 的固定版本加载数据和模型。抽题在每档内跳过带 Asymptote 图形代码的题，结果保存在批次的 `problems.csv`。离线准备可用 `prepare --dataset-csv` 指定完整的 30 题 CSV，至少包含 `url`、`problem`、`answer` 三列。模型已缓存时，可把配置的 `local_files_only` 设为 `true` 后准备新批次。

~~~powershell
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 prepare --config configs/aime2024_base_pilot.yaml
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 generate
python -m cognitive_measurement.aime_base_pilot --batch-id aime24_basepilot_001 summarize
~~~

`generate` 在每次调用后保存一行，重跑时跳过已完成的调用并补做缺失或运行异常的调用。若进程被强制结束并遗留批次中的空 `.active` 目录，确认原进程已结束后移除该目录再重跑。默认 SFT 序列总上限是 8,192 tokens，超过上限的正确输出会单列。若验证了更长的序列可训练，可在新批次同时调整生成与 SFT 上限。保留相同的分层抽样设置和种子可复用题目与配对种子。

`summarize` 对现有的 `generations.csv` 自动重新判分，支持跨行 LaTeX 方框及结论句里的终答。终答正确且符合 SFT 长度的输出进入 `candidate_trajectories.csv`，随后由分割与配对校验决定可测覆盖。重汇总可以复用已生成的原文。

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
- **配对。** 在候选之后选定同一检查点，构造“含原片段的完整前缀”和“仅移除该片段的完整前缀”。保留其余文字、题干和续答预算。现阶段由程序核查结构和终答泄露。后续自动构题对指代、依赖关系等疑难片段作保留或排除。重写另设编辑条件，保留逐字差异。优先用可程序核验的必要推导构造阳性对照，例如由已知两式消元得到关键方程。对疑似延迟起效的片段，在后续的未泄露检查点再测。
- **先导成本。** 从入选模型的可用轨迹中最多取 8 个候选，兼顾疑似干扰和有效推导，优先覆盖不同原题。四个能力档的响应模型各在两个版本续答一次，合计最多 **8 × 2 × 4 = 64 次**。选基模与配对小计最多 **112 次调用**（48 + 64）。若没有同配置的锚题响应，还需为四个响应模型各测 24 道共同锚题，共 96 次，此时首轮总计最多 **208 次**。锚题响应归入下一节的标定预算，可按键复用。若只有 6 个候选就测 6 个并报告缺口。日常筛选每条先查 1 个候选，即 8 次续答。每条最多检查 3 对，即 24 次；延期复核和重写对照也占此配额。证据不足时保留原文并标为待定。

### 大规模实验的自动分块

本批 7 条 DeepSeek 正确轨迹的 249 个 block 来自已有的标注文件。后续流程采用**生成后自动分割**，在原有生成提示下获得自然轨迹，再冻结切分规则及切分模型。切分、质量检查、评分、筛选与重构均采用自动流程。

1. **定位候选边界。** 程序将段落、句子、可独立审查的分句和等式行变成带原文偏移的候选单元。保护完整的行间公式和代码围栏，避免在括号或公式环境内部切开。段落换行、列表结构和自纠信号可提出边界。一个句子先给出正确式子、随后作出错误变形时，允许在两个动作之间划界。[ProcessBench §3.2 的事后重分段](https://aclanthology.org/2025.acl-long.50.pdf#page=4) · [ReasonOps §3 的句首话语信号](https://arxiv.org/html/2605.29192v1#S3)
2. **按推理动作选边界。** 切分模型读取题干及带编号的原文单元，返回分组首尾 ID 和动作类型。动作类型包括推导、重复、尝试、纠正、验证与结论，允许标为待定。典型长轨迹可按窗口处理，仅在跨窗口歧义处复判。程序从原文切片恢复 block 并校验顺序、无重叠、无丢字。原文、官方评分键和模型标注按各自字段保存，评分键仅在判分侧使用。切分模型提出疑似冗余或错误，由后续配对测量估计该片段对续答的影响。
3. **构造可编辑区间。** 先按动作细分，再检查是否需要把相邻的尝试、撤回或指代一起编辑。建立同一检查点的保留版和删除版，审计后文指代、公式完整性、重复结论和终答泄露。按每条轨迹的配对预算挑选候选。记录所有块的数量以及满足条件的编辑数。

将上述流程与两种对照比较。段落组按双换行切分，与事后模型切分组共用同一批原始轨迹。生成标记组让生成器显式输出分隔符，在相同原题、检查点和解码预算下另行采样。生成标记组记录遵循标记的比例、终答正确率及生成长度，以便判断提示是否改变了原本要筛选的轨迹分布。PRM800K 的生成器通过额外微调学习按换行输出步骤，可作为标记组的参考。[Let’s Verify Step by Step §2.3](https://arxiv.org/html/2305.20050#S2.SS3)

先用这 7 条轨迹调规则，再从约 32 道独立原题中按长度和题型分层抽样。另构造带已知偏移的受控插入，例如复制一条等式，或插入一处错误计算及其纠正。用已知插入边界计算定位率与边界误差，用真实轨迹报告结构通过率、可测覆盖率和同预算下配对效应的重测稳定性。无法确定位置或依赖关系的片段由程序标为待定并保留原文。切分版本在响应采集前冻结。

### AIME 配对先导与重测

源批次位于 `outputs/cognitive_measurement/aime24_editpilot_001/`。将整个目录及 `private/scoring_keys.json` 一起上传到 AutoDL 仓库对应位置。程序按清单校验哈希，验证原轨迹的终答与 SFT 长度、块偏移和配对身份、删除前后文本的精确差异、公式及代码边界、近答案截止点与答案数字泄露。自动通过的配对须覆盖至少 6 条不同轨迹及 4 道原题，排除原因写入 `pair_qc.csv`。现有批次的 `review_queue.csv` 作为原始轨迹表读取，只使用原文及偏移相关字段。

在仓库根目录激活环境并恢复同一 `HF_HOME`。首轮运行批次为 `aime24_editpilot_run_001`，含四个候选响应检查点。更新的配置 `configs/aime2024_edit_pilot.yaml` 将五模型面板冻结到 `aime24_editpilot_run_002`，新增候选中档 Phi-3.5-mini-instruct。Qwen2.5-1.5B 通用版在首轮 16 次都生成 1 token 后结束，解码结果全部为空。新批次在统一任务正文之后用 `Solution:` 引出补全，作答率需实测。候选能力档位由共同锚题实测。[Phi-3.5-mini-instruct 模型卡](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)

~~~bash
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 prepare
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 reuse --from-run aime24_editpilot_run_001 --responses /path/to/first_round/responses.csv
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 collect --slot weak --slot middle --pair P01 --pair P04
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 summarize
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 collect
python -m cognitive_measurement.aime_edit_pilot --run-batch aime24_editpilot_run_002 summarize
~~~

如果已上传冻结且写有复用数据的 `aime24_editpilot_run_002/`，从受限的 `collect` 命令开始。新面板首轮总数为 80 条，其中 48 条旧响应的题干、前缀、检查点、提示模式、解码设置和种子一致，经统一判分后可复用。程序将来源哈希和数量写入 `reuse_manifest.json`。两个改动的档位需新采 32 条，可先测 8 条检查空响应和判分状态，再补齐剩余调用。这 8 条计入首轮。若继续明显空答，应换用能正常响应的检查点并重新冻结一批。

预设重测对被排除时，程序在冻结阶段选择同题首个通过校验的配对。同题可用配对为空时跳过。五模型面板对 4 个锁定配对换种子重测，共 40 次。若打开 `include_r0`，首测额外采五模型在四道原题上的无前缀表现，共 20 次。正式标定另用独立的共同锚题。

`responses.csv` 记录两轮逐模型响应，`response_qc.json` 报告完成率、截断、格式失败与极端题项，`paired_effects.csv` 报告第一轮的四类配对结果及正确率差，`retest_effects.csv` 在共同完成两轮的模型上计算首测与重测方向，零差单列为方向未定。此批只用于诊断响应质量和编辑效应。稳定的逐节点 2PL 参数及留出预测仍用下一节的正式设计验证。

### AIME 检查点实验运行顺序

编号按实验先后排列，脚本名标出每轮的测试重点。批次 ID 继续用于查找和复用已有结果。

| 编号 | 运行入口 | 测试重点 | 默认输出批次 |
| --- | --- | --- | --- |
| 01 | [run_01_short_context_rollout.py](../cognitive_measurement/aime_runs/run_01_short_context_rollout.py) | 早、晚前缀的首轮测量及短预算诊断 | `aime24_checkpoint_rollout_002` |
| 02 | [run_02_long_context_rollout.py](../cognitive_measurement/aime_runs/run_02_long_context_rollout.py) | 用 Qwen2.5-3B-Instruct 扩展上下文，复用匹配响应 | `aime24_checkpoint_rollout_003` |
| 03 | [run_03_r1_prefill_diagnostics.py](../cognitive_measurement/aime_runs/run_03_r1_prefill_diagnostics.py) | R1 接入抽查、I-01 单值扰动、II-07 长预算诊断 | `aime24_checkpoint_validity_004` |
| 04 | [run_04_r1_rerun_late_perturbations.py](../cognitive_measurement/aime_runs/run_04_r1_rerun_late_perturbations.py) | 重跑 R1 全部续写条件，两模型作答 I-01 和 II-04 扰动 | `aime24_checkpoint_rollout_004` |

从仓库根目录通过 `python -m` 启动。第 04 轮从第 02 轮冻结的 `003` 读取题项，并接收可复用的历史归档。第 03 轮的产物是独立诊断。

### 01　同模型多次续答与累积前缀对照

`aime24_checkpoint_rollout_002` 从源批次 `aime24_editpilot_001` 的四道 AIME 题各取一条正确轨迹。每题有三个状态。R₀ 只有题干，早前缀止于相关方程或初始计数，晚前缀包含解出的关键中间量并止于终答之前。两个前缀来自同一轨迹，早前缀等于将晚前缀末尾新增的连续区间删除后的文本。所有输入使用既定的剩余认知需求模板。不同输入的字符偏移、提示和两节点之间的新增原文分别保存。[先导配置](../configs/aime2024_checkpoint_rollout.yaml)

新版面板用已有缓存的 Phi-3.5 Mini、Qwen2.5-Math-1.5B-Instruct 和 DeepSeek-R1-Distill-Qwen-1.5B。上一轮 16 个带前缀输入上三者分别答对 2、5、14 个，提供低、中、高的候选响应水平。每个模型在每题每个状态采六次，共 216 次。同一个模型在同一题的三个状态中共享每次重复的种子。

Qwen 数学指令版的上下文为 4,096 tokens。采集前将该模型的所有提示用实际聊天模板渲染，并按最长提示计算统一续答上限，即配置的 8,192 和“上下文上限减去最长提示 tokens”两者取小。三个状态使用同一个模型专属上限。程序在 `generation_budgets.json` 记录各模型实际预算，断点续跑时核对。模型之间首先比较各自从 R₀ 到晚前缀的增益。[Qwen Math 配置](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/blob/main/config.json)

从仓库根目录执行下列命令。上传已冻结目录后，从 `collect` 开始。也可以先只采每个状态两次，再补齐剩余四次，调用按同一批次续跑。

~~~bash
python -m cognitive_measurement.aime_runs.run_01_short_context_rollout prepare
python -m cognitive_measurement.aime_runs.run_01_short_context_rollout collect
python -m cognitive_measurement.aime_runs.run_01_short_context_rollout summarize
~~~

`checkpoint_rates.csv` 报告每道题各状态的答对次数、续答次数、生成截断和判分失败。`checkpoint_effects.csv` 报告晚前缀相对 R₀、早前缀相对 R₀、晚前缀相对早前缀的同种子配对差值，并给出两侧都可判分时的敏感性统计。主要对比是晚前缀相对 R₀，晚前缀相对早前缀反映增加的连续推理区间能否进一步提高续答率。汇总按原题等权。四道题上的重复作答用于检验同模型的成功率变化，正式 IRT 标定继续使用多检查点响应面板和独立锚题。

### 02　长上下文响应面板

如果 Qwen2.5-Math-1.5B 的续答受短上下文限制，将其 `002` 结果保留为短预算诊断。另开 `aime24_checkpoint_rollout_003`，由 Qwen2.5-3B-Instruct 接替该档。它支持 32,768 tokens 上下文及 8,192 tokens 生成。三个状态的累计前缀、随机种子和设置沿用 `002`。Phi 和 DeepSeek 在 `002` 已完成且完全匹配的响应可复用，最多 144 条。Qwen2.5-3B-Instruct 的候选能力仍需实测。[长上下文配置](../configs/aime2024_checkpoint_long_context.yaml) · [Qwen2.5-3B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

~~~bash
python -m cognitive_measurement.aime_runs.run_02_long_context_rollout prepare
python -m cognitive_measurement.aime_runs.run_02_long_context_rollout reuse --from-run aime24_checkpoint_rollout_002
python -m cognitive_measurement.aime_runs.run_02_long_context_rollout collect
python -m cognitive_measurement.aime_runs.run_02_long_context_rollout summarize
~~~

已上传冻结批次时跳过准备步骤。旧批次未采到可复用数据时跳过复用步骤。先用固定预算内的成功率描述实际运行表现，再另报两侧均未截断的配对差值。对于截断响应，敏感性区间允许其完整结果取对或错，判断阶段差异是否可能被截断解释。过滤截断后的差值按描述性结果解释，因为能否在预算内完成本身可能受前缀影响。

### 03　R1 的续写有效性检查

`003` 的 R1 聊天输入把轨迹放在 user 消息里，随后打开新的 assistant 回合。诊断将原轨迹接在固定版本聊天模板的 `<think>` 后，保留断点及其换行。空前缀使用原来的题干和聊天输入，因此可以复用预算和种子相同的 II-7 `r0` 响应。

~~~bash
python -m cognitive_measurement.aime_runs.run_03_r1_prefill_diagnostics --reuse-from /path/to/aime24_checkpoint_rollout_002
~~~

默认从冻结的 `003` 准备 `aime24_checkpoint_validity_004`。如果旧响应就在 `003`，可以省略 `--reuse-from`。缺少可复用数据时，脚本按原预算补跑 II-7 的 `r0`。创建新批次时用 `--fresh-short` 可在当前环境重采短预算组。用同一批次 ID 重试会跳过已完成的响应。`--prepare-only` 可先冻结任务，`--report-only` 可从已生成的响应重建报告，`--hf-cache` 可指定模型缓存目录。

1. 用原来的 8,192 tokens 和前两个种子，抽查 I-01 和 II-7 的晚前缀。将报告中的断点结尾和新生成开头一起读，判断模型从已知中间量开始、回头重算，还是重复题意和解题开头。
2. 用同样的 I-01 晚前缀和种子，把末句的 `t = 24 minutes.` 改为 `t = 34 minutes.`。若续写把 34 代入计算，说明末尾的预填状态影响了后续推理。前文仍留有 24 的验算，若模型回算或恢复 24，应结合它是否接着断点推理来解读，并降低对 R 作为固定状态测量的信心。
3. 仅对 DeepSeek 的 II-7 `r0` 使用 32,768 tokens 重跑六个原种子。`validity_report.json` 按同种子并列停止原因、终答和判分，同时记录长输出是否超过旧上限，以及与短输出共有的文本开头长度。若同种子在不同运行环境中走出了不同的轨迹，短、长结果的差异同时受到采样轨迹变化的影响。较长预算下仍截断的响应表示该预算仍未跑完。已经结束的错误终答与判分失败分别记录。完整续写见 `responses.csv`，实际预算见 `generation_budgets.json`。

### 04　修正 R1 续写后的重跑与双题扰动

新批次 `aime24_checkpoint_rollout_004` 以 `003` 为模板。R1 的四题 `early` 和 `late` 用修正后的 assistant 预填各重跑六次。原 `r0` 输入为空前缀，配置匹配的历史响应可复用，缺少的 `r0` 由本轮补采。工作面板排除旧的 Qwen2.5-Math-1.5B-Instruct。其他模型的原样组在题项、评分键、模型、种子、采样、运行配置和有效生成上限匹配时合并进本轮。

R1 和第二个模型各用六个原种子新答 I-01 与 II-04 的扰动 `late`。只改检查点末句，分别把 `t = 24` 改为 `t = 34`、把 `x = 2^(-7/24)` 改为 `x = 2^(-5/24)`。第二个模型默认 Phi，指定 `--comparison-slot qwen_instruct` 可改用 Qwen2.5-3B-Instruct。第二个模型沿用自己的聊天格式，同题原样 `late` 和扰动 `late` 使用相同种子和生成上限。历史原样 `late` 缺失时补采。

~~~bash
python -m cognitive_measurement.aime_runs.run_04_r1_rerun_late_perturbations --reuse-from /path/to/aime24_checkpoint_rollout_002 run
~~~

归档在源目录或同级 `002` 时可省略 `--reuse-from`。也可分别执行 `prepare`、`collect` 和 `summarize`。用原批次 ID 续跑会跳过已经完成的响应。

`responses.csv` 合并历史有效记录和本轮响应。`checkpoint_rates.csv`、`checkpoint_effects.csv` 和 `rollout_summary.json` 汇总原样和扰动条件。`perturbation_pairs.csv` 按题、模型、种子对照两组终答和判分状态，并标记扰动终答是否等于沿用错误中间量所得的 214 或 91。是否沿用了错误中间量还要核对原始续写。

## 4　怎样验证 2PL 确实测到了认知状态变化

**面板与题库。** 模型能力按无前缀共同锚题上的实测表现确定。候选可覆盖通用小模型、数学指令模型、1.5B 推理蒸馏模型和较大推理模型。正式标定拟用 **8 个拟合检查点 + 2 个独立验证检查点**，纳入不同模型家族。留出不同家族的验证模型优先，冻结模型 ID、revision、锚题和温度。主轨迹生成器若参与响应，用独立上下文和种子，并另做剔除它的敏感性分析。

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

在 θ = −1、0、+1 及由共同锚题定位的目标基模能力点上，报告 **V(θ) = P(答对 | 保留, θ) − P(答对 | 删除, θ)** 及其区间。V 为正意味着该片段有助于这一能力档续答。若两条曲线交叉，按能力层给结论。相邻原始前缀也可按同一方法描述状态变化，编辑价值以同检查点的配对干预验证。四模型日常快筛只产生初筛信号，单条新轨迹是否可删由程序结合既有量尺、自动依赖检查和不确定性判断。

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
| 基模决策 | 批次 I/O、稳定种子 | `summarize_batch` 自动复评终答、生成候选池并汇总逐模型产出及按题配对区间 |
| 标注、构题、采响应 | 批次 I/O、稳定种子、生成契约 | `aime_edit_pilot` 通过自动质量检查冻结配对，支持首测、重测和配对汇总。大规模构题待接入自动分块 |
| 标定与决策 | `cognitive_measurement.irt.fit_rasch` 提供 1PL 对照 | 拟新增 `fit_2pl` 联合估计 θ、a、b，`estimate_edit_value` 输出能力分层的 V，`select_or_reconstruct` 输出审核结果 |
| 下游对照 | `pipeline.star_pool.pool_content_hash`、`pipeline.sft.tokenize_prompt_completion` 及 completion-only 训练机制 | AIME 单独配置训练提示、长序列和选择清单，普通 STaR 与认知筛选通过冻结池 ID 对接 |

测量输出根固定为 `outputs/cognitive_measurement/<batch_id>/`，不同阶段使用不同批次，例如 `aime24_basepilot_001`、`aime24_editpilot_001`、`contest_2pl_001`、`aime25_eval_001`。批次清单登记上游批次和文件哈希。改变权重、预算或判分规则时另建批次。STaR 的生成、训练权重与运行日志继续由其独立运行目录管理。

| 批次 | 实验数据与汇总文件 |
|---|---|
| 基模先导 | `manifest.json`、`problems.csv`、`generations.csv`、`candidate_trajectories.csv`、`generator_yield.csv`、`generator_decision.json` |
| 编辑先导 | `run_manifest.json`、`pair_qc.csv`、`approved_pairs.csv`、`responses.csv`、`response_qc.json` |
| 2PL 标定 | `manifest.json`、`responses.csv`、`abilities.csv`、`item_parameters.csv`、`edit_value.csv`、`holdout_metrics.csv`、`recovery.json`、`decision.json` |
| 筛选与下游评估 | `manifest.json`、`selection.csv`、`edits.csv`、`per_problem_eval.csv`、`training_comparison.csv`、`costs.json` |

测量响应主键为 `batch_id, item_id, model_revision, repeat_id`，每条响应保留原题与轨迹 ID、编辑版本、原始文本、解析结果、正确性、种子、tokens 和结束状态。无可评分终答的生成计入端到端失败率，另报仅可判分响应上的结果。技术调用失败单列；重试按原键登记。评分键独立保存在批次的 `private/scoring_keys.json`。
