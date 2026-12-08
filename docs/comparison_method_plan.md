# 论文实验对比：最终保留清单

更新日期：2026-11-06。本清单替代上一轮宽泛调研，当前仅保留 **11篇计划实验对比文献 + 2篇会引用的直接近邻**。未入选条目及其成绩已从本轮对比档案移除，历史版本由Git保存。本轮不启动训练或评测。

发布条件复核见[代码、参数与训练反馈核查](../../../paper/对比方法_开源与训练反馈核查_2026-11-06.md)。**目前5/11篇确认有官方实质代码和训练后参数：OPA-DPO、HALVA、RLAIF-V、EFUF、SENTINEL。**LVLM-OnPolicy和TARS为部分实现，其他四篇未核实官方实现及参数，不能把11篇都称为已具备直接复现条件。

## 底模选择

| 用途 | 固定型号 |
|---|---|
| LLaVA小模型 | `liuhaotian/llava-v1.5-7b` |
| LLaVA规模对照 | `liuhaotian/llava-v1.5-13b` |
| 跨系列主模型 | `Qwen/Qwen2.5-VL-7B-Instruct` |

建议采用 **Qwen2.5-VL-7B-Instruct**：本次同任务文献中，SENTINEL、VES-RFT、MISP-DPO、SCAPO、OPPO均报告Qwen2.5-VL-7B实验。SENTINEL模型卡和SCAPO配方明确Instruct，VES补充明确instruction-tuned；MISP和OPPO未明确完整HF checkpoint，仍须核对。这个计数只针对本次选定文献，不是整个领域使用频率排名。

千问不按LLaVA的“7B/13B”命名套用。[官方Qwen2.5-VL资料](https://qwenlm.github.io/blog/qwen2.5-vl/)及[32B模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct)可核实3B、7B、32B、72B等规模；本方案没有确认到“Qwen2.5-VL-13B”的官方型号。当前先固定上述三个模型。如果增加千问规模对照，优先考虑[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)，因为MISP-DPO和UE-DPO有同规模原生实验；32B会增加资源需求且这里的原生对照更少。

## 纳入规则

1. 任务直接是图像条件下MLLM幻觉缓解，不将纯文本遗忘、幻觉检测器或通用优化算法列为实验方法。
2. **同benchmark按单元格判断**：至少报告我们使用的MMHal、ObjectHal、AMBER生成、POPE之一；没有报告全部四套的方法，不能提前补全其缺项。后续同底模模型可以统一重评四套，且应明确这是我们补做的评测。
3. 同基础模型要求同代际、同规模、同instruction checkpoint；仅“7B”或“千问系列”不够。HF格式转换应核对对应原始权重、视觉塔与处理器，不能只靠名称视为等价。
4. 论文原报成绩是文献证据；只有统一图片/问题、prompt、长度预算、解码和裁判得到的成绩才进入我们论文的实测对比主表。

标记：✓=论文或官方资源有该底模实验；†=实现/格式或指令版证据需按说明核对；△=同系列同规模已报告，但精确Instruct checkpoint仍待确认；—=本轮未核到原生结果，不从别的底模借用。M=MMHal，O=ObjectHal，Ag=AMBER生成，Ad=AMBER判别，P=POPE，C=普通COCO/CHAIR。O与C不互换，P的来源和划分仍需匹配。

## 11篇计划实验对比文献

| 工作 | LLaVA1.5-7B | LLaVA1.5-13B | Qwen2.5-VL-7B-Instruct | 原文共享benchmark | 为什么选它 | 实施条件 |
|---|---|---|---|---|---|---|
| [OPA-DPO](https://arxiv.org/html/2501.09695v2) | ✓ | ✓ | — | M、O、Ag、P | 参考论文；专家修订偏好与我们的直接token反馈比较 | 官方7B/13B发布物；统一重评 |
| [HALVA](https://arxiv.org/html/2405.18654v3) | ✓ | ✓ | — | M、Ag、P；另有C | 局部短语优化+KL保持能力 | 官方LoRA；O300需统一补评，C不冒充O |
| [RLAIF-V](https://arxiv.org/html/2405.17220v3) | ✓ | — | — | M、O；AMBER原文主要Ad | 开源模型事实反馈与迭代对齐 | 官方7B整模；不借用12B为13B |
| [EFUF](https://aclanthology.org/2024.emnlp-main.67.pdf) | 实现适配† | — | — | P；另有C | 无偏好对、局部正负NLL，是监督设置直接对照 | 官方7B增量参数已核实；模型卡为LLaVA1.5-7B，原文版本仍需区分 |
| [SENTINEL](https://arxiv.org/html/2507.12455v3) | ✓ | ✓ | ✓ | L：O、Ag；Q：O | 句级视觉核验与上下文偏好学习 | 三个目标底模均有官方资源；Q的Ag不是原文已报 |
| [LVLM-OnPolicy](https://arxiv.org/html/2512.00706) | ✓ | ✓ | — | M、O、Ag | 在线候选筛选与迭代更新 | 部分代码；作者Hub有迭代LoRA，但论文最终身份、样本加权实现待核 |
| [TARS](https://arxiv.org/html/2507.21584v4) | ✓ | ✓ | — | M、O、Ag、P | token自适应优化，并同时考察Cover | 部分训练代码；方法开关需核、已查评测仍占位，无已核实最终参数 |
| [VES-RFT](https://openaccess.thecvf.com/content/CVPR2026/papers/Hou_VES-RFT_Rewarding_Visual_Evidence_Sensitivity_to_Mitigate_Hallucinations_in_Large_CVPR_2026_paper.pdf) | ✓ | — | 指令版† | Ag、P；另有C | 视觉证据敏感度与可验证奖励的GRPO+KL | 原文配方；代码/最终权重未核实 |
| [MISP-DPO](https://arxiv.org/html/2509.25717) | HF† | — | △ | M、P | 近期多负样本DPO；覆盖两个模型系列 | 论文只写Qwen2.5-VL7B；精确Instruct checkpoint待核 |
| [SCAPO+DOPA](https://arxiv.org/html/2609.35294v1) | — | — | ✓ | M、Ag | 子句奖励、细粒度更新、避免少说的直接对照 | Instruct版本明确；代码/数据/权重未核实 |
| [OPPO](https://arxiv.org/html/2606.29805v2) | ✓ | — | △ | M、O、Ag、P | 视觉证据强度与span/token约束；补最新跨系列方法 | 明确Qwen2.5-VL7B，但完整checkpoint未披露；实现未核实 |

这些是后续对比对象，不是已完成复现。SENTINEL的Qwen底模证据见[官方模型卡](https://huggingface.co/psp-dada/Qwen2.5-VL-7B-Instruct-SENTINEL)及原文Table19；其LLaVA主表Ag成绩不能当作Qwen的Ag成绩。EFUF官方实现见[默认模型配置](https://raw.githubusercontent.com/starreeze/efuf/main/common/args.py)，原论文只写LLaVA的历史数字保留版本限制。

训练规模及反馈依赖已逐篇补入[训练反馈核查](../../../paper/对比方法_开源与训练反馈核查_2026-11-06.md#数据量与反馈来源)。统计单位分别是图片、prompt、偏好对及反馈器训练样本；原文未披露的实际训练量或裁判型号标为未报告。

## 分底模安排

- **LLaVA1.5-7B**：OPA-DPO、HALVA、RLAIF-V、EFUF、SENTINEL、LVLM-OnPolicy、TARS、VES-RFT、MISP-DPO、OPPO。其中MISP需核HF转换对应权重；EFUF核实际发布配方。
- **LLaVA1.5-13B**：OPA-DPO、HALVA、SENTINEL、LVLM-OnPolicy、TARS。没有原生13B证据的方法不直接加到这一组。
- **Qwen2.5-VL-7B-Instruct**：SENTINEL、VES-RFT、SCAPO为优先核验组；MISP-DPO、OPPO先确认完整checkpoint再进同底模实测表。

每组都保留原始底模、Ours。相同数据与预算下的vanilla DPO/正负NLL无调制等属于我们自行实现的控制实验，不能用来代替上面的论文方法，也不能把跨底模移植冒充作者原生结果。

## 仅保留引用、不进入当前补实验队列的两篇


- **[UE-DPO](https://arxiv.org/html/2605.04874v1)**：token正负学习力度与有效知识保持。仅相关工作引用；官方仓库当前无可执行实现。其原文成绩在配套档案保留为引用资料，不冒充我们实测。
- **[AVES-DPO](https://arxiv.org/html/2604.24395)**：声明解析—视觉核验—自修订，与我们的反馈链路接近。仅相关工作引用；代码/权重未核实，O500非O300。其原文成绩在配套档案保留为引用资料，不冒充我们实测。

## 成绩与评测口径

配套[保留文献的benchmark与成绩](../../../paper/MLLM幻觉缓解_Benchmark与成绩_2026-11-06.md)只展示上述13篇的原报数据与同文基线；[结构化清单](../../../paper/data/literature_scores/selection.json)记录角色和逐底模适用性。

主评测仍为MMHal96、ObjectHal300、AMBER生成1004、POPE adversarial3000，保留参考论文十项指标。AVES的O500只用于相关工作讨论；普通C500不替代O300；AMBER判别不替代Ag；不同POPE划分的均值不替代adversarial3000。

后续沿用本项目现有DeepSeek裁判统一重评，所有被测方法采用同一配置。原论文GPT类裁判成绩继续单独展示。SCAPO的DOPA扩展注释、Cap.Score和描述增强判别另标；MISP的精确checkpoint、VES原表内部不一致等在成绩档案中保留。

本轮只收敛实验文献与档案，不改正文中已有的方法原理、模型或工具引用；这些不是实验基线。未入选实验方法不会因旧成绩文件存在而重新加入主表。
