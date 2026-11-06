# 对比方法发布条件与统一重评

核查日期：2026-11-06。用户已授权启动公开权重统一重评，新流程与独立成绩表见[自动重评说明](released_baseline_reproduction.md)。本页保留发布条件核查，不代表所有候选都已有可运行参数。

完整证据见[paper中的代码、参数与训练反馈核查](../../../paper/对比方法_开源与训练反馈核查_2026-11-06.md)。当前5/11篇确认有官方实质代码及训练后参数，合计9个目标底模发布物；静态核查不等于已运行复现。

| 安排 | 方法 | 条件 |
|---|---|---|
| 已具备官方参数重评的发布条件 | OPA-DPO、HALVA、RLAIF-V、EFUF、SENTINEL | 代码及实际参数文件已核实，准确底模、参数类型、revision和文件元数据已记录 |
| 实现及权重身份待核 | LVLM-OnPolicy、TARS | 前者作者有迭代LoRA但论文最终身份和加权实现待核；后者有训练源码、方法开关需核、已查评测占位且无已核参数 |
| 等待官方发布或明确自行实现 | VES-RFT、MISP-DPO、SCAPO+DOPA、OPPO | 有原文配方与原报分数，未核到官方实现及训练后参数；不能称为现成可复现 |
| 仅相关工作引用 | UE-DPO、AVES-DPO | 不进入当前补实验队列 |

目标底模为LLaVA1.5-7B、LLaVA1.5-13B、Qwen2.5-VL-7B-Instruct。RLAIF-V另发的12B是OmniLMM，不移作LLaVA13B；HF转换版须核视觉塔、处理器及实际权重映射。当前千问组只有SENTINEL已核到官方Qwen2.5-VL7B-Instruct适配器。

加载HALVA和SENTINEL的LLaVA适配器时，需要同时加载`non_lora_trainables.bin`。EFUF约42MB的`.pth`是增量检查点，需要叠加LLaVA1.5-7B；因其原文没有当前CSV同口径指标，不进入本轮重评。OPA-DPO含视觉塔和投影层LoRA目标，按作者加载顺序接入。新流程逐个下载并校验参数，实际运行状态见独立成绩表；尚未完成的模型不宣称复现成功。

后续统一重评沿用本项目当前DeepSeek裁判。主结果仅登记参考论文十项：MMHal Score/Hal；ObjectHal CHAIRs/CHAIRi；AMBER生成CHAIR/Cover/Hal/Cog；POPE adversarial Accuracy/Precision。QA90及回答长度仅作诊断。原论文GPT类裁判成绩单列，不能与DeepSeek结果混排。

训练数据量、反馈器额外数据和反馈来源见[结构化训练监督核查](../../../paper/data/literature_scores/training_feedback_audit.json)。TARS/MISP复用已有人工偏好；VES仍用GT对象注释；SCAPO离线大模型标注与在线查表分开；EFUF公开约30K样本不是已确认的全部训练量；未知数明确保留未报告。

旧下载/重评草稿仍仅在历史Git中保留。新入口为`run/reproduce_comparison.py`和`run/supervise_release_reproduction.py`，仅执行固定清单中的公开参数重评，不启动训练。
