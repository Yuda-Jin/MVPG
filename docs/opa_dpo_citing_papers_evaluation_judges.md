# 引用 OPA-DPO 的后续论文：外接评测裁判核查

核查日期：2026-11-06。

参考论文为 Yang 等的 *Mitigating Hallucinations in Large Vision-Language Models via DPO: On-Policy Data Hold the Key*（CVPR 2025，arXiv:2501.09695）。本表选取八篇在正文或 References 中实际引用该论文的后续工作，不是全部引用文献的穷举统计。2025/2026 表示首次 arXiv 投稿年份；具体核查版本见表。

只将论文明确披露的 benchmark 评分模型计为评测裁判。训练数据的标注教师、表格中的被测商业模型、以及计算相对分数所用的参考答案模型，都不能自动视为裁判。未给日期版本的 GPT-4 不能推断成 GPT-4V、GPT-4 Turbo 或 GPT-4o。

## 先核对参考论文本身

[OPA-DPO 原文](https://arxiv.org/html/2501.09695)的 Evaluation Metrics 明确写：MMHal-Bench 使用 **GPT-4** 打 0—6 分，低于 3 分计为幻觉。训练反馈来源的 **GPT-4V** 与这一 benchmark 评分模型应分开记录。AMBER 使用官方自动指标；POPE 根据是非题标签统计；Object HalBench 沿用已有代码，但该段没有披露额外裁判的精确 API 型号。

## 后续论文对照

| 工作（核查版本） | benchmark 与外接评测模型 | 精确版本披露 | 原文定位与引用关系 |
|---|---|---|---|
| **OViP**，2025，[v2](https://arxiv.org/html/2505.15963v2)，*Online Vision-Language Preference Learning for VLM Hallucination* | **MMHal：GPT-4o**；**ObjectHal：GPT-4o 抽取物体**，再计算指标；**LLaVA-Bench-in-the-Wild：GPT-4o** | 三者均为 **`gpt-4o-2024-05-13`** | §3.1 Baselines 明确评估 OPA-DPO 公开权重；Appendix A.2 列出裁判，A.3.1 解释 MMHal 的改动；References 收录 Yang 等论文。 |
| **TARS**，2025，[v4](https://arxiv.org/html/2507.21584v4)，*MinMax Token-Adaptive Preference Strategy for Hallucination Reduction in MLLMs* | **MMHal 与 OBJHal：GPT-4V**；AMBER 使用 NLP 工具抽取与自动指标 | 明确写 **`gpt-4-1106-vision-preview`** | §7.3 的 evaluation feedback 段；References [77] 为 OPA-DPO。这是论文报告的实验版本，不代表该 API 现在仍可调用。 |
| **SCPO**，2025，[原文](https://arxiv.org/html/2509.24491)，*Mitigating Visual Hallucinations via Semantic Curriculum Preference Optimization in MLLMs* | **MMHal：GPT-4**；**LLaVA-in-the-Wild：GPT-4 评分** | 未给日期快照 | §4.1 的 Hallucination / General Capability Benchmarks；References 明确收录 OPA-DPO。 |
| **IRIS**，2026，[v2](https://arxiv.org/html/2602.01769v2)，*Implicit Reward-Guided Internal Sifting for Mitigating Multimodal Hallucination* | **MMHal：GPT-4**；LLaVA-Bench 只写 GPT-4-relative scores，不能仅凭这一表述确定裁判 API | MMHal 未给日期快照；LLaVA 裁判 API 未明确 | §5.1；Baselines 与 References 均包含 OPA-DPO。训练阶段宣称不依赖外部评分器，不意味着 benchmark 评估也没有外部裁判。 |
| **C3PO**，2026，[v3](https://arxiv.org/html/2602.03380v3)，*Seeing Through the Chain: Understanding and Mitigating Hallucinations in Multimodal Large Reasoning Models* | **GPT-assisted evaluation（Visual Genome，SHR）：GPT-4o-mini** | 只写 “mini version of GPT-4o”，未给日期快照 | Appendix B.2；§4.1 将 OPA-DPO 适配到推理模型，References 的 Yang et al. (2025b) 为该参考论文。该裁判的披露针对 VG/SHR，不能直接推广为 MMHal 的配置。 |
| **RC-DPO**，2026，[v1](https://arxiv.org/html/2605.27906v1)，*Reasoning Matters: Mitigate Hallucination in Multimodal Large Reasoning Models via Reasoning-Conditioned Preference Optimization* | **MMHal：GPT-4**；**GPT-assisted evaluation（Visual Genome，SHR/WHR）：GPT-4** | 两者均未给日期快照 | Appendix **E.3** 明确写 MMHal 的 GPT-4 裁判；D.2 明确 VG 的 GPT-4。§4.1 适配 OPA-DPO，References 收录原论文。不能只看 D.2 对 MMHal 的简述而漏掉 E.3。 |
| **OPPO**，2026，[v2](https://arxiv.org/html/2606.29805v2)，*Clearer Sight, Fewer Lies: Oriented Pickup Preference Optimization for Multimodal Hallucination Mitigation* | **MMHal：GPT-4**；HallusionBench 写 GPT4-assisted evaluation | 未给日期快照 | Appendix C；References [74] 与 Appendix A 的相关工作明确引用 OPA-DPO。 |
| **PEA-DPO / mPEA-DPO**，2026，[v1](https://arxiv.org/html/2608.19598v1)，*Perception-Enhanced Alignment Direct Preference Optimization for MLLMs Alignment* | **MMHal：GPT-4**；**LLaVA-Bench：GPT-4o** | 两者均未给日期快照 | §6.1.4 与 §6.7；Table 1 包含 OPA-DPO，References 收录原论文。表内 GPT-4V、Gemini-2.5-Pro 是被测对照模型，不是这两个 benchmark 的裁判。 |

## 是否实际使用图片

**OViP 的证据最明确。** Appendix A.3.1 指出原来的纯文本 `gpt-4-turbo-2024-04-09` 无法访问图片，只能利用文字描述与参考答案，因此会出现误判；作者改用 `gpt-4o-2024-05-13`，并用案例展示差异。其改动涉及输入信息和评测协议，而不只是替换模型名称。

其余工作在上述评估段落中，大多没有完整披露图片输入格式。即使所用模型支持视觉，也不能据此断言评分请求实际包含原图。C3PO 与 RC-DPO 的 VG 评估明确描述了对照人工标注，但相关文字没有明确说明是否另外传入原图。

## 对照分数是否重新评估

- **OViP**：§3.1 与 Table 1 图注明确使用公开权重进行直接评估，OPA-DPO 标记为公开权重方法；表内 GPT-4V 一行另明确为引用既有文献的数字。它提供了更换裁判后重新评估公开基线的直接先例。
- **PEA-DPO**：Table 1 声明使用公开代码与 checkpoint 复现，OPA-DPO 标记 ♯，作者定义该标记为使用原作者提供的 checkpoint 得到结果。这是作者明确的复现声明；单凭表格不能独立验证每次 API 调用。
- **C3PO、RC-DPO**：明确将 OPA-DPO 适配到新的推理底模，因此不是直接照搬原 LLaVA 的整张结果表；但不能据此补充其未披露的裁判快照或逐项调用细节。
- 其余条目没有足够信息支持“所有 baseline 都由同一快照统一重新评分”的结论。

## 对本项目的含义

1. 后续工作没有统一沿用某一个 GPT-4V 型号；GPT-4、GPT-4o 和 GPT-4o-mini 都有明确的使用先例，但分别对应不同 benchmark 和协议。
2. 若采用 GPT-4o 作为新裁判，OViP 是与本项目最直接的协议依据：它覆盖 MMHal、ObjectHal 与 LLaVA-Bench，还明确讨论纯文本裁判的误判。
3. 更换裁判或加入原图后，应在同一协议下重新评分原始模型、我们的检查点，以及需要比较的公开基线。原论文数字可单列为文献报告值，不应将两种协议的差值全部解释为训练收益。
4. 建议记录精确 model ID、评估日期、prompt、是否传图、temperature、重试规则与评分缓存。C3PO 使用 GPT-4o-mini 的事实可以说明存在低成本裁判先例，但不能证明其在 MMHal 上与 GPT-4o 等价。

本次只核查文献与评测协议，没有修改训练或评测程序，也没有调用付费模型评分。
