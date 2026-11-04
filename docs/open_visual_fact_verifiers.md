# 开源视觉事实核验方法：可复用性调查

核查日期：2026-11-04。目标任务是给定图片及已经生成的文本，判断文本的视觉忠实性。声明真假、回答是否含幻觉、幻觉字符区间和回答总分属于不同输出粒度，接入时需要明确转换规则。

建议把 **SpanCalib-VLM 作为现代开源候选先做小规模试验，保留 FaithScore 作为历史基线**。选择依据是任务相关、公开代码及权重可核实，并非已经证明它比 FaithScore 或当前外部裁判更准确。本次未核实其在整个 SHROOM-Visions 2026 共享任务中的总排名，不称其为最优方法。本次调查没有加载这些新权重或运行比较实验。

| 方法 | 方法内容及与我们的关系 | 已核实的公开状态 | 当前建议 |
|---|---|---|---|
| **FaithScore，2024** | 提取客观描述，拆为实体、属性、数量、关系等事实，用视觉模型逐条核验，再汇总支持比例。与现有声明级管线接近。 | [论文](https://aclanthology.org/2024.findings-emnlp.290/)、[代码及公开标注](https://github.com/bcdnlp/FAITHSCORE)可用，提供 LLaVA/OFA 后端。它是一套评估流程，核验能力取决于具体后端。 | 保留为基线。复用其核验提示和公开标签，明确版本、权重及标签规则；替换核验模型后不沿用论文准确率。 |
| **SpanCalib-VLM，2026** | 生成式 Qwen3.5-4B 给出幻觉文本区间，多模态序列标注器用视觉和文本特征给出校准概率，再融合结果。可覆盖虚构、属性错误、OCR、数量错误。输出偏向字符级幻觉检测，不是原生声明 S/F/U。 | [正式论文](https://aclanthology.org/2026.uncertainlp-main.59/)、[代码](https://github.com/Aman-byte1/Hallucination-Detection-in-LVLMs)可见；[Qwen SFT 权重](https://huggingface.co/amanuelbyte/Qwen3.5-4B-SHROOM-SFT)、[多模态标注器权重](https://huggingface.co/amanuelbyte/SpanCalib-VLM-Multimodal)均已通过 Hugging Face 元数据接口核实实际文件。 | 优先做候选试验。先验证两条支路与完整权重。已发现公开代码的融合规则与论文公式不同，需固定并单独命名所用变体；保留原始区间及概率，转换为声明标签的规则另作验证。 |
| **OmniHallu，2026** | 跨图片、视频、音频拆分并核验声明；另外训练 Qwen2.5-VL-7B 核验器输出支持、不支持、弃权，弃权时交给专家。其声明级接口与我们的三态核验更直接相关。 | [论文及方法说明](https://arxiv.org/html/2609.11244v1)可核实；本次未核实官方代码和训练后核验器的下载权重。完整系统还使用 GPT-4.1/GPT-5.2 与大型视觉专家，不能视作已发布的轻量纯开源裁判。 | 作为相关工作与待发布候选。当前可部署证据不足，不因论文较新或接口更接近就改变正在准备的试验协议。 |
| **VBackChecker，2025/2026** | 通过反向视觉接地、推理和指代分割验证丰富描述，提供图像区域依据，任务与完整声明核验相关。 | [论文](https://arxiv.org/abs/2511.12140)、[代码与数据说明](https://github.com/PinxueGuo/VBackChecker)可见。所核查 README 的 Model 链接仍为 `...` 占位，评测说明引用本地训练产物 `full_model.bin`；本次未核实可直接下载的最终核验权重。 | 关注其方法和 R2-HalBench；当前不把它列为可立即复现原性能的现成裁判。 |
| **OVFact，2025** | 为长描述结合开放词表视觉接地与工具核验，同时考虑事实精度和描述覆盖，研究目标与避免过度保守相关。 | [论文](https://arxiv.org/abs/2507.19262)可读；[官方仓库](https://github.com/wysoczanska/ovfact)所核查 README 仍写“Code will be released very soon”，尚未核实可执行实现。 | 可引用和研究设计，暂不作为立即可部署的替换组件。 |
| **MHALO / HaloDet-4B，2025** | MHALO 评估 token 级细粒度幻觉检测，包含感知与推理等多类错误；论文还提出专门训练的 HaloDet-4B。与“定位哪里错了”相关。 | [论文](https://aclanthology.org/2025.findings-acl.478/)、[评测和数据构造代码](https://github.com/walkeralan123/MHALO)可见。当前核查到的 README 提供评测及微调数据说明，本次未核实 HaloDet-4B 的可直接下载权重。 | 优先复用评测定义、指标和数据审查思路。将“有评测代码”与“有可直接运行的专用裁判权重”分别记录。 |
| **HalDet-LLaVA / EasyDetect，2024** | 基于 LLaVA-1.5 专门训练声明级幻觉检测，涉及物体、属性、图中文字和事实，输出标签及解释。 | [论文](https://aclanthology.org/2024.acl-long.178/)、[代码](https://github.com/zjunlp/EasyDetect)、[13B 权重](https://huggingface.co/zjunlp/HalDet-llava-13b/tree/main)可核实；13B 仓库有完整 safetensors 分片。 | 是较实际的备用对照。其训练示例和推理示例包含检测、OCR、外部知识等工具信息；省去这些信息属于改变输入条件，应明确报告。 |

SpanCalib-VLM 当前可核实的权重快照如下；这里只核查公开元数据与文件名，没有下载模型文件或验证加载成功。

| 发布项 | 核实内容 | revision |
|---|---|---|
| `amanuelbyte/Qwen3.5-4B-SHROOM-SFT` | public、非 gated，存在两个 safetensors 分片、索引、配置及处理器/分词器文件 | `7afed4f121b78bec92ff762010c4259e1b802194` |
| `amanuelbyte/SpanCalib-VLM-Multimodal` | public、非 gated，存在 `best_model.pt` 及 `spancalib_vlm` 模型、推理相关源码 | `2b88199488f77227c92b4cdaf6ed8217feb94b19` |

公开结果的比较口径需要保持一致。FaithScore 的 85.07% 是其 LLaVA-1.5 核验器在人工审核原子事实上的二分类准确率。SpanCalib-VLM 正式论文报告英语验证集整体检测准确率 70.7%、字符 IoU 约 0.39、校准 Pearson 约 0.41；官方盲测英语 Pearson 为 0.32、IoU 为 0.25。验证集、盲测集、字符区间指标和事实二分类准确率不属于同一比较，不能用这些数字直接判断谁在我们的声明上更好。[FaithScore 原论文](https://aclanthology.org/2024.findings-emnlp.290/)，[SpanCalib-VLM 正式论文](https://aclanthology.org/2026.uncertainlp-main.59/)。

OmniHallu 的同名搜索结果需要核对归属：[Eric1231/OmniHalluBench](https://huggingface.co/datasets/Eric1231/OmniHalluBench) 的数据卡实际指向 OmniConfess（arXiv:2610.02999），是另一个整合数据集；[ZexDong/omnihallucL-mprc](https://github.com/ZexDong/omnihallucL-mprc) 是 OmniHalluc-L/MPRC 项目。两者都不能作为 OmniHallu（arXiv:2609.11244）已经发布核验器权重的证据。

建议的接入顺序是：先固定一批图片和已有文本，保留当前外部模型标签作为比较对象；同时建立独立参考标签，比较不同裁判的负例精度、召回、不确定覆盖和运行成本。模型间的一致率只能说明分歧大小，不能确定谁正确。SpanCalib 的字符区间转换成声明判断时，需明确重叠率、置信度和拒绝判断规则；“未预测出错误区间”不能未经验证就解释为“声明受到图片支持”。

模型与标签协议应在试验前固定，并使用适配的独立运行环境。当前 LLaVA 训练模型可继续作为被检测模型，新核验器保持冻结。正式比较还需检查公开训练数据与我们的图片是否重叠，并使用统一输入条件；工具辅助方法和纯图像文本方法的成本也应计入结果。

公开标注可帮助启动核验器评测，但需要数据审查。FaithScore 发布文件含 180 个回答、30 张图片、1380 条事实条目，没有逐标注员投票字段。按“图片 ID＋原始事实文本”精确去重得到 1050 条，其中 8 条存在跨回答标签冲突；全部排除后得到 1042 条一致条目。这一集合与原论文的 1380 条分母不同。README 的标签含义与发布示例存在反向疑点，必须显式记录标签极性及核对依据；不能将六个回答当作六名标注员投票。[发布标注](https://github.com/bcdnlp/FAITHSCORE/blob/main/annotation.jsonl)。

实际接入及实验口径见[核验器对照协议](visual_verifier_comparison.md)。本调查记录公开状态，运行进度与结果另在输出目录中维护。
