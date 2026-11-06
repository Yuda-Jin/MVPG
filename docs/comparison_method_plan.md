# MLLM 幻觉缓解：对比方法与实验选择表

核查日期：2026-11-06。范围为**多模态大语言模型根据图像生成回答时的幻觉缓解**，包含对象、属性、关系等视觉不接地内容。本表是文献与复现候选清单，不是实验成绩单；本次没有启动训练、下载模型或补跑评测。近期工作选取截至核查日可查到的原论文，不宣称穷尽所有论文。

## 1. 收录与分组规则

- **主范围**：直接减少 MLLM 幻觉的训练方法、强化学习方法、推理干预与解码方法。对象幻觉是此任务的子集，仍然纳入。
- **同任务、不同设置**：使用 13B、Qwen、推理型 MLLM，或采用不同图像子集的方法仍是幻觉缓解；单独注明可比性，不因底模不同称为“其他任务”。
- **其他相关工作**：纯文本遗忘/参数编辑、一般多任务对齐、幻觉检测/事实评分器、独立目标检测器，以及专门的视频/医学等设置。本轮不要求把这些方法全部实现成生成模型对照。
- 原文未报告我们的全部 benchmark，**不等于方法不能在这些 benchmark 上评测**。选择主对照同时考虑任务、机制、同底模兼容性、近期代表性和公开发布物。

我们当前的训练方法是：学生在线生成回答 → 声明拆分 → 冻结视觉核验器 → 声明映射 token → 含负声明回答执行正负 NLL 与梯度/实际更新调制；完整全正回答执行冻结原始底模到学生的 KL。无需构造 chosen/rejected **成对回答**，但仍依赖自动生成的声明伪标签，不能称为无监督或完全无反馈。

## 2. 本项目统一评测协议

| 标记 | 本项目设置 | 主表指标 |
|---|---|---|
| **M** | MMHal-Bench，96 问 | Score ↑、Hal ↓ |
| **O300** | Object HalBench，COCO2014 的固定 300 图，沿用项目 LLM 对象抽取 | CHAIRs ↓、CHAIRi ↓ |
| **Ag** | AMBER 生成任务，1004 图 | CHAIR ↓、Cover ↑、Hal ↓、Cog ↓ |
| **P_adv** | POPE adversarial，固定 3000 问 | Accuracy ↑、Precision ↑ |
| 诊断 | 项目 QA90、平均回答长度、对象覆盖与生成示例 | 不计入上述十项主指标 |

下文 **Ad** 是 AMBER 判别任务；**C** 是作者自行抽样的 COCO/CHAIR，不能自动视为 O300；**O** 表示原文的 Object HalBench，**O\*** 强调其子集或提取协议与本项目不同/尚未核实；原文列的 **O300** 只确认 300 图设置，不保证与本项目裁判和抽取器相同。**P** 表示原文的 POPE，可能含不同来源和 random/popular/adversarial 划分，不自动等于本项目 P_adv。未区分生成/判别的“AMBER”只确认使用该评测集，不据此补全 Ag/Ad 指标。表中的集合表示**原文实际报告的评测**，不代表已经在本项目运行。

后续统一重评沿用用户已选择的现有 DeepSeek 裁判配置；需固定模型标识、prompt、输入信息、采样参数及缓存。不同论文的 GPT-4/GPT-4V/GPT-4o 数字只作单列文献参考，不能与我们的 DeepSeek 数字直接混排后解释为训练收益。QA90 也不能替代论文的 LLaVA-in-the-Wild60 或所有通用能力测试。

## 3. 优先进入实验主表的方法

以下均属于 MLLM 幻觉缓解范围。标为“权重公开”仅表示找到官方发布入口，尚未在本项目验证加载与性能；“未核实”不等于断言没有开源。

| 方法 / 年份 | 训练信号与方法 | 与我们最有关的比较点 | 原文评测重合 | 底模与公开状态 | 建议 |
|---|---|---|---|---|---|
| **原始 LLaVA-1.5-7B** | 不进行本方法适配 | 衡量实际幻觉改善、长度与能力变化的起点 | 统一跑 M/O300/Ag/P_adv | 与学生相同底模 | **必有** |
| **[OPA-DPO，CVPR 2025](https://arxiv.org/html/2501.09695)** | 从约 4.8k 样本获得 GPT-4V 修订；先做 on-policy alignment，再 DPO | 参考论文；专家修订的偏好训练，与我们单次回答直接标正负对比 | M/O300/Ag/P | LLaVA1.5-7B/13B；[代码](https://github.com/zhyang2226/OPA-DPO)、[7B LoRA](https://huggingface.co/zhyang2226/opadpo-lora_llava-v1.5-7b)公开 | **首批权重重评** |
| **[HALVA / DPA，ICLR 2025](https://arxiv.org/html/2405.18654)** | 改写正确回答的对象/属性/动作得到错误短语；短语对比优化，并用保留指令数据做 token KL | 最直接检查“局部纠错 + 保持原能力”；需要正确/错误回答及保留数据 | M/Ag/P，另 C；不是 O300 | LLaVA1.5-7B/13B；[代码与权重](https://github.com/pritamqu/HALVA)公开 | **首批权重重评** |
| **[RLAIF-V，CVPR 2025](https://arxiv.org/abs/2405.17220)** | 开源大模型分解核验反馈、构造偏好对、迭代 DPO | 对比自动事实反馈路线；并非所有方法都依赖商业裁判 | M/O/AMBER；本轮不据此补全未核实的 P 协议 | LLaVA1.5-7B；[代码](https://github.com/RLHF-V/RLAIF-V)、[整模](https://huggingface.co/openbmb/RLAIF-V-7B)公开 | **首批权重重评** |
| **[EFUF，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.67/)** | COCO 自生成描述；LLaMA2 抽对象、CLIP 筛正负子句；正 NLL、负 NLL 上升与整句保持损失，原文只更新多模态映射 | **无成对偏好 + 局部正负学习**，是不能遗漏的直接近邻；不能因名为 unlearning 排除 | P、C；无 M/Ag/O300 | 含 LLaVA1.5-7B；[代码](https://github.com/starreeze/efuf)、[7B 权重](https://huggingface.co/starreeze/llava-efuf-7b)公开 | **首批权重重评** |
| **[SENTINEL，ICCV 2025](https://arxiv.org/html/2507.12455)** | 约 4k Visual Genome 图；句子多候选、DINO+YOLOWorld 交叉核验对象；接地上下文逐步扩充，句级 C-DPO | “生成—核验—句级学习”的直接对照；自动构造偏好对，主要验证对象存在，不是完整属性/关系核验 | O/Ag/Ad，另 HallusionBench；无 M/P | LLaVA1.5-7B/13B 等；[代码与数据](https://github.com/pspdada/SENTINEL)、[7B LoRA](https://huggingface.co/psp-dada/LLaVA-v1.5-7B-SENTINEL)公开 | **新增首批权重重评** |
| **[TPO，Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1076/)** | RLHF-V 约 5k 偏好对；原图/噪声图分布差得到视觉 token 奖励，并加权偏好优化 | 对比 token 级优化；“无细粒度标注”不等于“无成对偏好” | M/Ad，另 HallusionBench、C；未见 P/O300 | LLaVA1.5-7B/13B、Qwen2-VL；[训练代码](https://github.com/alibaba/TPO)公开，最终权重未核实 | **优先训练复现候选** |
| **[LVLM-OnPolicy，WACV 2026](https://arxiv.org/html/2512.00706)** | DeepSeek-V3 标约 8.4k 回答训练视觉二分类器；在线每题生成 5 个候选，筛组并执行动态加权迭代 DPO | 对比当前学生在线反馈；仍需偏好候选组，干净组/全错组筛选与我们的回答分流不同 | M/O300/Ag；另 MMBench；未见 P | LLaVA1.5-7B/13B；[训练和构造代码](https://github.com/MilchstraB/LVLM-OnPolicy)公开，论文最终权重未核实 | **2026 训练首选候选** |
| **[VCD，CVPR 2024](https://arxiv.org/html/2311.16922)** | 原图/加噪图的下一 token 分布做对比解码，无训练 | 经典低训练成本对照；需要额外推理分支 | P；另 MME、开放问答；无原文 M/O300/Ag | 含 LLaVA1.5-7B；[代码](https://github.com/lying2020/MLLM_VCD)公开 | **经典推理对照** |
| **[MemVR，ICML 2025](https://proceedings.mlr.press/v267/zou25e.html)** | 不确定中间层重新注入视觉信息，无训练 | 幻觉缓解与通用能力保持；与我们的参数更新方法路线不同 | P、C、HallusionBench；无 M/O300/Ag | 含 LLaVA1.5-7B；[代码](https://github.com/1zhou-Wang/MemVR)公开 | **近年推理首选** |
| **[AIR，CVPR Findings 2026](https://arxiv.org/html/2603.24058)** | 注意力再分配及方差约束，无训练 | 补充 2026 年公开推理方法 | 论文 P/C/MM-Vet；仓库另有 M 脚本，不能算原文已报告 M | 含 LLaVA1.5-7B；[代码](https://github.com/Ice-wave/AIR)公开 | **最新推理候选** |

如果控制预算，建议首先形成 **11 行主表：原始底模 + Ours + OPA-DPO、HALVA、RLAIF-V、EFUF、SENTINEL、TPO、LVLM-OnPolicy、MemVR、AIR**。VCD 可替代一个推理近作，也可作为第 12 行追加。它兼顾参考论文、非偏好细粒度方法、在线方法与 2026 工作，不要求把每种 DPO 全跑一遍。TPO 和 LVLM-OnPolicy 是否实际重训，仍取决于完整配方、数据与资源核查；当前只是建议，没有启动。

## 4. 必须补充讨论的近期同任务工作

这些方法不能因为暂时没有可用权重就从相关工作中消失；但不把“论文存在/有仓库链接”当成“已经可以直接重评”。

| 方法 / 时间 | 具体方法与数据依赖 | 底模与原文 benchmark | 开源核查及对我们的意义 |
|---|---|---|---|
| **[AVES-DPO，2026-04](https://arxiv.org/html/2604.24395)** | DiscoSG 解析对象/属性/关系；DINO+YOLO 初核、两种 Qwen3-VL 共识复核；学生自我修订并补充细节；约 5.2k/4.6k 偏好对 | LLaVA1.5-7B/13B；M/O*/Ag/Ad，附录 P/MMHal-V | 官方代码/权重未核实。**与声明核验链路及避免内容贫乏直接相关**。ObjectHal 是 500 图+精确匹配，不能照抄进 O300。 |
| **[UE-DPO，CVPR 2026](https://arxiv.org/html/2605.04874)** | 清晰/模糊图估计 token 视觉敏感性和不确定性，调整 chosen/rejected 学习力度；使用 RLHF-V/RLAIF-V | LLaVA1.5-7B/13B、Qwen2.5-VL-3B；M/O300/Ag/Ad | [仓库](https://github.com/htzhang-code/UE-DPO)当前只有 README/许可证，未提供可运行实现或权重。**细粒度更新且避免压制有效知识**；Ag 主表未报 Cover。 |
| **[VGL-DPO，ACM TOMM 2026-06](https://doi.org/10.1145/3796715)** | GroundingDINO 指导正样本词级加权，根据正负重要词差异调节负偏好损失；RLHF-V/RLAIF-V 偏好数据 | LLaVA1.5-7B、Muffin13B；M/O*/Ad，另 LLaVA-Bench | 官方实现/权重未核实。**与正负词更新力度最接近的 DPO 近邻之一**；AMBER 报 Acc/F1，不能补为 Ag。 |
| **[VES-RFT，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VES-RFT_Rewarding_Visual_Evidence_Sensitivity_to_Mitigate_Hallucinations_in_Large_CVPR_2026_paper.html)** | 有图/无图分布熵差定义视觉敏感性奖励；事实标注核验正确性，GRPO+KL；无需离线偏好对 | LLaVA1.5-7B、Qwen2.5-VL-7B；P/Ag、C；无 M/O300 | 官方代码/最终权重未核实。**同底模的近期 RL 对照**；只有 VES 信号免标注，完整训练仍用事实标签。 |
| **[SCAPO + DOPA，2026-09-28](https://arxiv.org/html/2609.35294v1)** | 5000 COCO 图的稠密存在/不存在标注；子句奖励映射 token，奖励新增正确对象、惩罚幻觉和无信息句，PG+KL | Qwen2.5-VL-7B；M/Ag/Ad、COCO、PhD；部分为 DOPA 扩展注释协议 | 官方实现/权重/数据入口未核实。**直接讨论“少说逃避幻觉”和局部信用分配，必须引用**；有模型标注与人工抽查成本，非轻事实标注。不同底模另组。 |
| **[TARS，2025，v4 更新于 2026](https://arxiv.org/html/2507.21584v4)** | token 自适应 min-max 扰动与频谱对齐偏好训练；约 4.8k 偏好对 | LLaVA1.5-7B/13B；M/O/AMBER 等 | [代码](https://github.com/KejiaZhang-Robust/TARS)公开，最终权重未核实；补细粒度偏好优化，不将论文旧裁判 API 当作今天仍可用。 |
| **[IRIS，2026](https://arxiv.org/html/2602.01769v2)** | RLHF-V warm-up；隐式奖励/内部筛选构造在线偏好对，迭代优化 | LLaVA1.5-7B/13B；M/O300/Ag | [代码](https://github.com/TAGI-AISafety/IRIS_ICML26)公开，最终权重未核实；可作为 LVLM-OnPolicy 之外的在线方法备选。无外部评分器不等于无需 warm-up 数据。 |
| **[OViP，2025](https://arxiv.org/html/2505.15963v2)** | 在线视觉/文本偏好，使用 Qwen2.5 与 FLUX 合成视觉对比 | LLaVA1.5-7B-HF；M/O/Ag/Ad | [代码](https://github.com/lsjlsj35/Online-Vision-Language-Preference-Learning-for-VLM-Hallucination)公开，最终权重未核实；工程与图像生成成本高于直接单回答核验。 |
| **[SCPO，2025/2026](https://arxiv.org/html/2509.24491)** | 语义课程与分层偏好训练，使用外部模型生成反馈 | 论文含 LLaVA1.5-7B/13B；M/O/Ag/Ad | [代码](https://github.com/TAGI-AISafety/SCPO_ICML26)公开；README 的完整数据/模型仍待发布，默认底模配置需复核。 |
| **[PEA-DPO / mPEA-DPO，2026-08](https://arxiv.org/html/2608.19598v1)** | 约 22k RLAIF-V 偏好对；视觉掩码与感知增强偏好优化 | LLaVA1.5-7B/13B；M/O300/Ag | 本轮未完成官方发布物核查，列同任务备选，不能标成可直接重评。 |
| **[INFUSE，2026-08](https://arxiv.org/html/2608.29924)** | RLHF-V 约 2k 真实/幻觉描述；视觉特征稳定、跨模态对比及生成监督 | LLaVA1.5/1.6-7B、Qwen3-VL-8B；M/O*/Ag/Ad/P 等 | 官方代码/权重未核实。ObjectHal 使用 COCO2017，与本项目不同；提供非 DPO 训练机制备选。 |
| **[C²-DPO，2026-08](https://arxiv.org/html/2608.12158)** | SENTINEL 偏好对；完整与降级上下文的 DPO、校准项，纠正上下文忽视 | LLaVA1.5-7B、Qwen2-VL-2B；O/AMBER/HallusionBench；无 M/P | [论文所指仓库](https://github.com/mlvlab/C2-DPO)本次访问为 404，不能登记为已具备复现条件。 |
| **[CHASD，2026-05](https://arxiv.org/html/2605.23344)** | 低置信 token 触发注意力引导局部扰动与对比解码 | LLaVA1.5-7B、InstructBLIP7B；M/Ag/Ad/P、C/MME | 官方代码/权重未核实。**近期推理侧 benchmark 重合很高**，Ag 明确报 CHAIR/Cover/Hal/Cog。 |
| **[MISP-DPO，ICLR 2026](https://arxiv.org/html/2509.25717)** | RLHF-V 偏好数据；多负图像采样、语义多样性和重要性加权 | LLaVA1.5-7B-HF、Qwen2.5-VL；M/P、HallusionBench；无 O/Ag | 官方代码/最终权重未核实。仍是同任务，不因还有通用能力集而归为其他任务。 |

## 5. 同任务的经典补充与不同底模对照

| 方法 | 为什么保留 | 设置与复现注意 |
|---|---|---|
| **[HA-DPO](https://github.com/opendatalab/HA-DPO)** | 风格一致的正负回答 + DPO，是经典偏好基线 | [LLaVA1.5 LoRA](https://huggingface.co/juliozhao/hadpo-llava-1.5)公开；可低成本扩展首批，不必与所有旧 DPO 同时加入。 |
| **[POVID](https://github.com/YiyangZhou/POVID)** | 图像扰动与错误文本构造的视觉偏好优化 | 官方有两阶段 LLaVA LoRA；需先合并 stage1，再挂 stage2，不能只加载 stage2。 |
| **[mDPO](https://github.com/luka-group/mDPO)** | 同时约束图像与回答偏好，检查语言先验问题 | 代码/数据公开；尚未核实官方同底模 7B 最终权重，默认 Bunny 配方不等于本项目 LLaVA。 |
| **[HSA-DPO，AAAI 2025](https://arxiv.org/html/2404.14233)** | 幻觉严重度/位置检测 + 重写 + 加权 DPO；M/O/AMBER/P 高重合 | [代码](https://github.com/Mr-Loevan/HSA-DPO)、13B 权重公开；同任务但暂放 13B 组。 |
| **[RLHF-V，CVPR 2024](https://github.com/RLHF-V/RLHF-V)** | 细粒度人工纠错对齐，是自动反馈路线的来源之一 | 官方发布为 Muffin/Vicuna13B + BEiT3，不能当作 LLaVA1.5-7B。 |
| **[LLaVA-RLHF](https://github.com/llava-rlhf/LLaVA-RLHF)** | 经典奖励学习与 PPO 对照，也是 MMHal 来源 | 7B224 发布物使用 SFT+ 和 CLIP224；与我们 CLIP336 不同，需注明。 |
| **[Silkie](https://github.com/vlf-silkie/VLFeedback)** | AI 反馈偏好学习；参考论文已有对照 | Qwen-VL-Chat 系列，作为同任务跨底模参考，不与 7B 控制实验混同。 |
| **[V-DPO，Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.775/)** | 视觉引导 DPO，回答/图像对比偏好；原文 M/Ag/Ad/P | LLaVA1.5-7B；[代码](https://github.com/YuxiXie/V-DPO)公开，最终权重未核实。 |
| **[CLIP-DPO，ECCV 2024](https://arxiv.org/abs/2408.10433)** | CLIP 对自生成候选排名、规则过滤并构造偏好对，直接缓解幻觉 | 含 LLaVA1.5 与 MobileVLM；比较“轻外部反馈”时应讨论，仍然构造成对数据。本轮未完成发布物与逐项评测协议核查。 |
| **[CHiP，ICLR 2025](https://arxiv.org/html/2501.16629)** | 跨模态、回答/分段/token 分层偏好；M/O300/Ag/HallusionBench | LLaVA1.6-7B/Muffin13B；[代码](https://github.com/LVUGAI/CHiP)公开；是同任务，底模不同单列。 |
| **[SymMPO，NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/a1718f361df32ff3a1fc224f8673c556-Abstract-Conference.html)** | 对称视觉/文本偏好及一致性；M/O/AMBER/HallusionBench | 含 LLaVA1.5-7B/13B；[代码入口](https://github.com/iLearn-Lab/NeurIPS25-SymMPO)，最终权重与全部配方本轮未核实。 |
| **[ESREAL，ECCV 2024](https://arxiv.org/html/2403.16167)** | 描述重建图像 + DINO/CLIP 局部奖励 + token PPO/KL；不需偏好对 | 含 LLaVA1.5-7B；主要 Stanford Image Paragraph 的 CHAIR/coverage/FaithScore 等，非本项目四套协议；[训练代码](https://github.com/kmy17518/ESREAL)公开，重训较重。 |
| **[FiSAO，ICLR 2025](https://arxiv.org/html/2410.14148v4)** | 自身视觉编码器提供对象 token 正负奖，PPO+KL；不需成对偏好，包含直接幻觉实验 | LLaVA1.5-7B/InstructBLIP13B；P/C，非 M/O300/Ag。[仓库](https://github.com/gzcch/FISAO_ICLR)当前仅一行 README，无可运行实现/权重；奖励基线校准仍用 GT 对象标签。 |
| **[ASPO，Findings ACL 2025](https://aclanthology.org/2025.findings-acl.267/)** | 多任务细粒度对齐，明确包含幻觉缓解子目标，采用句级图文相似度/困惑度加权偏好优化 | LLaVA1.5-7B/13B 等；POPE/SHR。属于同范围方法近邻，优先级低于专门消幻觉方法；不因标题强调推理就误归纯其他任务。 |
| **[Less Is More / EOS，ACL 2024](https://aclanthology.org/2024.acl-long.633/)** | Selective EOS Supervision + 数据过滤，直接针对幻觉；适合检查长度取巧 | 不是单纯解码提前终止；[官方代码与 LLaVA1.5-7B LoRA](https://github.com/yuezih/less-is-more)公开，可作长度/覆盖诊断对照。 |
| **[OPERA，CVPR 2024](https://arxiv.org/html/2311.17911)** | 注意力过度聚集惩罚与回退，无训练 | LLaVA1.5-7B；P/C 等；[代码](https://github.com/shikiw/OPERA)公开；beam/注意力与回退成本须报告。 |
| **[SID，ICLR 2025](https://arxiv.org/html/2408.02032)** | 裁剪视觉 token 构造负分支并对比解码 | 含 LLaVA1.5-7B；P/C/SHR；[代码](https://github.com/huofushuo/SID)公开，可替换一个推理对照。 |
| **[HALC，ICML 2024](https://arxiv.org/html/2403.00425)** | GroundingDINO 与多局部视野对比解码 | 含 LLaVA1.5；C/P/OPOPE；[代码](https://github.com/BillChan226/HALC)公开；OPOPE 不等于普通 POPE，多裁块增加时延。 |
| **[C3PO，2026，v3 更新至 10 月](https://arxiv.org/html/2602.03380v3)** | CoT 压缩 + 偏好优化，缓解显式推理链幻觉 | 推理型 7B 模型组；C/P/Ad/VG-SHR；同任务不同推理设置，[代码](https://github.com/ffhibnese/MLRM_Understanding_Mitigating_Hallucination)公开。 |
| **[RC-DPO，2026](https://arxiv.org/html/2605.27906v1)** | reasoning-conditioned preference optimization，针对推理链条件下答案幻觉 | R1-Onevision/MM-Eureka/ThinkLite-VL/OpenVLThinker；M/O/AMBER/P 等；不因都是 7B 就与原始 LLaVA 控制主表混排。 |
| **[DEEPO，2026-09](https://arxiv.org/html/2609.28570)** | 对 advantage 正负做 Rényi 梯度预条件，并用语义熵触发推理前缀 | Qwen2.5-VL-7B/InternVL2.5-8B；图像 P/HallusionBench 及视频幻觉；同任务扩展设置，可讨论弱梯度，但不是声明核验，未核实代码/权重。 |

参考论文的 **OPA** 是 OPA-DPO 的前置对齐组件，可作为其组件对照；不是必须额外复现的独立新路线。参考论文的公开权重、固定 revision 和加载注意另见[既有复现核查](baseline_reproduction.md)。

## 6. 其他相关工作：暂不作为主实验对照

| 类别 / 例子 | 主要任务 | 本项目如何使用 |
|---|---|---|
| 纯文本 machine unlearning、task-vector 相减、通用 gradient surgery / 参数编辑 | 删除指定知识或处理多任务冲突，而不是图像接地幻觉缓解 | 只作优化原理来源；不要求在 M/O/Ag/P 比分。**EFUF 不在此类，它直接做 MLLM 幻觉缓解。** |
| [FaithScore](https://aclanthology.org/2024.findings-emnlp.290/)、SpanCalib 等事实评分/检测器 | 给既有回答/声明打分或定位错误 | 属于反馈组件选型，与生成模型消幻觉主表分开；单测负例精度/召回、类别和领域泛化。 |
| GroundingDINO、SAM、CLIP、FG-CLIP、DiscoSG | 检测、分割、图文匹配或结构解析 | 是工具/模块，不是完整 MLLM 幻觉缓解基线；不能与 OPA-DPO 同列模型得分。 |
| 未专门研究幻觉的通用多任务对齐、纯文本 DPO/GRPO 算法 | 通用偏好学习或任务性能优化 | 仅作算法背景，不直接列模型基线；有明确幻觉目标与实验的 ASPO 已放入上一表。 |
| 专门的视频动作/时序幻觉、医学等领域方法 | 同属广义多模态幻觉，但输入、错误类型或数据领域专门化 | 放扩展范围；只有计划研究这些设置时再补实验。DEEPO 另外含图像幻觉评测，已在上一表注明，不直接排除。 |

## 7. 正式实验前必须锁定的可比性

1. **区分官方权重重评与训练复现。**直接使用作者 checkpoint 只能称统一协议重评；我们重新训练的适配版要公开改动、数据和配方。
2. **同名 benchmark 不代表同协议。**AVES 的 ObjectHal500/词匹配、INFUSE 的 COCO2017、各家的 COCO500/CHAIR 都不能直接变成 O300；Ag/Ad 不互换。SCAPO 的 DOPA 扩展注释及描述增强判别也应另标。
3. **同为 LLaVA-7B 不代表全部受控。**记录 1.5/1.6、native/HF、视觉塔分辨率、投影器是否训练、tokenizer、LoRA 位置、prompt 与长度预算。训练数据、标注教师与算力不同需保留说明。
4. **不要用主观长度纠正评分。**主表仍报告既定十项，同时检查 Ag Cover、平均长度、正确声明数；幻觉下降伴随大幅少说，不能仅由一个幻觉率宣称方法更好。推理方法另报告时延/显存。
5. **核对原文与代码冲突。**EFUF 论文的三项损失权重与当前代码默认值不同；SENTINEL 正文和附录学习率也有差异。需锁源码版本和官方权重配方，不能静默挑选。
6. **预训练/对齐数据泄漏单独核查。**固定测试图像不得进入我们新构造的训练集；他人发布模型的数据不完全透明时如实记录，不承诺所有基线训练信息相同。

## 8. 对论文定位的约束

“无需偏好回答对”可以作为设置区别，但 EFUF、ESREAL、FiSAO、VES-RFT、SCAPO 已表明这不是首创；“细粒度奖励”“token 更新”“局部优化 + KL”也不能分别作为独占创新。EFUF、HALVA、SENTINEL、TPO、AVES-DPO、UE-DPO、SCAPO 是需要认真解释差异的直接近邻。

更稳妥的定位是检验：**对同一在线回答的局部正负反馈，能否通过回答级纠错/KL 分流，以及明确的梯度与实际更新控制，在降低幻觉时维持信息覆盖和能力**。这是待实验证明的贡献，不由拼接组件或省掉偏好对自动成立。

为区分机制作用，后续可在相同数据与预算下保留内部对照：无调制的正负 NLL；仅纠错/跳过全正；纠错+全正 NLL；当前纠错+全正 KL。它们是本方法的消融，不替代上述文献基线，也不在本轮启动。
