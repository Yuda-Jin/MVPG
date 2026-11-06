# 对比方法复现与统一重评

核查日期：2026-11-06。**当前范围：仅调研，不启动补实验。**用户此前选择后续沿用项目当前 DeepSeek 裁判，随后明确要求先调研；已停止本地与服务器的准备性下载，未启动训练、GPU推理或benchmark评分，也未启动自动评测监督程序。

以下均为候选方案与发布物核查结果，不是已经完成的复现。建议优先采用官方公开检查点，属于**官方权重重评**；不将其描述成从头复现训练。已准备的加载/评测代码仅为未提交草稿，不会自动执行；尚未完成真实官方模型的加载与显存实测。

## 候选首批范围

| 方法 | 官方发布物 | 固定版本 | 接入要点 |
|---|---|---|---|
| OPA-DPO | [代码](https://github.com/zhyang2226/OPA-DPO)、[7B LoRA](https://huggingface.co/zhyang2226/opadpo-lora_llava-v1.5-7b) | `f589492241ddfaf195cdedd20781edfa8d072717` | 约1.51GB；原生 LLaVA-v1.5-7B；先加载视觉塔再挂 LoRA，保留作者视觉与投影参数对应的适配器。 |
| HALVA | [代码](https://github.com/pritamqu/HALVA)、[7B LoRA](https://huggingface.co/pritamqu/halva7b-lora) | `9b96dbf31c5622157fbb90136dacf619addaf3c6` | 约682MB；必须同时加载约42MB的 `non_lora_trainables.bin`，不能只使用 LoRA。 |
| RLAIF-V | [代码](https://github.com/RLHF-V/RLAIF-V)、[7B 整模](https://huggingface.co/openbmb/RLAIF-V-7B) | `90e8e7338297c7ee753ae706b1571d46225c5c19` | 约14.1GB；完整分片 safetensors；使用作者训练后整模，不是把方法名称套在原模型上。 |

三个模型均以 LLaVA-v1.5-7B 为模型家族。各自训练数据、训练预算与损失不同；统一评测协议不意味着这些训练因素已受控。公开模型的确切训练更新次数如无可靠记录就留空。

缓存只放 `/root/autodl-tmp/cache/released-baselines/`，按模型仓库与完整 revision 分目录。只下载推理必需文件，排除 optimizer、RNG、训练状态和中间检查点。Hub 镜像仅作为公开下载通道，不发送凭据；记录来源仓库、固定 revision、文件大小、实际 SHA256，并校验已发布的 LFS SHA256。

## 评测与结果登记

后续如开展实验，建议沿用最近 COCO/FaithScore 实验的五类评测和12个阶段：QA90（90）、MMHal（96）、POPE adversarial（3000）、AMBER generative（1004）、ObjectHal（300）。使用相同问题、图片、prompt、贪心解码、BF16 和 batch 设置；MMHal、QA 与 ObjectHal 抽取使用项目 `.env` 中现有 DeepSeek 配置。

主结果只报告参考论文的10项指标：MMHal Score/Hal，AMBER CHAIR/Cover/Hal/Cog，ObjectHal CHAIRs/CHAIRi，POPE adversarial Accuracy/Precision。QA90 与平均回答长度保留为诊断信息。

每个方法的输出目录只保留 `results.md`、`results.json`、`details/` 三个入口。全部阶段、数量、ID顺序、模型文件和评分产物核验通过后，才自动登记 `output/evaluations/comparison/registry.json` 并同步项目根目录 `EXPERIMENT_RESULTS.md`。失败或未完成的分数不伪装成完整复现结果。训练更新数为未知，不创建虚假的 `online_state.json`，也不将评测内部编号解释为训练 step。

下载入口：`run/download_released_baseline.py`；固定发布清单：`run/released_baselines.json`。重评入口：`run/evaluate_released_baseline.py`。加载官方 LoRA 时逐项核对全部发布张量，附加参数也必须匹配，发现缺失/形状错误就中止。

## 其他原文对比方法

| 方法 | 当前可核实状态 | 本项目的处理 |
|---|---|---|
| HA-DPO | [代码](https://github.com/opendatalab/HA-DPO)、[官方 LLaVA-1.5 LoRA](https://huggingface.co/juliozhao/hadpo-llava-1.5)公开，另含非LoRA参数 | 可作为下一批同底模重评。 |
| POVID | [代码](https://github.com/YiyangZhou/POVID)、[stage1](https://huggingface.co/YiyangAiLab/llava_POVID_stage_one_lora)、[stage2](https://huggingface.co/YiyangAiLab/llava_POVID_stage_two_lora)公开 | 需要正确处理两阶段叠加；先合并 stage1，再加载 stage2。旧链接虽然含 merged，实际发布物为LoRA，不能只看目录名。 |
| mDPO | [代码](https://github.com/luka-group/mDPO)、[数据](https://huggingface.co/datasets/fwnlp/mDPO-preference-data)公开；未核实官方 LLaVA7B 检查点 | 需要补适配并重新训练，不能直接下载重评。 |
| HSA-DPO | [代码](https://github.com/Mr-Loevan/HSA-DPO)、[数据](https://huggingface.co/datasets/WenyiXiao/HSA-DPO)、[ModelScope 权重](https://modelscope.cn/models/xiaowenyi/HSA-DPO)可访问；已核实权重为13B | 暂不放进7B同底模主对照；7B需另训。 |
| RLHF-V | [官方代码](https://github.com/RLHF-V/RLHF-V)、[官方模型](https://huggingface.co/openbmb/RLHF-V)公开 | 官方发布物采用 Muffin/Vicuna13B、BEiT3，不能当作 LLaVA1.5-7B 权重使用。 |
| LLaVA-RLHF | [代码](https://github.com/llava-rlhf/LLaVA-RLHF)、[7B224发布物](https://huggingface.co/zhiqings/LLaVA-RLHF-7b-v1.5-224)公开 | 使用作者 SFT+ 底座和CLIP224；需要独立加载并注明架构/分辨率差异。 |
| Silkie | [代码](https://github.com/vlf-silkie/VLFeedback)、[模型](https://huggingface.co/MMInstruction/Silkie)公开 | 基于 Qwen-VL-Chat，适合跨模型参考，不放入同底模7B对照。 |

## 上一轮提到的后来者

以下“未找到权重”表示本次官方仓库核查的结果，不是断言其永远不公开。

| 方法 | 官方发布状态 | 复现判断 |
|---|---|---|
| [OViP](https://github.com/lsjlsj35/Online-Vision-Language-Preference-Learning-for-VLM-Hallucination) | 代码和样例公开，未找到官方训练后权重 | 可准备重训；底模使用 `llava-hf` 格式，另需 Qwen2.5-7B 和 FLUX.1-dev。 |
| [TARS](https://github.com/KejiaZhang-Robust/TARS) | 代码公开，未找到官方训练后权重链接 | 原生LLaVA1.5格式与本项目接近，适合作第二批训练复现。 |
| [SCPO](https://github.com/TAGI-AISafety/SCPO_ICML26) | 代码公开；README 表示数据和模型待审稿后发布 | 数据分层和完整发布物缺失，暂不能严格复现原结果。 |
| [IRIS](https://github.com/TAGI-AISafety/IRIS_ICML26) | 核心代码公开，未找到官方训练后模型下载链接 | 需要重建 warm-up 和迭代训练流程。 |

不能因为仓库存在，就直接把对应论文数字标记为“本项目已复现”。

当前代码已清理未启用的下载/重评草稿；上述脚本只存在于清理前提交`086ba00`，没有后台任务会执行。
