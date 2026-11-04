# 视觉声明核验器对照

本实验复用已有图片及声明，不生成描述、不重新拆分声明、不更新训练模型，也不修改训练反馈阈值。候选依据见[公开方法调查](open_visual_fact_verifiers.md)。

比较分为两组：

- FaithScore 作者公开事实标签：30 张 COCO 图片、1380 条原始事实条目。图片与事实文本精确去重后，排除全部 8 条标签有冲突的唯一事实，保留 1042 条，参考标签为 795 条支持、247 条不支持。README 标签极性与发布例子存在疑点，当前经例图核对显式使用 `1=supported`；保留原始值与冲突审计。它是作者发布的有限参考标签，不能替代我们的独立人工审核。没有逐人投票数据，不能将重复回答当作多名标注员投票。
- 现有丰富声明的开发集试验：前 20 张开发集图片、156 条声明。沿用已有 DeepSeek 标签，仅衡量裁判分歧；DeepSeek 标签不作为人工真值。两者均不调阈值。

三个固定核验程序如下。

| 程序 | 输入及判别规则 | 复现范围 |
|---|---|---|
| 当前 DeepSeek | 图片＋同图完整声明，必要时附已有原句上下文；支持／明确矛盾／不确定 | 沿用当前短提示。评测公开标签时不传原始回答或参考标签；保留 U、失败和全部请求用量 |
| FaithScore 核验基线 | 图片＋单条事实，官方 `Statement: … Is this statement is right according to the image? Please answer yes or no.` | 冻结原始 LLaVA-1.5-13B，`llava_v1` 对话模板，原图直接经过 CLIP 预处理。为稳定性使用 greedy／32 个新 token，区别于发布实现的采样 .2／1024。严格解析 yes/no；另保留原始 contains-yes 规则结果供审计，不沿用原论文 85.07% |
| SpanCalib 发布代码适配版 | 图片＋原问题＋单条已有声明，生成错误字符区间；XLM-R＋SigLIP 多模态标签器评分，再融合 | 冻结 Qwen3.5-4B-SHROOM-SFT 及完整多模态标签器。生成采用 greedy、关闭 thinking、512 个新 token。非法 JSON、错引原文或截断都记为无效，不自动变成支持或负例 |

SpanCalib 原生输出是错误区间，不是 S/F/U。声明内有超过固定阈值的错误区间则记为不支持；没有检出区间记为二分类“未检出错误”，不能解释为已证明视觉支持。输入没有独立的 U 类，不能用它的高覆盖率宣称不确定性已解决。

SpanCalib 的论文公式与发布代码不同。本文使用明确命名的 **发布代码 `union_calibrated` 变体**，不称严格复现论文公式。标签器首先按作者默认 .5 阈值生成连续区间，取区间概率均值并舍入四位；随后按照以下代码规则融合，最终阈值固定 .4：

```text
有生成器候选的位置：max(标签器概率, 0.45)
其余位置：标签器概率 × 0.35
```

因此在这个默认设置下，标签器改变置信度，但不会改变生成器候选决定的二值错误位置。没有在本次参考集上重新搜索融合权重或阈值。实际视觉编码器按发布代码使用 `google/siglip-base-patch16-224`。

固定的公开资产快照：

| 模型／资产 | revision |
|---|---|
| `amanuelbyte/Qwen3.5-4B-SHROOM-SFT` | `7afed4f121b78bec92ff762010c4259e1b802194` |
| `amanuelbyte/SpanCalib-VLM-Multimodal` | `2b88199488f77227c92b4cdaf6ed8217feb94b19` |
| `FacebookAI/xlm-roberta-large` 配置与分词器 | `c23d21b0620b635a76227c604d44e43a9f0ee389` |
| `google/siglip-base-patch16-224` 配置与预处理器 | `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` |

标签器检查点通过 `torch.load(weights_only=True)` 读取，必须严格匹配全部网络参数；不允许缺权重时使用随机初始化，也不允许缺图片时用白图。标签器完整检查点已包含编码器参数，只需另外取得编码器的配置／分词／预处理文件。新程序禁用远程模型代码，使用独立 Transformers 5 环境；原 LLaVA 训练环境保持原版本。

兼容记录：Transformers 5.16.1 会对缺少 `transformers_version` 的本地 SHROOM 配置误报 Mistral 分词正则问题。已对照官方 `Qwen/Qwen3.5-4B` 与 `unsloth/Qwen3.5-4B`，三者的预分词、规范化、后处理和解码结构一致，结构摘要为 `b79b6742fa6eecff163fb9f81497b2b72f9c740b4519f24bc6c2c09ab9fd191b`。当前保留发布的原生 Qwen 分词器，不启用会实际替换正则的 `fix_mistral_regex=True`。

云端运行入口：

```bash
# 公开标签准备：先把作者发布的 annotation.jsonl 与 30 张原始图片放在本地。
python run/prepare_faithscore_gold.py --annotations ANNOTATIONS \
  --image-root IMAGES --output-dir GOLD_DIR --one-means supported

# 新核验器使用单独的 Python 环境；MODELS 内含上述四个资产目录。
SPANCALIB_PYTHON run/run_visual_verifier.py --method spancalib \
  --input GOLD_DIR/cases.jsonl --output-dir SPANCALIB_RESULTS --model-root MODELS

# 原 LLaVA 环境运行 FaithScore，默认读取缓存的原始 13B。
LLAVA_PYTHON run/run_visual_verifier.py --method faithscore \
  --input GOLD_DIR/cases.jsonl --output-dir FAITHSCORE_RESULTS

# 使用项目 .env 中已有的外部裁判配置。
LLAVA_PYTHON run/run_visual_verifier.py --method deepseek \
  --input GOLD_DIR/cases.jsonl --output-dir DEEPSEEK_RESULTS

python run/compare_visual_verifiers.py \
  --a SPANCALIB_RESULTS/details/verified.jsonl --a-name SpanCalib-code \
  --b DEEPSEEK_RESULTS/details/verified.jsonl --b-name DeepSeek \
  --gold GOLD_DIR/gold.jsonl --gold-reference 'FaithScore author-released labels; 1042 deduplicated consistent facts; 1=supported' \
  --output-dir COMPARISON
```

相同入口和输出目录可恢复已完成记录。输入、图片字节、提示、代码、模型文件或依赖版本变化时拒绝混用旧结果，需另开实验目录；被中断的日志尾部会另存，完整记录可以恢复。永久 API 故障先停止，不将未完成的整组样本记成不可重试的判断。正常返回但格式不合法的输出留作无效记录。

每个核验运行顶层提供 `status.json`／`summary.json`，明细在 `details/`；比较结果顶层只保留 `results.md`／`results.json`，逐例及分歧文件在 `details/`。主要看负例精度、召回、F1、二分类覆盖率与共同回答子集上的准确率。U 和无效输出不参与负例挖掘，负例召回的分母保留全部参考负例。没有外部参考标签的比较只报告一致性。

核验输出中的 `response` 和 `source_spans` 仅以完整声明作为记录锚点，明确标记 `whole_claim_for_verifier_only`。未来训练时应按稳定的 `case_id` 联回原始生成文本与声明文件，再进行原文 token 对齐，不能把这些核验锚点当作段落 token 位置。

公开模型训练图片与这批 COCO 参考图的重叠尚未完整核实；少量图片上很多事实也不是很多独立图片，因此当前结果只用于裁判选型，不宣称无污染的跨域泛化或显著优于其他论文。
