# 当前训练基准的事实判别器选型

本次复核已完成的冻结预测，不重复GPU或API推理，不修改训练伪标签。

参考集：30张图片，1042条去重且标签一致的作者事实。

| 判别器／诊断规则 | 负例精度 | 负例召回 | 负例F1 | 二分类覆盖率 | 正确负例 | 误判为负 |
|---|---:|---:|---:|---:|---:|---:|
| faithscore | 66.37% | 59.92% | 62.98% | 99.14% | 148 | 75 |
| spancalib | 60.14% | 69.64% | 64.54% | 98.37% | 172 | 114 |
| deepseek | 75.76% | 30.36% | 43.35% | 80.42% | 75 | 24 |
| faithscore_spancalib_agreement | 76.02% | 52.63% | 62.20% | 82.92% | 130 | 41 |
| spancalib_deepseek_agreement | 84.42% | 26.32% | 40.12% | 69.87% | 65 | 12 |

## 与当前FaithScore基准的配对比较

以图片为单位进行2000次配对bootstrap；不把同图的多条事实当作独立图片。区间仅描述这批有限图片的抽样不确定性。

- SpanCalib−FaithScore 的 negative_precision：-6.23个百分点；95%区间 [-11.47, -1.34]。
- SpanCalib−FaithScore 的 negative_recall：+9.72个百分点；95%区间 [+5.28, +14.86]。

## 选择

当前训练仍保留冻结的FaithScore/LLaVA-13B。SpanCalib在这批数据上多找出负例，但也带来更多误伤；不把召回提升直接等同训练反馈质量提升。双模型一致规则只作候选分析，覆盖率下降会影响KL分流，尚不直接接入训练。

OmniHallu方法匹配，但尚未核实官方训练后核验器权重；VBackChecker模型入口仍为占位。缺失权重时不以原始Qwen或GSVA冒充论文模型。

详细逐图统计、分歧示例和原始文件哈希见同名JSON。

## 公开实现核查（2026-11-06）

- [SpanCalib-VLM正式论文](https://aclanthology.org/2026.uncertainlp-main.59/)与[完整标签器发布物](https://huggingface.co/amanuelbyte/SpanCalib-VLM-Multimodal)：代码、两分支权重可用。原生任务为错误区间检测，不能把“未检出错误”解释为已经证明视觉支持。沿用已封存的发布代码适配版，不在该参考集调阈值。
- [OmniHallu正式论文](https://aclanthology.org/2026.findings-emnlp.644/)：声明拆解、专家核验和紧凑核验器与本项目匹配；截至此次检索未核实作者发布的训练后核验器权重。它承接UniHD，不应未经原文确认就称FaithScore直接后继。
- [VBackChecker官方仓库](https://github.com/PinxueGuo/VBackChecker)：Model链接仍为占位，评测示例使用本地训练产物，不能把基础GSVA权重当作论文核验器。
- [HalDet-LLaVA / EasyDetect](https://github.com/zjunlp/EasyDetect)：有可下载专用模型，但属于2024方法，工具辅助输入与现有纯图像/声明核验不同，不是本次“最新模型”的优先替换对象。

本次复核1042条原始预测文件的SHA256和输入身份，补做图片分组配对bootstrap及双模型一致规则的离线选择测试；没有新GPU推理、外部API评分或学生更新。当前建议保持FaithScore13B训练基准，新候选规则需要独立样本确认后再切换。
