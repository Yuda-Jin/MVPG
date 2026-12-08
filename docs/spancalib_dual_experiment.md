# SpanCalib 双路反馈替换实验

日期：2026-11-17。代码分支：`codex/spancalib-dual-routedkl`。

**最新执行范围：仅 LLaVA-1.5-7B。** 用户于同日取消后续 LLaVA-13B、Qwen2.5-VL-7B 排队。7B 保持当前训练不中断，完成 2 epoch 后评估第 5000/10000 次推理检查点；百次统计继续。另两个模型尚未训练，准备文件保留。总目录名称沿用，`active_models.json` 仅启用 `llava7b`，汇总预期评估节点从 6 改为 2。以下三模型内容为先前准备方案，不代表仍会派发。

已按后续要求扩展至 **LLaVA-1.5-7B、LLaVA-1.5-13B、Qwen2.5-VL-7B**，每个模型均训练 2 epoch 并评估第 5000/10000 次推理检查点。下文固定设置以 7B 为示例；另两组复用各自原有纯 KL 控制实验的零更新适配器、模型处理器和环境，不混用底模或初始化。

独立总目录：`/root/autodl-tmp/output/spancalib_dual_3models_20261117`，包含 `llava7b/`、`llava13b/`、`qwen25vl7b/`。已运行的 7B 用目录链接纳入，避免迁移运行中的文件或改变检查点绝对路径。总队列依次完成各模型训练和两个 epoch 评估，再启动下一模型；不同时占用 GPU。

总队列入口：`run/run_spancalib_three_models.py`；13B/Qwen 监督入口：`run/run_spancalib_model_ablation.py`。总目录 `results.csv`、`results.json` 只汇总本轮六个节点成绩，未完成的节点不会虚填。

## 每百次统计口径

每个模型的 `training_reports/` 每 30 秒刷新，输出 `summary.md`、`summary.json`、`inference_windows.csv` 和 `optimizer_windows.csv`。

- **每 100 次图片推理**：纠错更新、KL 更新、跳过三者以窗口内实际图片数为共同分母；末尾不足 100 的窗口注明未满。
- **每 100 次实际优化更新**：纠错和 KL 以更新次数为分母；另列期间处理图片数、跳过数及跳过数/图片数。跳过不产生优化器更新，不能直接与前两者共用 100 更新这个分母。
- 附带生成长度、损失统计及跳过原因；原始 `steps.jsonl`、`metrics.jsonl` 和 trainer 的百次推理窗口全部保留。反馈分流比例不等同真实幻觉率。

对照为 `per_sample_purekl_coco7b_2epoch_20261111`。本实验从相同原始 LLaVA-1.5-7B 和零更新 LoRA 初始化，保留 COCO 5000 图清单、两轮训练预算、优化配置与评估协议，仅替换反馈模块。旧 SpanCalib 暂停实验和已有分支均保留，不接续其已训练权重。

## 反馈与更新

学生四图合批生成 → 本地冻结 SpanCalib 双路逐回答核验 → 精确字符片段映射到学生 token → 逐回答独立更新。

- 双路沿用此前保存的作者发布代码 `union_calibrated` 协议，不改为论文中的加权融合公式。最终阈值 0.4 下，生成分支决定负片段位置；标注分支影响置信度，并提供需要回避的区域。因此不能称为“两路一致才判负”。
- 生成分支精确引用的明确错误区域为负例。仅标注分支指出的区域、无法区分多次出现位置的重复引用为不确定区域，不参与正负损失。
- 其余未标出区域为弱保留锚点，不代表已经证明视觉接地。含明确负例的回答使用样本内正负 NLL 梯度调制；无负例且没有不确定区域的回答使用原始冻结模型到学生的全词表 KL。
- 无负例但有不确定区域、无有效反馈、token 对齐失败等沿用已有跳过规则，逐条记录原因。
- 不调用 DeepSeek 拆分，也不加载 FaithScore-13B。训练反馈完全本地运行；MMHal 和 QA90 的评估仍沿用既有 DeepSeek 裁判。

## 固定设置

| 项目 | 设置 |
| --- | --- |
| 学生 | LLaVA-1.5-7B |
| 数据 | 相同 COCO 5000 图，seed 42 |
| 预算 | 2 epoch，共 10000 次图片推理，跳过计入预算 |
| 生成 | batch 4；BF16；256 新 token；temperature 0.7；top_p 0.9 |
| SpanCalib | Qwen3.5-4B-SHROOM-SFT 生成分支 + SpanCalib-VLM-Multimodal 标注分支；独立运行环境 |
| 更新 | 每条有效回答一次 AdamW，不合并全正回答 |
| 优化器 | lr 0.002，betas=(0.9,0.999)，eps=1e-8，weight decay=0 |
| LoRA | q_proj/v_proj，rank 16，alpha 32 |
| 更新约束 | 纠错实际更新范数上限 0.01；纯 KL 系数 0.1、更新范数上限 0.001 |
| 日志 | 每回答 loss、正负 token 数、路由、耗时；每 100 次推理统计纠错/KL/跳过及长度 |
| 保存 | 每 1000 次推理，以及每 1000 次实际优化更新，保留可恢复状态 |
| 评估 | 完成训练后串行评估第 5000、10000 次推理的确切检查点 |

评估沿用 AMBER 1004、MMHal 96、ObjectHal 300、POPE adversarial 3000、LLaVA-Bench QA90 90。ObjectHal 使用本地 COCO 词表，MMHal/QA90 使用 DeepSeek-flash。结果独立保存，不混入参考论文原报表。

## 运行与产物

云端实验目录：`/root/autodl-tmp/output/mvpg_routedkl_experiments/spancalib_dual_coco7b_2epoch_20261117`。

监督入口为 `run/run_spancalib_ablation.py`。先进行独立 24 图验证，检查纠错和纯 KL 两个分支、逐样本更新与初始权重；通过后正式从零更新适配器训练。不会继承验证过程的更新。

- `job_status.json`：监督阶段及失败原因。
- `pilot_summary.json`：小规模实际运行检查。
- `train/steps.jsonl`、`train/metrics.jsonl`：逐回答及损失记录。
- `train/routing_windows.json`：每百次推理分流与长度统计。
- `train/checkpoint-*`：LoRA、优化器和随机状态。
- `epoch_evaluation/epoch_results.md`、`epoch_results.csv`：两个 epoch 的独立评估表。

本文件描述实验设计，不替代运行状态；训练/评估是否完成以实际产物为准。
