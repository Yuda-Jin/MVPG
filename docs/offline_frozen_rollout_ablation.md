# 固定离线反馈与在线反馈的对照实验

本消融仅运行 LLaVA-1.5-7B。在线对照为 `per_sample_purekl_coco7b_2epoch_20261111`，离线实验为 `offline_frozen_base_coco7b_2epoch_20261113`。目标是比较持续更新样本的在线策略与一次生成、固定反馈的离线策略。

## 数据与预算

使用同一份 COCO 5000 张图片清单、提示词、原始底模和零更新 LoRA 初始化。冻结原模型不加载 LoRA，对每张图片只生成一次回答。沿用现有 DeepSeek 文本声明拆分和冻结 FaithScore LLaVA-1.5-13B 视觉核验，保存回答的原始 token IDs、声明、标签、来源锚点和训练 token units。失败、未知标签和不完整解析均保留，使用原来的跳过规则。

全部 5000 条数据准备完毕后，再启动学生训练。两个 epoch 共呈现 10000 次固定样本；这不是 10000 次学生推理，也不保证发生 10000 次优化器更新。第二轮只重排固定样本顺序，不重新生成或判别。数据准备和训练期间都能恢复，已封存的生成结果、反馈和掩码禁止被覆盖。

24 张图、48 次呈现的小规模验证使用独立目录；正式训练重新加载在线对照的零更新适配器，不继承小规模验证后的参数。

## 保持一致的训练配置

| 项目 | 配置 |
| --- | --- |
| 学生 / 视觉核验器 | LLaVA-1.5-7B / 冻结 LLaVA-1.5-13B |
| 数据准备 | 原始 7B 合批生成 4 条；4 个文本拆分请求并行；13B 声明核验 batch 4 |
| 生成 | seed 42、temperature 0.7、top-p 0.9、最多 256 token |
| LoRA | 语言模型 q_proj/v_proj，r=16、alpha=32、dropout=0 |
| 优化器 | AdamW，学习率 0.002，betas=(0.9, 0.999)，eps=1e-8，weight decay=0 |
| 带负声明的回答 | 正 token NLL + 负 token NLL 上升，原有样本内梯度调制 |
| 核验完整且全正的回答 | KL(冻结原模型 ∥ 学生)，系数 0.1，不与学生 NLL 调制 |
| 更新粒度 | 每个有效回答独立更新一次；batch 4 不合并梯度 |
| 实际更新范数上限 | 纠错 0.01；纯 KL 0.001 |
| 日志 | 每条样本与更新的 loss、梯度诊断；每 100 次呈现统计纠错、KL、跳过 |
| 检查点 | 每 1000 次样本呈现，以及每 1000 次实际更新；同时保存优化器与恢复状态 |

训练阶段只加载学生 7B，冻结参考分布通过同一底模禁用 LoRA 得到，不再加载 13B，也不调用声明拆分 API。数据准备结束后对应进程退出释放显存。

## 评估与解释

训练完成后自动评估累计 5000、10000 次呈现的完整检查点。复用在线对照的评估代码、生成设置和数据：AMBER 1004、MMHal 96、ObjectHal 300、POPE adversarial 3000、LLaVA-Bench QA90 90。MMHal 与 QA90 沿用 DeepSeek-flash；ObjectHal 使用本地 COCO 词表。每个节点核对 11 个阶段、15 个评估产物及检查点身份。

两组结果按相同样本呈现预算比较，并同时报告实际更新次数、纠错/KL/跳过次数。固定池中标签不随学生变化；因此离线训练的分流比例不能用于估计学生幻觉变化，日志中的教材长度也不能证明学生生成长度保持。长度、覆盖率与幻觉改善必须通过评估时学生新生成的回答判断。

该消融同时改变了生成策略、反馈刷新频率和跨轮样本复用，检验的是完整离线策略。不能把结果差异单独归因于“生成者是原模型还是学生”，也不能将模型判别标签等同于人工真值。

## 实现与记录

- `run/prepare_faithscore_offline.py`：生成、判别、原子保存固定数据。
- `mvpg_run/claim_feedback/offline_feedback.py`：验证来源、SHA 和 token 对齐，提供不可变样本的深拷贝。
- `run/train_faithscore_offline.py`：替换生成与反馈入口，复用原 `train_online` 优化与恢复代码。
- `run/run_faithscore_offline_ablation.py`：验证原始代码/权重身份，运行小规模验证、正式数据准备、两轮训练、逐轮评估。

云端目录：`/root/autodl-tmp/output/mvpg_routedkl_experiments/offline_frozen_base_coco7b_2epoch_20261113`。

| 路径 | 内容 |
| --- | --- |
| `job_status.json` | 当前阶段与进程 |
| `experiment_protocol.json` | 输入、零步初始化、配置和源码哈希 |
| `pilot_summary.json` | 小规模双分支训练验证与显存峰值 |
| `corpus/manifest.json`、`corpus/records.jsonl` | 数据准备进度与最终固定数据 |
| `corpus/batches/` | 可恢复的逐批回答、反馈与生成后随机状态 |
| `train/manifest.json`、`train/steps.jsonl` | 正式进度、每次呈现与更新记录 |
| `train/routing_windows.json` | 每 100 次呈现的分流统计 |
| `epoch_evaluation/epoch_results.json` | 两个 epoch 的评估结果 |

代码位于 `codex/offline-frozen-rollout-routedkl` 分支。保留在线实验与原分支。
