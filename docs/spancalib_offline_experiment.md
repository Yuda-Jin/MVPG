# SpanCalib 固定离线数据实验

2026-11-17，分支 `codex/spancalib-offline-routedkl`。仅运行 LLaVA-1.5-7B；既有在线实验继续在独立进程和目录运行。

本实验使用原始冻结 LLaVA-7B 对同一批 COCO 5000 张图各生成一次回答，再由与当前在线实验相同的冻结 SpanCalib 双路核验。保留原始回答、生成 token IDs、原始判别输出、正负/不确定字符片段和 token 对齐，封存成固定数据。学生从相同零更新 LoRA 初始化，回放该数据两轮，共 10000 次样本呈现；训练期间不生成新回答，也不重新标注。

含明确负片段的回答沿用样本内正负 NLL 梯度调制；完整未标出问题的回答独立做原始冻结模型到学生的纯 KL 对齐。不确定和对齐失败记录保留，按相同规则跳过。每条有效回答独立更新，不合并 KL。

## 配置与比较

数据清单、seed 42、LoRA q/v rank 16/alpha 32、AdamW lr 0.002、纠错步长上限 0.01、KL 系数 0.1/步长上限 0.001、原始生成 batch 4/temperature 0.7/top_p 0.9/max_new_tokens 256 均与在线 SpanCalib 实验一致。核验仍按当前双路发布协议逐回答执行，不改融合阈值或跳过规则。

每 100 次固定样本呈现记录纠错/KL/跳过、loss 和文本长度；每 1000 次呈现及每 1000 次实际优化更新保存可恢复 checkpoint。静态数据中的长度是固定文本长度，不代表学生自由生成长度；后者由每轮 benchmark 的生成结果评估。

正式两轮完成后评估确切第 5000/10000 次样本呈现检查点。沿用 AMBER、MMHal、ObjectHal 本地词表、POPE adversarial、LLaVA-Bench QA90，以及相同 DeepSeek 评估裁判。离线评估等待既有在线实验完成其评估，避免两套 benchmark 同时占用显存。

## 独立目录

服务器：`/root/autodl-tmp/output/spancalib_offline_coco7b_2epoch_20261117`。

| 子目录/文件 | 内容 |
| --- | --- |
| `source/` | 封存代码快照 |
| `pilot_corpus/`、`pilot_train/` | 小规模数据生成与两轮回放验证，不把更新继承到正式训练 |
| `corpus/records.jsonl` | 固定训练数据、原始输出与反馈、token 对齐 |
| `corpus/batches/` | 可恢复的逐批生成/核验封存文件与 RNG |
| `dataset/images/` | 图片硬链接或复制，独立保留目录项；按只读数据使用 |
| `dataset/all.jsonl` | 全部图片的可读文本及标注 |
| `dataset/correction.jsonl` | 检出错误的回答，注明能否完成 token 对齐 |
| `dataset/no_correction.jsonl` | 未检出错误的回答，并非人工真值证明 |
| `dataset/uncertain.jsonl` | 不确定/失败记录，不静默丢弃 |
| `train/` | 两轮训练记录、loss、每百次分流、checkpoint |
| `training_reports/` | 每百次样本呈现与每百次实际更新的独立统计 |
| `epoch_evaluation/` | 两轮评估生成内容、评分与独立汇总表 |
| `job_status.json` | 当前阶段或失败原因 |

数据制作、离线训练允许在显存足够时与现有在线训练并行。新任务采集阶段要求至少 36 GiB 空闲显存，训练阶段要求至少 24 GiB；不会停止或重启已有在线训练。

这项消融比较“固定原模型输出数据”与“持续更新学生输出数据”的整体差异，不能把结果单独归因于某一项更新机制，也不用于证明 DPO 的偏好对构造存在问题。
