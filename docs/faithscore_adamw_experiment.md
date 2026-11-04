# FaithScore + COCO：提高更新强度的 AdamW 对照

本轮使用与原实验相同的 5000 张 COCO train2014 图像、当前策略回答生成、声明解析、冻结 FaithScore 13B 核验、token 对齐和正负目标。全正回答继续跳过；目标为 **1000 次实际提交的参数更新**，每 500 步保存检查点。

从上一轮封存的 `checkpoint-000000` 初始化语言 LoRA，保证初始 A、B 矩阵一致。新建输出目录与新计数，不继承旧轮的 1000 步权重。

| 配置 | 原实验 | 本轮 |
| --- | --- | --- |
| 优化器 | 手工无动量 SGD | AdamW 候选步 + 实际增量方向约束 |
| 学习率 | 0.001 | 0.002 |
| 实际参数更新范数上限 | 0.001 | 0.01 |
| AdamW betas | — | (0.9, 0.999) |
| epsilon / weight decay | — | 1e-8 / 0 |
| 模型 / 训练参数精度 | BF16 / FP32 LoRA | BF16 / FP32 LoRA |
| KL 项 | 无 | 无 |

AdamW 的动量与预条件会改变合成梯度所指向的实际参数步。因此提交前对实际增量重新检查、必要时投影或回退，记录候选步、实际步、方向约束与回退情况。这是带约束的 AdamW，不能直接沿用无动量 SGD 的方向公式解释最终步。

本轮同时放宽实际步幅上限，避免仅提高名义学习率后仍被旧上限裁回。更新前后的 NLL 审计采用相同的 autograd 开启路径；该测量调整不改变目标。

AdamW 检查点使用独立 v2 协议，封存适配器、优化器动量与计数、随机状态和日志前缀。恢复时校验全部哈希与超参数；跳过或拒绝的步不推进优化器状态。

自动程序先训练，再校验完整 1000 步检查点，随后比较本轮 0 / 1000 步：MMHal 96、POPE adversarial 3000、AMBER generative 1004、ObjectHal 300，并用 LLaVA-Bench QA90 检查通用回答能力。裁判沿用 `.env` 中的 DeepSeek 配置。

启动入口为 `run/supervise_faithscore_experiment.py --job-dir JOB --config CONFIG`。`JOB/experiment.md` 提供状态摘要，训练指标和检查点在 `JOB/train/`，完整测试结果在 `JOB/evaluation/results.md`。

这轮同时改变了优化器、学习率与步幅预算，回答的是“提高实际优化强度后能否获得改善”；单独归因于某一项仍需后续消融。
