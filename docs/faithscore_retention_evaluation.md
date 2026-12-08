# FaithScore 在线训练的能力保持检查

本检查比较同一次训练的 0、500、1000 次成功更新检查点，分别观察通用视觉问答能力与幻觉表现。0 步检查点的 LoRA B 矩阵全部为零，作为原始底模的无效应适配器基线；三个模型使用相同的加载与生成路径。

2026-11-04 按用户要求停止训练及自动重启程序。停止时完成 1234 次更新，最近完整保存的是 1000 步；未保存的 234 次更新不参与评测。停止记录、检查点哈希审计与评测记录放在同一个输出目录。

| 测试 | 规模 | 用途与方向 |
| --- | ---: | --- |
| LLaVA-Bench QA90 | 30 图 / 90 问 | 相对回答质量分数越高越好，覆盖对话、详细描述、复杂推理 |
| MMHal-Bench | 96 问 | 分数越高越好，幻觉率越低越好 |
| POPE adversarial | 3000 问 | Accuracy、Precision、Recall、F1；同时保留 Yes ratio |
| AMBER generative | 1004 图 | CHAIR / Hal / Cog 越低越好，Cover 越高越好 |
| ObjectHal | 300 图 | 分别保留本地与语言模型对象提取的 CHAIRs / CHAIRi |

生成使用 greedy、BF16、图像方形补边；支持批量的生成器使用 batch size 16。GPU 生成按顺序执行，先生成并评价三个检查点的 QA90，再执行后续测试。裁判沿用项目 `.env` 中的配置；当前使用 DeepSeek，结果不能直接当作论文官方 GPT 裁判分数比较。

```bash
python run/evaluate_retention.py \
  --training-dir /root/autodl-tmp/output/claim_feedback_faithscore_coco7b_5000step_20261104/train \
  --output-dir /root/autodl-tmp/output/faithscore_retention_20261104 \
  --data-root /root/autodl-tmp/data/eval \
  --env-file /root/MVPG/.env \
  --steps 0,500,1000 --batch-size 16
```

重复同一命令可继续评测；只复用通过来源、数量、顺序和哈希校验的完整阶段。协议、问题、代码或检查点变化时拒绝混用旧结果。失败阶段保留日志，其他独立阶段继续执行。

输出入口为 `results.md` 和 `results.json`，逐阶段记录在 `details/status.json`；原始回答、裁判结果与日志在 `details/step-XXXXXX/`。报告同时保留相对 0 步的变化、回答长度及空回答数量。

判断时分别检查：回答质量是否下降，幻觉是否增加，信息覆盖率是否下降。训练时的 FaithScore 弱负标签比例不能替代独立测试的幻觉率。QA90 是小规模诊断，不能代表全部通用能力；三个时间点也不足以证明普遍的单调退化规律。
