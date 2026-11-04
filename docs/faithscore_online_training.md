# COCO / FaithScore 在线训练

本轮从原始 LLaVA-1.5-7B 新建 LoRA，使用固定的 5000 张 COCO train2014 图片。每次用**当前策略**生成新回答，文本 API 提取带原文短语锚点的原子声明，冻结 LLaVA-1.5-13B 按 FaithScore 的视觉核验提示逐条回答 yes/no，再映射回原始生成 token，执行既有正负梯度调制。

文本 API 只拆分事实，不看图片、不提供正负标签；不需要人工偏好对。FaithScore 这里是带来源锚定的适配流程，不是官方包所有默认设置的原样复现。存在、属性、数量、动作和关系均可进入核验；主观分析排除。

## 反馈与更新边界

- 保存真实生成 token IDs；只接受指定原句内唯一、逐字匹配的短语锚点。不存在、重复或跨词边界的引文不训练。
- 否定或带不确定修饰的源句／事实保守排除，避免短锚点丢失 `not` 等词后产生相反的训练方向；拒绝原因落盘。
- FaithScore no 形成声明表达片段级负反馈，不伪造精确错误词 `error_spans`。显式启用 `allow_whole_claim_negative=True`；正负共享 token 从双方剔除。
- 截断、非法核验输出和无法锚定的事实均弃权。没有可训练负 token 的回答跳过，不进行训练前向，不计成功 step。
- 每条回答使用 masked CE / gradient ascent 与现有不对称冲突投影。平均正损失的一阶保护不等于通用能力保证。
- 原始底模 BF16；仅语言模型 q/v LoRA FP32，r=16、alpha=32。无动量手动 SGD，lr=0.001，alpha=beta=1，单步实际更新范数上限0.001。
- 启用 non-reentrant activation checkpointing，兼容两个 `autograd.grad` 调用；普通 reentrant 默认可能导致梯度不可用。

## 数据与计数

`run/prepare_coco_faithscore_train.py` 从官方 train2014 metadata 以 seed42 抽取5000张，排除现有评测图片中可识别的全局 COCO ID。图片使用官方地址，逐图完整解码、SHA256和下载收据校验。模型输入只有 `id/image/question`，不含原始 caption 或答案。非 COCO 命名的跨数据集图片尚不构成已认证的完全去重。

5000 step 表示5000次成功参数更新，而非5000次图片尝试。按固定随机顺序循环这5000张图，每轮重新生成回答；最多100000次尝试，预算耗尽明确报 `target_not_reached`。

## 输出与恢复

云端作业根目录：`/root/autodl-tmp/output/claim_feedback_faithscore_coco7b_5000step_20261104`。

- `job_status.json`：后台管理程序及子进程状态。
- `train/manifest.json`：当前阶段、尝试／更新／跳过数、目标及恢复来源。
- `train/steps.jsonl`、`metrics.jsonl`、TensorBoard：标签数量、正负 token 数、NLL、梯度、投影与更新结果。
- `train/details/sessions/`：每次实时生成和核验后的反馈；`feedback_attempts.jsonl` 保存拆分 API 用量和核验结果。
- `train/checkpoint-000500/` 等：每500次成功更新保存标准 LoRA 适配器、封存历史和随机状态。`latest_checkpoint.json` 是恢复指针；最终 checkpoint 指针保存在 manifest。
- `source.tar.gz`、`prelaunch-source.tar.gz`：部署代码和部署前云端代码备份。

`run/supervise_faithscore_training.py` 独占作业锁，自动准备数据并训练；失败最多重试3次。恢复严格回到最近已封存的 checkpoint，不保存可能只完成一半更新的紧急权重。被回滚的日志保存在 `recoveries/`，不覆盖原记录。CLI 也有训练进程锁。

```bash
python -u run/supervise_faithscore_training.py \
  --job-dir /root/autodl-tmp/output/claim_feedback_faithscore_coco7b_5000step_20261104 \
  --data-dir /root/autodl-tmp/data/coco_faithscore_train5000_20261104
```

运行配置读取云端现有 `.env`，密钥不写入代码、日志、配置快照或 Git。数据、缓存与训练产物均在数据盘。
