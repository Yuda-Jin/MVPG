# 丰富声明校准实验 v2

本轮研究的是声明是否保留了足够的视觉信息。复用 COCO1000 已保存的原始 LLaVA-7B 描述和 DiscoSG 图谱，不重新生成描述，不重新运行 DiscoSG，不做训练或 token 映射。

以描述原文为准，图谱仅提供候选提示。例如原文“鸟腿上有黄色标签”不能因图谱错误转述成“黄色的鸟”。声明保留具体属性、数量、动作及空间关系，按可独立判定的事实拆分，并保存来源句。数量必须保留指代群体和范围，“另外三辆车”不能转述成“图中总共三辆车”。

每条声明保存完整事实和丰富查询短语。外部视觉模型用图片验证完整事实，不接收 DINO 分数或旧标签；DINO 对丰富短语独立评分。检测分数不等于整条事实的正确概率，尤其 `dino_max` 可能只被其中一个词触发。

视觉判别采用独立的短提示词与紧凑三类输出：支持、明确反驳、不确定。小物体、遮挡、看不清数量等情况允许不确定。声明转述与视觉判别分成两个请求，记录全部尝试的实际 API 用量。

新目录保留每图的转述、标签、请求日志及校验摘要。源数据、图片、提示词、代码和执行参数写入冻结计划；成功图片可断点续跑。原实验及原有标签保持独立。先用少量开发图核查，再继续全部图片。

```bash
python run/run_rich_claim_calibration.py \
  --source /root/autodl-tmp/output/grounding_calibration/llava7b_coco1000_dino_20261103/details/decomposition/claims.jsonl \
  --run /root/autodl-tmp/output/grounding_calibration/llava7b_coco1000_rich_v2_20261104 \
  --max-images 5 --skip-score

# 使用相同代码、环境和参数恢复全量；不再指定 --max-images。
python run/run_rich_claim_calibration.py \
  --source /root/autodl-tmp/output/grounding_calibration/llava7b_coco1000_dino_20261103/details/decomposition/claims.jsonl \
  --run /root/autodl-tmp/output/grounding_calibration/llava7b_coco1000_rich_v2_20261104 \
  --resume
```

输出入口：`protocol.md`（思路与完整提示词）、`results.md`（数量与类型汇总）、`summary.json`（用量与标签统计）、`details/status.json`（进度）。原 400/600 开发、测试划分保持不变；阈值仅在开发集选择。`dino_max` 为主分数，mean/min 为预先登记的探索分数，不能查看测试集后选择主指标。结果按声明类型进一步分析。

参考标签仍是模型银标。新旧声明的范围不同，负例比例变化不代表生成模型幻觉率变化。后续应抽查转述忠实性、裁判证据及可靠负例的数量，而不是追求负例比例越高越好。
