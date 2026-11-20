# 项目实验结果

2026-11-21：离线与梯度消融已统一迁至 [output/ablation](output/ablation/README.md)，新增同底模主实验比较、300个完整百次窗口、更新/跳过、长度与loss曲线；论文目录副本见 [消融归档](../../paper/ablation/ablation_archive_20261121/README.md)。旧目录为兼容链接，未复制两份训练数据。新分流消融位于 `output/ablation/routing_ablation_skip_positive_3models_20261121`，三个底模各10000次推理，仅评估5000次检查点；保留原混合回答梯度调制，将全正KL改为跳过。29项逻辑检查通过，7B独立16条实测为12次纠错、4条全正跳过、0次KL，正式训练已从各主实验零更新检查点开始排队执行。该消融尚无benchmark结果，不能混入已完成结果。已设置每小时健康检查。

2026-11-21 00:43（北京时间）：三底模在线梯度消融全部完成，各10000次推理、两轮训练，仅评估第5000次推理检查点。33/33评估阶段和封存检查点哈希核验通过，各100个百次推理窗口已保留，原始评估输出、评分及训练记录已下载。完整结果及同预算在线方法对照见[梯度消融独立表](../../paper/ablation/梯度消融三底模结果_20261121.md)。取消调制后LLaVA的多个幻觉指标较弱，但部分Cover/QA90或MMHal更好；Qwen结果混合，不能概括为调制全面占优。

2026-11-19 23:39（北京时间）：FaithScore三底模离线实验全部完成：每底模10000次固定样本呈现、两个epoch检查点，共6个检查点、66/66评估阶段。权重、结果与协议哈希复核通过，Qwen两轮全部10个生成回执及回答数量核验通过，完整输出与训练报告已下载。Qwen E1/E2：AMBER CHAIR=4.3/5.7、Cover=64.8/67.5、Hal=25.9/35.1、Cog=1.7/2.4；MMHal Score=3.9271/3.7188、HalRate=32.29%/38.54%；本地ObjectHal CHAIRs=39.00/43.67、CHAIRi=7.84/9.60；POPE Acc=86.10%/87.53%、Pre=94.49%/92.59%；QA90=88.1/83.0。完整六节点结果、同底模在线对照、回答长度和训练计数已保存至[paper完整报告](../../paper/ablation/FaithScore离线三底模完整结果_20261119.md)。Qwen E2覆盖率更高，但多个幻觉指标及QA90退化，不能称为整体改善。旧调度失败记录保留，最终状态以独立的 `completion_summary.json` 为准；梯度消融仍单独运行，不计入本表。

2026-11-19 19:28（北京时间）：离线 Qwen 第1轮完整评估已完成；11/11阶段、原生 Qwen 协议、确切5000次呈现检查点及权重/结果哈希复核通过，36个结果与证据文件已下载。AMBER CHAIR/Cover/Hal/Cog=4.3/64.8/25.9/1.7；MMHal Score/HalRate=3.9271/32.2917%；本地 ObjectHal CHAIRs/CHAIRi=39.0/7.84；POPE Acc/Pre=86.10%/94.4947%；QA90=88.1。AMBER/ObjectHal平均回答长度为88.92/243.30词。第2轮正在评估，尚无完整成绩；两轮结果另存于 `output/faithscore_offline_3models_20261117/qwen25vl7b/epoch_evaluation/epoch_results.md`，不混入在线或梯度消融实验。

2026-11-19 15:51（北京时间）：按用户授权修复离线 Qwen 评估入口并恢复两轮评估。旧入口未从已封存、哈希核验通过的训练计划读取 Qwen 模型元数据，误走 LLaVA 生成入口。隔离修复副本只替换 `run/evaluate_checkpoint.py`；预检确认两个确切 epoch 检查点的全部 10 条生成命令均使用 Qwen 原生入口。训练、权重、提示词、解码参数及评分规则未改；旧失败目录完整保存在 `qwen25vl7b/evaluation_repair_20261119/failed_epoch_evaluation`。恢复程序已开始第 1 轮生成，随后自动执行第 2 轮，尚无完整 Qwen 成绩。修复证据已下载至 `output/faithscore_offline_3models_20261117/qwen25vl7b/evaluation_repair_20261119/repair_evidence.zip`。

2026-11-19 13:23（北京时间）：离线13B两轮评估完成，22个阶段与两个权重哈希核验通过，完整输出已下载至 `output/faithscore_offline_3models_20261117/monitor/llava13b_eval_completed_20261119.zip`。E2：AMBER CHAIR/Cover/Hal/Cog=3.1/42.4/11.0/0.9；MMHal Score/HalRate=2.4479/40.625%；ObjectHal CHAIRs/CHAIRi=9.67/3.73；POPE Acc/Pre=64.50%/59.94%；QA90=51.4。离线Qwen仍受评估入口错误阻塞。在线梯度消融7B运行至2348次推理、2144次更新（892纠错、1252KL）、204跳过；另外两个底模待排队。

2026-11-19：新增独立在线“梯度消融”，LLaVA-7B/13B与Qwen2.5-VL-7B，使用原在线配置、5000张图、两轮10000次推理，仅评估第5000次节点。混合样本以fixed模式直接优化正NLL−负NLL，全正纯KL不变。输出 `/root/autodl-tmp/output/gradient_ablation_online_3models_20261119`；分支 `codex/gradient-ablation-online-three-models`。启动前18项优化器检查通过，后台执行每底模8条验证后再从零更新初始化开始正式训练。尚无该消融成绩，不能混入离线实验或主结果。

2026-11-19 07:16（北京时间）：Qwen 离线评估两次自动尝试均在生成前失败，尚无 benchmark 分数。具体错误：评估调用 LLaVA `model_vqa.py`，在 Qwen 环境触发 `ValueError: 'llava' is already used by a Transformers config`；需要修正模型专用生成入口，不能靠重复启动或修改评分规则处理。失败证据：`output/faithscore_offline_3models_20261117/monitor/qwen_eval_failure_20261118T2316.zip`。13B 第2轮独立评估仍在运行（AMBER 128/1004）；MMHal 已保留94/96条有效评分，剩余格式失败等待现有重试。训练与数据均未修改。

2026-11-19 06:16（北京时间）：三底模离线训练均完成。Qwen 完成 10000 次呈现、9256 次更新（7762 次纠错、1494 次纯 KL）、744 次跳过。调度器在 Qwen 训练进程退出时发生 PID 身份检查异常；保留证据后重启未修改的调度程序，Qwen 第1轮评估已启动，与 13B 第2轮评估并行，未重跑训练。13B 第1轮全部 11 阶段完成：AMBER CHAIR/Cover/Hal/Cog=3.3/45.6/13.3/0.9；MMHal Score/HalRate=2.9271/37.5%；ObjectHal CHAIRs/CHAIRi=10.0/3.63；POPE Acc/Pre=81.00%/88.37%；QA90=56.9。结果及恢复证据保存于独立离线实验目录，尚待全部评估完成后统一比较。

2026-11-19 00:03（北京时间）：LLaVA-13B 离线两轮训练完成，10000 次固定样本呈现中纠错 7750 次、纯 KL 2041 次、跳过 209 次；两轮检查点及权重哈希已核验。训练日志和百次窗口已下载到独立实验目录，首轮评估已自动启动，与 Qwen 训练并行，尚无完整 13B benchmark 成绩。

2026-11-18 23:03（北京时间）：LLaVA-7B 离线训练及两轮评估全部完成，22/22 阶段与结果哈希核验通过。第2轮 QA90 53.8、MMHal 2.4792、POPE 准确率 70.20%，回答仍存在严重重复。两轮完整对照和长度诊断见[离线实验独立表](output/faithscore_offline_3models_20261117/offline_epoch_comparison.md)。13B、Qwen 继续训练，未改训练或评分配置。

本表仅收录本项目已完成的本地实验评估，保留历次结果；不混入参考论文原报，也不收录仅完成训练的记录。

运行中实验（未纳入下方成绩表）：[三底模 FaithScore 离线实验](docs/faithscore_offline_three_models.md)，2026-11-17 启动。LLaVA-7B、LLaVA-13B、Qwen2.5-VL-7B 分别用原始冻结底模生成同一批 5000 图的回答，使用 DeepSeek 拆声明、FaithScore-13B 核验并冻结各自 token 标记，再各回放两轮。有效回答逐条纠错或纯 KL，保留每百次呈现/实际更新窗口及 loss；自动评估六个 epoch 检查点。独立总目录 `/root/autodl-tmp/output/faithscore_offline_3models_20261117`，按显存预算并发制作和训练，不复制图片文件。

2026-11-18 10:00（北京时间）核验：上述 FaithScore 离线实验的 LLaVA-7B 已完成两轮、10000 次固定样本呈现，纠错 7740 次、纯 KL 1978 次、跳过 282 次。第 5000/10000 次呈现的检查点分别为 `checkpoint-004859-attempt-00005000` / `checkpoint-009718-attempt-00010000`，身份及权重校验已归档。[完整训练窗口及 loss](output/faithscore_offline_3models_20261117/llava7b/training_reports/summary.md)已下载；评估仍在队列中，尚无本轮 benchmark 成绩。LLaVA-13B 已开始训练，Qwen 正在制作数据；固定语料分流比例不能用于判断学生幻觉改善。

2026-11-18 13:39（北京时间）按用户要求启用按显存预算并行评估：LLaVA-7B 第 1 轮检查点评估已启动，与 LLaVA-13B、Qwen 训练并行。后续每个模型完成自己的两轮训练与报告即可自动评估两个 epoch，不再等待全部模型训练结束；至少预留 8 GiB 显存。原训练进程持续运行，原始封存协议未改写，调度补充记录见实验总目录 `scheduling_amendment.json`。

2026-11-18 14:06（北京时间）检查：LLaVA-7B 第 1 轮的 QA90、POPE 已完成，AMBER 正在生成；MMHal 已生成 96 条回答，但第 7 条的 DeepSeek 评分连续未通过唯一 `Rating: 0..6` 解析校验，当前只保存 6 条有效评分，不能汇报 MMHal 汇总分。现有监督程序将在其他项目结束后自动重试失败阶段；没有更改评分规则或重复启动评估。[失败诊断与现场文件](output/faithscore_offline_3models_20261117/monitor/mmhal_epoch01_failure_20261118T0606.zip)已下载。13B、Qwen 训练仍在推进。

2026-11-18 18:11（北京时间）更新：LLaVA-7B 离线第 1 轮已完成全部 11 个评估阶段，MMHal 原规则续跑恢复至 96/96，第 2 轮评估已启动。与同样 5000 次样本预算的在线对照相比，QA90 为 54.4（在线 79.0），MMHal 为 2.7396（在线 2.9375），AMBER CHAIR 为 3.2（在线 2.1）。AMBER 回答平均长度 808.40 词，但 Cover 44.5 未超过在线 44.9；回答含大量重复，不能将变长解释为覆盖率改善。完整 11 项指标、长度、检查点身份和重试说明单独保存于[离线实验对照表](output/faithscore_offline_3models_20261117/offline_epoch_comparison.md)，不混入下方在线成绩表。评分规则、训练参数及既有 13B/Qwen 训练进程均保持不变。

训练诊断提示分布漂移：LLaVA-7B 首/末百次呈现中，纠错分支正 token NLL 均值由 0.746 升至 16.104，全正分支未加权 reference KL 均值由 0.000492 升至 10.257。两个窗口并非同一批图片；这些是固定语料训练诊断，不能直接等同于通用能力退化或幻觉率变化，须结合独立 benchmark。

已按用户指示停止、保留记录：[SpanCalib 在线实验](docs/spancalib_dual_experiment.md)和[SpanCalib 离线实验](docs/spancalib_offline_experiment.md)。2026-11-17 的检查发现在线最近 100 条（1629—1728）有 99 条重复句并达到 256 token 上限，99 条跳过，其中 98 条 SpanCalib 判别输出截断；此为生成/核验异常，不能解释为幻觉率下降。两项进程均已停止，旧目录、分支和检查点保留。诊断存于 [检查记录](output/spancalib_monitor_20261117/online_repetition_diagnostic_20261117T1252Z.json)。新 FaithScore 离线实验不继承 SpanCalib 标注或更新权重。

完整归档见 [2026-11-13 方法结果汇总](../../paper/our_results_20261113/README.md)，包含三个底模的主结果、历史探索、训练曲线、Excel及可追溯来源。

2026-11-13 补齐当前 LLaVA-7B 训练的 1000—10000 次推理共 10 个整千节点；其中 5000/10000 复用既有完整逐轮评估，新增评估 8 个节点。独立保存 [检查点 Excel](../../paper/our_results_20261113/checkpoint_sweep_llava7b/results.xlsx) 与 [成绩及长度曲线](../../paper/our_results_20261113/checkpoint_sweep_llava7b/checkpoint_results.md)，所有节点沿用 DeepSeek 的 MMHal/QA90 和本地词表 ObjectHal 协议。

近期实验另存独立结果表，以下历史表的 ObjectHal 裁判协议与新表的本地词表协议不同，不直接混合比较：

- [上一轮合批推理、分流更新：四个 epoch](output/mvpg_routedkl_experiments/split_routed_faithscore_coco7b/evaluation/epoch_results.md)
- [逐样本 NLL＋调制 KL：3,000 次推理检查点](output/mvpg_routedkl_experiments/per_sample_positive_kl_coco7b_2epoch_20261110/epoch_evaluation/epoch_results.md)：2026-11-10 完成全部 11 个评估阶段；4,000 次评估已取消，训练保持暂停。

- [LLaVA-13B：逐样本纯 KL，两轮实验](output/mvpg_routedkl_experiments/per_sample_purekl_coco13b_2epoch_20261110/completion_report.md)：2026-11-11 完成 10,000 次推理、8,994 次独立更新；5,000/10,000 次推理的两轮检查点各完成 11 个评估阶段。独立表附既有统一协议原始13B基线、生成长度与100个百次窗口记录。

- [Qwen2.5-VL-7B：逐样本纯 KL，两轮结果](output/mvpg_routedkl_experiments/per_sample_purekl_coco_qwen25vl7b_2epoch_20261111/epoch_evaluation/epoch_results.md)：2026-11-13 北京时间 01:19 完成两个确切 epoch 检查点的评估，各 11 阶段；文件哈希及模型身份复核通过。累计 10000 次推理、3254 次纠错、4267 次纯 KL、2479 次跳过。初次评估的模型识别错误已修复并保留失败记录，未重新训练或修改检查点。

- [LLaVA-7B：当前配置逐样本纯 KL，两轮结果](output/mvpg_routedkl_experiments/per_sample_purekl_coco7b_2epoch_20261111/epoch_evaluation/epoch_results.md)：Qwen 全部完成后自动启动，2026-11-13 北京时间 10:31 完成训练及两轮评估。累计 10000 次推理、2255 次纠错、6788 次独立纯 KL、957 次跳过；确切 5000/10000 次推理检查点各完成 11 阶段、15 个结果文件校验。独立表包含生成长度及全部 11 项主要指标。

## 幻觉指标

### COCO：FaithScore实验

本组按各自评测协议展示；跨组的数据、反馈和评测范围不同，不能直接归因于训练方法。

| 实验 | Object CHAIRs↓ (%) | Object CHAIRi↓ (%) | MMHal Score↑ | MMHal Hal↓ (%) | AMBER CHAIR↓ (%) | AMBER Cover↑ (%) | AMBER Hal↓ (%) | AMBER Cog↓ (%) | POPE adv Acc↑ (%) | POPE adv Precision↑ (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C00 · 原始7B | 49.33 | 25.81 | 2.365 | 59.38 | 7.70 | 52.00 | 34.70 | 4.20 | 85.03 | 90.27 |
| C01 · 初版NLL 500步 | 48.00 | 25.41 | 2.479 | 57.29 | 7.70 | 51.80 | 34.60 | 4.20 | 84.97 | 90.25 |
| C02 · 初版NLL 1000步 | 49.67 | 26.07 | 2.302 | 61.46 | 7.60 | 51.60 | 34.30 | 4.00 | 85.00 | 90.26 |
| C03 · AdamW NLL 500步 | 23.67 | 11.53 | 2.750 | 47.92 | 3.60 | 48.40 | 17.80 | 1.40 | 84.83 | 90.04 |
| C04 · 确定命题NLL | 22.33 | 10.99 | 2.594 | 48.96 | 3.30 | 46.10 | 13.30 | 1.00 | 84.60 | 90.67 |
| C05 · 混合回答正token KL | 34.00 | 16.69 | 2.573 | 54.17 | 4.90 | 50.40 | 23.20 | 1.90 | 84.80 | 91.23 |
| C06 · 回答分流NLL/KL | 21.67 | 10.34 | 2.698 | 47.92 | 3.40 | 48.20 | 15.40 | 1.20 | 84.87 | 90.48 |
| C07 · 分流续训至5000次 | 11.00 | 5.96 | 2.677 | 46.88 | 2.50 | 44.00 | 11.50 | 0.80 | 84.87 | 90.67 |

### SA1B：早期反馈方案

本组按各自评测协议展示；跨组的数据、反馈和评测范围不同，不能直接归因于训练方法。

| 实验 | Object CHAIRs↓ (%) | Object CHAIRi↓ (%) | MMHal Score↑ | MMHal Hal↓ (%) | AMBER CHAIR↓ (%) | AMBER Cover↑ (%) | AMBER Hal↓ (%) | AMBER Cog↓ (%) | POPE adv Acc↑ (%) | POPE adv Precision↑ (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S01 · SA1B 100步 | 47.33 | 25.83 | 2.427 | 57.29 | 7.70 | 51.40 | 33.80 | 4.20 | 85.07 | 90.46 |
| S02 · SA1B 5000步 | 53.33 | 27.39 | 2.333 | 59.38 | 8.40 | 52.60 | 38.50 | 4.50 | 85.10 | 89.80 |

## 训练设置与实际更新

“总更新”是成功更新参数的次数。只有明确记录的路由计数才填入纠错与KL列，不能把总更新都算成纠错。推理次数与有效更新次数分开记录。

| 实验 | 底模 | 裁判 | 训练设置 | 图片推理 | 总更新 | 纠错更新 | KL保留更新 | 跳过 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C00 · 原始7B | LLaVA-v1.5-7B | deepseek-flash | 原始LLaVA-v1.5-7B，零作用LoRA，未训练。 | — | 0 | — | — | — |
| C01 · 初版NLL 500步 | LLaVA-v1.5-7B | deepseek-flash | COCO 5000张图片池；冻结FaithScore 13B；手工无动量SGD，lr=0.001，更新范数上限=0.001；正负NLL与调制。 | 711 | 500 | — | — | 211 |
| C02 · 初版NLL 1000步 | LLaVA-v1.5-7B | deepseek-flash | COCO 5000张图片池；冻结FaithScore 13B；手工无动量SGD，lr=0.001，更新范数上限=0.001；正负NLL与调制。 | 1454 | 1000 | — | — | 454 |
| C03 · AdamW NLL 500步 | LLaVA-v1.5-7B | deepseek-flash | 同一原始零步LoRA起点；AdamW，lr=0.002，更新范数上限=0.01；正负NLL与调制；全正回答跳过。 | 1033 | 500 | — | — | 533 |
| C04 · 确定命题NLL | LLaVA-v1.5-7B | deepseek-flash | 1000次图片推理；不确定候选按确定命题核验；正负NLL与调制；全正回答跳过；AdamW lr=0.002，更新范数上限=0.01。 | 1000 | 471 | 471 | 0 | 529 |
| C05 · 混合回答正token KL | LLaVA-v1.5-7B | deepseek-flash | 1000次图片推理；含负声明回答采用正token KL+负token NLL上升与调制；KL(冻结原模型\|\|学生)，系数=1；全正回答跳过；AdamW lr=0.002，上限=0.01。 | 1000 | 713 | 713 | 0 | 287 |
| C06 · 回答分流NLL/KL | LLaVA-v1.5-7B | deepseek-flash | 1000次图片推理；含负声明用正负NLL与调制；全正回答用KL(冻结原模型\|\|学生)，系数=0.1，KL实际更新上限=0.001；纠错AdamW lr=0.002，上限=0.01。 | 1000 | 943 | 547 | 396 | 57 |
| C07 · 分流续训至5000次 | LLaVA-v1.5-7B | deepseek-flash | 从C06的1000次推理/943次更新检查点恢复权重、AdamW状态和随机状态，继续到累计5000次推理；保持lr=0.002、纠错上限=0.01、KL系数=0.1与KL上限=0.001。 | 5000 | 4418 | 1354 | 3064 | 582 |
| S01 · SA1B 100步 | llava-v1.5-7b | deepseek-flash | SA1B；正负NLL与梯度调制；lr=0.001，更新范数上限=0.001；100次有效更新。 | 109 | 100 | — | — | 9 |
| S02 · SA1B 5000步 | llava-v1.5-7b | deepseek-flash | SA1B；正负NLL与梯度调制；lr=0.001，更新范数上限=0.001；5000次有效更新。 | 5378 | 5000 | — | — | 378 |

## 回答长度

以下为各评测集回答的平均单词数；缺失值用“—”表示，长度并非正确性或覆盖率的替代指标。

| 实验 | AMBER 平均单词数 | MMHal 平均单词数 | Object 平均单词数 |
| --- | --- | --- | --- |
| C00 · 原始7B | 76.13 | 25.26 | 100.27 |
| C01 · 初版NLL 500步 | 76.19 | 26.01 | 101.01 |
| C02 · 初版NLL 1000步 | 75.94 | 25.38 | 100.89 |
| C03 · AdamW NLL 500步 | 50.41 | 18.36 | 87.68 |
| C04 · 确定命题NLL | 36.61 | 17.05 | 82.13 |
| C05 · 混合回答正token KL | 73.98 | 25.35 | 98.02 |
| C06 · 回答分流NLL/KL | 47.07 | 18.25 | 86.97 |
| C07 · 分流续训至5000次 | 59.05 | 23.47 | 88.78 |
| S01 · SA1B 100步 | — | — | — |
| S02 · SA1B 5000步 | — | — | — |

## 比较口径

- 仅展示参考论文使用的10项指标。POPE与MMHal幻觉率在原始数据中为0到1的比例，表中乘100；AMBER与Object已是百分数。真实零值正常显示，缺失值显示“—”。
- 裁判模型以各行记录为准。本批历史结果采用DeepSeek-flash替代GPT，不能直接当作官方GPT分数比较。Object字段中的历史“gpt”命名表示裁判抽取流程，实际裁判仍以记录为准；不使用本地规则提取分数代替。
- COCO与SA1B实验训练数据和反馈方案不同，评测范围以各条协议为准；相同图片推理预算也不等于相同有效更新或纠错预算。
- 幻觉下降应结合Cover、回答长度和保留能力分析；同一训练轨迹的多个检查点不视为独立重复实验。

## 结果来源与核验

完整方法、云端路径、64位SHA256、评测协议、计数与原始长度统计保存在[版本化结果数据](docs/experiment_results.json)。下表的校验值仅展示SHA256前12位，不能代替完整哈希核验。

| 实验 | 完整ID | 原始结果文件 | 检查点目录名 | 结果SHA256前12位 |
| --- | --- | --- | --- | --- |
| C00 · 原始7B | `faithscore_coco7b_online_retention_step0_20261104` | [打开结果文件](<output/archive/experiments/faithscore_retention_20261104/results.json>) | checkpoint-000000 | ef173b62a7f1 |
| C01 · 初版NLL 500步 | `faithscore_coco7b_online_retention_step500_20261104` | [打开结果文件](<output/archive/experiments/faithscore_retention_20261104/results.json>) | checkpoint-000500 | ef173b62a7f1 |
| C02 · 初版NLL 1000步 | `faithscore_coco7b_online_retention_step1000_20261104` | [打开结果文件](<output/archive/experiments/faithscore_retention_20261104/results.json>) | checkpoint-001000 | ef173b62a7f1 |
| C03 · AdamW NLL 500步 | `faithscore_coco7b_adamw_lr002_cap01_stopped_step500_20261105` | [打开结果文件](<output/archive/experiments/faithscore_adamw_setup_20261104/evaluation_stopped_latest/results.json>) | checkpoint-000500 | 2f976f977885 |
| C04 · 确定命题NLL | `faithscore_canonical_coco7b_1000attempt_20261105_final_eval` | [打开结果文件](<output/archive/experiments/faithscore_canonical_setup_20261105/evaluation/results.json>) | checkpoint-000471-attempt-00001000 | c76ec65f92c6 |
| C05 · 混合回答正token KL | `faithscore_positivekl_coco7b_1000attempt_20261105_final_eval` | [打开结果文件](<output/archive/experiments/faithscore_positivekl_setup_20261105/evaluation/results.json>) | checkpoint-000713-attempt-00001000 | 7aa280d65d04 |
| C06 · 回答分流NLL/KL | `faithscore_routedkl_coco7b_1000attempt_20261105_final_eval` | [打开结果文件](<output/current/parent1000/evaluation/results.json>) | checkpoint-000943-attempt-00001000 | 1d36a9bd55b9 |
| C07 · 分流续训至5000次 | `faithscore_routedkl_coco7b_5000attempt_20261106_final_eval` | [打开结果文件](<output/current/baseline/evaluation/results.json>) | checkpoint-004418-attempt-00005000 | 4dc24b3c207f |
| S01 · SA1B 100步 | `sa1b7b_modulated_100step_seed42_deepseekflash` | [打开结果文件](<output/archive/experiments/remote_sa1b_100step_20261102/evaluation_artifacts/evaluation/summary_sa1b7b_modulated_100step_seed42_deepseekflash.json>) | — | 37b6e5179b35 |
| S02 · SA1B 5000步 | `sa1b7b_modulated_5000step_seed42_deepseekflash` | [打开结果文件](<output/evaluations/benchmark_results/llava7b_step5000/details/summary_sa1b7b_modulated_5000step_seed42_deepseekflash.json>) | — | 68ad170439e8 |

- C00 · 原始7B：保留一次基线记录；后续实验引用该历史基线，不冒充每轮重新评估。
- C01 · 初版NLL 500步：初版训练的第500次有效更新检查点；不确定候选尚未统一转为确定命题核验。
- C02 · 初版NLL 1000步：与C01为同一训练轨迹的不同检查点，不是独立重复实验。
- C03 · AdamW NLL 500步：提前停止后评估已封存的500步检查点；不能把停训时849次总更新算到这个检查点。
- C04 · 确定命题NLL：471次纠错更新；与C05/C06匹配图片推理预算、图片池、核心纠错超参数和评测口径。
- C05 · 混合回答正token KL：713次含负回答更新；KL替换正token NLL，不是额外叠加NLL。
- C06 · 回答分流NLL/KL：943次总更新=547次纠错+396次KL保留；两分支共享参数和AdamW状态。
- C07 · 分流续训至5000次：从C06继续至累计5000次推理；新增4000次=807次纠错+2668次KL+525次跳过；累计4418次总更新=1354次纠错+3064次KL。百次窗口仅统计1001—5000次。
- S01 · SA1B 100步：早期反馈与训练数据均不同于COCO/FaithScore；MMHal采用96条原始review重算的精确值。
- S02 · SA1B 5000步：早期反馈与训练数据均不同于COCO/FaithScore；MMHal采用96条原始review重算的精确值。

## 更新方式

评估完成并注册后会自动同步。手动导入已完成结果：

```text
python run/experiment_results.py --registry output/evaluations/comparison/registry.json
```

仅根据已保存数据重新生成本表（不要求缓存目录存在）：

```text
python run/experiment_results.py
```
