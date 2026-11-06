# 当前实验基准与日志约定

固定基准为 **FaithScore回答分流，累计5000次图片推理、4418次有效更新**，不是旧SA1B方案，也不是正token全部KL的实验。训练反馈是冻结 LLaVA-1.5-13B；DeepSeek用于声明解析及benchmark裁判，两者不可混为同一个视觉核验器。

## 固定设置

- 学生：LLaVA-1.5-7B，语言侧q/v LoRA，rank16、alpha32。
- 数据：固定5000张COCO训练图片，在线采样当前学生回答；不重复使用benchmark图片训练。
- 含负声明：正token NLL下降、负token NLL上升，沿用现有梯度与实际更新调制。
- 全正且核验完整：冻结原始底模到学生的全词表KL，系数0.1；不确定、被拒候选或对齐不完整按既有条件跳过。
- AdamW，lr0.002、betas0.9/0.999、eps1e-8、weight decay0；纠错更新范数上限0.01，KL保留分支上限0.001。
- 按图片推理次数管理训练预算；每500次有效更新保存检查点，另保留原实验每100推理保存策略。检查点含优化器、RNG、历史和文件校验。
- 最终检查点：`/root/autodl-tmp/output/claim_feedback_faithscore_routedkl_coco7b_5000attempt_20261106/train/checkpoint-004418-attempt-00005000`。适配器SHA256为 `52f21edff9ab69f862849f0ca18d46df33d9efc6c157236b328e9727597bcc59`。

完整指标见[终点评测报告](faithscore_routedkl_5000_results.md)，本地入口为[当前基准](../output/current/baseline/results.md)。

## 训练记录

新训练保留以下文件：

| 文件 | 内容 |
|---|---|
| `train.log` | 每次推理的更新分支、跳过原因、已记录的loss、梯度范数和实际更新范数；逐条刷新 |
| `steps.jsonl` | 可恢复的完整逐次训练历史，包括声明、对齐和更新审计 |
| `metrics.jsonl` | 扁平标量，便于绘图、统计和TensorBoard |
| `routing_windows.json/md/jsonl` | 每100次已提交推理的实际纠错更新次数、KL更新次数、跳过次数及各自比例；分支分别统计loss |
| `tensorboard/` | 使用`--tensorboard`开启的事件记录 |

“被修正次数”定义为**确实执行纠错分支参数更新的回答数**。它不代表这条回答的错误已经消失；判负但未能更新的回答另记为纠错分支跳过。比例的分母包含全部推理，不能只对成功更新计数。

纠错窗口记录正/负NLL的均值、有效记录数、min/max；开启`--audit-loss-change`时记录同一回答更新后的loss及after−before。负NLL的目标方向是上升。KL分支区分原始KL与乘系数后的优化loss，不将其混入正NLL均值。缺失值不补0。新建`split_nll_kl + attempts`实验默认从第一次推理开始百次统计；继续训练仅统计新增段，不回填父段缺失窗口。

既有5000次实验仅重新汇总1001—5000的40个窗口，未改原始日志或原窗口文件。新增loss报告见[训练诊断](../output/current/baseline/training_diagnostics/routing_windows.md)，[曲线](../output/current/baseline/training_diagnostics/training_curves.png)。在线回答与路由分布持续变化，loss均值不是固定验证集收敛曲线。

恢复时归档未封存的旧日志，再从已封存历史重建，避免重复计数。历史运行仍按其封存源码、配置和检查点恢复；本次日志改动不覆写已完成实验计划或绕过源码校验。继续到新预算时使用新输出目录及`--continue-from`。

## 下一步判别器选型

尚未修改训练判别器。SpanCalib有可部署的公开权重并已完成同集对照；OmniHallu、VBackChecker尚未核实完整训练后核验器权重。当前判别器选型报告在[selection/results.md](../output/verifiers/selection/results.md)。本次没有启动新的学生训练，也没有补跑对比方法benchmark。
