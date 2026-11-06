# 续训、指标记录与实验对照

## 检查点与继续训练

默认每 **500 次成功的参数更新**保存一次 `checkpoint-000500/`、`checkpoint-001000/`；
被跳过的回答不计数，也不会反复保存同一个检查点。训练结束始终保存 `final/`，即使不足500步。
这些目录仍是标准的扁平 LoRA 目录，可直接作为现有评测器的适配器路径。

新增检查点同时包含 `trainer_state.json`、`rng_state.pt`、`history.jsonl`：
模型参数、全局成功/尝试/跳过计数、下一条数据位置、Python/Torch/CUDA/NumPy随机状态、
固定反馈池及文件哈希、目标设置都与同一个快照绑定。当前使用无动量手动SGD，没有另需恢复的Adam或调度器状态。
保存动作不改变训练随机流；失败或中断的未完成更新不会被发布为可恢复快照。

续训写入**新目录**，原来的检查点、训练记录和评测结果保留。
`--max-updates`、`--max-steps`、`--epochs` 都是从实验起点累计的总预算。
例如从500步恢复到1000步，实际再更新500次，不会重置为0，也不会回放已经消费的数据。

```bash
python -m mvpg_run.claim_feedback train \
  --model-name /root/autodl-tmp/cache/llava-v1.5-7b \
  --input /path/to/feedback.jsonl \
  --resume-from /path/to/run/checkpoint-000500 \
  --output-dir /root/autodl-tmp/output/continue_to_1000 \
  --epochs 6 --max-updates 1000 --tensorboard
```

损失目标及权重、学习率、反馈池、底模、精度及LoRA结构不匹配时会拒绝真正的断点恢复。
改变这些条件开展新实验应使用已有的 `--adapter-path` 热启动方式，它会开启新计数和新数据游标。
输出频率和总预算可以在续训时调整；检查点频率默认使用当前的500步配置。

### 已有100步结果

之前的100步 `final/` 只有适配器和父目录训练日志，没有随机状态与游标快照。
保留它作为已评测的原始结果。若要继续它，需要显式使用 `--allow-legacy-resume`：
程序核对完整日志与反馈池，推断全局步数及下一条数据，并记录 `legacy_inferred_no_rng`，
不会把这种恢复标成保存过完整随机状态的精确恢复。

```bash
python -m mvpg_run.claim_feedback train \
  --model-name /root/autodl-tmp/cache/llava-v1.5-7b \
  --input /root/autodl-tmp/output/claim_feedback_sa1b_7b_100step_20261102/data/feedback_object_only.jsonl \
  --resume-from /root/autodl-tmp/output/claim_feedback_sa1b_7b_100step_20261102/train/final \
  --allow-legacy-resume \
  --output-dir /root/autodl-tmp/output/claim_feedback_continue_to_1000 \
  --epochs 6 --max-updates 1000 --tensorboard
```

旧版本按“尝试次数”命名的中间检查点不支持这种推断恢复，避免把25次尝试的参数错配到100步游标。
一旦新续训保存了完整状态，之后从新检查点恢复便不再需要旧格式选项。

## 训练时记录

每次尝试都会追加：

- `steps.jsonl`：原始token对齐、反馈单元及完整更新诊断。
- `metrics.jsonl`：方便画曲线的扁平指标，包含全局成功步数、尝试数、正负NLL、token数、梯度范数、
  实际更新范数、冲突/投影、方向约束、系数、耗时；CUDA训练还记录显存。
- `training_metrics_summary.json`：累计分支覆盖、跳过数、冲突及实际NLL变化统计。
- `manifest.json`：持续更新计数、游标、来源和运行状态。

`--log-every 10` 默认每10次尝试输出进度；`--tensorboard` 额外写入 `tensorboard/` 事件文件。
若环境未安装该可选依赖，运行 `python -m pip install tensorboard`。
可以用 `tensorboard --logdir /path/to/run/tensorboard` 查看。
续训会继承检查点封存的历史日志，并用累计步数衔接指标；不会从原实验可能损坏或多写的日志尾部恢复。
这些是训练诊断，不能作为幻觉准确率或能力保持指标。

## 实验对照表

项目内持续维护的入口为根目录 [EXPERIMENT_RESULTS.md](../EXPERIMENT_RESULTS.md)。
该表只收录已经完成的本项目评测，按训练数据及评测口径分组；主表仅展示参考论文的10项指标，
另外记录训练设置、图片推理次数、总更新与纠错/KL更新次数，以及回答长度。
原始精度数值、评测路径和来源哈希位于受Git管理的 `docs/experiment_results.json`，
中文短名称和说明维护在 `docs/experiment_result_labels.json`。原始回答和大型缓存仍由Git忽略。

默认的 `output/evaluations/comparison` 登记成功后会自动刷新根目录总表。
`run/evaluate_retention.py` 完成全部评测后也会自动登记，各检查点分别记录；
不完整评测和仅训练的记录不会作为新成绩加入根表，已有历史记录不会因一次局部导入而消失。
更换模型、裁判、检查点或评分结果时使用新实验ID，避免覆盖已有完整结果。

手动同步或重新生成总表：

```bash
python run/experiment_results.py --registry output/evaluations/comparison/registry.json
python run/experiment_results.py
```

跨机器同步时，把云端最新 `registry.json` 下载到本地同名目录后运行第一条命令，
或同步生成的 `docs/experiment_results.json` 与 `EXPERIMENT_RESULTS.md`。
工具不会自动连接服务器。生成表及精简数据受Git管理，`output/` 中缓存、原始回答和权重仍保持忽略。

`output/evaluations/comparison/comparison.md` 是人读表格，`registry.json` 保存完整数值和来源。
论文固定数据位于受Git管理的 `run/reference_results/opa_dpo.json`，而输出表由程序维护。

输出目录的对照表还保留所给PDF Table 2的18行、7B/13B及Qwen分组；根目录总表专门记录本项目实测。
未报告的F1、qa90或AMBER判别指标留空；不会补0或推算。论文原报与本项目实测分组，
保留论文引用/作者复测标记及裁判差异，不据此直接计算效果提升。

`run/eval_all_metrics.sh` 结束后自动登记评测摘要；检查点自身状态优先于父运行清单，
因此 `checkpoint-000500` 不会被父目录后来1000步的计数误标。
每个检查点应使用独立的 `MODEL_SUFFIX`，如 `claim7b_step500`。

也可手动登记：

```bash
python run/compare_experiments.py \
  --summary /path/to/evaluation/summary_claim7b_step500.json \
  --run-id claim7b_step500 --method claim_feedback/modulated \
  --model llava-v1.5-7b --judge deepseek-flash \
  --training-manifest /path/to/checkpoint-000500/trainer_state.json \
  --output-dir output/evaluations/comparison
```

相同ID用于更新同一实验，原有其他实验会保留。裁判或协议变化需要新ID；
部分评分不会静默覆盖完整记录。训练反馈来源与评测裁判分开登记。

仅训练的运行也可登记，使用训练清单中已完成的实际更新数，目标步数单独展示：

```bash
python run/compare_experiments.py \
  --training-only --training-manifest /path/to/run/train/manifest.json \
  --run-id claim7b_train5000 --method claim_feedback --model llava-v1.5-7b \
  --training-data 'SA1B fixed 256-record feedback pool' \
  --feedback-source 'DiscoSG + FGCLIP' \
  --output-dir output/evaluations/comparison
```

这类记录的裁判为 `not_evaluated`，指标留空，状态区分训练中与训练完成未评测。
同一ID可持续更新进度，但配置、数据来源变化或计数回退会被拒绝。
后续评测应另用独立ID，保留训练记录；不能覆盖已有100步评测或复用它的分数。

## 本次验证记录（2026-11-02）

- 离线全套209项检查通过；续训专项14项通过，涵盖随后补充的更新后审计失败保护。
- 每500次实际更新保存的默认行为使用真实执行500次更新、夹杂500次跳过的CPU小模型测试验证。
- 云端真实LLaVA-7B验证：原100步结果分别连续到102步，以及先到101步、保存后恢复到102步。
  两条路径的128个适配器张量逐项完全一致，最大绝对差为0，数据游标均到111条尝试、102次更新。
- 三次短验证均写出完整状态、逐步指标、汇总及TensorBoard事件；原100步适配器SHA256未改变。
- 验证结果位于云端 `/root/autodl-tmp/output/maintenance_20261102_resume/`，
  本地同名输出目录保留 `gpu_resume_validation.json` 与 `resume-validation-evidence.zip`。
  这些是功能验证，未作为新的正式评测行加入对照表。
- 代码与表格生成器已同步云端；本地/云端当前对照表均包含18行论文参考和1行100步实测。
