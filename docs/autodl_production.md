# AutoDL 生产实验

## 主实验

在 Linux 的项目根目录使用 `run/train_faithscore_online.py`。三套原始实验位于 `/root/autodl-tmp/output/mvpg_routedkl_experiments/` 下。每个目录的 `experiment_protocol.json`、`launch.py`、`source/` 和 `train/plan.json` 共同记录当时运行的参数和代码。复核历史结果请以这些文件为准。

| 学生 | 运行目录 | 10K 推理对应的优化器步数 |
|---|---|---:|
| LLaVA-1.5-7B | `per_sample_purekl_coco7b_2epoch_20261111` | 9043 |
| LLaVA-1.5-13B | `per_sample_purekl_coco13b_2epoch_20261110` | 8994 |
| Qwen2.5-VL-7B | `per_sample_purekl_coco_qwen25vl7b_2epoch_20261111` | 7521 |

每轮使用 5,000 张 COCO 图像。推理批量为 4，声明拆分批量为 1，核验批量为 4。纠错和全正保留按回答独立更新。每 100 次推理统计一次路由，每 1,000 次推理保存一个节点。部分回答被跳过，不能以优化器步数替代推理次数。复现时显式指定分流参数，避免使用早期实验的 CLI 默认值。

下面是 LLaVA-7B 的主实验参数。先配置 `INPUT`、`MODEL`、`VERIFIER`、`ENV_FILE` 和独立的 `OUT`。核验器使用冻结的 LLaVA-1.5-13B。密钥通过本地环境文件传入。严格重放已有实验时还需指定原运行的 `--init-checkpoint`。

```bash
unset MVPG_CFC MVPG_PROJECT_ONLY
python run/train_faithscore_online.py \
  --input "$INPUT" --model-name "$MODEL" --verifier-model "$VERIFIER" \
  --output-dir "$OUT" --env-file "$ENV_FILE" --decomposer-model deepseek-flash \
  --canonicalize-uncertainty --verifier-max-new-tokens 64 --precision bf16 \
  --expected-images 5000 --budget-unit attempts --max-attempts 10000 \
  --seed 42 --max-new-tokens 256 --temperature 0.7 --top-p 0.9 \
  --lr 0.002 --max-update-norm 0.01 --optimizer adamw --weight-decay 0.0 \
  --optimizer-beta1 0.9 --optimizer-beta2 0.999 --optimizer-eps 1e-8 \
  --lora-rank 16 --lora-alpha 32 --positive-objective nll --alpha 1 --beta 1 \
  --feedback-routing split_nll_kl --retention-kl-coefficient 0.1 \
  --retention-objective reference_kl --batch-update-schedule per_sample_routed \
  --checkpoint-every 1000 --checkpoint-every-attempts 1000 \
  --routing-window-size 100 --log-every 100 --rollout-batch-size 4 \
  --decomposition-batch-size 1 --verifier-batch-size 4 \
  --tensorboard --audit-loss-change --resume auto
```

Qwen 使用独立解释器，并传入 `--student-family qwen25_vl --verifier-python "$LLAVA_PYTHON" --qwen-min-pixels 3136 --qwen-max-pixels 12845056 --qwen-attention-implementation sdpa`。各底模的 LoRA 初始化参数见各自协议。CFC 与仅投影的实验分别由 `MVPG_CFC=1` 和 `MVPG_PROJECT_ONLY=1` 显式开启，两个开关互斥。

## 续训和消融

* `python run/continue_main_20k.py all --model llava7b --output-dir "$NEW_RUN"` 从原始 10K 节点续训到 20K，评估 15K 和 20K。模型名可换为 `llava13b` 或 `qwen25vl7b`。使用相应的训练解释器。可用 `train` 或 `eval` 代替 `all`。脚本会执行原目录的 `launch.py`，只使用可信的历史运行目录。Qwen 评估还需原有 `evaluation_recovery_20261112/source`。
* `run/run_stage_ablation.py` 与 `run/continue_stage1_only.py` 复现仅保留 Stage I 的两段实验。依次运行，分别评估 5K 与 10K。它们依赖原始 `ablation/gradient_ablation_online_3models_20261119` 的 `payload/`、各模型源码和协议，以及主实验的初始化检查点。脚本针对存档版本做文本替换，请保留原目录结构。
* 离线、直接加减损失、跳过全正和句子级实验分别使用 `run/run_faithscore_offline_ablation.py`、`run/run_gradient_ablation.py`、`run/run_routing_ablation.py`、`run/run_sentence_ablation.py`。

## 评估

* `python run/evaluate_llava_sweep.py --root "$EXPERIMENTS" --output-dir "$SWEEP" --collect-only` 检查两套 LLaVA 的 2K、4K、6K、8K、10K 结果。`EXPERIMENTS` 指上面三个主实验目录的父目录。省略 `--collect-only` 会评估缺失节点。脚本复用原实验的 `source/` 和既有结果，要求 MMHal、QA90 使用原裁判，Object HalBench 使用本地词表。
* `run/evaluate_released_model.py` 使用模型规格文件评估对照模型。12 月的补测路径覆盖 EFUF 投影层、DA-DPO 和 FiSAO 的 LoRA、完整 Qwen 权重以及特定旧版 RoPE 缓冲区。保留原模型别名和文件摘要。
* `python run/evaluate_mme_sqa.py --jobs "$JOBS" --data-root "$TSV_DIR" --output-dir "$OUT"` 评估 MME 和 ScienceQA 图像子集。数据目录应包含 `MME.tsv` 和 `ScienceQA_TEST.tsv`。任务 JSON 将每个模型名映射到 `["模型规格.json", "LoRA目录"]`，没有 LoRA 时第二项用 `null`。不同检查点使用独立输出目录。单模型可额外传入模型名。
