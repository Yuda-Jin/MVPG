# 梯度消融（在线，三个底模）

采用原在线对照的源代码快照、训练命令、5000张图片与零更新LoRA。每个模型先运行8条验证，然后正式从相同零更新检查点训练10000次推理；验证样本不计入正式实验。只评估5000次推理节点。

混合样本梯度等价于最小化 `beta * positive_NLL - alpha * negative_NLL`。使用已有fixed更新模式，禁用梯度投影、系数回退和方向保护；保留AdamW及原始更新范数上限。全正样本仍独立执行原纯KL更新，不消融其约束。默认alpha=beta=1、lr=0.002、KL系数0.1；其余配置以每个模型protocol.json中的原命令为准。

启动器：`run/run_gradient_ablation.py`。按显存余量排队，三个模型顺序运行训练与E1评估，避免与原实验抢占导致OOM。原实验文件不修改。

`tests/test_gradient_ablation.py`验证多步AdamW结果与直接signed loss反传一致。启动器另检查实际验证阶段的纠错日志确为fixed、无投影或回退，之后自动开始正式训练。原有每百次窗口、loss、检查点和resume保留。

评估沿用原生成/评分脚本，补入已存在的checkpoint metadata读取修复，以便Qwen从密封plan中正确识别模型家族，避免错误退回LLaVA入口。评估只使用E1的确切检查点，输出独立于在线主实验和离线实验。

服务器输出：`/root/autodl-tmp/output/gradient_ablation_online_3models_20261119`。
