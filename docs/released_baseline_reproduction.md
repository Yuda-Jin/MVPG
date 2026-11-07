# 官方权重重评与独立成绩表

本流程只加载已核实的公开参数，重新执行当前五套benchmark，不重新训练论文方法。

2026-11-07 词法重评使用独立目录 `/root/autodl-tmp/output/released_baseline_reproduction_object_local_20261107` 和本地表 `paper/MLLM幻觉缓解_复现成绩_ObjectHal词法.csv`。计划由 `prepare --object-mode local` 创建。每个模型完成11个阶段后入表，其中 ObjectHal 用 COCO 词表与标注计算 CHAIR，MMHal 和 QA90 使用 DeepSeek。仅有原报成绩的行在新表的 MMHal、ObjectHal 列留空。OURS 的 ObjectHal 复用5000次推理检查点的300条回答，并按当前标注重算。

本轮沿用 OPA-DPO-7B 的跳过指令，优先运行上轮耗尽显存的三个 LLaVA-13B 方法。每次加载一个模型。QA90、POPE 和 AMBER 的批次上限为4，MMHal 和 ObjectHal 用单图。CUDA 显存不足时同一阶段减半批次重试，生成记录保存缩批次数和峰值显存。两项 Qwen 使用 SDPA，模型清单保存在运行目录的 `setup/model_manifest.json`。

```text
python run/supervise_release_reproduction.py --output-dir /root/autodl-tmp/output/released_baseline_reproduction_object_local_20261107 --network-turbo --batch-size 4
```

## 表格与备份

- 原论文表：`paper/MLLM幻觉缓解_实验对比.csv`，保留用户编辑，不由重评脚本覆盖。
- 已备份原表：`paper/archive/comparison_tables/20261106_180019/MLLM幻觉缓解_实验对比.csv`，同目录记录原文件SHA256。
- 新成绩表：`paper/MLLM幻觉缓解_复现成绩.csv`。11个官方模型任务完成前指标为空；无已核实参数的参考行复制原论文值，标记`paper_reported_fallback / paper_only`，保留原裁判与出处。
- 已有OURS7B的5000次完整终点评测另标`existing_completed_ours`；13B/Qwen的OURS仍为空，不创建虚假结果。

本轮评测8个训练后模型：OPA-DPO的LLaVA7B/13B，HALVA的LLaVA7B/13B，RLAIF-V的LLaVA7B，以及SENTINEL的LLaVA7B/13B/Qwen2.5-VL7B。另重评三个原始底模，共11项GPU任务。LVLM-OnPolicy作者虽有迭代适配器，但最终参数身份未核实，因此同TARS、VES-RFT、MISP-DPO、SCAPO、OPPO按原文回填，不将其标记成复现。

## 评测协议

QA90、MMHal96、POPE adversarial3000、AMBER生成1004、ObjectHal300；11个表头指标及回答长度均记录。沿用项目`.env`中的当前DeepSeek裁判，三个LLM评分程序、标注文件及图片字节均做指纹。LLaVA使用原`llava_v1`模板、方形补边、BF16、贪心生成；Qwen组使用其原生模板与视觉处理器，组内统一，不伪装成相同架构。生成预算为1024 tokens，POPE为64；QA/POPE/AMBER批量16，MMHal/ObjectHal单例，与既有评估安排一致。

每个公开模型固定Hub revision，下载时校验LFS SHA256或小文件Git blob ID；进入加载前再记录全部文件SHA256。LLaVA先装载CLIP再加载OPA-DPO视觉LoRA；HALVA/SENTINEL的附加非LoRA参数必须加载。RLAIF-V整模在视觉塔构建后重新加载完整分片，避免延迟初始化漏掉其视觉权重。张量键、形状或覆盖不符即失败，不能静默测成原模型。

HALVA/SENTINEL的LLaVA适配器采用语言模块的完整路径，显式排除`vision_tower / vision_resampler / mm_projector`，并继续要求所有适配器张量精确匹配。这样与作者在延迟加载CLIP前接入适配器的实现一致；OPA-DPO保留其原配置中的视觉适配器目标。加载审计保存原始目标与实际目标，不能用放宽缺失键检查替代正确的模块映射。加载顺序见固定版本的[HALVA实现](https://github.com/pritamqu/HALVA/blob/059b086f7b4d3d5af436f043d5c9eb9cc627c3e0/llava/model/builder.py)与[SENTINEL实现](https://github.com/pspdada/SENTINEL/blob/a99360ec25188cb30fc238ac111a2678dc0d8733/llava/model/builder.py)。

SENTINEL的LLaVA配置由较新版PEFT导出。旧环境仅对明确未启用的六个字段做兼容转换，并在加载审计中记录；不修改下载的配置或参数字节，遇到启用的新功能或未知字段立即失败。首次预检修复后，未完成的首个评测已归档并重新启动，避免运行代码与协议指纹不一致。

Qwen使用独立环境`/root/autodl-tmp/envs/mvpg-qwen-release`，固定Transformers4.51.3、PEFT0.15.2、Accelerate1.6.0，并复用现有PyTorch；不升级原训练环境。所有新缓存及日志放数据盘。

## 自动程序

1. `run/released_baselines.json`：11项任务的固定发布清单；不扫描猜测作者账号下的其他权重。
2. `run/reproduce_comparison.py prepare`：冻结原表快照，建立新表和任务计划；有权重清空待评测指标，无权重复制原报，OURS单独处理。
3. `run/supervise_release_reproduction.py`：在独立环境准备Qwen依赖，同时串行评测LLaVA，之后评测Qwen。GPU一次只执行一个任务。
4. `run/evaluate_released_model.py`：每个模型12阶段生成/评分，按输入、权重和产物校验值恢复。全部阶段成功且11项指标有效才登记结果，不伪造训练step。
5. 每任务结束即更新服务器`results.csv`。失败任务指标保持空白并记录日志；不会因下载或加载失败改用论文分数冒充复现。不同模型的裁判、问题/图像和评分实现必须一致才允许进入同一重评组。

网络中断、超时、HTTP429/5xx按同一固定版本断点续传，单文件最多尝试五次并记录重试。权限或不存在等HTTP错误、校验失败不做网络重试。保留未完成下载；恢复队列不重复已完成模型的评测。

用户要求暂时跳过的任务使用`skipped_user`状态，其11项指标留空，不回填论文值。普通恢复和`--wait`恢复均不会重新运行该任务。所有其余任务完成后，监督状态为`completed_with_skips`，并列出跳过任务，不冒称全部模型都已评测。缓存及未完成评测产物保留。先停止正在使用队列的进程，再执行`run/reproduce_comparison.py skip --output-dir ... --jobs <model_id> --reason "用户说明"`；该命令持有队列锁，拒绝擦除已完成模型的成绩。日后须有用户明确恢复指令，再将对应任务恢复为`pending`。

云端入口：`/root/autodl-tmp/output/released_baseline_reproduction_20261106/`。

```text
results.csv                      新成绩主表
results.md                       任务状态入口
details/plan.json                可恢复的完整任务计划
details/job_status.json          每项任务的下载/评测/完成/失败状态
details/specs/                   实际加载的固定模型配置及参数身份
details/evaluations/<model_id>/  每模型results.json/md与12阶段details
details/logs/                    每项任务日志
details/supervisor/              队列与独立Qwen环境日志
```

启动已经准备好的队列：

```text
python run/supervise_release_reproduction.py --output-dir /root/autodl-tmp/output/released_baseline_reproduction_20261106
```

恢复失败或未完成任务：保持参数、代码、裁判和数据一致，重复以上命令；已完成任务重新核对身份，阶段产物一致时复用。模型文件或评测代码发生变化时应使用新评测目录，不能沿用旧分数。单项调试可用`run/reproduce_comparison.py run --output-dir ... --jobs <job_id>`。

若当前监督进程仍在运行，可以添加`--wait`启动一次恢复程序。它先等待监督锁释放，再恢复未完成任务，不另起并行GPU任务，也不重复已完成模型；不是无限循环重跑。

AutoDL学术加速可用`--network-turbo`启用，入口在当前进程内执行`source /etc/network_turbo`并只读取代理和证书变量，默认改用`https://huggingface.co`。裁判API主机加入`no_proxy`，保持原评分网络；不输出或保存代理地址、完整环境或私密凭据。配置概要记在`details/supervisor/network.json`。已运行进程不会自动继承新设置，需要保留断点恢复队列。恢复程序也要带同一参数。官方范围见[AutoDL文档](https://www.autodl.com/docs/network_turbo/)。

```text
python run/supervise_release_reproduction.py --output-dir /root/autodl-tmp/output/released_baseline_reproduction_20261106 --network-turbo
```

本地`paper`下的新CSV是已同步快照；运行中的权威结果位于云端，查询进度或结束时同步下载，不声称云端自动写入未挂载的本地OneDrive目录。论文原报行与DeepSeek重评行的来源字段必须保留，不能对整张混合表直接进行“统一协议”排名。
