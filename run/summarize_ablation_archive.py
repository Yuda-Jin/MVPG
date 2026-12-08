"""Build auditable ablation tables and 100-inference scientific plots."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics

NAMES = {'llava7b': 'LLaVA-1.5-7B', 'llava13b': 'LLaVA-1.5-13B', 'qwen25vl7b': 'Qwen2.5-VL-7B'}
CONTROLS = {'llava7b': 'per_sample_purekl_coco7b_2epoch_20261111',
            'llava13b': 'per_sample_purekl_coco13b_2epoch_20261110',
            'qwen25vl7b': 'per_sample_purekl_coco_qwen25vl7b_2epoch_20261111'}
OFFLINE = 'faithscore_offline_3models_20261117'
GRADIENT = 'gradient_ablation_online_3models_20261119'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]) + '\n'


def value(metrics, key):
    x = metrics.get(key)
    if x is None:
        return ''
    if key in ('mmhal_hallucination_rate', 'pope_adv_accuracy', 'pope_adv_precision'):
        x *= 100
    return f'{x:.2f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-root', type=Path, required=True)
    a = ap.parse_args()
    root, report = a.output_root.resolve(), a.output_root.resolve() / 'ablation'
    figures, data = report / 'figures', report / 'data'
    figures.mkdir(exist_ok=True); data.mkdir(exist_ok=True)
    sources = []

    def load(path):
        raw = path.read_bytes()
        sources.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
        return json.loads(raw)

    offline = load(report / OFFLINE / 'completion_summary.json')
    gradient = load(report / GRADIENT / 'completion_summary.json')
    assert offline['status'] == gradient['status'] == 'completed'
    records, route_rows, length_rows, all_windows = [], [], [], {}
    for key, label in NAMES.items():
        control = root / 'mvpg_routedkl_experiments' / CONTROLS[key]
        main_epochs = load(control / 'epoch_evaluation/epoch_results.json')['epochs']
        gm = gradient['models'][key]
        om = offline['models'][key]
        for epoch in (1, 2):
            main_epoch = next(e for e in main_epochs if e['epoch'] == epoch)
            records.append((label, '主实验在线', epoch, main_epoch['metrics']))
            length_rows.append((label, '主实验在线', epoch,
                *[f"{main_epoch['response_lengths'][s]['mean_words']:.1f}" for s in ('amber','object','mmhal','qa')]))
            if epoch == 1:
                records.append((label, '梯度消融', 1, gm['metrics']))
                length_rows.append((label, '梯度消融', 1,
                    *[f"{gm['response_lengths'][s]['mean_words']:.1f}" for s in ('amber','object','mmhal','qa')]))
            oe = next(e for e in om['epochs'] if e['epoch'] == epoch)
            records.append((label, '离线消融', epoch, oe['metrics']))
            length_rows.append((label, '离线消融', epoch,
                *[f"{oe['response_lengths'][s]['mean_words']:.1f}" for s in ('amber','object','mmhal','qa')]))
        all_windows[key] = {}
        for kind, directory in (('主实验', control), ('梯度消融', report / GRADIENT / key)):
            windows = load(directory / 'train/routing_windows.json')['complete_windows']
            assert len(windows) == 100
            assert [(w['first_attempt'],w['last_attempt']) for w in windows] == [(i+1,i+100) for i in range(0,10000,100)]
            assert all(w['counts']['attempted'] == 100 for w in windows)
            all_windows[key][kind] = windows
        for kind, counts, routing in (('梯度消融',gm['counts'],gm['routing_counts']),
                                      ('离线消融',om['training_counts'],om['routing_counts'])):
            c, k, s = routing['correction_updates'], routing['retention_updates'], counts['skipped']
            assert c + k + s == counts['attempted'] == 10000
            route_rows.append((label, kind, '10000', f'{c} ({c/100:.2f}%)',
                               f'{k} ({k/100:.2f}%)', f'{s} ({s/100:.2f}%)', counts['updated']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 180, 'pdf.fonttype': 42})
    colors = {'主实验': '#1f5c99', '梯度消融': '#d46a1e'}
    labels = {'主实验': 'Main: modulation + KL', '梯度消融': 'Ablation: signed loss + KL'}
    fig, axes = plt.subplots(3,4,figsize=(16,9),sharex=True,sharey=True,layout='constrained')
    kinds = ['correction_updates','retention_updates','all_updates','skipped']
    titles = ['Correction updates', 'KL updates', 'All updates', 'Skipped']
    for row,(key,label) in enumerate(NAMES.items()):
        for col,(metric,title) in enumerate(zip(kinds,titles)):
            ax = axes[row,col]
            for kind,windows in all_windows[key].items():
                y = [(w['counts']['correction_updates']+w['counts']['retention_updates'])
                     if metric == 'all_updates' else w['counts'][metric] for w in windows]
                ax.plot([w['last_attempt'] for w in windows],y,color=colors[kind],
                        linewidth=1.25,alpha=.88,label=labels[kind])
            ax.axvline(5000,color='#777',linestyle=':',linewidth=1)
            ax.set_ylim(-2,102);ax.grid(alpha=.17);ax.set_title(title if row==0 else '')
            if col==0:ax.set_ylabel(label+'\ncount / 100 inferences')
            if row==2:ax.set_xlabel('Cumulative image inferences')
    axes[0,0].legend(fontsize=8,loc='upper right')
    fig.suptitle('Routing frequencies: each point is one disjoint 100-inference window')
    for suffix in ('png','pdf'):fig.savefig(figures/('routing_comparison.'+suffix))
    plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(14,3.8),sharex=True,layout='constrained')
    for ax,(key,label) in zip(axes,NAMES.items()):
        for kind,windows in all_windows[key].items():
            ax.plot([w['last_attempt'] for w in windows],
                    [w['response_statistics']['response_words']['mean'] for w in windows],
                    color=colors[kind],label=labels[kind],linewidth=1.3)
        ax.axvline(5000,color='#777',linestyle=':');ax.set_title(label);ax.grid(alpha=.17)
        ax.set_xlabel('Cumulative image inferences');ax.set_ylabel('Mean generated words')
    axes[0].legend(fontsize=8)
    for suffix in ('png','pdf'):fig.savefig(figures/('response_length.'+suffix))
    plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(13,8),sharex=True,layout='constrained')
    for row,(key,label) in enumerate(NAMES.items()):
        for col,(branch,metric,title) in enumerate((('correction','positive_nll','Positive-token NLL'),
                       ('correction','negative_nll','Negative-token NLL'),('retention','reference_kl','Reference KL'))):
            ax=axes[row,col]
            for kind,windows in all_windows[key].items():
                y=[w.get('loss_statistics',{}).get(branch,{}).get('scalars',{}).get(metric,{}).get('mean') for w in windows]
                ax.plot([w['last_attempt'] for w in windows],[float('nan') if v is None else v for v in y],
                        color=colors[kind],label=labels[kind],linewidth=1.1)
            ax.axvline(5000,color='#777',linestyle=':');ax.grid(alpha=.17)
            if row==0:ax.set_title(title)
            if col==0:ax.set_ylabel(label)
            if row==2:ax.set_xlabel('Cumulative image inferences')
    axes[0,0].legend(fontsize=8)
    for suffix in ('png','pdf'):fig.savefig(figures/('loss_comparison.'+suffix))
    plt.close(fig)
    fields_a=['amber_chair','amber_cover','amber_hal','amber_cog','mmhal_avg_score','mmhal_hallucination_rate']
    fields_b=['object_hal_local_chairs','object_hal_local_chairi','pope_adv_accuracy','pope_adv_precision','llava_bench_gpt_score']
    trend_rows=[]
    for key,label in NAMES.items():
        w=all_windows[key]['梯度消融']
        mean=lambda chunk,field: statistics.mean(x['counts'][field] for x in chunk)
        last=[x['counts']['correction_updates'] for x in w[-10:]]
        trend_rows.append((label,f"{mean(w[:5],'correction_updates'):.1f}",f"{mean(w[-5:],'correction_updates'):.1f}",
                           f"{min(last)}–{max(last)}",f"{statistics.pstdev(last):.2f}",
                           f"{mean(w[:5],'skipped'):.1f}",f"{mean(w[-5:],'skipped'):.1f}"))
    md=['# 消融实验归档与结果', '', '更新：2026-11-21。以下数值来自已完成的原始评估文件，未重新评分。', '',
        '## 实验与目录', '',
        f'- [离线消融]({OFFLINE}/)：三个冻结底模各生成 5000 张图片的回答，FaithScore 标注后复用固定文本训练两轮；正负样本调制，全正样本独立 KL；两轮均有评估。',
        f'- [梯度消融]({GRADIENT}/)：保留在线生成与全正独立 KL，只将混合样本的梯度调制改成普通正 NLL 减负 NLL；三个底模均训练两轮，仅评估第一轮，第二轮保留。',
        '- [分流消融](routing_ablation_skip_positive_3models_20261121/)：新实验。在线生成、原梯度调制保持不变，全正回答跳过；三底模训练两轮，仅评估第一轮。结果待完成，不能用旧结果填充。', '',
        '云端总目录：`/root/autodl-tmp/output/ablation/`。两个旧路径保留为兼容链接，数据只有一份；封存计划、检查点和评分原文件未改写。', '',
        '## 评估口径', '',
        'AMBER 1004 张；MMHal-Bench 96 条；ObjectHal 300 张，使用本地 CHAIR 词表评估；POPE adversarial 3000 条；LLaVA-Bench/QA90 90 条。MMHal 与 LLaVA-Bench 继续使用同一 DeepSeek 裁判配置，不是原论文 GPT-4V 得分。MMHal 幻觉率、POPE 准确率和精确率在表中统一显示为百分数。', '',
        'Epoch 按 5000 次图像推理/样本呈现计数，跳过也计入预算；不是完成 5000 次优化器更新。离线数据集只生成一次，训练阶段的两轮表示重复呈现固定数据。', '',
        '## 幻觉评估结果（一）', '',
        table(['底模','方案','Epoch','AMBER CHAIR↓','Cover↑','Hal↓','Cog↓','MMHal Score↑','MMHal Hal%↓'],
              [[label,kind,ep,*[value(m,k) for k in fields_a]] for label,kind,ep,m in records]),
        '## 幻觉与通用能力结果（二）', '',
        table(['底模','方案','Epoch','Object CHAIRs↓','CHAIRi↓','POPE Acc%↑','Prec%↑','LLaVA-Bench↑'],
              [[label,kind,ep,*[value(m,k) for k in fields_b]] for label,kind,ep,m in records]),
        '## 两轮训练的更新与跳过', '',
        table(['底模','消融','呈现/推理数','纠错更新','KL 更新','跳过','实际更新数'],route_rows),
        '“纠错”仅指反馈器触发且实际执行的更新，不等于真实幻觉率。“跳过”包含解析、定位、未解决声明和数值保护等情况。离线比例由固定数据重复呈现产生，不用它判断在线收敛。', '',
        '## 每 100 次推理的曲线', '',
        '每个点是互不重叠的 100 次推理窗口，不做平滑。分母包括跳过；此时次数与百分数数值相同。竖虚线为第一轮结束。蓝色为同底模主实验，橙色为梯度消融。', '',
        '![纠错、KL、总更新和跳过](figures/routing_comparison.png)', '',
        '[完整百次窗口表](routing_windows.md)；[曲线 PDF](figures/routing_comparison.pdf)。', '',
        table(['底模','前5窗纠错均值','末5窗纠错均值','末10窗纠错范围','末10窗标准差','前5窗跳过均值','末5窗跳过均值'],trend_rows),
        '反馈更新比例的下降或波动不能单独证明模型收敛，需要联合独立 benchmark、长度和覆盖率判断。', '',
        '## 生成长度与 loss', '',
        '![训练回答平均长度](figures/response_length.png)', '',
        '![百次窗口内成功更新的平均 loss](figures/loss_comparison.png)', '',
        'Loss 只在对应分支成功更新的样本内取均值；缺失窗口留空，不填成零。不同阶段生成的文本不同，因此 loss 不是固定验证集的可比风险。', '',
        table(['底模','方案','Epoch','AMBER词数','Object词数','MMHal词数','QA90词数'],length_rows),
        '离线消融的 LLaVA 通用问答得分下降明显，部分回答变长并不代表覆盖提升；需结合重复生成与 Cover 判断。梯度消融在 LLaVA 上多项幻觉指标弱于主实验，但部分指标提高，Qwen 结果也存在混合变化，不能宣称梯度调制在所有指标上都更好。', '',
        '## 可复核材料', '',
        '- 每个实验保留 `completion_summary.json`、各底模 `train/steps.jsonl`、`train/routing_windows.json`、检查点身份、评估结果与生成文本。',
        '- [本汇总的源文件路径及 SHA256](data/report_sources.json)。绘图数据为原始窗口统计，表格不是手工转录。',
    ]
    (report/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    detail=['# 梯度消融：每100次推理原始窗口', '', '纠错 + KL + 跳过 = 100；更新 = 纠错 + KL。按推理窗口计数。','']
    for key,label in NAMES.items():
        detail += ['## '+label,'',table(['推理区间','纠错','KL','更新','跳过','平均词数'],
            [[f"{w['first_attempt']}–{w['last_attempt']}",w['counts']['correction_updates'],w['counts']['retention_updates'],
              w['counts']['correction_updates']+w['counts']['retention_updates'],w['counts']['skipped'],
              f"{w['response_statistics']['response_words']['mean']:.2f}"] for w in all_windows[key]['梯度消融']]),'']
    (report/'routing_windows.md').write_text('\n'.join(detail),encoding='utf-8')
    (data/'report_sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    (data/'routing_plot_data.json').write_text(json.dumps(all_windows,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'report':str(report/'README.md'),'models':3,'completed_metric_rows':len(records),
                      'gradient_windows':300,'figures':3}))


if __name__=='__main__':
    main()
