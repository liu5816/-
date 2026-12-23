"""Generate 12 result-driven figures as 300-DPI PNG and vector SVG."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.experiment_io import ROOT, load_results, pareto_indices, write_json, file_digest

FIGURES = [
    ('fig3_1_architecture', '图3.1 MS-ECA-ResNet 总体结构'),
    ('fig4_1_eca_and_ms_mechanism', '图4.1 多尺度提取与 ECA 通道权重'),
    ('fig5_1_dataset_samples', '图5.1 十类服饰及退化样本'),
    ('fig5_2_training_curves', '图5.2 训练损失与验证准确率'),
    ('fig5_3_model_comparison_pareto', '图5.3 准确率与模型成本'),
    ('fig5_4_confusion_matrix', '图5.4 核心模型测试集混淆矩阵'),
    ('fig5_5_ablation_study', '图5.5 模块消融结果'),
    ('fig5_6_tsne_representations', '图5.6 配对样本的表征投影'),
    ('fig5_7_gradcam_and_errors', '图5.7 预测类别的 Grad-CAM'),
    ('fig5_8_robustness_curves', '图5.8 三类退化下的准确率'),
    ('fig5_9_calibration_selective', '图5.9 温度缩放与选择性预测'),
    ('fig5_10_hyperparam_sensitivity', '图5.10 标签平滑与宽度倍率敏感性'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/smoke')
    args = parser.parse_args()
    data = load_results(args.results)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch
    import numpy as np
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((font for font in ['SimSun', 'SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC'] if font in fonts), None)
    if chinese is None:
        raise RuntimeError('No Chinese font found. Install SimSun/SimHei or Noto Sans CJK SC.')
    plt.rcParams.update({'font.family': ['Times New Roman', chinese, 'DejaVu Sans'],
        'font.size': 10, 'axes.unicode_minus': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'svg.fonttype': 'none'})
    destination = args.results / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    smoke = data['manifest']['mode'] == 'smoke'
    exported = []
    model_labels={'mlp':'MLP','lenet5':'LeNet5','plain_cnn':'PlainCNN','ds_cnn':'DSCNN',
                  'resnet_light':'ResNetLight','ms_eca_resnet':'MS-ECA-ResNet'}

    def save(fig, number, bottom=0):
        name, caption = FIGURES[number]
        if smoke:
            epochs = data['manifest']['config']['training']['epochs']
            fig.suptitle(f'小规模流程验证 · {epochs} epoch · 不作为正式性能结论', fontsize=11, color='#8b3a3a')
        # Keep lettering readable when the complete figure is printed at 15.4 cm.
        from matplotlib.text import Text
        minimum_pt=8 * fig.get_figwidth() / (15.4/2.54)
        for text in fig.findobj(match=Text):
            text.set_fontsize(max(text.get_fontsize(),minimum_pt))
        fig.tight_layout(rect=(0, bottom, 1, 0.94) if smoke else (0, bottom, 1, 1))
        png = destination / (name + '.png')
        fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig(destination / (name + '.svg'), bbox_inches='tight', facecolor='white')
        from PIL import Image
        with Image.open(png) as image:
            dpi, size = image.info.get('dpi'), image.size
        if dpi is None or any(abs(value - 300) > 1 for value in dpi):
            raise RuntimeError(f'Invalid DPI: {png}')
        exported.append({'file': png.name, 'caption': caption, 'dpi': dpi, 'pixels': size, 'sha256': file_digest(png)})
        plt.close(fig)

    benchmark = data['benchmark']
    names = list(benchmark)
    colors = dict(zip(names, plt.get_cmap('tab10').colors))
    def box(ax, xy, text, width=0.14, height=0.24):
        x, y = xy
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.004',
                                  facecolor='#edf3f7', edgecolor='#315775'))
        ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=9)
    def arrow(ax, start, end):
        ax.annotate('', xy=end, xytext=start, arrowprops={'arrowstyle': '->', 'color': '#315775'})

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    labels = ['输入\n1×28×28', 'Stem\n3×3 / 32', 'Stage 1\n64×14×14', 'Stage 2\n128×7×7', 'Stage 3\n128×7×7', 'GAP + Dropout\nLinear → 10']
    for i, label in enumerate(labels):
        x = 0.015 + i * 0.165
        box(ax, (x, 0.52), label)
        if i < 5:
            arrow(ax, (x + 0.14, 0.64), (x + 0.165, 0.64))
    ax.text(0.5, 0.28, '各 Stage：MS-DW → PW → MS-DW → PW → ECA → 残差相加 → SiLU', ha='center')
    ax.text(0.5, 0.10, '默认宽度 α=1；温度 T 仅在验证集拟合；测试概率 softmax(logits / T)', ha='center')
    save(fig, 0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].axis('off')
    axes[0].text(0.5, 0.9, '多尺度分支（实际实现）', ha='center', weight='bold')
    for y, label in [(0.72, '输入 → DW 3×3, d=1 → BN'), (0.55, '输入 → DW 3×3, d=2 → BN'),
                     (0.36, '两路相加 → SiLU → PW 1×1'), (0.12, 'ECA：GAP → Conv1d → Sigmoid → 通道乘权')]:
        axes[0].text(0.5, y, label, ha='center', va='center')
    for name, item in data['interpretability']['eca'].items():
        mean, std = np.asarray(item['mean']), np.asarray(item['std'])
        axes[1].plot(mean, label=name)
        axes[1].fill_between(np.arange(len(mean)), mean-std, mean+std, alpha=0.15)
    axes[1].set(xlabel='通道索引', ylabel='ECA 权重', title='配对测试样本均值 ± 标准差')
    axes[1].legend(); save(fig, 1)

    fig, axes = plt.subplots(4, 10, figsize=(12, 5.3))
    kinds = ['clean', 'gaussian_noise', 'occlusion', 'brightness_contrast']
    for col, sample in enumerate(data['interpretability']['dataset_samples']):
        for row, kind in enumerate(kinds):
            value = sample['images'][kind]
            axes[row, col].imshow(value if kind == 'clean' else value['image'], cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(str(sample['label']))
            if col == 0:
                label = ['原图', '高斯 σ', '遮挡比例', '亮度偏移'][row]
                axes[row, col].set_ylabel(label + ('' if row == 0 else f"\n{value['severity']:g}"), fontsize=8, rotation=0, ha='right', va='center')
    fig.text(0.5, 0.005, '类别 0–9：T恤、长裤、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包袋、短靴', ha='center', fontsize=9)
    save(fig, 2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for name, item in benchmark.items():
        history = item['history']; epochs = np.arange(1, len(history['train_loss'])+1)
        axes[0].plot(epochs, history['train_loss'], '.-', label=model_labels[name], color=colors[name])
        axes[1].plot(epochs, np.asarray(history['val_acc'])*100, '.-', label=model_labels[name], color=colors[name])
    axes[0].set(xlabel='Epoch', ylabel='训练损失'); axes[1].set(xlabel='Epoch', ylabel='验证准确率 / %')
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(epochs) == 1:
            ax.set_xticks([1]); ax.set_xlim(.5,1.5)
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',ncol=3,frameon=False,fontsize=10)
    save(fig, 3,bottom=.22)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    rows = list(benchmark.values())
    for ax, cost, xlabel, scale in zip(axes, ['params', 'latency_b1_ms'], ['参数量 / 千', 'CPU 单样本延迟 / ms'], [1000, 1]):
        for name, item in benchmark.items():
            ax.scatter(item[cost]/scale, item['accuracy']*100, s=55+20*np.log10(max(1,item['macs'])), color=colors[name], label=model_labels[name])
        front = sorted(pareto_indices(rows, cost), key=lambda i: rows[i][cost])
        ax.plot([rows[i][cost]/scale for i in front], [rows[i]['accuracy']*100 for i in front], '--', color='gray', lw=1)
        ax.set(xlabel=xlabel, ylabel='测试准确率 / %')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,.04),ncol=3,frameon=False,fontsize=10)
    fig.text(.5, .005, '气泡面积随 log10(MACs) 增大；虚线连接非支配点', ha='center', fontsize=9)
    save(fig, 4, bottom=.27)

    matrix = np.asarray(benchmark['ms_eca_resnet']['confusion_matrix'])
    normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
    for row in range(10):
        for col in range(10):
            ax.text(col, row, f'{normalized[row,col]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if normalized[row,col] > .5 else 'black')
    labels = data['interpretability']['class_names']
    ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels, xlabel='预测类别', ylabel='真实类别')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right'); fig.colorbar(im, ax=ax, label='按真实类别归一化')
    save(fig, 5)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    items = data['ablation']; labels = ['完整模型','关闭多尺度','关闭ECA','关闭残差','关闭平滑与增强']; pos = np.arange(len(labels))
    for ax, metric, label, scale in zip(axes, ['accuracy','params'], ['测试准确率 / %', '参数量 / 千'], [100, .001]):
        values = [v[metric]*scale for v in items.values()]
        bars = ax.barh(pos, values, color='#477b9d')
        ax.bar_label(bars, fmt='%.2f' if metric == 'accuracy' else '%.1f', padding=3)
        ax.set_xlim(0, max(values)*1.16)
        ax.set(yticks=pos, yticklabels=labels, xlabel=label); ax.invert_yaxis()
    save(fig, 6)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, embedding) in zip(axes, data['interpretability']['embeddings'].items()):
        coords = np.asarray(embedding['coords'])
        ax.scatter(coords[:,0], coords[:,1], c=embedding['labels'], cmap='tab10', vmin=-.5, vmax=9.5, s=10, alpha=.75)
        ax.set(title=f"{model_labels.get(name,'原始像素')}\nsilhouette={embedding['silhouette_score']:.3f}", xticks=[], yticks=[])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', linestyle='', color=plt.get_cmap('tab10')(i),
                      label=f'{i}: {label}', markersize=5)
               for i,label in enumerate(data['interpretability']['class_names'])]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8)
    save(fig, 7, bottom=.22)

    cams = data['interpretability']['gradcam']
    fig, axes = plt.subplots(2, max(1,len(cams)), figsize=(max(6,len(cams)*1.8), 4), squeeze=False)
    if not cams:
        for ax in axes.flat:
            ax.axis('off')
        axes[0,0].text(.5,.5,'无可用样本',ha='center')
    for i, item in enumerate(cams):
        axes[0,i].imshow(item['image'], cmap='gray'); axes[1,i].imshow(item['image'], cmap='gray')
        axes[1,i].imshow(item['heatmap'], cmap='jet', vmin=0, vmax=1, alpha=.5)
        axes[0,i].set_title(f"{item['outcome']} #{item['test_index']}\n真值 {item['target']} / 预测 {item['prediction']}", fontsize=9)
        axes[0,i].axis('off'); axes[1,i].axis('off')
    save(fig, 8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2))
    for ax, kind, label in zip(axes, kinds[1:], ['高斯噪声 σ', '遮挡面积比例', '亮度偏移\n（含对比度变化）']):
        for name in names:
            rows = [r for r in data['robustness'] if r['model'] == name and r['corruption'] == kind]
            rows.append({'severity': 0, 'accuracy': benchmark[name]['accuracy']}); rows.sort(key=lambda r:r['severity'])
            ax.plot([r['severity'] for r in rows], [r['accuracy']*100 for r in rows], '.-', label=model_labels[name], color=colors[name])
        ax.set(xlabel=label, ylabel='测试准确率 / %')
    handles,legend_labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',ncol=3,frameon=False,fontsize=10)
    save(fig, 9,bottom=.25)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    calibration = data['calibration']['ms_eca_resnet']
    for phase, label in [('before','校准前'), ('after','校准后')]:
        stats = calibration[phase]; mask = np.asarray(stats['bin_counts']) > 0
        axes[0].plot(np.asarray(stats['bin_confs'])[mask], np.asarray(stats['bin_accs'])[mask], 'o-', label=f"{label}: ECE={stats['ece']:.3f}")
    axes[0].plot([0,1],[0,1], '--', color='gray'); axes[0].set(xlabel='分箱平均置信度', ylabel='分箱准确率', xlim=(0,1), ylim=(0,1)); axes[0].legend()
    for name in names:
        curve = data['calibration'][name]['selective_curve']
        axes[1].plot([p.get('actual_coverage',p['coverage']) for p in curve], [p['risk'] for p in curve], '.-', label=model_labels[name])
    axes[1].set(xlabel='测试样本覆盖率（按置信度排序）', ylabel='错误率')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',ncol=3,frameon=False,fontsize=10)
    save(fig, 10,bottom=.22)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, prefix, label in zip(axes, ['label_smoothing_', 'width_mult_'], ['标签平滑 ε', '通道宽度倍率 α']):
        rows = sorted([(float(k.removeprefix(prefix)), v) for k,v in data['sensitivity'].items() if k.startswith(prefix)])
        ax.plot([x for x,_ in rows], [r['accuracy']*100 for _,r in rows], 'o-', label='测试准确率')
        ax.plot([x for x,_ in rows], [r['validation_accuracy']*100 for _,r in rows], 's--', label='验证准确率')
        ax.set(xlabel=label, ylabel='准确率 / %', xticks=[x for x,_ in rows]); ax.legend()
    save(fig, 11)
    write_json(destination / 'manifest.json', {'run_id': data['manifest']['run_id'], 'mode': data['manifest']['mode'],
                'chinese_font': chinese, 'source_sha256': file_digest(__file__), 'figures': exported})
    print(f'Generated {len(exported)} PNG/SVG pairs in {destination}')


if __name__ == '__main__':
    main()
