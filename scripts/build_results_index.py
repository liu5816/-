"""Create a portable results browser; it is not the course report."""
import argparse
from html import escape
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.experiment_io import ROOT,load_results,read_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    args=parser.parse_args(); data=load_results(args.results)
    m=data['manifest']; check=read_json(args.results/'metrics/verification.json')
    if check['status']!='passed' or check['run_id']!=m['run_id']:
        raise ValueError('Verified results required')
    figures=read_json(args.results/'figures/manifest.json')['figures']
    counts=m['sample_counts']; epochs=m['config']['training']['epochs']
    intro=f"{m['mode']}模式；训练/验证/测试：{counts['train']:,}/{counts['val']:,}/{counts['test']:,}；每个条件{epochs}轮；随机种子{m['config']['seed']}。"
    table=''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in [name,f"{r['accuracy']*100:.2f}",f"{r['macro_f1']:.4f}",f"{r['params']:,}",f"{r['macs']/1e6:.3f}",f"{r['latency_b1_ms']:.3f}"] )+'</tr>' for name,r in data['benchmark'].items())
    sections=''.join(f'<section id="{Path(f["file"]).stem}"><h2>{escape(f["caption"])}</h2><p><a href="figures/{f["file"]}" download>300 DPI PNG</a> · <a href="figures/{Path(f["file"]).with_suffix(".svg")}" download>矢量 SVG</a></p><img loading="lazy" src="figures/{f["file"]}" alt="{escape(f["caption"])}"></section>' for f in figures)
    tables=''.join(f'<li><a href="tables/{p.name}">{p.name}</a></li>' for p in sorted((args.results/'tables').glob('*.csv')))
    sessions=m.get('execution_sessions',[])
    environment_note='训练中断后进行了Python补丁版本切换；各阶段环境与源码摘要见run_manifest.json中的execution_sessions。' if sessions else '完整环境与源码摘要见run_manifest.json。'
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>分支3实验结果</title><style>body{{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#172b3a;background:#fafbfc}}h1,h2{{line-height:1.3}}section{{margin:36px 0;padding:24px;background:white;border:1px solid #d8e1e8;border-radius:8px}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:10px;border-bottom:1px solid #ccd5df;text-align:right}}th:first-child,td:first-child{{text-align:left}}a{{color:#175c93}}code{{overflow-wrap:anywhere}}nav a{{display:inline-block;margin-right:20px}}</style><h1>分支3实验结果</h1><p>{intro}</p><p>已完成{m['unique_training_runs']}个训练条件、{check['robustness_conditions']}组退化评估、{check['calibration_models']}个模型校准和12组图表。数值核验通过。</p><nav><a href="metrics/run_manifest.json">运行清单</a><a href="metrics/verification.json">核验记录</a><a href="#tables">CSV表格</a></nav><p>{environment_note}</p><p>单随机种子结果；CPU延迟不包含预处理、I/O和实际分拣执行时间。合成退化不代表现场部署验证。</p><h2>六模型对比</h2><table><tr><th>模型</th><th>Accuracy / %</th><th>Macro-F1</th><th>参数量</th><th>MACs / M</th><th>CPU延迟 / ms</th></tr>{table}</table><h2 id="tables">数据表</h2><ul>{tables}</ul>{sections}<p>运行标识：<code>{m['run_id']}</code></p></html>'''
    (args.results/'index.html').write_text(html,encoding='utf-8')
    print(f'Created {args.results / "index.html"}')

if __name__=='__main__': main()
