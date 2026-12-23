# 分支3实验运行与交接说明

当前优先范围为：全量实验、JSON/CSV归档、12组300 DPI PNG/SVG图表。课程报告暂缓；report目录内的排版预检文件不属于本轮正式交付。

## 开发位置

开发副本：E:/D盘迁移/branch3-experiments-report；分支：feat/member3-experiments-report。基于成员1分支整合成员2分支，成员1、2的src源码未修改。原项目E:/智能信息处理报告/Project/-未改动。本轮实验代码、结果与图表已提交至该分支并推送远程，报告相关文件不在本轮提交范围。

## 完整实验

在仓库根目录运行。本机启动器使用任务专用CUDA与科学计算依赖目录，并设置4个CPU线程。

```powershell
.\scripts\python_local.ps1 scripts/test_local.py
.\scripts\python_local.ps1 -u scripts/run_all_experiments.py --mode full --experiment-config configs/experiments_cuda.yaml
.\scripts\finalize_experiments.ps1 -Results results
```

使用54,000个训练样本、6,000个验证样本及10,000个独立测试样本，随机种子42，每个条件训练15轮。6个模型、4个新增消融条件及去重后的敏感性条件共16次训练。退化测试为6模型×13条件，共78组。主配置保持不变，所有模型共享优化器和训练预算。

CUDA用于训练，CPU用于延迟和吞吐测量；CPU机器可使用configs/experiments.yaml。其他机器按照requirements.txt配置环境，调用标准python入口即可，本地PowerShell启动器不作为跨机器环境路径。

普通中断可追加--resume。只有配置、代码、数据、环境以及检查点和数组摘要匹配的完整条件才复用；未完成条件从第1轮重新训练。

本次宿主环境曾从Python 3.12.16切换至3.12.14，GPU、所有计算库版本、数据与模型/训练代码均相同。经兼容性检查后，用以下命令继续，原始运行清单保留，新增执行环境写入execution_sessions，新增训练记录保存execution_session_id。不把不同环境伪记为同一次进程。

```powershell
.\scripts\python_local.ps1 -u scripts/run_all_experiments.py --mode full --experiment-config configs/experiments_cuda.yaml --resume --allow-python-patch-resume
```

该选项不接受Python主/次版本、计算库、硬件、模型/训练代码或配置变化。仅认可已审查的编排元数据升级；其他变化使用新输出目录。当前缓存也绑定Git提交版本，完成提交后不应把不同HEAD的工作区当作原运行直接恢复。

## 结果阅读与核验

- results/index.html：完整结果索引、六模型对比、CSV下载与12组图像。
- results/metrics/*_summary.json：基线、消融、敏感性、退化、校准及可解释性六类结果，统一封装为{schema_version, run_id, mode, data}。
- results/tables/*.csv：6张UTF-8 BOM表格，可直接用Excel读取。
- results/figures/：12张300 DPI PNG及对应SVG；manifest记录DPI、尺寸和SHA-256。
- results/metrics/trials/：16个完整训练记录；results/arrays/保留验证/测试logits及标签，results/checkpoints/保留验证最优权重。
- results/metrics/run_manifest.json和splits.json：配置、环境、源码/数据摘要、运行状态、原始样本索引与类别计数。
- results/metrics/verification.json：从logits独立重算Accuracy、Macro-F1及混淆矩阵，检查文件摘要、数据划分和图像完整性。

只有运行状态为completed且各文件run_id一致时，绘图与核验程序才读取结果。图表、CSV和说明依据实测数据生成，不手填性能。finalize_experiments.ps1 -WaitForTraining可在训练完成后自动生成与核验前三项，不构建报告。

```powershell
.\scripts\python_local.ps1 scripts/generate_figures.py --results results
.\scripts\python_local.ps1 scripts/verify_results.py --results results
.\scripts\python_local.ps1 scripts/build_results_index.py --results results
```

## 解释范围

温度与接受阈值仅在验证集拟合，固定阈值再应用于测试集。相同置信度样本整体处理，目标不可达及零接受样本明确记录；测试风险—覆盖率曲线是描述性结果，不用于选择部署阈值。验证NLL下降不等于测试ECE必然下降。

多尺度模块为普通与膨胀3×3深度卷积相加。MACs只计卷积和线性层，不包括归一化、激活、池化等算子。CPU测速不含预处理、I/O和部署调度。t-SNE使用同一批配对样本，轮廓系数在原特征空间计算。关闭标签平滑与增强属于联合消融，不能归因于单一因素。

实验仅含单个随机种子，不能给出跨种子统计显著性结论；合成退化不能直接代表现场部署表现。训练耗时、参数量、理论运算量与实测延迟应分别解释。

## 小规模记录

results/smoke保留1000/200/200个真实样本、1轮训练的完整验证结果，只检验流程。历史中间目录smoke-initial和smoke-before-cache-binding不作为正式结果引用。最终交付只引用results根目录下完成且通过核验的全量结果。
