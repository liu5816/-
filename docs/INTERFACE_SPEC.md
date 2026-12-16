# 《智能信息处理》课程项目：三人团队分工与模块接口对齐规范（Interface Spec v1.0）

- **项目课题**：面向边缘视觉分拣的轻量化多尺度注意力残差神经网络（MS-ECA-ResNet）表达建模与鲁棒预测研究
- **目标仓库**：`https://github.com/liu5816/-.git`
- **分支模型**：基础骨架分支 `chore/project-init` + 3 条成员特性分支（由仓库所有者审阅后使用 `--no-ff` 合入 `main`）

---

## 一、分支状态与分工总览

| 分支编号 | 分支名 | 负责模块与交付内容 | 当前状态 | 负责课程报告章节 |
| :--- | :--- | :--- | :--- | :--- |
| 分支 0 | `chore/project-init` | 项目目录骨架、`configs/default.yaml`、`src/utils/config.py`、`requirements.txt`、`README.md`、本接口规范文档 `docs/INTERFACE_SPEC.md` | 已就绪（待合并入 `main`） | 公共规范与项目总览 |
| 分支 1 | `feat/member1-data-baselines` | 数据加载与双镜像兜底、3 类工业退化测试集、通用训练/评估引擎、5 个经典基线模型、单元测试 | 已就绪（待合并入 `main`） | 第 1 章 绪论、第 2 章 研究现状、第 5.1–5.3 节 |
| 分支 2 | `feat/member2-core-model` | 核心创新架构 `MSECAResNet` 及消融开关、统一模型工厂 `build_model`、温度缩放置信度校准与分拣拒识、复杂度/CPU 延迟测速、Grad-CAM 与 t-SNE 特征提取、单元测试 | 已就绪（待合并入 `main`） | 第 3 章 总体框架、第 4 章 执行细节与算法设计 |
| 分支 3 | `feat/member3-experiments-report` | 全量实验主控脚本 `scripts/run_all_experiments.py`、300 DPI 可视化制图 `scripts/generate_figures.py`、合工大规范 Word 报告构建 `scripts/build_report.py` 及最终报告文档 | **预留给其他成员开发** | 第 5.4–5.8 节实验分析、第 6 章 总结、参考文献与附录 |

---

## 二、目录归属防冲突约定

为了确保仓库所有者合入分支 0、1、2 时**零合并冲突**，各分支修改的文件路径严格正交：

- **分支 0（`chore/project-init`）**：`.gitignore`, `README.md`, `requirements.txt`, `configs/default.yaml`, `docs/INTERFACE_SPEC.md`, `src/utils/config.py`, 各包空 `__init__.py`
- **分支 1（`feat/member1-data-baselines`）**：
  - `src/utils/seed.py`
  - `src/utils/metrics.py`
  - `src/data/dataset.py`
  - `src/data/corruptions.py`
  - `src/engine/trainer.py`
  - `src/models/baselines.py`
  - `tests/test_data_and_baselines.py`
- **分支 2（`feat/member2-core-model`）**：
  - `src/models/ms_eca_resnet.py`
  - `src/models/__init__.py`（提供统一模型注册工厂 `build_model`）
  - `src/engine/calibration.py`
  - `src/utils/complexity.py`
  - `src/analysis/interpretability.py`
  - `tests/test_core_model.py`
- **分支 3（`feat/member3-experiments-report`）**：
  - `scripts/run_all_experiments.py`
  - `scripts/generate_figures.py`
  - `scripts/build_report.py`
  - `docs/report.md`
  - `results/metrics/*.json`, `results/tables/*.csv`, `results/figures/*.png`
  - `report/《智能信息处理》课程报告.docx`

---

## 三、模块间严格接口契约（供分支 3 直接调用）

### 1. 公共配置与随机种子

```python
from src.utils.config import load_config
from src.utils.seed import set_seed

cfg = load_config("configs/default.yaml")
set_seed(cfg["seed"])
```

### 2. 数据加载与工业退化测试集（分支 1 提供）

```python
from src.data.dataset import CLASS_NAMES, CLASS_NAMES_ZH, get_dataloaders
from src.data.corruptions import get_corrupted_test_loader

# 返回 (train_loader, val_loader, test_loader)
# 图像张量: (B, 1, 28, 28), float32, mean=0.2860, std=0.3530
# 标签张量: (B,), int64, 取值 0..9
train_loader, val_loader, test_loader = get_dataloaders(cfg, use_aug=True)

# 构造 3 类现实边缘退化测试集（确定性随机种子，跨模型公平对比）
# corruption_type 固定可选: "gaussian_noise" | "occlusion" | "brightness_contrast"
noisy_loader = get_corrupted_test_loader(
    corruption_type="gaussian_noise",
    severity=0.20,
    cfg=cfg,
)
```

- `CLASS_NAMES`: 长度 10 的英文类别名列表（`T-shirt/top` ~ `Ankle boot`）
- `CLASS_NAMES_ZH`: 长度 10 的中文类别名列表（`T恤/上衣` ~ `短靴`）

### 3. 统一模型注册工厂与标准模型接口（分支 1 & 分支 2 提供）

所有 6 个模型均通过 `build_model` 统一创建：

```python
from src.models import build_model, list_available_models

print(list_available_models())
# ['mlp', 'lenet5', 'plain_cnn', 'ds_cnn', 'resnet_light', 'ms_eca_resnet']

# 创建基线模型
mlp = build_model("mlp", num_classes=10)
resnet_light = build_model("resnet_light", num_classes=10)

# 创建完整核心模型 MS-ECA-ResNet
core_model = build_model(
    "ms_eca_resnet",
    num_classes=10,
    width_mult=1.0,
    dropout=0.2,
    use_multiscale=True,
    use_eca=True,
    use_residual=True,
)

# 创建消融变体（例如移除 ECA 或移除多尺度分支）
ablation_no_eca = build_model("ms_eca_resnet", use_eca=False)
ablation_no_ms = build_model("ms_eca_resnet", use_multiscale=False)
ablation_no_res = build_model("ms_eca_resnet", use_residual=False)
```

每个模型严格实现 3 个方法：
- `model(x) -> Tensor`: 输入 `(B, 1, 28, 28)`，输出未归一化 `logits (B, 10)`。
- `model.extract_features(x) -> Tensor`: 输出分类头前的分布式语义嵌入向量 `(B, D)`。
- `model.get_cam_target_layer() -> Optional[nn.Module]`: 返回最后一层空间卷积层（`BaselineMLP` 返回 `None`）。

### 4. 统一训练与评估引擎（分支 1 提供）

```python
import torch
from src.engine.trainer import train_model, evaluate_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_res = train_model(
    model=core_model,
    train_loader=train_loader,
    val_loader=val_loader,
    cfg=cfg,
    save_path="checkpoints/ms_eca_resnet.pt",
    device=device,
    label_smoothing=0.1,  # 消融实验可设为 0.0
)
# train_res 字段:
# {
#   "history": {"train_loss": [...], "train_acc": [...], "val_loss": [...], "val_acc": [...], "lr": [...]},
#   "best_val_acc": float,
#   "best_epoch": int,
#   "train_time_sec": float,
#   "ckpt_path": str,
# }

eval_res = evaluate_model(core_model, test_loader, device=device)
# eval_res 字段:
# {
#   "accuracy": float,
#   "macro_f1": float,
#   "macro_precision": float,
#   "macro_recall": float,
#   "per_class_f1": list[float],          # 长度 10
#   "per_class_precision": list[float],   # 长度 10
#   "per_class_recall": list[float],      # 长度 10
#   "confusion_matrix": list[list[int]],  # 10x10
#   "logits": np.ndarray,                 # (N, 10)
#   "targets": np.ndarray,                # (N,)
# }
```

### 5. 温度缩放置信度校准、复杂度测速与可解释性（分支 2 提供）

```python
from src.engine.calibration import (
    TemperatureScaler,
    softmax_numpy,
    compute_ece,
    evaluate_selective_prediction,
)
from src.utils.complexity import profile_model
from src.analysis.interpretability import GradCAM, extract_embeddings, compute_tsne

# 1) 置信度校准与拒识分析
val_eval = evaluate_model(core_model, val_loader, device=device)
test_eval = evaluate_model(core_model, test_loader, device=device)

uncal_probs = softmax_numpy(test_eval["logits"])
uncal_stats = compute_ece(uncal_probs, test_eval["targets"], n_bins=15)

scaler = TemperatureScaler()
best_temp = scaler.fit(val_eval["logits"], val_eval["targets"])
cal_probs = scaler.predict_proba(test_eval["logits"])
cal_stats = compute_ece(cal_probs, test_eval["targets"], n_bins=15)

# uncal_stats / cal_stats 字段:
# {"ece": float, "nll": float, "brier": float, "bin_accs": [...], "bin_confs": [...], "bin_counts": [...]}

selective_curve = evaluate_selective_prediction(
    cal_probs,
    test_eval["targets"],
    coverages=cfg["calibration"]["coverages"],
)
# selective_curve 每项字段:
# {"coverage": float, "actual_coverage": float, "threshold": float, "selective_acc": float, "risk": float}

# 2) 模型参数量、理论 MACs 与 CPU 实时延迟测速
perf = profile_model(core_model, input_size=(1, 1, 28, 28), batch_size=64, runs=30)
# perf 字段:
# {"params": int, "macs": int, "flops": int, "model_size_mb": float,
#  "latency_b1_ms": float, "latency_b1_std": float, "latency_b64_ms": float, "fps_b64": float}

# 3) Grad-CAM 与 t-SNE 特征表征分析
cam = GradCAM(core_model, core_model.get_cam_target_layer())
heatmap = cam.generate(sample_tensor_1x1x28x28, target_class=None)  # np.ndarray (28, 28) in [0, 1]

embeddings, labels = extract_embeddings(core_model, test_loader, device=device, max_samples=2000)
tsne_res = compute_tsne(embeddings, labels, random_state=cfg["seed"])
# tsne_res 字段: {"coords": np.ndarray (M, 2), "labels": np.ndarray (M,), "silhouette_score": float}
```

### 6. 建议分支 3 落盘的实验 JSON Schema

建议成员 3 在 `scripts/run_all_experiments.py` 中将结果保存至 `results/metrics/` 下，供 `generate_figures.py` 与 `build_report.py` 解耦读取：
- `results/metrics/benchmark_summary.json`（6 个对比模型指标、训练历史、混淆矩阵、复杂度与延迟）
- `results/metrics/ablation_summary.json`（完整模型与 4 个消融变体指标对比）
- `results/metrics/robustness_summary.json`（3 类退化在各强度下各模型准确率）
- `results/metrics/calibration_summary.json`（校准前后 ECE/NLL/Brier、分箱统计与 Risk-Coverage 曲线）
- `results/metrics/sensitivity_summary.json`（`label_smoothing` 与 `width_mult` 敏感性分析）
- `results/metrics/interpretability_summary.json`（t-SNE 坐标、轮廓系数、代表性样本 Grad-CAM 与 ECA 通道权重）

---

## 四、仓库所有者合并指南与分支 3 启动步骤

### 1. 仓库所有者合并分支 0、1、2 到 `main`

当前分支 0、1、2 均未推送至 `main`，仓库所有者审核无误后可按以下顺序无冲突合并：

```bash
git fetch origin
git checkout -b main origin/chore/project-init
git merge --no-ff origin/feat/member1-data-baselines -m "merge: integrate member1 data pipeline & baseline models"
git merge --no-ff origin/feat/member2-core-model -m "merge: integrate member2 MS-ECA-ResNet, calibration & interpretability"
python -m unittest discover -s tests -v
git push -u origin main
```

### 2. 成员 3 创建分支 3 并启动开发

待仓库所有者将分支 0、1、2 合入 `main` 后，成员 3 执行：

```bash
git fetch origin
git checkout -b feat/member3-experiments-report origin/main
# 确认分支 1 和分支 2 单元测试均通过
python -m unittest discover -s tests -v
```

随后按接口规范开发 `scripts/run_all_experiments.py`、`scripts/generate_figures.py`、`scripts/build_report.py` 与课程报告即可。
