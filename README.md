# 面向边缘视觉分拣的轻量化多尺度注意力残差神经网络（MS-ECA-ResNet）

《智能信息处理》课程实验与合作研究项目：围绕**人工神经网络的连接主义表达建模与学习**方向，基于 Fashion-MNIST 及多维度工业退化场景，设计融合多尺度深度可分离卷积、无降维高效通道注意力（ECA）、残差恒等映射与温度缩放置信度校准的轻量化视觉分类框架。

## 团队分工与分支架构

本项目采用 3 人并行协作分支策略，详细接口契约与合并指南见 **[docs/INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md)**：

- `chore/project-init`（分支 0）：项目骨架、全局配置 `configs/default.yaml`、团队分工与模块接口对齐文档 `docs/INTERFACE_SPEC.md`。
- `feat/member1-data-baselines`（分支 1）：Fashion-MNIST 双镜像数据管线、工业退化测试集（高斯噪声/遮挡/亮度偏移）、通用训练评估引擎及 5 个对比基线模型（MLP、LeNet-5、Plain-CNN、DS-CNN、ResNet-Light）。
- `feat/member2-core-model`（分支 2）：核心创新模型 `MSECAResNet` 及消融开关、统一模型工厂 `build_model`、温度缩放概率校准与选择性拒识、参数量/MACs/CPU 延迟剖析器、Grad-CAM 与 t-SNE 表征可解释性模块。
- `feat/member3-experiments-report`（分支 3，预留待开发）：全量实验编排脚本、300 DPI 可视化制图与合肥工业大学规范 Word 课程报告构建。

## 环境安装

```bash
pip install -r requirements.txt
```

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```

## 仓库所有者合并流程

分支 0、1、2 均保持独立分支推送，未直接写入 `main`。仓库所有者审核后可按 [docs/INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md) 第四节命令依次 `--no-ff` 合入 `main`，再由成员 3 从 `main` 切出 `feat/member3-experiments-report` 完成实验与报告部分。
