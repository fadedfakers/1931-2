# MultiModal Rail FOD System (多模态铁路障碍物检测与分割系统)

本项目是一个专门针对铁路环境设计的实时多模态感知系统。基于 **OSDaR23 (Open Sensor Data for Rail 2023)** 数据集，整合了 RGB、红外、LiDAR 和毫米波雷达数据，旨在实现高精度的障碍物检测、轨道分割以及侵入判定。

---

## 🌟 核心特性

### 1. 深度融合架构
- **可学习小波变换 (Learnable Wavelet Transform)**：使用可学习的滤波器替代传统小波，在频率域保留更多边缘细节。
- **多尺度特征提取**：分辨率保持在 32x32，兼顾计算效率与小目标识别能力。
- **跨模态注意力融合 (Cross-Attention Fusion)**：支持伯努利掩码（Bernoulli Mask）增强系统鲁棒性。

### 2. 铁路专用算法
- **坐标缩放自动适配**：内置自动计算原始分辨率到模型分辨率（256x256）的缩放因子，确保标注框与图像严丝合缝。
- **BEV 投影优化**：使用矢量化 PyTorch 操作实现 3D 点云到 BEV 的实时投影，带有点位边界保护逻辑。
- **实时侵入检测**：结合语义分割与检测框，使用 `Shapely` 进行几何运算实现智能入侵报警。

---

## 📁 项目结构

```text
check_dataset/
├── config.py                # 全局配置中心
├── dataset.py               # 数据加载器 (含坐标缩放、Projector 初始化)
├── train.py                 # 训练管线 (含 AMP、混合损失监控)
├── evaluate.py              # 评估脚本 (mAP, AP_small)
├── inference.py             # 推理脚本 (入侵检测、可视化)
├── check_alignment.py       # 标定对齐验证脚本 (3D-2D 投影检查)
├── mock_dataset_test.py     # 离线数据流测试脚本
├── models/                  # 模型组件 (Wavelet, Extractor, Fusion, Head)
├── data_processing/         # 投影与预处理
├── utils/                   # 工具类
│   ├── label_encoder.py     # Anchor 匹配与编码
│   ├── post_process.py      # NMS 与解码逻辑
│   ├── detection_metrics.py # 检测指标计算
│   └── visualization.py     # Loss 曲线绘制
└── requirements.txt         # 环境依赖
```

---

## 🛠️ 环境准备

建议使用 Python 3.9+ 和 CUDA 11.8+。

```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装 raillabel (OSDaR23 数据集官方解析库)
pip install git+https://github.com/DSD-DBS/raillabel.git
```

---

## 🚀 快速开始

### 1. 标定对齐验证 (重要)
在正式训练前，运行以下脚本验证点云与图像是否对齐：
```bash
python check_alignment.py
```
*生成的 `alignment_check.png` 中，绿点应与图像物体边缘吻合。*

### 2. 模型训练
```bash
python train.py --data_root ./data --batch_size 4 --save_dir ./outputs
```

### 3. 入侵检测推理
```bash
python inference.py --model_path ./outputs/best_model.pth --input_dir ./data/test_scene --visualize
```

---

## 📊 评估指标
- **mAP**: 多类别检测平均精度。
- **AP_small**: 针对远端细小障碍物的专项评估。
- **mIoU**: 轨道区域分割精度。
- **Intrusion Sensitivity**: 入侵检测的灵敏度。

---

## 📝 引用与说明
数据集: [OSDaR23 - Open Sensor Data for Rail](https://github.com/DSD-DBS/osdar23)
算法架构: 融合可学习小波变换与跨模态注意力机制。
```bibtex
@article{rail_fod_2026,
    title={Multimodal Rail Foreign Object Detection with Learnable Wavelets},
    year={2026}
}
```
