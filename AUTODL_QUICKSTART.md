# AutoDL 快速上手指南 (MultiModal Rail FOD System)

本指南专门针对在 [AutoDL](https://www.autodl.com/) 租用 GPU 实例运行本项目的流程进行说明。

---

## 1. 实例环境选择
在创建实例时，建议选择以下镜像：
- **PyTorch**: 2.0.0 及以上版本
- **Python**: 3.9 及以上版本
- **CUDA**: 11.8 或 12.1

*推荐显卡：RTX 4090 (24GB) 或 RTX 3090 (24GB)*

---

## 2. 环境配置 (SSH 登录后)

进入终端，执行以下命令安装依赖：

```bash
# 升级 pip
python -m pip install --upgrade pip

# 安装基础依赖
pip install -r requirements.txt

# 安装 raillabel (OSDaR23 官方解析库)
pip install git+https://github.com/DSD-DBS/raillabel.git

# 安装 Open3D (如果镜像中没有)
pip install open3d
```

---

## 3. 数据集准备
AutoDL 的 `/root/autodl-tmp` 是高速系统盘，建议将数据存放在此处。

1. **上传数据**：通过 FileZilla 或 AutoDL 自带的网盘功能，将 OSDaR23 数据集上传到 `/root/autodl-tmp/data`。
2. **结构确认**：
   ```text
   /root/autodl-tmp/data/
   └── scene_name/
       ├── calibration.json
       ├── rgb_center/
       ├── lidar/
       └── ..._labels.json
   ```

---

## 4. 运行前验证 (必做)

在开始大规模训练前，请务必执行以下两步验证，以防浪费算力：

### A. 数据流测试
验证 `collate_fn` 和坐标缩放逻辑是否正常：
```bash
python mock_dataset_test.py
```

### B. 标定对齐验证
检查 3D 点云投影到 2D 图像是否对齐（会生成 `alignment_check.png`）：
```bash
# 修改脚本中的 scene_path 为实际路径后运行
python check_alignment.py
```

---

## 5. 开始训练

建议使用 `tmux` 或 `screen` 开启后台会话，防止网络掉线中断训练。

```bash
# 使用 4090 (24G) 的推荐配置
python train.py \
    --data_root /root/autodl-tmp/data \
    --batch_size 16 \
    --save_dir /root/autodl-tmp/outputs \
    --log_level INFO
```

### 💡 调优建议：
- **显存充足**：如果运行稳定，可将 `batch_size` 尝试加到 24。
- **训练加速**：代码已内置 `num_workers` 自动检测，在 Linux 下会默认开启多进程读取。
- **监控 Loss**：查看 `/root/autodl-tmp/outputs/visualizations/loss_curves.png` 观察收敛情况。

---

## 6. 模型推理与评估

训练完成后，使用最优模型进行推理：

```bash
python inference.py \
    --model_path /root/autodl-tmp/outputs/checkpoints/best_model.pth \
    --input_dir /root/autodl-tmp/data/test_scene \
    --visualize
```

---

## ❓ 常见问题
1. **安装失败**：如果 `pip install` 极慢，请更换国内源（AutoDL 默认通常已换源）。
2. **显存溢出**：如果报错 `CUDA out of memory`，请在 `config.py` 中减小 `batch_size`。
3. **路径错误**：请确保 `--data_root` 参数指向的是绝对路径。
