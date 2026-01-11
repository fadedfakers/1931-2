# 检测可视化工具
# 用于生成Grad-CAM和不确定性可视化

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Optional, Tuple
import os
from utils.gradcam import GradCAM, save_gradcam_visualization

def visualize_uncertainty(uncertainty: torch.Tensor,
                          predictions: torch.Tensor,
                          save_path: str,
                          threshold: float = 0.5):
    """
    可视化不确定性
    Args:
        uncertainty: [B] 不确定性值
        predictions: [B, num_classes] 预测概率
        save_path: 保存路径
        threshold: 不确定性阈值（高于此值需要人工检测）
    """
    uncertainty_np = uncertainty.cpu().numpy() if isinstance(uncertainty, torch.Tensor) else uncertainty
    predictions_np = predictions.cpu().numpy() if isinstance(predictions, torch.Tensor) else predictions
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 不确定性分布直方图
    axes[0].hist(uncertainty_np, bins=50, alpha=0.7, edgecolor='black')
    axes[0].axvline(threshold, color='r', linestyle='--', label=f'阈值={threshold}')
    axes[0].set_xlabel('不确定性')
    axes[0].set_ylabel('样本数')
    axes[0].set_title('不确定性分布')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 不确定性与置信度的关系
    if predictions_np.ndim == 2:
        max_probs = np.max(predictions_np, axis=1)
    else:
        max_probs = predictions_np
    
    axes[1].scatter(max_probs, uncertainty_np, alpha=0.5)
    axes[1].axhline(threshold, color='r', linestyle='--', label=f'阈值={threshold}')
    axes[1].set_xlabel('最大预测概率（置信度）')
    axes[1].set_ylabel('不确定性')
    axes[1].set_title('置信度 vs 不确定性')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 标记需要人工检测的样本
    high_uncertainty = uncertainty_np > threshold
    if high_uncertainty.sum() > 0:
        axes[1].scatter(max_probs[high_uncertainty], 
                       uncertainty_np[high_uncertainty],
                       color='red', marker='x', s=100, label='需人工检测')
        axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 统计信息
    stats = {
        'mean_uncertainty': float(np.mean(uncertainty_np)),
        'std_uncertainty': float(np.std(uncertainty_np)),
        'max_uncertainty': float(np.max(uncertainty_np)),
        'min_uncertainty': float(np.min(uncertainty_np)),
        'high_uncertainty_count': int(high_uncertainty.sum()),
        'high_uncertainty_ratio': float(high_uncertainty.sum() / len(uncertainty_np))
    }
    
    return stats


def save_detection_visualization(model: torch.nn.Module,
                                 multimodal_data: Dict[str, torch.Tensor],
                                 outputs: Dict[str, torch.Tensor],
                                 save_dir: str,
                                 epoch: int,
                                 batch_idx: int = 0):
    """
    保存检测可视化（Grad-CAM + 不确定性）
    Args:
        model: 模型
        multimodal_data: 多模态输入数据
        outputs: 模型输出
        save_dir: 保存目录
        epoch: 当前epoch
        batch_idx: 批次索引
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Grad-CAM可视化
    try:
        gradcam = GradCAM(model, target_layers=['feature_extractor', 'cross_attention_fusion'])
        cam_maps = gradcam.generate_cam(multimodal_data)
        
        # 提取输入图像（用于可视化）
        input_images = {}
        for modality, data in multimodal_data.items():
            if isinstance(data, torch.Tensor) and data.dim() == 4:  # [B, C, H, W]
                # 取第一个batch
                img = data[0].cpu().numpy()
                if img.shape[0] == 3:  # RGB
                    img = img.transpose(1, 2, 0)
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                    img = (img * 255).astype(np.uint8)
                    input_images[modality] = img
        
        if cam_maps and input_images:
            cam_path = os.path.join(save_dir, f'gradcam_epoch_{epoch}_batch_{batch_idx}.png')
            try:
                save_gradcam_visualization(cam_maps, input_images, cam_path)
            except Exception as e:
                print(f"保存Grad-CAM失败: {e}")
    except Exception as e:
        print(f"Grad-CAM可视化失败: {e}")
    
    # 2. 不确定性可视化
    if 'uncertainty' in outputs and 'predictions' in outputs:
        try:
            uncertainty = outputs['uncertainty']
            predictions = outputs['predictions']
            
            uncertainty_path = os.path.join(save_dir, f'uncertainty_epoch_{epoch}_batch_{batch_idx}.png')
            stats = visualize_uncertainty(uncertainty, predictions, uncertainty_path)
            
            # 保存统计信息
            stats_path = os.path.join(save_dir, f'uncertainty_stats_epoch_{epoch}.txt')
            with open(stats_path, 'w', encoding='utf-8') as f:
                f.write(f"Epoch {epoch} - 不确定性统计:\n")
                for key, value in stats.items():
                    f.write(f"{key}: {value:.4f}\n")
        except Exception as e:
            print(f"不确定性可视化失败: {e}")

