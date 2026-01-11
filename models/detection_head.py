# 检测头模块 - 用于多类别物体检测
# 包括分类头、边界框回归头、分割头

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

class DetectionHead(nn.Module):
    """检测头 - 输出分类和边界框"""
    
    def __init__(self,
                 feature_dim: int,
                 num_classes: int,
                 num_anchors: int = 9,  # 3 scales * 3 ratios
                 hidden_dim: int = 256):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # 分类头
        self.cls_head = nn.Sequential(
            nn.Conv2d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, num_classes * num_anchors, kernel_size=3, padding=1)
        )
        
        # 边界框回归头
        self.reg_head = nn.Sequential(
            nn.Conv2d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 4 * num_anchors, kernel_size=3, padding=1)  # [x, y, w, h]
        )
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        Args:
            features: [B, C, H, W] 特征图
        Returns:
            cls_logits: [B, num_anchors*num_classes, H, W] 分类logits
            bbox_preds: [B, num_anchors*4, H, W] 边界框预测
        """
        cls_logits = self.cls_head(features)
        bbox_preds = self.reg_head(features)
        
        return {
            'cls_logits': cls_logits,
            'bbox_preds': bbox_preds
        }


class SegmentationHead(nn.Module):
    """分割头 - 用于轨道分割"""
    
    def __init__(self,
                 feature_dim: int,
                 num_classes: int = 2,  # 背景 + 轨道
                 hidden_dim: int = 256):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # 分割头（类似FCN）
        self.seg_head = nn.Sequential(
            nn.Conv2d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        Args:
            features: [B, C, H, W] 特征图
        Returns:
            seg_logits: [B, num_classes, H, W] 分割logits
        """
        seg_logits = self.seg_head(features)
        return seg_logits


class UncertaintyEstimator(nn.Module):
    """不确定性估计模块 - 使用Monte Carlo Dropout或Ensemble"""
    
    def __init__(self,
                 feature_dim: int,
                 num_classes: int,
                 dropout_rate: float = 0.5,
                 num_samples: int = 10):
        super().__init__()
        
        self.num_samples = num_samples
        self.dropout_rate = dropout_rate
        
        # 分类头（带dropout）
        self.cls_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim // 2, num_classes)
        )
    
    def forward(self, features: torch.Tensor, training: bool = True) -> Dict[str, torch.Tensor]:
        """
        前向传播，返回预测和不确定性
        Args:
            features: [B, feature_dim] 全局特征
            training: 是否训练模式（影响dropout行为）
        Returns:
            predictions: [B, num_classes] 平均预测
            uncertainty: [B] 不确定性（熵或方差）
        """
        if training or self.num_samples == 1:
            # 训练时或单次采样
            logits = self.cls_head(features)
            probs = F.softmax(logits, dim=-1)
            
            # 计算熵作为不确定性
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            
            return {
                'predictions': probs,
                'uncertainty': entropy,
                'logits': logits
            }
        else:
            # 推理时：Monte Carlo采样
            self.train()  # 启用dropout
            samples = []
            
            with torch.no_grad():
                for _ in range(self.num_samples):
                    logits = self.cls_head(features)
                    probs = F.softmax(logits, dim=-1)
                    samples.append(probs)
            
            samples = torch.stack(samples, dim=0)  # [num_samples, B, num_classes]
            mean_probs = samples.mean(dim=0)  # [B, num_classes]
            
            # 计算预测方差作为不确定性
            variance = samples.var(dim=0).sum(dim=-1)  # [B]
            
            # 或者计算熵
            entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)
            
            self.eval()  # 恢复eval模式
            
            return {
                'predictions': mean_probs,
                'uncertainty': variance + entropy,  # 组合方差和熵
                'logits': mean_probs.log()  # 近似logits
            }

