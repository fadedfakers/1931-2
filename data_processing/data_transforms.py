# 数据变换模块 - 提供数据增强和预处理功能
# 包括图像变换、点云变换等，支持训练时的数据增强

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import random
from typing import Dict, Any, Optional, Tuple

class DataTransforms:
    """数据变换类"""
    
    def __init__(self, 
                 image_size: Tuple[int, int] = (256, 256),
                 augment: bool = True,
                 normalize: bool = True):
        self.image_size = image_size
        self.augment = augment
        self.normalize = normalize
        
        # 图像变换
        self.image_transforms = self._build_image_transforms()
        self.ir_transforms = self._build_ir_transforms()
        
    def _build_image_transforms(self):
        """构建RGB图像变换"""
        transform_list = []
        
        # 基础变换
        transform_list.append(transforms.Resize(self.image_size))
        
        if self.augment:
            # 数据增强
            transform_list.extend([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            ])
        
        transform_list.append(transforms.ToTensor())
        
        if self.normalize:
            transform_list.append(
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            )
        
        return transforms.Compose(transform_list)
    
    def _build_ir_transforms(self):
        """构建红外图像变换"""
        transform_list = []
        
        # 基础变换
        transform_list.append(transforms.Resize(self.image_size))
        
        if self.augment:
            # 红外图像增强（较温和）
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            ])
        
        transform_list.append(transforms.ToTensor())
        
        if self.normalize:
            transform_list.append(transforms.Normalize(mean=[0.5], std=[0.5]))
        
        return transforms.Compose(transform_list)
    
    def transform_rgb_image(self, image: Any) -> torch.Tensor:
        """变换RGB图像"""
        return self.image_transforms(image)
    
    def transform_ir_image(self, image: Any) -> torch.Tensor:
        """变换红外图像"""
        return self.ir_transforms(image)
    
    def transform_lidar_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        变换LiDAR点云数据
        Args:
            points: 点云数据 [N, 3] 或 [N, 4] (x, y, z, intensity)
        Returns:
            变换后的点云
        """
        if not self.augment:
            return points
        
        # 随机旋转（绕z轴）
        if random.random() < 0.5:
            angle = random.uniform(-np.pi/4, np.pi/4)  # ±45度
            cos_angle, sin_angle = np.cos(angle), np.sin(angle)
            
            if isinstance(points, torch.Tensor):
                rotation_matrix = torch.tensor([
                    [cos_angle, -sin_angle, 0],
                    [sin_angle, cos_angle, 0],
                    [0, 0, 1]
                ], dtype=points.dtype, device=points.device)
                points[:, :3] = torch.matmul(points[:, :3], rotation_matrix.T)
            else:
                rotation_matrix = np.array([
                    [cos_angle, -sin_angle, 0],
                    [sin_angle, cos_angle, 0],
                    [0, 0, 1]
                ], dtype=points.dtype)
                points[:, :3] = np.dot(points[:, :3], rotation_matrix.T)
        
        # 随机平移
        if random.random() < 0.5:
            if isinstance(points, torch.Tensor):
                translation = torch.tensor([
                    random.uniform(-2.0, 2.0),  # x方向
                    random.uniform(-2.0, 2.0),  # y方向
                    random.uniform(-0.5, 0.5)   # z方向
                ], dtype=points.dtype, device=points.device)
            else:
                translation = np.array([
                    random.uniform(-2.0, 2.0),  # x方向
                    random.uniform(-2.0, 2.0),  # y方向
                    random.uniform(-0.5, 0.5)   # z方向
                ], dtype=points.dtype)
            
            points[:, :3] += translation
        
        # 随机缩放
        if random.random() < 0.3:
            scale = random.uniform(0.95, 1.05)
            points[:, :3] *= scale
        
        # 随机噪声
        if random.random() < 0.3:
            if isinstance(points, torch.Tensor):
                noise = torch.randn_like(points[:, :3]) * 0.01
            else:
                noise = np.random.randn(*points[:, :3].shape) * 0.01
                noise = noise.astype(points.dtype)
            points[:, :3] += noise
        
        return points
    
    def random_point_dropout(self, points: torch.Tensor, dropout_ratio: float = 0.1) -> torch.Tensor:
        """
        随机丢弃点云中的点
        Args:
            points: 点云数据 [N, 3]
            dropout_ratio: 丢弃比例
        Returns:
            丢弃后的点云
        """
        if not self.augment or dropout_ratio <= 0:
            return points
        
        num_points = points.shape[0]
        num_keep = int(num_points * (1 - dropout_ratio))
        
        if num_keep <= 0:
            return points
        
        # 随机选择保留的点
        indices = torch.randperm(num_points)[:num_keep]
        return points[indices]
    
    def apply_mask_augmentation(self, data: torch.Tensor, mask_ratio: float = 0.15) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        应用掩码增强（效仿Transformer的掩码策略）
        Args:
            data: 输入数据 [B, C, H, W]
            mask_ratio: 掩码比例
        Returns:
            masked_data: 掩码后的数据
            mask: 掩码位置 [B, 1, H, W]
        """
        if not self.augment:
            return data, torch.zeros_like(data[:, :1])
        
        B, C, H, W = data.shape
        device = data.device
        
        # 创建随机掩码
        mask = torch.rand(B, 1, H, W, device=device) < mask_ratio
        
        # 应用掩码（掩码位置设为0）
        masked_data = data.clone()
        masked_data[mask.expand_as(data)] = 0.0
        
        return masked_data, mask.float()
    
    def spatial_dropout_2d(self, data: torch.Tensor, dropout_ratio: float = 0.1) -> torch.Tensor:
        """
        2D空间dropout
        Args:
            data: 输入数据 [B, C, H, W]
            dropout_ratio: dropout比例
        Returns:
            dropout后的数据
        """
        if not self.augment or dropout_ratio <= 0:
            return data
        
        B, C, H, W = data.shape
        device = data.device
        
        # 创建空间dropout掩码
        keep_prob = 1 - dropout_ratio
        mask = torch.rand(B, 1, H, W, device=device) < keep_prob
        
        # 应用掩码并调整尺度
        data = data * mask.float() / keep_prob
        
        return data
    
    def cutmix_augmentation(self, data1: torch.Tensor, data2: torch.Tensor, 
                          alpha: float = 1.0) -> Tuple[torch.Tensor, float]:
        """
        CutMix数据增强
        Args:
            data1: 第一个数据 [B, C, H, W]
            data2: 第二个数据 [B, C, H, W]  
            alpha: Beta分布参数
        Returns:
            mixed_data: 混合后的数据
            lambda_: 混合比例
        """
        if not self.augment:
            return data1, 1.0
        
        B, C, H, W = data1.shape
        
        # 从Beta分布采样混合比例
        lambda_ = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        
        # 随机选择切割区域
        cut_ratio = np.sqrt(1 - lambda_)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # 应用CutMix
        mixed_data = data1.clone()
        mixed_data[:, :, bby1:bby2, bbx1:bbx2] = data2[:, :, bby1:bby2, bbx1:bbx2]
        
        # 调整lambda
        lambda_ = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        return mixed_data, lambda_
    
    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用变换到多模态数据
        Args:
            data: 包含多模态数据的字典
        Returns:
            变换后的数据字典
        """
        transformed_data = {}
        
        for modality, modal_data in data.items():
            if 'rgb' in modality.lower():
                transformed_data[modality] = self.transform_rgb_image(modal_data)
            elif 'ir' in modality.lower():
                transformed_data[modality] = self.transform_ir_image(modal_data)
            elif 'lidar' in modality.lower():
                transformed_data[modality] = self.transform_lidar_points(modal_data)
            else:
                # 其他模态保持不变
                transformed_data[modality] = modal_data
        
        return transformed_data
