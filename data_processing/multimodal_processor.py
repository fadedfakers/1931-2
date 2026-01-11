# 多模态数据处理器 - 负责处理不同模态的数据（RGB、IR、LiDAR、Radar等）
# 将各种模态数据转换为统一格式，为小波变换做准备

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Tuple, Optional
import cv2
from PIL import Image

class MultiModalProcessor(nn.Module):
    """多模态数据处理器"""
    
    def __init__(self, 
                 image_size: Tuple[int, int] = (256, 256),
                 lidar_points: int = 16384,
                 normalize: bool = True):
        super().__init__()
        self.image_size = image_size
        self.lidar_points = lidar_points
        self.normalize = normalize
        
        # 图像归一化参数
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.rgb_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        
        # IR图像归一化参数（假设单通道）
        self.ir_mean = torch.tensor([0.5]).view(1, 1, 1, 1)
        self.ir_std = torch.tensor([0.5]).view(1, 1, 1, 1)
        
    def process_rgb_image(self, rgb_data: torch.Tensor) -> torch.Tensor:
        """
        处理RGB图像数据
        Args:
            rgb_data: RGB图像张量 [B, 3, H, W] 或 [3, H, W]
        Returns:
            处理后的RGB张量
        """
        if rgb_data.dim() == 3:
            rgb_data = rgb_data.unsqueeze(0)
        
        # 调整尺寸
        if rgb_data.shape[-2:] != self.image_size:
            rgb_data = torch.nn.functional.interpolate(
                rgb_data, size=self.image_size, mode='bilinear', align_corners=False
            )
        
        # 归一化
        if self.normalize:
            device = rgb_data.device
            rgb_data = (rgb_data - self.rgb_mean.to(device)) / self.rgb_std.to(device)
        
        return rgb_data
    
    def process_ir_image(self, ir_data: torch.Tensor) -> torch.Tensor:
        """
        处理红外图像数据
        Args:
            ir_data: 红外图像张量 [B, 1, H, W] 或 [1, H, W] 或 [H, W]
        Returns:
            处理后的IR张量
        """
        if ir_data.dim() == 2:
            ir_data = ir_data.unsqueeze(0).unsqueeze(0)
        elif ir_data.dim() == 3:
            if ir_data.shape[0] != 1:  # [H, W, 1] -> [1, H, W]
                ir_data = ir_data.permute(2, 0, 1)
            ir_data = ir_data.unsqueeze(0)  # [1, 1, H, W]
        
        # 调整尺寸
        if ir_data.shape[-2:] != self.image_size:
            ir_data = torch.nn.functional.interpolate(
                ir_data, size=self.image_size, mode='bilinear', align_corners=False
            )
        
        # 归一化
        if self.normalize:
            device = ir_data.device
            ir_data = (ir_data - self.ir_mean.to(device)) / self.ir_std.to(device)
        
        return ir_data
    
    def process_lidar_data(self, lidar_data: torch.Tensor) -> torch.Tensor:
        """
        高效处理 LiDAR 点云数据，转换为 BEV 表示
        移除了耗时的 Python 循环，使用 PyTorch 矢量化操作
        """
        if lidar_data.dim() == 2:
            lidar_data = lidar_data.unsqueeze(0)
        
        batch_size = lidar_data.shape[0]
        device = lidar_data.device
        h, w = self.image_size
        
        # BEV 投影参数
        x_range = (-50.0, 50.0)
        y_range = (-50.0, 50.0)
        z_range = (-3.0, 5.0)
        
        x_min, x_max = x_range
        y_min, y_max = y_range
        z_min, z_max = z_range
        
        # 1. 过滤范围
        mask = (
            (lidar_data[..., 0] >= x_min) & (lidar_data[..., 0] < x_max) &
            (lidar_data[..., 1] >= y_min) & (lidar_data[..., 1] < y_max) &
            (lidar_data[..., 2] >= z_min) & (lidar_data[..., 2] < z_max)
        )
        
        bev_images = []
        for b in range(batch_size):
            points = lidar_data[b][mask[b]]
            if points.shape[0] == 0:
                bev_images.append(torch.zeros(3, h, w, device=device))
                continue
                
            # 2. 映射到像素坐标
            x_img = ((points[:, 0] - x_min) / (x_max - x_min) * (w - 1)).long()
            y_img = ((points[:, 1] - y_min) / (y_max - y_min) * (h - 1)).long()
            
            # --- 核心修改：增加 clamp 防止越界 ---
            x_img = x_img.clamp(0, w - 1)
            y_img = y_img.clamp(0, h - 1)
            
            # 3. 计算特征
            bev_img = torch.zeros(3, h, w, device=device)
            
            # 密度通道 (使用 scatter_add_)
            ones = torch.ones(points.shape[0], device=device)
            bev_img[1].index_put_((y_img, x_img), ones, accumulate=True)
            
            # 高度通道 (取最大高度，先排序再 index_put_ 会覆盖旧值留下最大值)
            z_norm = (points[:, 2] - z_min) / (z_max - z_min)
            sorted_idx = torch.argsort(z_norm)
            bev_img[0].index_put_((y_img[sorted_idx], x_img[sorted_idx]), z_norm[sorted_idx])
            
            # 强度通道 (如果没有强度，暂时用高度代替)
            bev_img[2].index_put_((y_img[sorted_idx], x_img[sorted_idx]), z_norm[sorted_idx])
            
            # 密度通道归一化
            if bev_img[1].max() > 0:
                bev_img[1] = torch.log1p(bev_img[1]) / torch.log1p(bev_img[1].max())
                
            bev_images.append(bev_img)
            
        return torch.stack(bev_images)
    
    def process_radar_data(self, radar_data: torch.Tensor) -> torch.Tensor:
        """
        处理雷达数据
        Args:
            radar_data: 雷达数据张量
        Returns:
            处理后的雷达张量
        """
        if radar_data.dim() == 3 and radar_data.shape[0] == 3:
            # 假设是RGB格式的雷达图像
            radar_data = radar_data.unsqueeze(0)
        elif radar_data.dim() == 2:
            # 单通道雷达图像
            radar_data = radar_data.unsqueeze(0).unsqueeze(0)
        
        # 调整尺寸
        if radar_data.shape[-2:] != self.image_size:
            radar_data = torch.nn.functional.interpolate(
                radar_data, size=self.image_size, mode='bilinear', align_corners=False
            )
        
        # 归一化到[0, 1]
        if self.normalize:
            radar_data = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min() + 1e-8)
        
        return radar_data
    
    def forward(self, multimodal_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        处理多模态数据
        Args:
            multimodal_data: 包含不同模态数据的字典
        Returns:
            处理后的多模态数据字典
        """
        processed_data = {}
        
        for modality, data in multimodal_data.items():
            if 'rgb' in modality.lower():
                processed_data[modality] = self.process_rgb_image(data)
            elif 'ir' in modality.lower():
                processed_data[modality] = self.process_ir_image(data)
            elif 'lidar' in modality.lower():
                processed_data[modality] = self.process_lidar_data(data)
            elif 'radar' in modality.lower():
                processed_data[modality] = self.process_radar_data(data)
            else:
                # 默认按图像处理
                processed_data[modality] = self.process_rgb_image(data)
        
        return processed_data
    
    def get_modality_channels(self, modality: str) -> int:
        """获取模态的通道数"""
        if 'rgb' in modality.lower():
            return 3
        elif 'ir' in modality.lower():
            return 1
        elif 'lidar' in modality.lower():
            return 3  # BEV表示：高度、密度、强度
        elif 'radar' in modality.lower():
            return 1  # 假设单通道
        else:
            return 3  # 默认RGB通道数
