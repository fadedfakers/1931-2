# BEV投影模块 - 将3D点云数据投影到鸟瞰图视角
# 为LiDAR等3D数据提供统一的2D表示，便于与其他模态数据融合

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Dict

class BEVProjection(nn.Module):
    """鸟瞰图投影模块"""
    
    def __init__(self,
                 x_range: Tuple[float, float] = (-50.0, 50.0),
                 y_range: Tuple[float, float] = (-50.0, 50.0), 
                 z_range: Tuple[float, float] = (-3.0, 5.0),
                 bev_size: Tuple[int, int] = (256, 256),
                 max_points_per_voxel: int = 10):
        super().__init__()
        
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.z_min, self.z_max = z_range
        self.bev_h, self.bev_w = bev_size
        self.max_points_per_voxel = max_points_per_voxel
        
        # 计算分辨率
        self.x_res = (self.x_max - self.x_min) / self.bev_w
        self.y_res = (self.y_max - self.y_min) / self.bev_h
        self.z_res = (self.z_max - self.z_min)
        
    def points_to_voxel_indices(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将点云坐标转换为体素索引
        Args:
            points: 点云数据 [N, 3] (x, y, z)
        Returns:
            valid_points: 有效点 [M, 3]
            voxel_indices: 体素索引 [M, 2] (i, j)
        """
        # 过滤范围外的点
        mask = (
            (points[:, 0] >= self.x_min) & (points[:, 0] < self.x_max) &
            (points[:, 1] >= self.y_min) & (points[:, 1] < self.y_max) &
            (points[:, 2] >= self.z_min) & (points[:, 2] < self.z_max)
        )
        valid_points = points[mask]
        
        if len(valid_points) == 0:
            return valid_points, torch.empty((0, 2), dtype=torch.long, device=points.device)
        
        # 计算体素索引
        x_idx = ((valid_points[:, 0] - self.x_min) / self.x_res).long()
        y_idx = ((valid_points[:, 1] - self.y_min) / self.y_res).long()
        
        # 确保索引在有效范围内
        x_idx = torch.clamp(x_idx, 0, self.bev_w - 1)
        y_idx = torch.clamp(y_idx, 0, self.bev_h - 1)
        
        voxel_indices = torch.stack([y_idx, x_idx], dim=1)  # [M, 2]
        
        return valid_points, voxel_indices
    
    def create_height_map(self, points: torch.Tensor, voxel_indices: torch.Tensor) -> torch.Tensor:
        """
        创建高度图
        Args:
            points: 有效点云 [M, 3]
            voxel_indices: 体素索引 [M, 2]
        Returns:
            height_map: 高度图 [H, W]
        """
        device = points.device
        height_map = torch.full((self.bev_h, self.bev_w), self.z_min, device=device)
        
        if len(points) == 0:
            return height_map
        
        # 归一化高度值
        heights = (points[:, 2] - self.z_min) / self.z_res
        
        # 对于每个体素，取最大高度值
        for i in range(len(points)):
            y_idx, x_idx = voxel_indices[i]
            current_height = height_map[y_idx, x_idx]
            if current_height == self.z_min or heights[i] > current_height:
                height_map[y_idx, x_idx] = heights[i]
        
        return height_map
    
    def create_density_map(self, voxel_indices: torch.Tensor) -> torch.Tensor:
        """
        创建密度图
        Args:
            voxel_indices: 体素索引 [M, 2]
        Returns:
            density_map: 密度图 [H, W]
        """
        device = voxel_indices.device
        density_map = torch.zeros((self.bev_h, self.bev_w), device=device)
        
        if len(voxel_indices) == 0:
            return density_map
        
        # 统计每个体素中的点数
        for i in range(len(voxel_indices)):
            y_idx, x_idx = voxel_indices[i]
            density_map[y_idx, x_idx] += 1.0
        
        # 归一化
        max_density = density_map.max()
        if max_density > 0:
            density_map = density_map / max_density
        
        return density_map
    
    def create_intensity_map(self, points: torch.Tensor, voxel_indices: torch.Tensor, 
                           intensities: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        创建强度图
        Args:
            points: 有效点云 [M, 3]
            voxel_indices: 体素索引 [M, 2]
            intensities: 强度值 [M] (如果为None，使用高度作为强度)
        Returns:
            intensity_map: 强度图 [H, W]
        """
        device = points.device
        intensity_map = torch.zeros((self.bev_h, self.bev_w), device=device)
        
        if len(points) == 0:
            return intensity_map
        
        if intensities is None:
            # 使用归一化高度作为强度
            intensities = (points[:, 2] - self.z_min) / self.z_res
        
        # 对于每个体素，取平均强度值
        intensity_sum = torch.zeros((self.bev_h, self.bev_w), device=device)
        count_map = torch.zeros((self.bev_h, self.bev_w), device=device)
        
        for i in range(len(points)):
            y_idx, x_idx = voxel_indices[i]
            intensity_sum[y_idx, x_idx] += intensities[i]
            count_map[y_idx, x_idx] += 1.0
        
        # 计算平均强度
        mask = count_map > 0
        intensity_map[mask] = intensity_sum[mask] / count_map[mask]
        
        return intensity_map
    
    def forward(self, points: torch.Tensor, 
                intensities: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        将点云投影到BEV
        Args:
            points: 点云数据 [B, N, 3] 或 [N, 3]
            intensities: 强度值 [B, N] 或 [N] (可选)
        Returns:
            bev_features: BEV特征图 [B, 3, H, W] (高度、密度、强度)
        """
        if points.dim() == 2:
            points = points.unsqueeze(0)  # [1, N, 3]
        
        batch_size = points.shape[0]
        device = points.device
        
        bev_features = []
        
        for b in range(batch_size):
            batch_points = points[b]  # [N, 3]
            batch_intensities = intensities[b] if intensities is not None else None
            
            # 获取有效点和体素索引
            valid_points, voxel_indices = self.points_to_voxel_indices(batch_points)
            
            # 创建三个特征图
            height_map = self.create_height_map(valid_points, voxel_indices)
            density_map = self.create_density_map(voxel_indices)
            intensity_map = self.create_intensity_map(valid_points, voxel_indices, batch_intensities)
            
            # 堆叠为3通道特征图
            bev_feature = torch.stack([height_map, density_map, intensity_map], dim=0)  # [3, H, W]
            bev_features.append(bev_feature)
        
        return torch.stack(bev_features, dim=0)  # [B, 3, H, W]
    
    def get_bev_coordinates(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取BEV坐标网格
        Returns:
            x_coords: x坐标网格 [H, W]
            y_coords: y坐标网格 [H, W]
        """
        x_coords = torch.linspace(self.x_min, self.x_max, self.bev_w)
        y_coords = torch.linspace(self.y_min, self.y_max, self.bev_h)
        
        x_grid, y_grid = torch.meshgrid(x_coords, y_coords, indexing='xy')
        
        return x_grid.T, y_grid.T  # 转置以匹配图像坐标系
