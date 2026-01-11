# 特征提取网络 - 对小波变换后的各个子带独立提取特征
# 为每个模态的LL、LH、HL、HH子带设计专门的特征提取器

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
from .learnable_wavelet import LearnableWaveletTransform

class SubbandFeatureExtractor(nn.Module):
    """子带特征提取器 - 为单个子带提取特征"""
    
    def __init__(self, 
                 in_channels: int,
                 feature_dim: int = 256,
                 num_layers: int = 3):
        super().__init__()
        
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        
        # 构建特征提取层
        layers = []
        current_channels = in_channels
        
        for i in range(num_layers):
            out_channels = feature_dim if i == num_layers - 1 else current_channels * 2
            layers.extend([
                nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ])
            
            if i < num_layers - 1:
                layers.append(nn.MaxPool2d(2, 2))
                current_channels = out_channels
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # 自适应池化到固定尺寸 (从 8x8 提高到 32x32，以适应检测任务)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((32, 32))
        
        # 最终特征映射
        self.final_conv = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取子带特征
        Args:
            x: 子带输入 [B, C, H, W]
        Returns:
            特征张量 [B, feature_dim, 8, 8]
        """
        features = self.feature_extractor(x)
        features = self.adaptive_pool(features)
        features = self.final_conv(features)
        return features

class ModalitySpecificExtractor(nn.Module):
    """模态特定特征提取器"""
    
    def __init__(self,
                 modality_type: str,
                 in_channels: int,
                 feature_dim: int = 256):
        super().__init__()
        
        self.modality_type = modality_type
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        
        # 为不同模态设计不同的网络结构
        if modality_type in ['rgb', 'ir']:
            # 图像模态使用ResNet风格的块
            self.backbone = self._build_image_backbone()
        elif modality_type == 'lidar':
            # LiDAR BEV使用专门的卷积结构
            self.backbone = self._build_lidar_backbone()
        elif modality_type == 'radar':
            # 雷达使用轻量级结构
            self.backbone = self._build_radar_backbone()
        else:
            # 默认结构
            self.backbone = self._build_default_backbone()
    
    def _build_image_backbone(self):
        """构建图像模态的主干网络"""
        return nn.Sequential(
            # 第一阶段
            nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # 残差块
            self._make_layer(64, 64, 2),
            self._make_layer(64, 128, 2, stride=2),
            self._make_layer(128, 256, 2, stride=2),
            self._make_layer(256, self.feature_dim, 2, stride=2),
            
            nn.AdaptiveAvgPool2d((32, 32))
        )
    
    def _build_lidar_backbone(self):
        """构建LiDAR模态的主干网络"""
        return nn.Sequential(
            # 针对BEV数据的特殊处理
            nn.Conv2d(self.in_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, self.feature_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((32, 32))
        )
    
    def _build_radar_backbone(self):
        """构建雷达模态的主干网络"""
        return nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, self.feature_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((32, 32))
        )
    
    def _build_default_backbone(self):
        """构建默认主干网络"""
        return self._build_image_backbone()
    
    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        """构建残差层"""
        layers = []
        
        # 第一个块可能需要下采样
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        
        # 其余块
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.backbone(x)

class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 下采样层
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = F.relu(out)
        
        return out

class MultiModalFeatureExtractor(nn.Module):
    """多模态特征提取器 - 整合小波变换和特征提取"""
    
    def __init__(self,
                 modality_configs: Dict[str, Dict],
                 wavelet_config: Dict,
                 feature_dim: int = 256):
        super().__init__()
        
        self.modality_configs = modality_configs
        self.feature_dim = feature_dim
        
        # 小波变换模块
        self.wavelet_transforms = nn.ModuleDict()
        
        # 子带特征提取器
        self.subband_extractors = nn.ModuleDict()
        
        # 模态特定提取器
        self.modality_extractors = nn.ModuleDict()
        
        for modality, config in modality_configs.items():
            in_channels = config['channels']
            modality_type = config.get('type', 'rgb')
            
            # 创建小波变换
            self.wavelet_transforms[modality] = LearnableWaveletTransform(
                **wavelet_config
            )
            
            # 创建子带提取器（为4个子带各创建一个）
            for subband in ['LL', 'LH', 'HL', 'HH']:
                key = f"{modality}_{subband}"
                self.subband_extractors[key] = SubbandFeatureExtractor(
                    in_channels=in_channels,
                    feature_dim=feature_dim
                )
            
            # 创建模态特定提取器
            self.modality_extractors[modality] = ModalitySpecificExtractor(
                modality_type=modality_type,
                in_channels=in_channels,
                feature_dim=feature_dim
            )
    
    def extract_subband_features(self, 
                                modality: str, 
                                data: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        提取子带特征
        Args:
            modality: 模态名称
            data: 输入数据 [B, C, H, W]
        Returns:
            子带特征字典
        """
        # 小波分解
        subbands = self.wavelet_transforms[modality](data)
        
        # 提取各子带特征
        subband_features = {}
        for subband_name, subband_data in subbands.items():
            if subband_name.endswith('_L0'):  # 只使用第0层
                band_type = subband_name.split('_')[0]  # LL, LH, HL, HH
                extractor_key = f"{modality}_{band_type}"
                
                if extractor_key in self.subband_extractors:
                    features = self.subband_extractors[extractor_key](subband_data)
                    subband_features[band_type] = features
        
        return subband_features
    
    def extract_global_features(self, 
                               modality: str, 
                               data: torch.Tensor) -> torch.Tensor:
        """
        提取全局特征
        Args:
            modality: 模态名称
            data: 输入数据 [B, C, H, W]
        Returns:
            全局特征 [B, feature_dim, 8, 8]
        """
        return self.modality_extractors[modality](data)
    
    def forward(self, multimodal_data: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        前向传播 - 提取所有模态的特征
        Args:
            multimodal_data: 多模态数据字典
        Returns:
            特征字典，包含子带特征和全局特征
        """
        all_features = {}
        
        for modality, data in multimodal_data.items():
            if modality in self.modality_configs:
                # 提取子带特征
                subband_features = self.extract_subband_features(modality, data)
                
                # 提取全局特征
                global_features = self.extract_global_features(modality, data)
                
                all_features[modality] = {
                    'subbands': subband_features,
                    'global': global_features
                }
        
        return all_features
    
    def get_feature_dimensions(self) -> Dict[str, int]:
        """获取特征维度信息"""
        return {
            'subband_feature_dim': self.feature_dim,
            'global_feature_dim': self.feature_dim,
            'spatial_size': (32, 32)
        }
