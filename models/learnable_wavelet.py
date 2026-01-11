# 可学习小波变换模块 - 实现可学习的小波变换，将数据分解为LL、LH、HL、HH四个子带
# 这是整个模型架构的核心组件，负责将多模态数据转换为小波域表示

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, List
import pywt

class LearnableWaveletFilters(nn.Module):
    """可学习的小波滤波器"""
    
    def __init__(self, filter_length: int = 8, init_wavelet: str = "db4"):
        super().__init__()
        self.filter_length = filter_length
        
        # 初始化小波滤波器
        wavelet = pywt.Wavelet(init_wavelet)
        
        # 获取初始滤波器系数
        if len(wavelet.dec_lo) >= filter_length:
            init_lo = torch.tensor(wavelet.dec_lo[:filter_length], dtype=torch.float32)
            init_hi = torch.tensor(wavelet.dec_hi[:filter_length], dtype=torch.float32)
        else:
            # 如果初始滤波器长度不够，进行零填充
            init_lo = torch.zeros(filter_length)
            init_hi = torch.zeros(filter_length)
            init_lo[:len(wavelet.dec_lo)] = torch.tensor(wavelet.dec_lo, dtype=torch.float32)
            init_hi[:len(wavelet.dec_hi)] = torch.tensor(wavelet.dec_hi, dtype=torch.float32)
        
        # 可学习的低通和高通滤波器
        self.low_pass = nn.Parameter(init_lo)
        self.high_pass = nn.Parameter(init_hi)
        
    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回归一化的滤波器"""
        # 归一化滤波器以保持能量守恒
        low_norm = F.normalize(self.low_pass, p=2, dim=0)
        high_norm = F.normalize(self.high_pass, p=2, dim=0)
        return low_norm, high_norm

class WaveletDecomposition2D(nn.Module):
    """2D小波分解模块"""
    
    def __init__(self, wavelet_filters: LearnableWaveletFilters):
        super().__init__()
        self.wavelet_filters = wavelet_filters
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        对输入进行2D小波分解
        Args:
            x: 输入张量 [B, C, H, W]
        Returns:
            包含LL、LH、HL、HH四个子带的字典
        """
        B, C, H, W = x.shape
        low_filter, high_filter = self.wavelet_filters()
        
        # 确保滤波器长度为偶数
        filter_len = low_filter.size(0)
        if filter_len % 2 != 0:
            low_filter = F.pad(low_filter, (0, 1))
            high_filter = F.pad(high_filter, (0, 1))
            filter_len += 1
        
        # 将滤波器扩展为卷积核格式
        low_filter = low_filter.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        high_filter = high_filter.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        
        # 水平方向分解
        padding = filter_len // 2
        x_padded = F.pad(x, (padding, padding, 0, 0), mode='reflect')
        
        # 低通和高通滤波
        x_low = F.conv2d(x_padded, low_filter, groups=C, stride=(1, 2))
        x_high = F.conv2d(x_padded, high_filter, groups=C, stride=(1, 2))
        
        # 垂直方向分解
        low_filter_v = low_filter.transpose(-1, -2)  # [C, 1, filter_len, 1]
        high_filter_v = high_filter.transpose(-1, -2)
        
        x_low_padded = F.pad(x_low, (0, 0, padding, padding), mode='reflect')
        x_high_padded = F.pad(x_high, (0, 0, padding, padding), mode='reflect')
        
        # 得到四个子带
        LL = F.conv2d(x_low_padded, low_filter_v, groups=C, stride=(2, 1))  # 低频近似
        LH = F.conv2d(x_low_padded, high_filter_v, groups=C, stride=(2, 1))  # 水平细节
        HL = F.conv2d(x_high_padded, low_filter_v, groups=C, stride=(2, 1))  # 垂直细节
        HH = F.conv2d(x_high_padded, high_filter_v, groups=C, stride=(2, 1))  # 对角细节
        
        return {
            'LL': LL,  # 低频近似分量
            'LH': LH,  # 水平高频细节
            'HL': HL,  # 垂直高频细节
            'HH': HH   # 对角高频细节
        }

class WaveletReconstruction2D(nn.Module):
    """2D小波重构模块（利用小波的可逆性）"""
    
    def __init__(self, wavelet_filters: LearnableWaveletFilters):
        super().__init__()
        self.wavelet_filters = wavelet_filters
        
    def forward(self, subbands: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        从四个子带重构原始信号
        Args:
            subbands: 包含LL、LH、HL、HH的字典
        Returns:
            重构的张量
        """
        LL, LH, HL, HH = subbands['LL'], subbands['LH'], subbands['HL'], subbands['HH']
        B, C, H, W = LL.shape
        
        low_filter, high_filter = self.wavelet_filters()
        filter_len = low_filter.size(0)
        
        # 确保滤波器长度为偶数
        if filter_len % 2 != 0:
            low_filter = F.pad(low_filter, (0, 1))
            high_filter = F.pad(high_filter, (0, 1))
            filter_len += 1
        
        # 重构滤波器（时间反转）
        recon_low = torch.flip(low_filter, [0])
        recon_high = torch.flip(high_filter, [0])
        
        # 垂直方向重构
        recon_low_v = recon_low.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        recon_high_v = recon_high.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        
        # 上采样并卷积
        LL_up = F.conv_transpose2d(LL, recon_low_v, groups=C, stride=(2, 1))
        LH_up = F.conv_transpose2d(LH, recon_high_v, groups=C, stride=(2, 1))
        HL_up = F.conv_transpose2d(HL, recon_low_v, groups=C, stride=(2, 1))
        HH_up = F.conv_transpose2d(HH, recon_high_v, groups=C, stride=(2, 1))
        
        # 合并低频和高频
        x_low = LL_up + LH_up
        x_high = HL_up + HH_up
        
        # 水平方向重构
        recon_low_h = recon_low.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        recon_high_h = recon_high.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        
        x_low_up = F.conv_transpose2d(x_low, recon_low_h, groups=C, stride=(1, 2))
        x_high_up = F.conv_transpose2d(x_high, recon_high_h, groups=C, stride=(1, 2))
        
        # 最终重构
        reconstructed = x_low_up + x_high_up
        
        return reconstructed

class LearnableWaveletTransform(nn.Module):
    """可学习小波变换主模块"""
    
    def __init__(self, 
                 filter_length: int = 8,
                 init_wavelet: str = "db4",
                 decomposition_levels: int = 1):
        super().__init__()
        
        self.decomposition_levels = decomposition_levels
        self.wavelet_filters = LearnableWaveletFilters(filter_length, init_wavelet)
        
        # 创建多层分解模块
        self.decompositions = nn.ModuleList([
            WaveletDecomposition2D(self.wavelet_filters) 
            for _ in range(decomposition_levels)
        ])
        
        self.reconstruction = WaveletReconstruction2D(self.wavelet_filters)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播 - 进行小波分解
        Args:
            x: 输入张量 [B, C, H, W]
        Returns:
            包含各个子带的字典
        """
        current_input = x
        all_subbands = {}
        
        for level in range(self.decomposition_levels):
            subbands = self.decompositions[level](current_input)
            
            # 存储当前层的子带
            for band_name, band_data in subbands.items():
                key = f"{band_name}_L{level}"
                all_subbands[key] = band_data
            
            # 下一层使用当前层的LL作为输入
            current_input = subbands['LL']
        
        return all_subbands
    
    def inverse_transform(self, subbands: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        逆变换 - 从子带重构原始信号（利用小波可逆性）
        Args:
            subbands: 子带字典
        Returns:
            重构的张量
        """
        # 从最高层开始重构
        for level in range(self.decomposition_levels - 1, -1, -1):
            level_subbands = {
                'LL': subbands[f'LL_L{level}'],
                'LH': subbands[f'LH_L{level}'],
                'HL': subbands[f'HL_L{level}'],
                'HH': subbands[f'HH_L{level}']
            }
            reconstructed = self.reconstruction(level_subbands)
            
            # 如果不是最后一层，更新下一层的LL
            if level > 0:
                subbands[f'LL_L{level-1}'] = reconstructed
        
        return reconstructed
    
    def get_subband_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        获取所有子带特征用于后续处理
        Args:
            x: 输入张量
        Returns:
            子带特征列表 [LL, LH, HL, HH]
        """
        subbands = self.forward(x)
        
        # 收集最后一层的所有子带
        last_level = self.decomposition_levels - 1
        features = [
            subbands[f'LL_L{last_level}'],
            subbands[f'LH_L{last_level}'],
            subbands[f'HL_L{last_level}'],
            subbands[f'HH_L{last_level}']
        ]
        
        return features
