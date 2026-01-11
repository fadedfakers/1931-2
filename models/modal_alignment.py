# 模态对齐模块 - 使用LayerNorm进行归一化，计算子带间相似度，对齐高低频
# 利用可学习小波函数实现不同模态间的特征对齐

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional

class SubbandAlignmentModule(nn.Module):
    """子带对齐模块 - 对齐不同模态的相同子带"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 num_modalities: int = 4,
                 temperature: float = 0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_modalities = num_modalities
        self.temperature = temperature
        
        # LayerNorm用于特征归一化
        self.layer_norm = nn.LayerNorm(feature_dim)
        
        # 投影层，将特征映射到对齐空间
        self.projection = nn.Linear(feature_dim, feature_dim)
        
        # 相似度计算的可学习参数
        self.similarity_weight = nn.Parameter(torch.ones(1))

        # 动态通道投影：将任意通道数投影到 feature_dim（1x1卷积）
        # 按输入通道数缓存，避免重复创建
        self.channel_projections = nn.ModuleDict()
        
    def normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """
        使用LayerNorm归一化特征
        Args:
            features: 输入特征 [B, feature_dim, H, W]
        Returns:
            归一化后的特征
        """
        B, C, H, W = features.shape

        # 若输入通道数与feature_dim不一致，先用1x1卷积对齐到feature_dim
        if C != self.feature_dim:
            proj_key = str(C)
            if proj_key not in self.channel_projections:
                self.channel_projections[proj_key] = nn.Conv2d(C, self.feature_dim, kernel_size=1, bias=False)
                # 保持设备一致
                self.channel_projections[proj_key] = self.channel_projections[proj_key].to(features.device)
            features = self.channel_projections[proj_key](features)
            B, C, H, W = features.shape  # 现在C应为feature_dim
        
        # 重塑为 [B*H*W, C] 以应用LayerNorm
        features_flat = features.permute(0, 2, 3, 1).reshape(-1, C)
        
        # 应用LayerNorm
        normalized_flat = self.layer_norm(features_flat)
        
        # 重塑回原始形状
        normalized = normalized_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return normalized
    
    def compute_similarity(self, 
                          features1: torch.Tensor, 
                          features2: torch.Tensor) -> torch.Tensor:
        """
        计算两个特征之间的相似度
        Args:
            features1: 第一个特征 [B, C, H, W]
            features2: 第二个特征 [B, C, H, W]
        Returns:
            相似度矩阵 [B, B]
        """
        # 统一调整到相同形状 - 使用固定尺寸避免形状问题
        target_size = (16, 16)  # 固定目标尺寸
        
        features1 = F.adaptive_avg_pool2d(features1, target_size)
        features2 = F.adaptive_avg_pool2d(features2, target_size)
        
        B, C, H, W = features1.shape
        
        # 直接使用全局平均池化，避免形状问题
        feat1_global = F.adaptive_avg_pool2d(features1, (1, 1)).squeeze(-1).squeeze(-1)  # [B, C]
        feat2_global = F.adaptive_avg_pool2d(features2, (1, 1)).squeeze(-1).squeeze(-1)  # [B, C]
        
        # 计算相似度矩阵
        similarity = torch.mm(feat1_global, feat2_global.t())  # [B, B]
        similarity = similarity * self.similarity_weight / self.temperature
        
        return similarity
    
    def align_features(self, 
                      source_features: torch.Tensor,
                      target_features: torch.Tensor) -> torch.Tensor:
        """
        基于相似度对齐特征
        Args:
            source_features: 源特征 [B, C, H, W]
            target_features: 目标特征 [B, C, H, W]
        Returns:
            对齐后的源特征
        """
        # 统一调整到相同形状 - 使用固定尺寸避免形状问题
        target_size = (16, 16)  # 固定目标尺寸
        
        source_features = F.adaptive_avg_pool2d(source_features, target_size)
        target_features = F.adaptive_avg_pool2d(target_features, target_size)
        
        B, C, H, W = source_features.shape
        
        # 计算相似度
        similarity = self.compute_similarity(source_features, target_features)
        
        # 软对齐权重
        alignment_weights = F.softmax(similarity, dim=-1)  # [B, B]
        
        # 应用对齐 - 使用全局特征对齐
        target_global = F.adaptive_avg_pool2d(target_features, (1, 1)).squeeze(-1).squeeze(-1)  # [B, C]
        aligned_global = torch.mm(alignment_weights, target_global)  # [B, C]
        
        # 将全局特征广播回空间维度
        aligned_features = aligned_global.view(B, C, 1, 1).expand(B, C, H, W)
        
        return aligned_features
    
    def forward(self, 
                subband_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        对齐同一子带的不同模态特征
        Args:
            subband_features: 子带特征字典 {modality: features}
        Returns:
            对齐后的特征字典
        """
        aligned_features = {}
        
        # 首先归一化所有特征
        normalized_features = {}
        for modality, features in subband_features.items():
            normalized_features[modality] = self.normalize_features(features)
        
        # 选择参考模态（通常选择第一个）
        modalities = list(normalized_features.keys())
        if len(modalities) < 2:
            return normalized_features
        
        reference_modality = modalities[0]
        reference_features = normalized_features[reference_modality]
        
        # 将其他模态对齐到参考模态
        aligned_features[reference_modality] = reference_features
        
        for modality in modalities[1:]:
            aligned_features[modality] = self.align_features(
                normalized_features[modality], 
                reference_features
            )
        
        return aligned_features

class FrequencyAlignmentModule(nn.Module):
    """频率对齐模块 - 使用可学习小波函数对齐高低频"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 wavelet_dim: int = 64):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.wavelet_dim = wavelet_dim
        
        # 可学习的频率对齐滤波器
        self.low_freq_filter = nn.Parameter(torch.randn(wavelet_dim))
        self.high_freq_filter = nn.Parameter(torch.randn(wavelet_dim))
        
        # 频率特征投影
        self.freq_projection = nn.Linear(feature_dim, wavelet_dim)
        self.inverse_projection = nn.Linear(wavelet_dim, feature_dim)
        
        # LayerNorm
        self.freq_norm = nn.LayerNorm(wavelet_dim)
        
    def frequency_decomposition(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将特征分解为高频和低频分量
        Args:
            features: 输入特征 [B, C, H, W]
        Returns:
            low_freq: 低频分量
            high_freq: 高频分量
        """
        B, C, H, W = features.shape
        device = features.device  # 获取输入张量的设备

        # 若通道与feature_dim不一致，使用1x1卷积对齐
        if C != self.feature_dim:
            if not hasattr(self, 'channel_projection'):
                self.channel_projection = nn.Conv2d(C, self.feature_dim, kernel_size=1, bias=False).to(device)
            # 若已存在但通道不匹配，重新创建
            elif isinstance(self.channel_projection, nn.Conv2d) and self.channel_projection.in_channels != C:
                self.channel_projection = nn.Conv2d(C, self.feature_dim, kernel_size=1, bias=False).to(device)
            features = self.channel_projection(features)
            B, C, H, W = features.shape
        
        # 投影到频率空间
        features_flat = features.permute(0, 2, 3, 1).reshape(-1, C)
        freq_features = self.freq_projection(features_flat)  # [B*H*W, wavelet_dim]
        freq_features = self.freq_norm(freq_features)
        
        # 确保滤波器在正确的设备上
        low_filter = self.low_freq_filter.to(device)
        high_filter = self.high_freq_filter.to(device)
        
        # 应用可学习滤波器
        low_freq = freq_features * F.softmax(low_filter, dim=0)
        high_freq = freq_features * F.softmax(high_filter, dim=0)
        
        # 重塑回空间形状
        low_freq = low_freq.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        high_freq = high_freq.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        
        return low_freq, high_freq
    
    def frequency_reconstruction(self, 
                               low_freq: torch.Tensor, 
                               high_freq: torch.Tensor) -> torch.Tensor:
        """
        从高低频分量重构特征
        Args:
            low_freq: 低频分量
            high_freq: 高频分量
        Returns:
            重构的特征
        """
        B, C, H, W = low_freq.shape
        
        # 合并高低频
        combined_freq = low_freq + high_freq
        
        # 投影回特征空间
        combined_flat = combined_freq.permute(0, 2, 3, 1).reshape(-1, C)
        reconstructed_flat = self.inverse_projection(combined_flat)
        
        # 重塑回原始形状
        reconstructed = reconstructed_flat.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        
        return reconstructed
    
    def align_frequency_components(self, 
                                 ll_features: torch.Tensor,
                                 lh_features: torch.Tensor,
                                 hl_features: torch.Tensor,
                                 hh_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        对齐不同子带的频率分量
        Args:
            ll_features: LL子带特征（低频近似）
            lh_features: LH子带特征（水平细节）
            hl_features: HL子带特征（垂直细节）
            hh_features: HH子带特征（对角细节）
        Returns:
            对齐后的特征字典
        """
        # 分解频率分量
        ll_low, ll_high = self.frequency_decomposition(ll_features)
        lh_low, lh_high = self.frequency_decomposition(lh_features)
        hl_low, hl_high = self.frequency_decomposition(hl_features)
        hh_low, hh_high = self.frequency_decomposition(hh_features)
        
        # 对齐低频分量（以LL为参考）
        aligned_lh_low = self.align_low_freq_component(lh_low, ll_low)
        aligned_hl_low = self.align_low_freq_component(hl_low, ll_low)
        aligned_hh_low = self.align_low_freq_component(hh_low, ll_low)
        
        # 对齐高频分量
        aligned_ll_high = self.align_high_freq_component(ll_high, lh_high, hl_high, hh_high)
        aligned_lh_high = self.align_high_freq_component(lh_high, ll_high, hl_high, hh_high)
        aligned_hl_high = self.align_high_freq_component(hl_high, ll_high, lh_high, hh_high)
        aligned_hh_high = self.align_high_freq_component(hh_high, ll_high, lh_high, hl_high)
        
        # 重构对齐后的特征
        aligned_ll = self.frequency_reconstruction(ll_low, aligned_ll_high)
        aligned_lh = self.frequency_reconstruction(aligned_lh_low, aligned_lh_high)
        aligned_hl = self.frequency_reconstruction(aligned_hl_low, aligned_hl_high)
        aligned_hh = self.frequency_reconstruction(aligned_hh_low, aligned_hh_high)
        
        return {
            'LL': aligned_ll,
            'LH': aligned_lh,
            'HL': aligned_hl,
            'HH': aligned_hh
        }
    
    def align_low_freq_component(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """对齐低频分量"""
        # 简单的特征对齐（可以扩展为更复杂的方法）
        return source + 0.1 * (reference - source)
    
    def align_high_freq_component(self, source: torch.Tensor, *references) -> torch.Tensor:
        """对齐高频分量"""
        # 使用多个参考的平均值进行对齐
        ref_mean = torch.stack(references).mean(dim=0)
        return source + 0.1 * (ref_mean - source)

class ModalAlignmentModule(nn.Module):
    """模态对齐主模块 - 整合子带对齐和频率对齐"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 wavelet_dim: int = 64,
                 num_modalities: int = 4,
                 temperature: float = 0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # 子带对齐模块（为每个子带创建一个）
        self.subband_aligners = nn.ModuleDict({
            'LL': SubbandAlignmentModule(feature_dim, num_modalities, temperature),
            'LH': SubbandAlignmentModule(feature_dim, num_modalities, temperature),
            'HL': SubbandAlignmentModule(feature_dim, num_modalities, temperature),
            'HH': SubbandAlignmentModule(feature_dim, num_modalities, temperature)
        })
        
        # 频率对齐模块（为每个模态创建一个）
        self.frequency_aligners = nn.ModuleDict()
        
    def add_modality(self, modality_name: str):
        """为新模态添加频率对齐器"""
        aligner = FrequencyAlignmentModule(self.feature_dim, 64)
        
        # 确保新模块在正确的设备上
        if hasattr(self, 'subband_aligners') and len(self.subband_aligners) > 0:
            # 使用已有模块的设备
            device = next(self.subband_aligners.parameters()).device
            aligner = aligner.to(device)
        
        self.frequency_aligners[modality_name] = aligner
    
    def forward(self, 
                multimodal_features: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        对齐多模态特征
        Args:
            multimodal_features: 多模态特征字典
                {modality: {'subbands': {subband: features}}}
        Returns:
            对齐后的特征字典
        """
        aligned_features = {}
        
        # 收集所有子带特征
        subband_collections = {'LL': {}, 'LH': {}, 'HL': {}, 'HH': {}}
        
        for modality, modal_features in multimodal_features.items():
            subbands = modal_features['subbands']
            for subband, features in subbands.items():
                subband_collections[subband][modality] = features
        
        # 对每个子带进行模态间对齐
        aligned_subbands = {}
        for subband, subband_features in subband_collections.items():
            if len(subband_features) > 1:  # 只有多个模态时才需要对齐
                aligned_subbands[subband] = self.subband_aligners[subband](subband_features)
            else:
                aligned_subbands[subband] = subband_features
        
        # 对每个模态进行频率对齐
        for modality in multimodal_features.keys():
            if modality not in self.frequency_aligners:
                self.add_modality(modality)
            
            # 收集该模态的所有子带特征
            modality_subbands = {}
            for subband in ['LL', 'LH', 'HL', 'HH']:
                if modality in aligned_subbands[subband]:
                    modality_subbands[subband] = aligned_subbands[subband][modality]
            
            # 频率对齐
            if len(modality_subbands) == 4:
                freq_aligned = self.frequency_aligners[modality].align_frequency_components(
                    modality_subbands['LL'],
                    modality_subbands['LH'], 
                    modality_subbands['HL'],
                    modality_subbands['HH']
                )
                
                aligned_features[modality] = {
                    'subbands': freq_aligned,
                    'global': multimodal_features[modality].get('global', None)
                }
            else:
                # 如果子带不完整，保持原特征
                aligned_features[modality] = multimodal_features[modality]
        
        return aligned_features
