# 交叉注意力机制 - 效仿Transformer的自注意力机制，利用小波函数的可逆性
# 实现多模态特征融合和掩码训练策略

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional

class MultiHeadCrossAttention(nn.Module):
    """多头交叉注意力模块"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 temperature: float = 1.0):
        super().__init__()
        
        assert feature_dim % num_heads == 0
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.temperature = temperature
        
        # 线性变换层
        self.query_projection = nn.Linear(feature_dim, feature_dim)
        self.key_projection = nn.Linear(feature_dim, feature_dim)
        self.value_projection = nn.Linear(feature_dim, feature_dim)
        
        # 输出投影
        self.output_projection = nn.Linear(feature_dim, feature_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(feature_dim)
        
    def forward(self, 
                query: torch.Tensor,
                key: torch.Tensor, 
                value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        交叉注意力前向传播
        Args:
            query: 查询张量 [B, N_q, D]
            key: 键张量 [B, N_k, D]
            value: 值张量 [B, N_v, D]
            mask: 注意力掩码 [B, N_q, N_k]
        Returns:
            注意力输出 [B, N_q, D]
        """
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)
        
        # 添加位置编码
        query = self.positional_encoding(query)
        key = self.positional_encoding(key)
        value = self.positional_encoding(value)
        
        # 线性变换
        Q = self.query_projection(query)  # [B, N_q, D]
        K = self.key_projection(key)      # [B, N_k, D]
        V = self.value_projection(value)  # [B, N_v, D]
        
        # 重塑为多头形式
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N_q, D_h]
        K = K.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N_k, D_h]
        V = V.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N_v, D_h]
        
        # 计算注意力分数
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (math.sqrt(self.head_dim) * self.temperature)
        
        # 应用掩码
        if mask is not None:
            mask = mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # 应用softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        attention_output = torch.matmul(attention_weights, V)  # [B, H, N_q, D_h]
        
        # 重塑回原始形状
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.feature_dim
        )
        
        # 输出投影
        output = self.output_projection(attention_output)
        
        return output

class PositionalEncoding(nn.Module):
    """位置编码模块"""
    
    def __init__(self, feature_dim: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, feature_dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, feature_dim, 2).float() * 
                           -(math.log(10000.0) / feature_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        添加位置编码
        Args:
            x: 输入张量 [B, N, D]
        Returns:
            添加位置编码后的张量
        """
        return x + self.pe[:, :x.size(1)]

class WaveletReversibilityModule(nn.Module):
    """小波可逆性模块 - 利用小波变换的可逆性进行特征重构"""
    
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # 可逆变换层
        self.forward_transform = nn.Linear(feature_dim, feature_dim)
        self.inverse_transform = nn.Linear(feature_dim, feature_dim)
        
        # 残差连接
        self.residual_weight = nn.Parameter(torch.ones(1))
        
    def forward_pass(self, x: torch.Tensor) -> torch.Tensor:
        """前向变换"""
        return self.forward_transform(x)
    
    def inverse_pass(self, x: torch.Tensor) -> torch.Tensor:
        """逆变换"""
        return self.inverse_transform(x)
    
    def reversible_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        可逆前向传播
        Args:
            x: 输入特征
        Returns:
            transformed: 变换后的特征
            residual: 残差信息
        """
        transformed = self.forward_pass(x)
        residual = x - self.inverse_pass(transformed) * self.residual_weight
        
        return transformed, residual
    
    def reversible_backward(self, transformed: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        可逆反向传播
        Args:
            transformed: 变换后的特征
            residual: 残差信息
        Returns:
            原始特征的重构
        """
        reconstructed = self.inverse_pass(transformed) * self.residual_weight + residual
        return reconstructed

class MaskedAttentionModule(nn.Module):
    """掩码注意力模块 - 实现掩码训练策略"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 num_heads: int = 8,
                 mask_ratio: float = 0.15,
                 dropout: float = 0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.mask_ratio = mask_ratio
        
        # 交叉注意力
        self.cross_attention = MultiHeadCrossAttention(
            feature_dim, num_heads, dropout
        )
        
        # 掩码token
        self.mask_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        
        # 重构网络
        self.reconstruction_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.ReLU(),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
    def create_random_mask(self, 
                          batch_size: int, 
                          seq_len: int, 
                          device: torch.device) -> torch.Tensor:
        """
        创建随机掩码
        Args:
            batch_size: 批大小
            seq_len: 序列长度
            device: 设备
        Returns:
            掩码张量 [B, N] (1表示保留，0表示掩码)
        """
        mask = torch.rand(batch_size, seq_len, device=device) > self.mask_ratio
        return mask.float()
    
    def apply_mask(self, 
                   features: torch.Tensor, 
                   mask: torch.Tensor) -> torch.Tensor:
        """
        应用掩码到特征
        Args:
            features: 输入特征 [B, N, D]
            mask: 掩码 [B, N]
        Returns:
            掩码后的特征
        """
        batch_size, seq_len, _ = features.shape
        
        # 扩展掩码token
        mask_tokens = self.mask_token.expand(batch_size, seq_len, -1)
        
        # 应用掩码
        mask_expanded = mask.unsqueeze(-1).expand_as(features)
        masked_features = features * mask_expanded + mask_tokens * (1 - mask_expanded)
        
        return masked_features
    
    def forward(self, 
                features: torch.Tensor,
                context_features: Optional[torch.Tensor] = None,
                training: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        掩码注意力前向传播
        Args:
            features: 输入特征 [B, N, D]
            context_features: 上下文特征 [B, M, D]
            training: 是否训练模式
        Returns:
            attended_features: 注意力输出
            reconstructed_features: 重构特征
            mask: 使用的掩码
        """
        batch_size, seq_len, _ = features.shape
        device = features.device
        
        if training:
            # 创建随机掩码
            mask = self.create_random_mask(batch_size, seq_len, device)
            
            # 应用掩码
            masked_features = self.apply_mask(features, mask)
        else:
            mask = torch.ones(batch_size, seq_len, device=device)
            masked_features = features
        
        # 如果没有上下文特征，使用自注意力
        if context_features is None:
            context_features = masked_features
        
        # 交叉注意力
        attended_features = self.cross_attention(
            query=masked_features,
            key=context_features,
            value=context_features
        )
        
        # 重构原始特征
        reconstructed_features = self.reconstruction_head(attended_features)
        
        return attended_features, reconstructed_features, mask

class CrossAttentionFusion(nn.Module):
    """交叉注意力融合模块 - 主要的多模态融合组件"""
    
    def __init__(self, 
                 feature_dim: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 mask_ratio: float = 0.15,
                 use_reversibility: bool = True):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.use_reversibility = use_reversibility
        
        # 多层交叉注意力
        self.attention_layers = nn.ModuleList([
            MaskedAttentionModule(feature_dim, num_heads, mask_ratio, dropout)
            for _ in range(num_layers)
        ])
        
        # 小波可逆性模块
        if use_reversibility:
            self.reversibility_modules = nn.ModuleList([
                WaveletReversibilityModule(feature_dim)
                for _ in range(num_layers)
            ])
        
        # 层归一化
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(feature_dim) for _ in range(num_layers)
        ])
        
        # 最终融合层
        self.final_fusion = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
    def prepare_multimodal_input(self, 
                                multimodal_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        准备多模态输入
        Args:
            multimodal_features: 多模态特征字典
        Returns:
            合并的特征张量 [B, N_total, D]
        """
        processed: List[torch.Tensor] = []
        batch_sizes: List[int] = []
        devices: List[torch.device] = []
        
        # 预处理：展平空间维、通道投影到feature_dim
        for modality, features in multimodal_features.items():
            if features.dim() == 4:  # [B, C, H, W]
                B, C, H, W = features.shape
                features = features.view(B, C, -1).permute(0, 2, 1)  # [B, H*W, C]
                if C != self.feature_dim:
                    projection_key = f"{modality}_projection_{C}"
                    if not hasattr(self, '_projections'):
                        self._projections = nn.ModuleDict()
                    if projection_key not in self._projections:
                        proj = nn.Linear(C, self.feature_dim)
                        if hasattr(self, 'attention_layers') and len(self.attention_layers) > 0:
                            device = next(self.attention_layers.parameters()).device
                            proj = proj.to(device)
                        self._projections[projection_key] = proj
                    features = self._projections[projection_key](features)
            elif features.dim() == 3:  # [B, N, D]
                B, N, D = features.shape
                if D != self.feature_dim:
                    projection_key = f"{modality}_projection_{D}"
                    if not hasattr(self, '_projections'):
                        self._projections = nn.ModuleDict()
                    if projection_key not in self._projections:
                        proj = nn.Linear(D, self.feature_dim)
                        if hasattr(self, 'attention_layers') and len(self.attention_layers) > 0:
                            device = next(self.attention_layers.parameters()).device
                            proj = proj.to(device)
                        self._projections[projection_key] = proj
                    features = self._projections[projection_key](features)
            else:
                raise ValueError(f"不支持的特征维度: {features.dim()} for modality {modality}")
            processed.append(features)
            batch_sizes.append(features.shape[0])
            devices.append(features.device)
        
        # 统一到相同batch size（取最小的，避免复制开销）
        target_B = min(batch_sizes) if batch_sizes else 0
        if target_B == 0:
            raise RuntimeError("空的多模态特征输入")
        
        normalized_features: List[torch.Tensor] = []
        for feat in processed:
            B = feat.shape[0]
            if B == target_B:
                normalized_features.append(feat)
            elif B > target_B:
                normalized_features.append(feat[:target_B])
            else:  # B < target_B，用最后一个样本重复填充
                pad = feat[-1:].expand(target_B - B, -1, -1)
                normalized_features.append(torch.cat([feat, pad], dim=0))
        
        # 确保都在同一设备（以第一项为准）
        target_device = normalized_features[0].device
        normalized_features = [f.to(target_device) for f in normalized_features]
        
        combined_features = torch.cat(normalized_features, dim=1)  # [B, N_total, D]
        return combined_features
    
    def forward(self, 
                multimodal_features: Dict[str, torch.Tensor],
                training: bool = True) -> Dict[str, torch.Tensor]:
        """
        交叉注意力融合前向传播
        Args:
            multimodal_features: 多模态特征字典
            training: 是否训练模式
        Returns:
            融合结果字典
        """
        # 准备输入
        combined_features = self.prepare_multimodal_input(multimodal_features)
        
        current_features = combined_features
        reconstruction_losses = []
        reversibility_info = []
        
        # 多层注意力处理
        for i in range(self.num_layers):
            # 层归一化
            normalized_features = self.layer_norms[i](current_features)
            
            # 可逆性处理
            if self.use_reversibility:
                transformed_features, residual = self.reversibility_modules[i].reversible_forward(
                    normalized_features
                )
                reversibility_info.append((transformed_features, residual))
            else:
                transformed_features = normalized_features
            
            # 掩码注意力
            attended_features, reconstructed_features, mask = self.attention_layers[i](
                transformed_features, training=training
            )
            
            # 残差连接
            current_features = current_features + attended_features
            
            # 记录重构损失（用于训练）
            if training:
                reconstruction_loss = F.mse_loss(
                    reconstructed_features * (1 - mask.unsqueeze(-1)),
                    combined_features * (1 - mask.unsqueeze(-1))
                )
                reconstruction_losses.append(reconstruction_loss)
        
        # 最终融合
        fused_features = self.final_fusion(current_features)
        
        # 全局池化得到最终表示
        global_features = torch.mean(fused_features, dim=1)  # [B, D]
        
        results = {
            'fused_features': fused_features,
            'global_features': global_features,
        }
        
        if training:
            results['reconstruction_losses'] = reconstruction_losses
            results['reversibility_info'] = reversibility_info
        
        return results
    
    def reconstruct_from_reversibility(self, reversibility_info: List[Tuple]) -> torch.Tensor:
        """
        从可逆性信息重构原始特征
        Args:
            reversibility_info: 可逆性信息列表
        Returns:
            重构的原始特征
        """
        if not self.use_reversibility or not reversibility_info:
            return None
        
        # 从最后一层开始逆向重构
        current_features = None
        for i in reversed(range(len(reversibility_info))):
            transformed, residual = reversibility_info[i]
            reconstructed = self.reversibility_modules[i].reversible_backward(
                transformed, residual
            )
            current_features = reconstructed
        
        return current_features
