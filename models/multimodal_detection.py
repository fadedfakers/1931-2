# 多模态物体检测模型 - 从异物检测改为多类别物体检测
# 支持分类、边界框回归、分割、不确定性估计

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from config import Config

from .learnable_wavelet import LearnableWaveletTransform
from .feature_extractor import MultiModalFeatureExtractor
from .modal_alignment import ModalAlignmentModule
from .cross_attention import CrossAttentionFusion
from .detection_head import DetectionHead, SegmentationHead, UncertaintyEstimator
from .detection_losses import DetectionLossCombined, FocalLoss, ContrastiveAlignmentLoss
from data_processing.multimodal_processor import MultiModalProcessor

from utils.label_encoder import LabelEncoder

class MultiModalDetectionModel(nn.Module):
    """多模态物体检测模型"""
    
    def __init__(self, config: Config):
        super().__init__()
        
        self.config = config
        self.num_classes = config.model.num_detection_classes
        
        # 初始化 LabelEncoder
        target_h, target_w = config.data.image_size
        scale = 2 ** config.wavelet.decomposition_levels
        self.label_encoder = LabelEncoder(
            image_size=config.data.image_size,
            feature_size=(target_h // scale, target_w // scale),
            anchor_sizes=config.model.anchor_sizes,
            anchor_ratios=config.model.anchor_ratios
        )
        
        # 数据处理器
        self.data_processor = MultiModalProcessor(
            image_size=config.data.image_size,
            lidar_points=config.data.lidar_points,
            normalize=True
        )
        
        # 构建模态配置
        self.modality_configs = self._build_modality_configs()
        
        # 特征提取器
        self.feature_extractor = MultiModalFeatureExtractor(
            modality_configs=self.modality_configs,
            wavelet_config=self._build_wavelet_config(),
            feature_dim=config.model.feature_dim
        )
        
        # 模态对齐模块
        self.modal_alignment = ModalAlignmentModule(
            feature_dim=config.model.feature_dim,
            wavelet_dim=config.wavelet.wavelet_dim,
            num_modalities=len(config.data.modalities),
            temperature=0.1
        )
        
        # 交叉注意力融合（支持伯努利mask）
        self.cross_attention_fusion = CrossAttentionFusion(
            feature_dim=config.model.feature_dim,
            num_heads=config.model.num_heads,
            num_layers=3,
            dropout=config.model.dropout,
            mask_ratio=config.training.mask_ratio,
            use_reversibility=True
        )
        
        # 检测头
        if config.model.use_detection_head:
            num_anchors = len(config.model.anchor_sizes) * len(config.model.anchor_ratios)
            self.detection_head = DetectionHead(
                feature_dim=config.model.feature_dim,
                num_classes=self.num_classes,
                num_anchors=num_anchors
            )
        else:
            self.detection_head = None
        
        # 分割头（轨道分割）
        if config.model.use_segmentation_head:
            self.segmentation_head = SegmentationHead(
                feature_dim=config.model.feature_dim,
                num_classes=2  # 背景 + 轨道
            )
        else:
            self.segmentation_head = None
        
        # 不确定性估计
        self.uncertainty_estimator = UncertaintyEstimator(
            feature_dim=config.model.feature_dim,
            num_classes=self.num_classes,
            dropout_rate=config.model.dropout,
            num_samples=10
        )
        
        # 损失函数
        self.loss_fn = DetectionLossCombined(
            num_classes=self.num_classes,
            lambda_cls=config.training.lambda_cls,
            lambda_box=config.training.lambda_box,
            lambda_seg=config.training.lambda_seg,
            lambda_align=config.training.lambda_align,
            focal_alpha=config.training.focal_loss_alpha,
            focal_gamma=config.training.focal_loss_gamma
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _build_modality_configs(self) -> Dict[str, Dict]:
        """构建模态配置"""
        modality_configs = {}
        
        for modality in self.config.data.modalities:
            if 'rgb' in modality.lower():
                modality_configs[modality] = {
                    'channels': 3,
                    'type': 'rgb'
                }
            elif 'ir' in modality.lower():
                modality_configs[modality] = {
                    'channels': 1,
                    'type': 'ir'
                }
            elif 'lidar' in modality.lower():
                modality_configs[modality] = {
                    'channels': 3,
                    'type': 'lidar'
                }
            elif 'radar' in modality.lower():
                modality_configs[modality] = {
                    'channels': 3,
                    'type': 'radar'
                }
        
        return modality_configs
    
    def _build_wavelet_config(self) -> Dict:
        """构建小波配置"""
        return {
            'filter_length': 8,
            'init_wavelet': self.config.wavelet.init_wavelet,
            'decomposition_levels': self.config.wavelet.decomposition_levels
        }
    
    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            torch.nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def _apply_bernoulli_mask(self, 
                              multimodal_data: Dict[str, torch.Tensor],
                              mask_prob: float = 0.3) -> Dict[str, torch.Tensor]:
        """
        应用伯努利分布的mask训练
        Args:
            multimodal_data: 多模态数据
            mask_prob: 每个模态被mask的概率
        Returns:
            掩码后的数据
        """
        masked_data = {}
        mask_info = {}
        
        for modality, data in multimodal_data.items():
            # 伯努利采样：每个模态独立决定是否被mask
            should_mask = torch.rand(1).item() < mask_prob
            
            if should_mask and self.training:
                # 创建零掩码（或使用特殊token）
                if isinstance(data, torch.Tensor):
                    if data.dim() == 4:  # 图像 [B, C, H, W]
                        masked_data[modality] = torch.zeros_like(data)
                    elif data.dim() == 3:  # 点云 [B, N, 3]
                        masked_data[modality] = torch.zeros_like(data)
                    else:
                        masked_data[modality] = torch.zeros_like(data)
                else:
                    masked_data[modality] = data
                mask_info[modality] = True
            else:
                masked_data[modality] = data
                mask_info[modality] = False
        
        return masked_data, mask_info
    
    def forward(self,
                multimodal_data: Dict[str, torch.Tensor],
                training: bool = True) -> Dict[str, torch.Tensor]:
        """
        前向传播
        Args:
            multimodal_data: 多模态输入数据
            training: 是否训练模式
        Returns:
            输出字典包含检测结果、分割结果、不确定性等
        """
        # 应用伯努利mask（训练时）
        if training and self.config.training.use_bernoulli_mask:
            masked_data, mask_info = self._apply_bernoulli_mask(
                multimodal_data,
                mask_prob=self.config.training.mask_probability
            )
        else:
            masked_data = multimodal_data
            mask_info = {mod: False for mod in multimodal_data.keys()}
        
        # 1. 数据预处理
        processed_data = self.data_processor(masked_data)
        
        # 2. 特征提取（包含小波变换）
        extracted_features = self.feature_extractor(processed_data)
        
        # 3. 模态对齐
        aligned_features = self.modal_alignment(extracted_features)
        
        # 4. 准备融合输入
        fusion_input = self._prepare_fusion_input(aligned_features)
        
        # 5. 交叉注意力融合
        fusion_results = self.cross_attention_fusion(fusion_input, training=training)
        
        # 6. 提取特征图（用于检测和分割）
        fused_features = fusion_results['fused_features']  # [B, N, D]
        global_features = fusion_results['global_features']  # [B, D]
        
        # 将融合特征转换为特征图格式（如果需要）
        # 假设融合特征可以reshape为特征图
        feature_map = self._features_to_map(fused_features)
        
        # 7. 构建输出
        outputs = {
            'global_features': global_features,
            'fused_features': fused_features,
            'feature_map': feature_map,
            'mask_info': mask_info
        }
        
        # 8. 检测输出
        if self.detection_head is not None:
            det_outputs = self.detection_head(feature_map)
            outputs.update(det_outputs)
        
        # 9. 分割输出
        if self.segmentation_head is not None:
            seg_logits = self.segmentation_head(feature_map)
            outputs['seg_logits'] = seg_logits
        
        # 10. 不确定性估计
        uncertainty_outputs = self.uncertainty_estimator(global_features, training=training)
        outputs.update(uncertainty_outputs)
        
        return outputs
    
    def _prepare_fusion_input(self, aligned_features: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """准备融合输入，保持 32x32 分辨率以利于检测"""
        fusion_input = {}
        
        for modality, modal_features in aligned_features.items():
            subbands = modal_features['subbands']
            if len(subbands) == 4:
                subband_list = [subbands['LL'], subbands['LH'], subbands['HL'], subbands['HH']]
                combined_subbands = torch.cat(subband_list, dim=1)
                # 保持 32x32 分辨率
                pooled_subbands = F.adaptive_avg_pool2d(combined_subbands, (32, 32))
                fusion_input[f'{modality}_subbands'] = pooled_subbands
            
            if 'global' in modal_features and modal_features['global'] is not None:
                global_feat = modal_features['global']
                if global_feat.dim() == 4:
                    # 保持 32x32 分辨率
                    global_feat = F.adaptive_avg_pool2d(global_feat, (32, 32))
                fusion_input[f'{modality}_global'] = global_feat
        
        return fusion_input
    
    def _features_to_map(self, features: torch.Tensor) -> torch.Tensor:
        """
        将序列特征转换为特征图，修复暴力 reshape 的 bug
        Args:
            features: [B, N, D] 序列特征（通常是小波变换后的特征拼接）
        Returns:
            feature_map: [B, D, H, W] 特征图
        """
        B, N, D = features.shape
        
        # 这里的重构逻辑：
        # 我们不再假设 N 是 H*W 的简单排列。
        # 如果是小波变换分解出的子带（如 LL, LH, HL, HH），
        # 它们应该在特征提取阶段就保持 [B, C, H, W] 形状。
        # 如果这里收到的已经是扁平化的序列，我们使用配置中定义的 image_size 来推导 H, W
        
        target_h, target_w = self.config.data.image_size
        # 经过 3 层小波分解（Level 3），空间分辨率通常会缩小 2^3 = 8 倍
        scale_factor = 2 ** self.config.wavelet.decomposition_levels
        feat_h, feat_w = target_h // scale_factor, target_w // scale_factor
        
        if N == feat_h * feat_w:
            feature_map = features.view(B, feat_h, feat_w, D).permute(0, 3, 1, 2)
        else:
            # 如果维度不匹配，说明特征提取器输出的序列长度发生了变化（如加入了 Global Token）
            # 此时我们取前 feat_h * feat_w 个元素进行还原
            valid_n = feat_h * feat_w
            feature_map = features[:, :valid_n, :].view(B, feat_h, feat_w, D).permute(0, 3, 1, 2)
            
        return feature_map
    
    def compute_loss(self,
                     outputs: Dict[str, torch.Tensor],
                     targets: Dict[str, Any],
                     alignment_features: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        计算损失，支持新的目标检测格式
        """
        # 1. 编码 Targets
        batch_boxes = targets['boxes']
        batch_labels = targets['labels']
        batch_masks = targets['masks']
        
        encoded_targets = {
            'cls_labels': [],
            'bbox_targets': [],
            'seg_masks': batch_masks  # 分割掩码可以直接使用
        }
        
        for i in range(len(batch_boxes)):
            encoded = self.label_encoder.encode(batch_boxes[i], batch_labels[i])
            encoded_targets['cls_labels'].append(encoded['cls_labels'])
            encoded_targets['bbox_targets'].append(encoded['bbox_targets'])
            
        encoded_targets['cls_labels'] = torch.stack(encoded_targets['cls_labels']).to(batch_masks.device)
        encoded_targets['bbox_targets'] = torch.stack(encoded_targets['bbox_targets']).to(batch_masks.device)
        
        # 2. 提取对齐特征
        if alignment_features is None:
            alignment_features = {}
            if 'rgb_features' in outputs and 'lidar_features' in outputs:
                alignment_features['rgb_features'] = outputs['rgb_features']
                alignment_features['lidar_features'] = outputs['lidar_features']
        
        # 3. 调用组合损失函数
        losses = self.loss_fn(outputs, encoded_targets, alignment_features)
        
        return losses
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'MultiModalDetection',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'modalities': list(self.modality_configs.keys()),
            'num_classes': self.num_classes,
            'feature_dim': self.config.model.feature_dim,
            'has_detection_head': self.detection_head is not None,
            'has_segmentation_head': self.segmentation_head is not None
        }

