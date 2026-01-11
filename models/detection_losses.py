# 检测损失函数模块
# 实现：Focal Loss, IoU Loss, Dice Loss, Contrastive Loss

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import math

class FocalLoss(nn.Module):
    """Focal Loss - 用于处理类别不平衡"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, num_classes] 分类logits
            targets: [B] 或 [B, num_classes] 目标标签
        Returns:
            loss: 标量损失
        """
        # 转换为one-hot（如果是类别索引）
        if targets.dim() == 1:
            num_classes = inputs.size(1)
            targets_one_hot = F.one_hot(targets, num_classes).float()
        else:
            targets_one_hot = targets
        
        # 计算交叉熵
        ce_loss = F.cross_entropy(inputs, targets_one_hot.argmax(dim=-1), reduction='none')
        
        # 计算pt（预测概率）
        pt = torch.exp(-ce_loss)
        
        # 计算alpha权重
        if isinstance(self.alpha, (float, int)):
            alpha_t = self.alpha
        else:
            alpha_t = self.alpha[targets_one_hot.argmax(dim=-1)]
        
        # Focal Loss
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class IoULoss(nn.Module):
    """IoU Loss - 用于边界框回归"""
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_boxes: [B, 4] 预测边界框 [x, y, w, h]
            target_boxes: [B, 4] 目标边界框 [x, y, w, h]
        Returns:
            loss: IoU损失
        """
        # 转换为 [x1, y1, x2, y2] 格式
        pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
        pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
        pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
        pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2
        
        target_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
        target_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
        target_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
        target_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2
        
        # 计算交集
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        
        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
        
        # 计算并集
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area
        
        # 计算IoU
        iou = inter_area / (union_area + 1e-8)
        
        # IoU Loss = 1 - IoU
        iou_loss = 1 - iou
        
        if self.reduction == 'mean':
            return iou_loss.mean()
        elif self.reduction == 'sum':
            return iou_loss.sum()
        else:
            return iou_loss


class DiceLoss(nn.Module):
    """Dice Loss - 用于分割任务"""
    
    def __init__(self, smooth: float = 1e-6, reduction: str = 'mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, num_classes, H, W] 预测logits
            target: [B, H, W] 或 [B, num_classes, H, W] 目标掩码
        Returns:
            loss: Dice损失
        """
        # 转换为概率
        pred_probs = F.softmax(pred, dim=1)
        
        # 转换target为one-hot（如果是类别索引）
        if target.dim() == 3:
            num_classes = pred.size(1)
            target_one_hot = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()
        else:
            target_one_hot = target
        
        # 展平
        pred_flat = pred_probs.view(pred_probs.size(0), pred_probs.size(1), -1)  # [B, C, H*W]
        target_flat = target_one_hot.view(target_one_hot.size(0), target_one_hot.size(1), -1)
        
        # 计算Dice系数（对每个类别）
        intersection = (pred_flat * target_flat).sum(dim=2)  # [B, C]
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)  # [B, C]
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice  # [B, C]
        
        # 平均所有类别
        dice_loss = dice_loss.mean(dim=1)  # [B]
        
        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class ContrastiveAlignmentLoss(nn.Module):
    """对比对齐损失 - 用于拉近RGB和LiDAR特征"""
    
    def __init__(self, temperature: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(self, 
                features1: torch.Tensor, 
                features2: torch.Tensor,
                positive_pairs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            features1: [B, D] 第一个模态的特征（如RGB）
            features2: [B, D] 第二个模态的特征（如LiDAR）
            positive_pairs: [B, B] 正样本对矩阵（可选，默认同一batch索引为正对）
        Returns:
            loss: 对比损失
        """
        # 归一化特征
        features1_norm = F.normalize(features1, p=2, dim=1)
        features2_norm = F.normalize(features2, p=2, dim=1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features1_norm, features2_norm.t()) / self.temperature  # [B, B]
        
        # 构建正样本对（默认：同一batch索引为正对）
        if positive_pairs is None:
            batch_size = features1.size(0)
            positive_pairs = torch.eye(batch_size, device=features1.device)
        
        # 计算对比损失（InfoNCE）
        # 对于每个样本，正样本是同一索引，负样本是其他索引
        labels = torch.arange(features1.size(0), device=features1.device)
        loss = F.cross_entropy(similarity_matrix, labels)
        
        return loss


class DetectionLossCombined(nn.Module):
    """组合检测损失：L_total = λ_cls L_Focal + λ_box L_IoU + λ_seg L_Dice + λ_align L_Contrast"""
    
    def __init__(self,
                 num_classes: int,
                 lambda_cls: float = 1.0,
                 lambda_box: float = 1.0,
                 lambda_seg: float = 0.5,
                 lambda_align: float = 0.3,
                 focal_alpha: float = 0.25,
                 focal_gamma: float = 2.0):
        super().__init__()
        
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.lambda_seg = lambda_seg
        self.lambda_align = lambda_align
        
        # 初始化各个损失函数
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.iou_loss = IoULoss()
        self.dice_loss = DiceLoss()
        self.contrast_loss = ContrastiveAlignmentLoss()
    
    def forward(self,
                outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                alignment_features: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        计算组合损失
        Args:
            outputs: 模型输出
                - cls_logits: [B, num_anchors*num_classes, H, W] 分类logits
                - bbox_preds: [B, num_anchors*4, H, W] 边界框预测
                - seg_logits: [B, num_classes, H, W] 分割logits（可选）
            targets: 目标标签
                - cls_labels: [B, num_anchors, H, W] 分类标签
                - bbox_targets: [B, num_anchors, 4, H, W] 边界框目标
                - seg_masks: [B, H, W] 分割掩码（可选）
            alignment_features: 对齐特征（用于对比损失）
                - rgb_features: [B, D]
                - lidar_features: [B, D]
        Returns:
            losses: 损失字典
        """
        losses = {}
        
        # 1. 分类损失（Focal Loss）
        if 'cls_logits' in outputs and 'cls_labels' in targets:
            cls_logits = outputs['cls_logits']
            cls_labels = targets['cls_labels']
            
            # 重塑为 [B*H*W*num_anchors, num_classes] 和 [B*H*W*num_anchors]
            B, _, H, W = cls_logits.shape
            num_anchors = cls_labels.size(1)
            num_classes = cls_logits.size(1) // num_anchors
            
            cls_logits_flat = cls_logits.view(B, num_anchors, num_classes, H, W)
            cls_logits_flat = cls_logits_flat.permute(0, 1, 3, 4, 2).contiguous()
            cls_logits_flat = cls_logits_flat.view(-1, num_classes)
            
            cls_labels_flat = cls_labels.view(-1)
            
            # 过滤掉背景（-1）或无效标签
            valid_mask = cls_labels_flat >= 0
            if valid_mask.sum() > 0:
                cls_loss = self.focal_loss(
                    cls_logits_flat[valid_mask],
                    cls_labels_flat[valid_mask]
                )
                losses['cls_loss'] = cls_loss
            else:
                losses['cls_loss'] = torch.tensor(0.0, device=cls_logits.device)
        
        # 2. 边界框损失（IoU Loss）
        if 'bbox_preds' in outputs and 'bbox_targets' in targets:
            bbox_preds = outputs['bbox_preds']
            bbox_targets = targets['bbox_targets']
            
            # 重塑为 [B*H*W*num_anchors, 4]
            B, _, H, W = bbox_preds.shape
            num_anchors = bbox_targets.size(1)
            
            bbox_preds_flat = bbox_preds.view(B, num_anchors, 4, H, W)
            bbox_preds_flat = bbox_preds_flat.permute(0, 1, 3, 4, 2).contiguous()
            bbox_preds_flat = bbox_preds_flat.view(-1, 4)
            
            bbox_targets_flat = bbox_targets.view(-1, 4)
            
            # 只计算正样本的损失
            if 'cls_labels' in targets:
                cls_labels_flat = targets['cls_labels'].view(-1)
                pos_mask = cls_labels_flat > 0  # 正样本
                
                if pos_mask.sum() > 0:
                    box_loss = self.iou_loss(
                        bbox_preds_flat[pos_mask],
                        bbox_targets_flat[pos_mask]
                    )
                    losses['box_loss'] = box_loss
                else:
                    losses['box_loss'] = torch.tensor(0.0, device=bbox_preds.device)
            else:
                losses['box_loss'] = torch.tensor(0.0, device=bbox_preds.device)
        
        # 3. 分割损失（Dice Loss）
        if 'seg_logits' in outputs and 'seg_masks' in targets:
            seg_logits = outputs['seg_logits']
            seg_masks = targets['seg_masks']
            seg_loss = self.dice_loss(seg_logits, seg_masks)
            losses['seg_loss'] = seg_loss
        
        # 4. 对齐损失（Contrastive Loss）
        if alignment_features is not None:
            if 'rgb_features' in alignment_features and 'lidar_features' in alignment_features:
                rgb_feat = alignment_features['rgb_features']
                lidar_feat = alignment_features['lidar_features']
                
                # 确保batch大小一致
                min_batch = min(rgb_feat.size(0), lidar_feat.size(0))
                rgb_feat = rgb_feat[:min_batch]
                lidar_feat = lidar_feat[:min_batch]
                
                align_loss = self.contrast_loss(rgb_feat, lidar_feat)
                losses['align_loss'] = align_loss
        
        # 计算总损失
        total_loss = (
            self.lambda_cls * losses.get('cls_loss', torch.tensor(0.0, device=next(iter(outputs.values())).device)) +
            self.lambda_box * losses.get('box_loss', torch.tensor(0.0, device=next(iter(outputs.values())).device)) +
            self.lambda_seg * losses.get('seg_loss', torch.tensor(0.0, device=next(iter(outputs.values())).device)) +
            self.lambda_align * losses.get('align_loss', torch.tensor(0.0, device=next(iter(outputs.values())).device))
        )
        
        losses['total_loss'] = total_loss
        
        return losses

