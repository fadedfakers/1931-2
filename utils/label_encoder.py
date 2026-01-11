import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple

class LabelEncoder:
    """
    将原始的 [N, 4] boxes 和 [N] labels 编码为 
    [num_anchors, H, W] 的分类标签和 [num_anchors, 4, H, W] 的回归目标
    """
    def __init__(self, 
                 image_size: Tuple[int, int],
                 feature_size: Tuple[int, int],
                 anchor_sizes: List[float],
                 anchor_ratios: List[float]):
        self.image_size = image_size
        self.feature_size = feature_size
        self.anchor_sizes = anchor_sizes
        self.anchor_ratios = anchor_ratios
        self.num_anchors = len(anchor_sizes) * len(anchor_ratios)
        
        # 预计算所有 Anchor 的中心点
        self.anchors = self._generate_anchors()

    def _generate_anchors(self) -> torch.Tensor:
        """生成所有 Anchor [H*W*num_anchors, 4]"""
        h, w = self.feature_size
        stride_h = self.image_size[0] / h
        stride_w = self.image_size[1] / w
        
        # 网格中心
        shift_x = torch.arange(0, w) * stride_w + stride_w / 2
        shift_y = torch.arange(0, h) * stride_h + stride_h / 2
        shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij')
        
        # [H, W, num_anchors, 4]
        anchors = torch.zeros((h, w, self.num_anchors, 4))
        for i, size in enumerate(self.anchor_sizes):
            for j, ratio in enumerate(self.anchor_ratios):
                idx = i * len(self.anchor_ratios) + j
                anchors[:, :, idx, 0] = shift_x
                anchors[:, :, idx, 1] = shift_y
                anchors[:, :, idx, 2] = size * (ratio ** 0.5)
                anchors[:, :, idx, 3] = size / (ratio ** 0.5)
                
        return anchors.view(-1, 4)

    def encode(self, boxes: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        编码逻辑：Max-IoU 匹配
        Args:
            boxes: [N, 4] 真实框 (x1, y1, x2, y2)
            labels: [N] 类别标签
        """
        num_anchors_total = self.anchors.size(0)
        cls_labels = torch.zeros(num_anchors_total, dtype=torch.long)
        bbox_targets = torch.zeros((num_anchors_total, 4))
        
        if boxes.shape[0] == 0:
            return {
                'cls_labels': cls_labels.view(self.num_anchors, *self.feature_size),
                'bbox_targets': bbox_targets.view(self.num_anchors, 4, *self.feature_size)
            }
            
        # 1. 计算 IoU 矩阵 [num_anchors, N]
        anchors_xyxy = self._xywh_to_xyxy(self.anchors)
        iou_matrix = self._calculate_iou(anchors_xyxy, boxes)
        
        # 2. 为每个 Anchor 找到最匹配的 Ground Truth
        best_gt_iou, best_gt_idx = iou_matrix.max(dim=1)
        
        # 3. 设定阈值 (IoU > 0.5 为正样本, < 0.4 为背景)
        pos_mask = best_gt_iou >= 0.5
        neg_mask = best_gt_iou < 0.4
        
        # 4. 填充标签
        cls_labels[pos_mask] = labels[best_gt_idx[pos_mask]]
        cls_labels[neg_mask] = 0  # 背景
        cls_labels[~pos_mask & ~neg_mask] = -1  # 忽略区域
        
        # 5. 计算 BBox 回归目标 (Δx, Δy, Δw, Δh)
        if pos_mask.any():
            matched_gt_boxes = boxes[best_gt_idx[pos_mask]]
            bbox_targets[pos_mask] = self._calculate_deltas(self.anchors[pos_mask], matched_gt_boxes)
        
        return {
            'cls_labels': cls_labels.view(self.num_anchors, *self.feature_size),
            'bbox_targets': bbox_targets.view(self.num_anchors, 4, *self.feature_size)
        }

    def _xywh_to_xyxy(self, boxes: torch.Tensor) -> torch.Tensor:
        res = boxes.clone()
        res[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        res[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        res[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        res[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return res

    def _calculate_iou(self, anchors: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        # anchors: [A, 4], boxes: [N, 4]
        lt = torch.max(anchors[:, None, :2], boxes[:, :2])
        rb = torch.min(anchors[:, None, 2:], boxes[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, :, 0] * wh[:, :, 1]
        area_a = (anchors[:, 2] - anchors[:, 0]) * (anchors[:, 3] - anchors[:, 1])
        area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return inter / (area_a[:, None] + area_b - inter)

    def _calculate_deltas(self, anchors: torch.Tensor, gts: torch.Tensor) -> torch.Tensor:
        # GT 是 xyxy 格式，先转为 xywh
        gt_w = gts[:, 2] - gts[:, 0]
        gt_h = gts[:, 3] - gts[:, 1]
        gt_cx = gts[:, 0] + gt_w / 2
        gt_cy = gts[:, 1] + gt_h / 2
        
        dx = (gt_cx - anchors[:, 0]) / anchors[:, 2]
        dy = (gt_cy - anchors[:, 1]) / anchors[:, 3]
        dw = torch.log(gt_w / anchors[:, 2])
        dh = torch.log(gt_h / anchors[:, 3])
        return torch.stack([dx, dy, dw, dh], dim=1)
