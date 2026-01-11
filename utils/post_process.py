import torch
import numpy as np
from typing import List, Dict, Any

def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """
    非极大值抑制 (NMS)
    Args:
        boxes: [N, 4] (x1, y1, x2, y2)
        scores: [N] 分数
        iou_threshold: IoU 阈值
    Returns:
        keep: 保留的索引
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long)
        
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    _, order = scores.sort(0, descending=True)
    
    keep = []
    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break
        i = order[0].item()
        keep.append(i)
        
        xx1 = torch.clamp(x1[order[1:]], min=x1[i])
        yy1 = torch.clamp(y1[order[1:]], min=y1[i])
        xx2 = torch.clamp(x2[order[1:]], max=x2[i])
        yy2 = torch.clamp(y2[order[1:]], max=y2[i])
        
        w = torch.clamp(xx2 - xx1, min=0.0)
        h = torch.clamp(yy2 - yy1, min=0.0)
        inter = w * h
        
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        
        ids = (ovr <= iou_threshold).nonzero().squeeze()
        if ids.numel() == 0:
            break
        order = order[ids + 1]
        
    return torch.tensor(keep, dtype=torch.long)

def decode_detections(cls_logits: torch.Tensor, 
                      bbox_preds: torch.Tensor, 
                      anchors: torch.Tensor,
                      conf_threshold: float = 0.5,
                      nms_threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    将模型输出解码为最终检测结果
    """
    # 1. 应用 Sigmoid 获取分数
    scores = torch.sigmoid(cls_logits)
    
    # 2. 这里的逻辑取决于具体实现，简化处理：
    # 假设每个 Anchor 预测一个类别
    max_scores, labels = scores.max(dim=-1)
    
    # 3. 过滤低分
    mask = max_scores > conf_threshold
    if not mask.any():
        return []
        
    keep_boxes = bbox_preds[mask]
    keep_scores = max_scores[mask]
    keep_labels = labels[mask]
    keep_anchors = anchors[mask]
    
    # 4. 还原 Box (dx, dy, dw, dh) -> (x1, y1, x2, y2)
    # x = dx * anchor_w + anchor_cx
    # w = exp(dw) * anchor_w
    # ... (与 LabelEncoder 逆向)
    
    # 5. 应用 NMS
    # keep_idx = nms(decoded_boxes, keep_scores, nms_threshold)
    
    return [] # 返回检测框列表
