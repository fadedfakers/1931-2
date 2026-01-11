# 检测评估指标模块
# 包括mAP、AP_small等检测专用指标

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

def compute_iou(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """
    计算IoU
    Args:
        box1: [N, 4] (x, y, w, h) 或 (x1, y1, x2, y2)
        box2: [M, 4]
    Returns:
        iou: [N, M]
    """
    # 转换为 (x1, y1, x2, y2) 格式
    if box1.shape[1] == 4:
        # 假设是 (x, y, w, h)
        box1_x1 = box1[:, 0] - box1[:, 2] / 2
        box1_y1 = box1[:, 1] - box1[:, 3] / 2
        box1_x2 = box1[:, 0] + box1[:, 2] / 2
        box1_y2 = box1[:, 1] + box1[:, 3] / 2
    else:
        box1_x1, box1_y1, box1_x2, box1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
    
    if box2.shape[1] == 4:
        box2_x1 = box2[:, 0] - box2[:, 2] / 2
        box2_y1 = box2[:, 1] - box2[:, 3] / 2
        box2_x2 = box2[:, 0] + box2[:, 2] / 2
        box2_y2 = box2[:, 1] + box2[:, 3] / 2
    else:
        box2_x1, box2_y1, box2_x2, box2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]
    
    # 计算交集
    inter_x1 = np.maximum(box1_x1[:, None], box2_x1[None, :])
    inter_y1 = np.maximum(box1_y1[:, None], box2_y1[None, :])
    inter_x2 = np.minimum(box1_x2[:, None], box2_x2[None, :])
    inter_y2 = np.minimum(box1_y2[:, None], box2_y2[None, :])
    
    inter_area = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    
    # 计算并集
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
    union_area = box1_area[:, None] + box2_area[None, :] - inter_area
    
    iou = inter_area / (union_area + 1e-8)
    return iou


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    计算平均精度（AP）
    Args:
        recalls: 召回率数组
        precisions: 精确率数组
    Returns:
        AP值
    """
    # 在recall=0处添加precision=0
    recalls = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[0.0], precisions, [0.0]])
    
    # 计算AP（使用11点插值或所有点）
    # 使用所有点插值（更准确）
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = np.maximum(precisions[i], precisions[i + 1])
    
    # 计算曲线下面积
    ap = 0.0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    
    return ap


def compute_detection_metrics(predictions: List[Dict],
                              targets: List[Dict],
                              iou_threshold: float = 0.5,
                              small_area_threshold: float = 32 * 32) -> Dict[str, float]:
    """
    计算检测指标（mAP、AP_small等）
    Args:
        predictions: 预测列表，每个元素包含：
            - boxes: [N, 4] 边界框
            - scores: [N] 置信度
            - labels: [N] 类别标签
        targets: 目标列表，每个元素包含：
            - boxes: [M, 4] 边界框
            - labels: [M] 类别标签
        iou_threshold: IoU阈值
        small_area_threshold: 小目标面积阈值（像素²）
    Returns:
        指标字典
    """
    # 收集所有类别
    all_classes = set()
    for pred in predictions:
        if 'labels' in pred:
            all_classes.update(pred['labels'].tolist())
    for tgt in targets:
        if 'labels' in tgt:
            all_classes.update(tgt['labels'].tolist())
    all_classes = sorted(list(all_classes))
    
    if len(all_classes) == 0:
        return {'mAP': 0.0, 'AP_small': 0.0}
    
    # 按类别计算AP
    aps = []
    aps_small = []
    
    for cls_id in all_classes:
        # 收集该类别的所有预测和目标
        cls_predictions = []
        cls_targets = []
        
        for i, (pred, tgt) in enumerate(zip(predictions, targets)):
            # 预测
            if 'labels' in pred and 'boxes' in pred and 'scores' in pred:
                cls_mask = pred['labels'] == cls_id
                if cls_mask.any():
                    cls_predictions.append({
                        'boxes': pred['boxes'][cls_mask].cpu().numpy() if isinstance(pred['boxes'], torch.Tensor) else pred['boxes'][cls_mask],
                        'scores': pred['scores'][cls_mask].cpu().numpy() if isinstance(pred['scores'], torch.Tensor) else pred['scores'][cls_mask],
                        'image_id': i
                    })
            
            # 目标
            if 'labels' in tgt and 'boxes' in tgt:
                cls_mask = tgt['labels'] == cls_id
                if cls_mask.any():
                    cls_targets.append({
                        'boxes': tgt['boxes'][cls_mask].cpu().numpy() if isinstance(tgt['boxes'], torch.Tensor) else tgt['boxes'][cls_mask],
                        'image_id': i
                    })
        
        # 计算该类别的AP
        if len(cls_predictions) == 0 or len(cls_targets) == 0:
            aps.append(0.0)
            aps_small.append(0.0)
            continue
        
        # 合并所有预测并按分数排序
        all_pred_boxes = []
        all_pred_scores = []
        all_pred_image_ids = []
        
        for pred in cls_predictions:
            for box, score in zip(pred['boxes'], pred['scores']):
                all_pred_boxes.append(box)
                all_pred_scores.append(score)
                all_pred_image_ids.append(pred['image_id'])
        
        if len(all_pred_boxes) == 0:
            aps.append(0.0)
            aps_small.append(0.0)
            continue
        
        # 按分数排序
        sorted_indices = np.argsort(all_pred_scores)[::-1]
        all_pred_boxes = np.array(all_pred_boxes)[sorted_indices]
        all_pred_scores = np.array(all_pred_scores)[sorted_indices]
        all_pred_image_ids = np.array(all_pred_image_ids)[sorted_indices]
        
        # 计算TP和FP
        tp = np.zeros(len(all_pred_boxes))
        fp = np.zeros(len(all_pred_boxes))
        matched_targets = defaultdict(set)  # 每个图像已匹配的目标索引
        
        for i, (pred_box, image_id) in enumerate(zip(all_pred_boxes, all_pred_image_ids)):
            # 找到该图像的目标
            image_targets = [tgt for tgt in cls_targets if tgt['image_id'] == image_id]
            
            if len(image_targets) == 0:
                fp[i] = 1
                continue
            
            # 计算与所有目标的IoU
            target_boxes = np.array(image_targets[0]['boxes'])
            ious = compute_iou(pred_box[None, :], target_boxes)[0]
            
            # 找到最大IoU
            max_iou_idx = np.argmax(ious)
            max_iou = ious[max_iou_idx]
            
            # 判断是否为TP
            if max_iou >= iou_threshold and max_iou_idx not in matched_targets[image_id]:
                tp[i] = 1
                matched_targets[image_id].add(max_iou_idx)
            else:
                fp[i] = 1
        
        # 计算累积TP和FP
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        # 计算总目标数
        num_targets = sum(len(tgt['boxes']) for tgt in cls_targets)
        
        if num_targets == 0:
            aps.append(0.0)
            aps_small.append(0.0)
            continue
        
        # 计算精确率和召回率
        recalls = tp_cumsum / num_targets
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        
        # 计算AP
        ap = compute_ap(recalls, precisions)
        aps.append(ap)
        
        # 计算AP_small（只考虑小目标）
        # 计算每个预测框的面积
        pred_areas = []
        for pred_box in all_pred_boxes:
            if len(pred_box) == 4:
                # (x, y, w, h)
                area = pred_box[2] * pred_box[3]
            else:
                # (x1, y1, x2, y2)
                area = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
            pred_areas.append(area)
        
        pred_areas = np.array(pred_areas)
        small_mask = pred_areas < small_area_threshold
        
        if small_mask.sum() > 0:
            tp_small = tp[small_mask]
            fp_small = fp[small_mask]
            
            tp_cumsum_small = np.cumsum(tp_small)
            fp_cumsum_small = np.cumsum(fp_small)
            
            # 只计算小目标的召回率
            small_targets = sum(
                sum((box[2] - box[0]) * (box[3] - box[1]) < small_area_threshold 
                    if len(box) == 4 else box[2] * box[3] < small_area_threshold
                    for box in tgt['boxes'])
                for tgt in cls_targets
            )
            
            if small_targets > 0:
                recalls_small = tp_cumsum_small / small_targets
                precisions_small = tp_cumsum_small / (tp_cumsum_small + fp_cumsum_small + 1e-8)
                ap_small = compute_ap(recalls_small, precisions_small)
            else:
                ap_small = 0.0
        else:
            ap_small = 0.0
        
        aps_small.append(ap_small)
    
    # 计算mAP
    mAP = np.mean(aps) if len(aps) > 0 else 0.0
    mAP_small = np.mean(aps_small) if len(aps_small) > 0 else 0.0
    
    return {
        'mAP': float(mAP),
        'AP_small': float(mAP_small),
        'AP_per_class': {f'class_{cls_id}': float(ap) for cls_id, ap in zip(all_classes, aps)}
    }

