# 推理脚本 - 多模态异物检测模型的推理程序
# 用于对新数据进行异物检测预测

import torch
import torch.nn as nn
import os
import argparse
import numpy as np
from PIL import Image
import open3d as o3d
from typing import Dict, Any, List, Optional

from config import Config
from models.multimodal_detection import MultiModalDetectionModel
from data_processing.multimodal_processor import MultiModalProcessor
from utils.checkpoint import CheckpointManager
import cv2
from shapely.geometry import Polygon, box as shapely_box

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多模态异物检测推理')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='输入数据目录')
    parser.add_argument('--output_dir', type=str, default='inference_results',
                       help='输出目录')
    parser.add_argument('--device', type=str, default='auto',
                       help='推理设备 (cuda/cpu/auto)')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化结果')
    
    return parser.parse_args()

def setup_device(device_arg: str) -> torch.device:
    """设置推理设备"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("使用CPU推理")
    else:
        device = torch.device(device_arg)
        print(f"使用指定设备: {device}")
    
    return device

def load_inference_model(model_path: str, device: torch.device):
    """加载推理模型"""
    checkpoint_manager = CheckpointManager()
    
    # 加载模型数据
    model_data = torch.load(model_path, map_location=device)
    
    # 获取配置
    if 'config' in model_data:
        config_dict = model_data['config']
        config = Config(**config_dict)
    else:
        raise ValueError("模型文件中缺少配置信息")
    
    # 创建模型
    model = MultiModalDetectionModel(config)
    model.load_state_dict(model_data['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, config

def load_multimodal_data(input_dir: str, timestamp: str, modalities: List[str]) -> Dict[str, Any]:
    """加载多模态数据"""
    multimodal_data = {}
    
    for modality in modalities:
        try:
            if 'rgb' in modality or 'ir' in modality or 'radar' in modality:
                # 图像数据
                file_path = os.path.join(input_dir, modality, f"{timestamp}.png")
                if os.path.exists(file_path):
                    image = Image.open(file_path)
                    if 'ir' in modality:
                        image = image.convert('L')
                    else:
                        image = image.convert('RGB')
                    multimodal_data[modality] = image
                else:
                    print(f"警告: 找不到文件 {file_path}")
                    
            elif 'lidar' in modality:
                # 点云数据
                file_path = os.path.join(input_dir, modality, f"{timestamp}.pcd")
                if os.path.exists(file_path):
                    point_cloud = o3d.io.read_point_cloud(file_path)
                    points = np.asarray(point_cloud.points)
                    
                    if point_cloud.has_colors():
                        colors = np.asarray(point_cloud.colors)
                        points = np.concatenate([points, colors], axis=1)
                    
                    multimodal_data[modality] = points
                else:
                    print(f"警告: 找不到文件 {file_path}")
                    
        except Exception as e:
            print(f"加载模态 {modality} 数据失败: {e}")
    
    return multimodal_data

def preprocess_data(multimodal_data: Dict[str, Any], 
                   processor: MultiModalProcessor,
                   device: torch.device) -> Dict[str, torch.Tensor]:
    """预处理数据"""
    # 数据预处理
    processed_data = processor(multimodal_data)
    
    # 转换为张量并添加批次维度
    tensor_data = {}
    for modality, data in processed_data.items():
        if isinstance(data, torch.Tensor):
            tensor_data[modality] = data.unsqueeze(0).to(device)
        elif isinstance(data, np.ndarray):
            tensor_data[modality] = torch.from_numpy(data).float().unsqueeze(0).to(device)
        else:
            print(f"警告: 未知数据类型 {type(data)} for modality {modality}")
    
    return tensor_data

def run_inference(model: nn.Module, 
                 multimodal_data: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """运行推理"""
    with torch.no_grad():
        outputs = model(multimodal_data, training=False)
    
    # 1. 基础特征提取
    global_features = outputs['global_features'].cpu().numpy()[0]
    
    # 2. 目标检测解码 (简化版)
    # 实际项目中这里应配合 model.label_encoder 进行 decode
    cls_logits = outputs['cls_logits']  # [B, num_anchors*num_classes, H, W]
    bbox_preds = outputs['bbox_preds']  # [B, num_anchors*4, H, W]
    
    # 3. 侵入检测 (Shapely)
    has_intrusion = False
    track_poly = None
    if 'seg_logits' in outputs:
        seg_mask = torch.argmax(outputs['seg_logits'], dim=1)[0].cpu().numpy().astype(np.uint8)
        contours, _ = cv2.findContours(seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            track_poly = Polygon(contours[0].reshape(-1, 2))
            
    # 4. 模拟检测结果 (待接入 NMS)
    # 目前先返回一个基础字典结构
    return {
        'class_prediction': 1 if has_intrusion else 0, # 这里暂时保持兼容
        'has_intrusion': has_intrusion,
        'track_polygon': track_poly,
        'global_features': global_features
    }

def process_single_sample(model: nn.Module,
                         processor: MultiModalProcessor,
                         input_dir: str,
                         timestamp: str,
                         modalities: List[str],
                         device: torch.device) -> Dict[str, Any]:
    """处理单个样本"""
    # 加载数据
    multimodal_data = load_multimodal_data(input_dir, timestamp, modalities)
    
    if not multimodal_data:
        return None
    
    # 预处理
    tensor_data = preprocess_data(multimodal_data, processor, device)
    
    # 推理
    result = run_inference(model, tensor_data)
    
    result['timestamp'] = timestamp
    result['input_modalities'] = list(multimodal_data.keys())
    
    return result

def batch_inference(model: nn.Module,
                   config: Config,
                   input_dir: str,
                   device: torch.device) -> List[Dict[str, Any]]:
    """批量推理"""
    # 创建数据处理器
    processor = MultiModalProcessor(
        image_size=config.data.image_size,
        lidar_points=config.data.lidar_points,
        normalize=True
    )
    
    # 获取所有时间戳
    timestamps = set()
    modalities = config.data.modalities
    
    for modality in modalities:
        modality_dir = os.path.join(input_dir, modality)
        if os.path.exists(modality_dir):
            files = os.listdir(modality_dir)
            for file in files:
                if file.endswith('.png') or file.endswith('.pcd'):
                    timestamp = os.path.splitext(file)[0]
                    timestamps.add(timestamp)
    
    timestamps = sorted(list(timestamps))
    print(f"找到 {len(timestamps)} 个时间戳")
    
    # 批量处理
    results = []
    for i, timestamp in enumerate(timestamps):
        print(f"处理 {i+1}/{len(timestamps)}: {timestamp}")
        
        result = process_single_sample(
            model, processor, input_dir, timestamp, modalities, device
        )
        
        if result:
            results.append(result)
    
    return results

def save_results(results: List[Dict[str, Any]], 
                output_dir: str,
                confidence_threshold: float):
    """保存推理结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    import json
    
    # 转换numpy数组为列表
    results_serializable = []
    for result in results:
        serializable_result = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                serializable_result[key] = value.tolist()
            else:
                serializable_result[key] = value
        results_serializable.append(serializable_result)
    
    with open(os.path.join(output_dir, 'inference_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)
    
    # 生成摘要报告
    generate_summary_report(results, output_dir, confidence_threshold)
    
    # 保存异物检测结果
    save_anomaly_detections(results, output_dir, confidence_threshold)

def generate_summary_report(results: List[Dict[str, Any]], 
                          output_dir: str,
                          confidence_threshold: float):
    """生成摘要报告"""
    total_samples = len(results)
    anomaly_count = sum(1 for r in results if r['class_prediction'] == 1)
    high_confidence_anomalies = sum(
        1 for r in results 
        if r['class_prediction'] == 1 and r['confidence'] >= confidence_threshold
    )
    
    avg_confidence = np.mean([r['confidence'] for r in results])
    
    report_path = os.path.join(output_dir, 'summary_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("多模态异物检测推理报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"总样本数: {total_samples}\n")
        f.write(f"检测到异物数量: {anomaly_count}\n")
        f.write(f"异物检出率: {anomaly_count/total_samples:.2%}\n")
        f.write(f"高置信度异物数量 (>{confidence_threshold}): {high_confidence_anomalies}\n")
        f.write(f"平均置信度: {avg_confidence:.4f}\n\n")
        
        # 按时间戳列出异物检测结果
        f.write("异物检测详情:\n")
        f.write("-" * 30 + "\n")
        
        for result in results:
            if result['class_prediction'] == 1:
                f.write(f"时间戳: {result['timestamp']}\n")
                f.write(f"  置信度: {result['confidence']:.4f}\n")
                f.write(f"  概率: 正常={result['probabilities'][0]:.4f}, "
                       f"异物={result['probabilities'][1]:.4f}\n")
                f.write(f"  输入模态: {', '.join(result['input_modalities'])}\n\n")

def save_anomaly_detections(results: List[Dict[str, Any]], 
                          output_dir: str,
                          confidence_threshold: float):
    """保存异物检测结果"""
    anomalies = [
        r for r in results 
        if r['class_prediction'] == 1 and r['confidence'] >= confidence_threshold
    ]
    
    anomaly_file = os.path.join(output_dir, 'anomaly_detections.txt')
    with open(anomaly_file, 'w', encoding='utf-8') as f:
        f.write("高置信度异物检测结果\n")
        f.write("=" * 30 + "\n\n")
        
        for anomaly in anomalies:
            f.write(f"{anomaly['timestamp']},{anomaly['confidence']:.4f}\n")

def visualize_results(results: List[Dict[str, Any]], output_dir: str):
    """可视化结果"""
    try:
        import matplotlib.pyplot as plt
        
        # 置信度分布
        confidences = [r['confidence'] for r in results]
        predictions = [r['class_prediction'] for r in results]
        
        plt.figure(figsize=(12, 5))
        
        # 置信度直方图
        plt.subplot(1, 2, 1)
        plt.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('置信度')
        plt.ylabel('频次')
        plt.title('置信度分布')
        plt.grid(True, alpha=0.3)
        
        # 预测结果饼图
        plt.subplot(1, 2, 2)
        normal_count = predictions.count(0)
        anomaly_count = predictions.count(1)
        
        labels = ['正常', '异物']
        sizes = [normal_count, anomaly_count]
        colors = ['lightblue', 'lightcoral']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('检测结果分布')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'inference_visualization.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("可视化结果已保存")
        
    except ImportError:
        print("警告: 无法导入matplotlib，跳过可视化")

def main():
    """主推理函数"""
    # 解析参数
    args = parse_arguments()
    
    # 设置设备
    device = setup_device(args.device)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        print("加载模型...")
        model, config = load_inference_model(args.model_path, device)
        
        print("开始推理...")
        results = batch_inference(model, config, args.input_dir, device)
        
        if not results:
            print("没有找到有效的输入数据")
            return
        
        print("保存结果...")
        save_results(results, args.output_dir, args.confidence_threshold)
        
        if args.visualize:
            print("生成可视化...")
            visualize_results(results, args.output_dir)
        
        print("=" * 50)
        print("推理完成!")
        print(f"处理了 {len(results)} 个样本")
        print(f"检测到 {sum(1 for r in results if r['class_prediction'] == 1)} 个异物")
        print(f"结果已保存到: {args.output_dir}")
        print("=" * 50)
        
    except Exception as e:
        print(f"推理过程中发生错误: {e}")
        raise

if __name__ == '__main__':
    main()
