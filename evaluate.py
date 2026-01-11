# 评估脚本 - 多模态异物检测模型的评估程序
# 加载训练好的模型，在测试集上进行全面评估

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import argparse
import numpy as np
from typing import Dict, List, Any, Tuple

from config import Config, default_config
from models.multimodal_detection import MultiModalDetectionModel
from dataset import create_dataloaders
from utils.logger import setup_logger
from utils.checkpoint import CheckpointManager
# from utils.visualization import Visualizer

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多模态异物检测模型评估')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--data_root', type=str, default='data',
                       help='数据根目录')
    parser.add_argument('--device', type=str, default='auto',
                       help='评估设备 (cuda/cpu/auto)')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='批大小')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='输出目录')
    parser.add_argument('--save_features', action='store_true',
                       help='保存特征用于分析')
    parser.add_argument('--visualize', action='store_true',
                       help='生成可视化结果')
    
    return parser.parse_args()

def setup_device(device_arg: str) -> torch.device:
    """设置评估设备"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("使用CPU评估")
    else:
        device = torch.device(device_arg)
        print(f"使用指定设备: {device}")
    
    return device

def load_model_and_config(model_path: str, 
                         config_path: str = None,
                         device: torch.device = torch.device('cpu')) -> Tuple[nn.Module, Config]:
    """加载模型和配置"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 加载模型数据
    model_data = torch.load(model_path, map_location=device)
    
    # 加载配置
    if config_path and os.path.exists(config_path):
        config = Config.load(config_path)
    elif 'config' in model_data:
        # 从模型文件中加载配置
        config_dict = model_data['config']
        config = Config(**config_dict)
    else:
        # 使用默认配置
        config = default_config
        print("警告: 使用默认配置")
    
    # 创建模型
    model = MultiModalDetectionModel(config)
    
    # 加载模型权重
    if 'model_state_dict' in model_data:
        model.load_state_dict(model_data['model_state_dict'])
    else:
        model.load_state_dict(model_data)
    
    model = model.to(device)
    model.eval()
    
    return model, config

def evaluate_model(model: nn.Module,
                  data_loader: DataLoader,
                  device: torch.device,
                  save_features: bool = False) -> Dict[str, Any]:
    """评估模型"""
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    all_features = []
    all_metadata = []
    
    total_loss = 0.0
    num_batches = len(data_loader)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            print(f"处理批次 {batch_idx + 1}/{num_batches}", end='\r')
            
            # 数据移动到设备
            multimodal_data = batch['data']
            labels = batch['labels'].to(device)
            metadata = batch['metadata']
            
            for modality in multimodal_data:
                if isinstance(multimodal_data[modality], torch.Tensor):
                    multimodal_data[modality] = multimodal_data[modality].to(device)
                elif isinstance(multimodal_data[modality], list):
                    for i in range(len(multimodal_data[modality])):
                        if isinstance(multimodal_data[modality][i], torch.Tensor):
                            multimodal_data[modality][i] = multimodal_data[modality][i].to(device)
            
            # 前向传播
            outputs = model(multimodal_data, training=False)
            
            # 计算损失
            losses = model.compute_loss(outputs, labels)
            total_loss += losses['total_loss'].item()
            
            # 收集结果
            predictions = outputs['predictions'].argmax(dim=-1)
            probabilities = outputs['predictions']
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_metadata.extend(metadata)
            
            # 保存特征（如果需要）
            if save_features:
                features = outputs['global_features']
                all_features.extend(features.cpu().numpy())
    
    print()  # 换行
    
    avg_loss = total_loss / num_batches
    
    results = {
        'predictions': np.array(all_predictions),
        'targets': np.array(all_targets),
        'probabilities': np.array(all_probabilities),
        'metadata': all_metadata,
        'avg_loss': avg_loss
    }
    
    if save_features:
        results['features'] = np.array(all_features)
    
    return results

def analyze_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """分析评估结果"""
    predictions = results['predictions']
    targets = results['targets']
    probabilities = results['probabilities']
    
    # 计算基本指标
    metrics = compute_metrics(
        torch.from_numpy(predictions),
        torch.from_numpy(targets),
        torch.from_numpy(probabilities),
        num_classes=2
    )
    
    # 按场景分析
    metadata = results['metadata']
    scene_results = {}
    
    for i, meta in enumerate(metadata):
        scene = meta['scene']
        if scene not in scene_results:
            scene_results[scene] = {
                'predictions': [],
                'targets': [],
                'probabilities': []
            }
        
        scene_results[scene]['predictions'].append(predictions[i])
        scene_results[scene]['targets'].append(targets[i])
        scene_results[scene]['probabilities'].append(probabilities[i])
    
    # 计算每个场景的指标
    scene_metrics = {}
    for scene, scene_data in scene_results.items():
        scene_predictions = np.array(scene_data['predictions'])
        scene_targets = np.array(scene_data['targets'])
        scene_probabilities = np.array(scene_data['probabilities'])
        
        scene_metrics[scene] = compute_metrics(
            torch.from_numpy(scene_predictions),
            torch.from_numpy(scene_targets),
            torch.from_numpy(scene_probabilities),
            num_classes=2
        )
    
    # 错误分析
    error_analysis = analyze_errors(predictions, targets, metadata)
    
    return {
        'overall_metrics': metrics,
        'scene_metrics': scene_metrics,
        'error_analysis': error_analysis,
        'avg_loss': results['avg_loss']
    }

def analyze_errors(predictions: np.ndarray, 
                  targets: np.ndarray, 
                  metadata: List[Dict]) -> Dict[str, Any]:
    """错误分析"""
    errors = predictions != targets
    error_indices = np.where(errors)[0]
    
    error_analysis = {
        'total_errors': len(error_indices),
        'error_rate': len(error_indices) / len(predictions),
        'false_positives': [],  # 预测为异物但实际正常
        'false_negatives': [],  # 预测为正常但实际异物
        'error_by_scene': {}
    }
    
    for idx in error_indices:
        pred = predictions[idx]
        target = targets[idx]
        meta = metadata[idx]
        
        error_info = {
            'index': idx,
            'prediction': int(pred),
            'target': int(target),
            'scene': meta['scene'],
            'timestamp': meta['timestamp']
        }
        
        if pred == 1 and target == 0:  # False Positive
            error_analysis['false_positives'].append(error_info)
        elif pred == 0 and target == 1:  # False Negative
            error_analysis['false_negatives'].append(error_info)
        
        # 按场景统计错误
        scene = meta['scene']
        if scene not in error_analysis['error_by_scene']:
            error_analysis['error_by_scene'][scene] = {
                'total': 0,
                'false_positives': 0,
                'false_negatives': 0
            }
        
        error_analysis['error_by_scene'][scene]['total'] += 1
        if pred == 1 and target == 0:
            error_analysis['error_by_scene'][scene]['false_positives'] += 1
        elif pred == 0 and target == 1:
            error_analysis['error_by_scene'][scene]['false_negatives'] += 1
    
    return error_analysis

def save_results(results: Dict[str, Any], 
                analysis: Dict[str, Any],
                output_dir: str):
    """保存评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存原始结果
    np.savez(
        os.path.join(output_dir, 'evaluation_results.npz'),
        predictions=results['predictions'],
        targets=results['targets'],
        probabilities=results['probabilities']
    )
    
    # 保存特征（如果有）
    if 'features' in results:
        np.save(
            os.path.join(output_dir, 'features.npy'),
            results['features']
        )
    
    # 保存分析结果
    import json
    
    # 转换numpy类型为Python类型以便JSON序列化
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj
    
    analysis_serializable = convert_numpy(analysis)
    
    with open(os.path.join(output_dir, 'analysis_results.json'), 'w', encoding='utf-8') as f:
        json.dump(analysis_serializable, f, indent=2, ensure_ascii=False)
    
    # 生成报告
    generate_report(analysis, os.path.join(output_dir, 'evaluation_report.txt'))

def generate_report(analysis: Dict[str, Any], report_path: str):
    """生成评估报告"""
    overall_metrics = analysis['overall_metrics']
    scene_metrics = analysis['scene_metrics']
    error_analysis = analysis['error_analysis']
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("多模态异物检测模型评估报告\n")
        f.write("=" * 60 + "\n\n")
        
        # 整体指标
        f.write("整体评估指标:\n")
        f.write("-" * 30 + "\n")
        f.write(f"准确率 (Accuracy): {overall_metrics.get('accuracy', 0):.4f}\n")
        f.write(f"精确率 (Precision): {overall_metrics.get('precision_macro', 0):.4f}\n")
        f.write(f"召回率 (Recall): {overall_metrics.get('recall_macro', 0):.4f}\n")
        f.write(f"F1分数: {overall_metrics.get('f1_macro', 0):.4f}\n")
        
        if 'auc' in overall_metrics:
            f.write(f"AUC: {overall_metrics['auc']:.4f}\n")
        
        if 'specificity' in overall_metrics:
            f.write(f"特异性 (Specificity): {overall_metrics['specificity']:.4f}\n")
            f.write(f"灵敏度 (Sensitivity): {overall_metrics['sensitivity']:.4f}\n")
        
        f.write(f"平均损失: {analysis['avg_loss']:.4f}\n\n")
        
        # 类别特定指标
        f.write("各类别指标:\n")
        f.write("-" * 30 + "\n")
        if 'precision_normal' in overall_metrics:
            f.write(f"正常类 - 精确率: {overall_metrics['precision_normal']:.4f}, "
                   f"召回率: {overall_metrics['recall_normal']:.4f}, "
                   f"F1: {overall_metrics['f1_normal']:.4f}\n")
            f.write(f"异物类 - 精确率: {overall_metrics['precision_anomaly']:.4f}, "
                   f"召回率: {overall_metrics['recall_anomaly']:.4f}, "
                   f"F1: {overall_metrics['f1_anomaly']:.4f}\n\n")
        
        # 混淆矩阵
        if 'confusion_matrix' in overall_metrics:
            cm = overall_metrics['confusion_matrix']
            f.write("混淆矩阵:\n")
            f.write("-" * 30 + "\n")
            f.write(f"真实\\预测    正常    异物\n")
            f.write(f"正常        {cm[0][0]:4d}    {cm[0][1]:4d}\n")
            f.write(f"异物        {cm[1][0]:4d}    {cm[1][1]:4d}\n\n")
        
        # 错误分析
        f.write("错误分析:\n")
        f.write("-" * 30 + "\n")
        f.write(f"总错误数: {error_analysis['total_errors']}\n")
        f.write(f"错误率: {error_analysis['error_rate']:.4f}\n")
        f.write(f"假阳性 (False Positives): {len(error_analysis['false_positives'])}\n")
        f.write(f"假阴性 (False Negatives): {len(error_analysis['false_negatives'])}\n\n")
        
        # 按场景分析
        f.write("按场景分析:\n")
        f.write("-" * 30 + "\n")
        for scene, metrics in scene_metrics.items():
            f.write(f"场景: {scene}\n")
            f.write(f"  准确率: {metrics.get('accuracy', 0):.4f}\n")
            f.write(f"  F1分数: {metrics.get('f1_macro', 0):.4f}\n")
            if scene in error_analysis['error_by_scene']:
                scene_errors = error_analysis['error_by_scene'][scene]
                f.write(f"  错误数: {scene_errors['total']}\n")
            f.write("\n")

def main():
    """主评估函数"""
    # 解析参数
    args = parse_arguments()
    
    # 设置设备
    device = setup_device(args.device)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(
        name='MultiModalFOD_Eval',
        log_dir=args.output_dir,
        log_level='INFO'
    )
    
    try:
        # 加载模型和配置
        logger.info("加载模型和配置...")
        model, config = load_model_and_config(args.model_path, args.config, device)
        
        # 更新配置
        config.data.data_root = args.data_root
        if args.batch_size:
            config.data.batch_size = args.batch_size
        
        # 创建数据加载器
        logger.info("创建数据加载器...")
        _, _, test_loader = create_dataloaders(config)
        
        # 评估模型
        logger.info("开始评估...")
        results = evaluate_model(model, test_loader, device, args.save_features)
        
        # 分析结果
        logger.info("分析结果...")
        analysis = analyze_results(results)
        
        # 保存结果
        logger.info("保存结果...")
        save_results(results, analysis, args.output_dir)
        
        # 生成可视化（如果需要）
        if args.visualize:
            logger.info("生成可视化...")
            visualizer = Visualizer(args.output_dir)
            
            # 混淆矩阵
            cm = np.array(analysis['overall_metrics']['confusion_matrix'])
            visualizer.plot_confusion_matrix(cm)
            
            # 特征分布（如果有特征）
            if 'features' in results:
                visualizer.plot_feature_distribution(
                    torch.from_numpy(results['features']),
                    torch.from_numpy(results['targets']),
                    method='tsne'
                )
        
        # 打印摘要
        metrics_calculator = FODMetrics(2)
        metrics_calculator.update(
            results['predictions'],
            results['targets'],
            results['probabilities']
        )
        
        print("\n" + "=" * 60)
        print("评估完成!")
        print("=" * 60)
        print(metrics_calculator.get_summary())
        print("=" * 60)
        
        logger.info(f"评估结果已保存到: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"评估过程中发生错误: {e}")
        raise

if __name__ == '__main__':
    main()
