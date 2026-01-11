# 检查点管理模块 - 管理模型保存和加载
# 支持最佳模型保存、定期保存和断点续训

import torch
import os
import json
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime

class CheckpointManager:
    """检查点管理器"""
    
    def __init__(self, 
                 save_dir: str = 'checkpoints',
                 max_keep: int = 5,
                 save_best: bool = True,
                 best_metric: str = 'f1_macro'):
        """
        初始化检查点管理器
        Args:
            save_dir: 保存目录
            max_keep: 最多保留的检查点数量
            save_best: 是否保存最佳模型
            best_metric: 用于判断最佳模型的指标
        """
        self.save_dir = save_dir
        self.max_keep = max_keep
        self.save_best = save_best
        self.best_metric = best_metric
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 跟踪最佳指标
        self.best_metric_value = -float('inf')
        self.best_epoch = -1
        
        # 保存的检查点列表
        self.saved_checkpoints = []
    
    def save_checkpoint(self,
                       model: torch.nn.Module,
                       optimizer: torch.optim.Optimizer,
                       epoch: int,
                       metrics: Dict[str, float],
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       extra_info: Optional[Dict[str, Any]] = None) -> str:
        """
        保存检查点
        Args:
            model: 模型
            optimizer: 优化器
            epoch: 当前epoch
            metrics: 评估指标
            scheduler: 学习率调度器
            extra_info: 额外信息
        Returns:
            保存的文件路径
        """
        # 构建检查点数据
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        if scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()
        
        if extra_info is not None:
            checkpoint_data['extra_info'] = extra_info
        
        # 生成文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_filename = f'checkpoint_epoch_{epoch+1}_{timestamp}.pth'
        checkpoint_path = os.path.join(self.save_dir, checkpoint_filename)
        
        # 保存检查点
        torch.save(checkpoint_data, checkpoint_path)
        
        # 更新检查点列表
        self.saved_checkpoints.append({
            'path': checkpoint_path,
            'epoch': epoch,
            'metrics': metrics,
            'timestamp': timestamp
        })
        
        # 检查是否是最佳模型
        current_metric_value = metrics.get(self.best_metric, -float('inf'))
        is_best = False
        
        if self.save_best and current_metric_value > self.best_metric_value:
            self.best_metric_value = current_metric_value
            self.best_epoch = epoch
            is_best = True
            
            # 保存最佳模型
            best_model_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint_data, best_model_path)
            
            # 保存最佳模型信息
            best_info = {
                'epoch': epoch,
                'metrics': self._convert_to_json_serializable(metrics),
                'checkpoint_path': checkpoint_path,
                'timestamp': timestamp
            }
            best_info_path = os.path.join(self.save_dir, 'best_model_info.json')
            with open(best_info_path, 'w', encoding='utf-8') as f:
                json.dump(best_info, f, indent=2, ensure_ascii=False)
        
        # 清理旧的检查点
        self._cleanup_old_checkpoints()
        
        return checkpoint_path, is_best
    
    def load_checkpoint(self, 
                       checkpoint_path: str,
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       device: str = 'cpu') -> Dict[str, Any]:
        """
        加载检查点
        Args:
            checkpoint_path: 检查点路径
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
            device: 设备
        Returns:
            检查点信息
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
        
        # 加载检查点数据
        checkpoint_data = torch.load(checkpoint_path, map_location=device)
        
        # 加载模型状态
        model.load_state_dict(checkpoint_data['model_state_dict'])
        
        # 加载优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint_data:
            optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        
        # 加载调度器状态
        if scheduler is not None and 'scheduler_state_dict' in checkpoint_data:
            scheduler.load_state_dict(checkpoint_data['scheduler_state_dict'])
        
        return {
            'epoch': checkpoint_data.get('epoch', 0),
            'metrics': checkpoint_data.get('metrics', {}),
            'timestamp': checkpoint_data.get('timestamp', ''),
            'extra_info': checkpoint_data.get('extra_info', {})
        }
    
    def load_best_model(self,
                       model: torch.nn.Module,
                       device: str = 'cpu') -> Dict[str, Any]:
        """
        加载最佳模型
        Args:
            model: 模型
            device: 设备
        Returns:
            最佳模型信息
        """
        best_model_path = os.path.join(self.save_dir, 'best_model.pth')
        
        if not os.path.exists(best_model_path):
            raise FileNotFoundError("最佳模型文件不存在")
        
        return self.load_checkpoint(best_model_path, model, device=device)
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """
        获取最新的检查点路径
        Returns:
            最新检查点路径，如果没有则返回None
        """
        if not self.saved_checkpoints:
            return None
        
        # 按epoch排序，返回最新的
        latest_checkpoint = max(self.saved_checkpoints, key=lambda x: x['epoch'])
        return latest_checkpoint['path']
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """
        列出所有保存的检查点
        Returns:
            检查点信息列表
        """
        return self.saved_checkpoints.copy()
    
    def _cleanup_old_checkpoints(self):
        """清理旧的检查点文件"""
        if len(self.saved_checkpoints) <= self.max_keep:
            return
        
        # 按epoch排序
        self.saved_checkpoints.sort(key=lambda x: x['epoch'])
        
        # 删除最旧的检查点
        while len(self.saved_checkpoints) > self.max_keep:
            old_checkpoint = self.saved_checkpoints.pop(0)
            old_path = old_checkpoint['path']
            
            if os.path.exists(old_path):
                os.remove(old_path)
    
    def get_best_model_info(self) -> Dict[str, Any]:
        """
        获取最佳模型信息
        Returns:
            最佳模型信息字典
        """
        best_info_path = os.path.join(self.save_dir, 'best_model_info.json')
        
        if os.path.exists(best_info_path):
            with open(best_info_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {
                'epoch': self.best_epoch,
                'best_metric': self.best_metric,
                'best_metric_value': self.best_metric_value
            }
    
    def save_model_for_inference(self,
                                model: torch.nn.Module,
                                config: Any,
                                metrics: Dict[str, float],
                                filename: str = 'model_for_inference.pth'):
        """
        保存用于推理的模型（只保存模型权重和配置）
        Args:
            model: 模型
            config: 配置对象
            metrics: 评估指标
            filename: 文件名
        """
        inference_data = {
            'model_state_dict': model.state_dict(),
            'config': config.__dict__ if hasattr(config, '__dict__') else config,
            'metrics': self._convert_to_json_serializable(metrics),
            'timestamp': datetime.now().isoformat(),
            'model_info': {
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
            }
        }
        
        save_path = os.path.join(self.save_dir, filename)
        torch.save(inference_data, save_path)
        
        return save_path
    
    def load_model_for_inference(self,
                                model: torch.nn.Module,
                                filepath: str,
                                device: str = 'cpu') -> Dict[str, Any]:
        """
        加载用于推理的模型
        Args:
            model: 模型
            filepath: 模型文件路径
            device: 设备
        Returns:
            模型信息
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"推理模型文件不存在: {filepath}")
        
        data = torch.load(filepath, map_location=device)
        model.load_state_dict(data['model_state_dict'])
        
        return {
            'config': data.get('config', {}),
            'metrics': data.get('metrics', {}),
            'timestamp': data.get('timestamp', ''),
            'model_info': data.get('model_info', {})
        }
    
    def _convert_to_json_serializable(self, obj):
        """将numpy类型转换为JSON可序列化的Python原生类型"""
        if isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        else:
            return obj
