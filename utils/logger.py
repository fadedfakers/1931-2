# 日志模块 - 设置和管理训练过程中的日志记录
# 支持控制台输出和文件保存

import logging
import os
import sys
from datetime import datetime
from typing import Optional

def setup_logger(name: str = 'MultiModalFOD',
                log_dir: str = 'logs',
                log_level: str = 'INFO',
                console_output: bool = True,
                file_output: bool = True) -> logging.Logger:
    """
    设置日志记录器
    Args:
        name: 日志记录器名称
        log_dir: 日志文件目录
        log_level: 日志级别
        console_output: 是否输出到控制台
        file_output: 是否输出到文件
    Returns:
        配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除现有的处理器
    logger.handlers.clear()
    
    # 创建格式化器
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台处理器
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件处理器
    if file_output:
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 创建日志文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_filename = f'{name}_{timestamp}.log'
        log_filepath = os.path.join(log_dir, log_filename)
        
        file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"日志文件保存至: {log_filepath}")
    
    return logger

class TrainingLogger:
    """训练日志记录器"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.epoch_start_time = None
        self.batch_times = []
    
    def log_training_start(self, config, model_info):
        """记录训练开始信息"""
        self.logger.info("=" * 50)
        self.logger.info("开始训练多模态异物检测模型")
        self.logger.info("=" * 50)
        
        # 记录配置信息
        self.logger.info(f"模型参数总数: {model_info['total_parameters']:,}")
        self.logger.info(f"可训练参数: {model_info['trainable_parameters']:,}")
        self.logger.info(f"模态列表: {model_info['modalities']}")
        self.logger.info(f"类别数: {model_info['num_classes']}")
        
        # 记录训练配置
        self.logger.info(f"训练轮数: {config.training.epochs}")
        self.logger.info(f"批大小: {config.data.batch_size}")
        self.logger.info(f"学习率: {config.training.learning_rate}")
        self.logger.info(f"权重衰减: {config.training.weight_decay}")
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """记录epoch开始"""
        self.logger.info(f"\nEpoch [{epoch+1}/{total_epochs}]")
        self.logger.info("-" * 30)
        self.epoch_start_time = datetime.now()
        self.batch_times = []
    
    def log_batch(self, batch_idx: int, total_batches: int, loss: float, 
                  batch_time: float, data_time: float):
        """记录batch信息"""
        self.batch_times.append(batch_time)
        
        if (batch_idx + 1) % 10 == 0:  # 每10个batch记录一次
            avg_batch_time = sum(self.batch_times[-10:]) / min(10, len(self.batch_times))
            self.logger.info(
                f"Batch [{batch_idx+1}/{total_batches}] - "
                f"Loss: {loss:.4f}, "
                f"Time: {batch_time:.3f}s (Data: {data_time:.3f}s), "
                f"Avg: {avg_batch_time:.3f}s/batch"
            )
    
    def log_epoch_end(self, epoch: int, train_metrics: dict, val_metrics: dict, 
                     lr: float, epoch_time: float):
        """记录epoch结束信息"""
        self.logger.info(f"\nEpoch [{epoch+1}] 完成 - 用时: {epoch_time:.2f}s")
        self.logger.info(f"学习率: {lr:.2e}")
        
        # 训练指标
        if train_metrics:
            self.logger.info("训练指标:")
            self.logger.info(f"  准确率: {train_metrics.get('accuracy', 0):.4f}")
            self.logger.info(f"  F1分数: {train_metrics.get('f1_macro', 0):.4f}")
        
        # 验证指标
        if val_metrics:
            self.logger.info("验证指标:")
            self.logger.info(f"  准确率: {val_metrics.get('accuracy', 0):.4f}")
            self.logger.info(f"  F1分数: {val_metrics.get('f1_macro', 0):.4f}")
            if 'auc' in val_metrics:
                self.logger.info(f"  AUC: {val_metrics['auc']:.4f}")
            if 'confusion_matrix' in val_metrics:
                cm = val_metrics['confusion_matrix']
                if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                    tn, fp = cm[0]
                    fn, tp = cm[1]
                    self.logger.info(f"  混淆矩阵: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
            if 'label_distribution' in val_metrics:
                self.logger.info(f"  标签分布: {val_metrics['label_distribution']}")
            if 'prediction_distribution' in val_metrics:
                self.logger.info(f"  预测分布: {val_metrics['prediction_distribution']}")
            if 'pos_prob_mean' in val_metrics:
                mean_p = val_metrics.get('pos_prob_mean', 0.0)
                min_p = val_metrics.get('pos_prob_min', 0.0)
                max_p = val_metrics.get('pos_prob_max', 0.0)
                std_p = val_metrics.get('pos_prob_std', 0.0)
                self.logger.info(
                    f"  正类概率统计: mean={mean_p:.4f}, std={std_p:.4f}, "
                    f"min={min_p:.4f}, max={max_p:.4f}"
                )
    
    def log_best_model(self, epoch: int, metric_name: str, metric_value: float):
        """记录最佳模型信息"""
        self.logger.info(f"🎉 新的最佳模型! Epoch {epoch+1}, {metric_name}: {metric_value:.4f}")
    
    def log_training_complete(self, total_time: float, best_metrics: dict):
        """记录训练完成信息"""
        self.logger.info("=" * 50)
        self.logger.info(f"训练完成! 总用时: {total_time:.2f}s ({total_time/3600:.2f}小时)")
        
        if best_metrics:
            self.logger.info(f"最佳模型 (Epoch {best_metrics['epoch']+1}):")
            val_metrics = best_metrics['val_metrics']
            self.logger.info(f"  验证准确率: {val_metrics.get('accuracy', 0):.4f}")
            self.logger.info(f"  验证F1分数: {val_metrics.get('f1_macro', 0):.4f}")
            if 'auc' in val_metrics:
                self.logger.info(f"  验证AUC: {val_metrics['auc']:.4f}")
            if 'map' in val_metrics:
                self.logger.info(f"  验证mAP: {val_metrics['map']:.4f}")
        
        self.logger.info("=" * 50)
    
    def log_error(self, error_msg: str, exception: Optional[Exception] = None):
        """记录错误信息"""
        self.logger.error(f"错误: {error_msg}")
        if exception:
            self.logger.exception("详细错误信息:")
    
    def log_warning(self, warning_msg: str):
        """记录警告信息"""
        self.logger.warning(f"警告: {warning_msg}")
    
    def log_info(self, info_msg: str):
        """记录普通信息"""
        self.logger.info(info_msg)

class TensorBoardLogger:
    """TensorBoard日志记录器"""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.writer = None
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
        except ImportError:
            print("警告: 无法导入TensorBoard，跳过TensorBoard日志记录")
    
    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量值"""
        if self.writer:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """记录多个标量值"""
        if self.writer:
            # 仅记录可转为标量的条目，跳过列表/矩阵
            safe_dict = {}
            for k, v in tag_scalar_dict.items():
                try:
                    # torch张量处理
                    import torch
                    import numpy as np
                    if isinstance(v, torch.Tensor):
                        if v.numel() == 1:
                            safe_dict[k] = float(v.detach().cpu().item())
                        else:
                            continue
                    elif isinstance(v, (int, float)):
                        safe_dict[k] = float(v)
                    elif isinstance(v, np.ndarray):
                        if v.size == 1:
                            safe_dict[k] = float(v.reshape(-1)[0])
                        else:
                            continue
                    else:
                        # 其它类型（如list/dict）跳过
                        continue
                except Exception:
                    continue
            if safe_dict:
                self.writer.add_scalars(main_tag, safe_dict, step)
    
    def log_histogram(self, tag: str, values, step: int):
        """记录直方图"""
        if self.writer:
            self.writer.add_histogram(tag, values, step)
    
    def log_image(self, tag: str, image, step: int):
        """记录图像"""
        if self.writer:
            self.writer.add_image(tag, image, step)
    
    def log_graph(self, model, input_to_model):
        """记录模型图"""
        if self.writer:
            self.writer.add_graph(model, input_to_model)
    
    def close(self):
        """关闭writer"""
        if self.writer:
            self.writer.close()
