# 训练脚本 - 多模态异物检测模型的训练主程序
# 整合所有组件，实现完整的训练流程

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.metrics import f1_score
import os
import time
import argparse
from typing import Dict, Any, Tuple

from config import Config, default_config
from models.multimodal_detection import MultiModalDetectionModel
from utils.detection_visualization import save_detection_visualization
from dataset import create_dataloaders, collate_fn
# from utils.metrics import MetricsTracker
from utils.logger import setup_logger, TrainingLogger, TensorBoardLogger
from utils.checkpoint import CheckpointManager
from utils.visualization import Visualizer

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多模态异物检测模型训练')
    
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    parser.add_argument('--device', type=str, default='auto',
                       help='训练设备 (cuda/cpu/auto)')
    parser.add_argument('--data_root', type=str, default='data',
                       help='数据根目录')
    parser.add_argument('--save_dir', type=str, default='outputs',
                       help='输出保存目录')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日志级别')
    parser.add_argument('--no_tensorboard', action='store_true',
                       help='禁用TensorBoard日志')
    
    return parser.parse_args()

def setup_device(device_arg: str) -> torch.device:
    """设置训练设备"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("使用CPU训练")
    else:
        device = torch.device(device_arg)
        print(f"使用指定设备: {device}")
    
    return device

def setup_directories(save_dir: str) -> Dict[str, str]:
    """设置输出目录"""
    dirs = {
        'checkpoints': os.path.join(save_dir, 'checkpoints'),
        'logs': os.path.join(save_dir, 'logs'),
        'visualizations': os.path.join(save_dir, 'visualizations'),
        'tensorboard': os.path.join(save_dir, 'tensorboard')
    }
    
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    return dirs

def create_model_and_optimizer(config: Config, device: torch.device) -> Tuple[nn.Module, optim.Optimizer, optim.lr_scheduler._LRScheduler]:
    """创建模型、优化器和调度器"""
    # 创建模型
    model = MultiModalDetectionModel(config)
    model = model.to(device)
    
    # 创建优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    # 创建学习率调度器：Warmup + Cosine
    warmup_epochs = max(1, getattr(config.training, 'warmup_epochs', 5))
    total_epochs = config.training.epochs
    cosine_epochs = max(1, total_epochs - warmup_epochs)
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=max(1e-6, config.training.learning_rate * 0.1)
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )
    
    return model, optimizer, scheduler

def train_epoch(model: nn.Module,
                train_loader: DataLoader,
                optimizer: optim.Optimizer,
                scaler: torch.cuda.amp.GradScaler,
                device: torch.device,
                logger: TrainingLogger,
                epoch: int) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    num_batches = len(train_loader)
    
    for batch_idx, batch in enumerate(train_loader):
        batch_start_time = time.time()
        
        # 数据和目标移动到设备
        multimodal_data = batch['data']
        targets = batch['targets']
        
        # 将目标中的张量移动到设备
        for key in ['boxes', 'labels', 'masks']:
            if key in targets:
                if isinstance(targets[key], list):
                    targets[key] = [t.to(device) for t in targets[key]]
                else:
                    targets[key] = targets[key].to(device)
        
        for modality in multimodal_data:
            if isinstance(multimodal_data[modality], torch.Tensor):
                multimodal_data[modality] = multimodal_data[modality].to(device)
        
        data_time = time.time() - batch_start_time
        
        # 前向传播 (使用 AMP)
        optimizer.zero_grad()
        
        # 这里假设已经初始化了 scaler = torch.cuda.amp.GradScaler()
        # 且在 train 循环外层
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(multimodal_data, training=True)
            # 计算损失
            losses = model.compute_loss(outputs, targets)
            total_loss_batch = losses['total_loss']
        
        # 反向传播 (使用 AMP)
        if torch.cuda.is_available():
            scaler.scale(total_loss_batch).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss_batch.backward()
            optimizer.step()
        
        # 梯度裁剪 (如果需要，在 scaler.step 之前调用 scaler.unscale_)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 累计损失
        total_loss += total_loss_batch.item()
        
        batch_time = time.time() - batch_start_time
        
        # 记录日志
        logger.log_batch(batch_idx, num_batches, total_loss_batch.item(),
                        batch_time, data_time)
    
    avg_loss = total_loss / num_batches
    return {'loss': avg_loss}

def validate_epoch(model: nn.Module,
                  val_loader: DataLoader,
                  device: torch.device) -> Dict[str, float]:
    """验证一个epoch"""
    model.eval()
    
    total_loss = 0.0
    num_batches = len(val_loader)
    
    with torch.no_grad():
        for batch in val_loader:
            # 数据移动到设备
            multimodal_data = batch['data']
            targets = batch['targets']
            
            for key in ['boxes', 'labels', 'masks']:
                if key in targets:
                    if isinstance(targets[key], list):
                        targets[key] = [t.to(device) for t in targets[key]]
                    else:
                        targets[key] = targets[key].to(device)
            
            for modality in multimodal_data:
                if isinstance(multimodal_data[modality], torch.Tensor):
                    multimodal_data[modality] = multimodal_data[modality].to(device)
            
            # 前向传播
            outputs = model(multimodal_data, training=False)
            
            # 计算损失
            losses = model.compute_loss(outputs, targets)
            total_loss += losses['total_loss'].item()
    
    avg_loss = total_loss / num_batches
    return {'loss': avg_loss}

def main():
    """主训练函数"""
    # 解析参数
    args = parse_arguments()
    
    # 设置设备
    device = setup_device(args.device)
    
    # 设置目录
    dirs = setup_directories(args.save_dir)
    
    # 加载配置
    if args.config:
        config = Config.load(args.config)
    else:
        config = default_config
    
    # 更新数据路径
    config.data.data_root = args.data_root
    
    # 设置日志
    main_logger = setup_logger(
        name='MultiModalFOD_Train',
        log_dir=dirs['logs'],
        log_level=args.log_level
    )
    training_logger = TrainingLogger(main_logger)
    
    # TensorBoard日志
    tensorboard_logger = None
    if not args.no_tensorboard:
        tensorboard_logger = TensorBoardLogger(dirs['tensorboard'])
    
    # 创建可视化器
    visualizer = Visualizer(dirs['visualizations'])
    
    # 创建检查点管理器
    checkpoint_manager = CheckpointManager(
        save_dir=dirs['checkpoints'],
        max_keep=5,
        save_best=True,
        best_metric='f1_macro'
    )
    
    # 创建历史记录
    history = {'train_loss': [], 'val_loss': []}
    
    try:
        # 创建数据加载器
        main_logger.info("创建数据加载器...")
        train_loader, val_loader, test_loader = create_dataloaders(config)

            main_logger.info("数据加载器创建完成，开始训练...")
            
            # 创建模型、优化器和调度器
            main_logger.info("创建模型和优化器...")
            model, optimizer, scheduler = create_model_and_optimizer(config, device)
        
        # 初始化 AMP Scaler
        scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        
        # 获取模型信息
        model_info = model.get_model_info()
        
        # 记录训练开始
        training_logger.log_training_start(config, model_info)
        
        # 恢复训练（如果指定）
        start_epoch = 0
        if args.resume:
            main_logger.info(f"从检查点恢复训练: {args.resume}")
            checkpoint_info = checkpoint_manager.load_checkpoint(
                args.resume, model, optimizer, scheduler, device
            )
            start_epoch = checkpoint_info['epoch'] + 1
            main_logger.info(f"从第 {start_epoch + 1} 轮继续训练")
        
        # 训练循环
        train_losses = []
        val_losses = []
        best_metric_value = -float('inf')
        training_start_time = time.time()
        
        for epoch in range(start_epoch, config.training.epochs):
            epoch_start_time = time.time()
            
            # 记录epoch开始
            training_logger.log_epoch_start(epoch, config.training.epochs)
            
            # 训练
            train_results = train_epoch(
                model, train_loader, optimizer, scaler, device,
                training_logger, epoch
            )
            
            # 验证
            val_results = validate_epoch(
                model, val_loader, device
            )
            
            # 更新学习率
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # 记录损失
            train_losses.append(train_results['loss'])
            val_losses.append(val_results['loss'])
            
            # 计算epoch时间
            epoch_time = time.time() - epoch_start_time
            
            # 记录日志 (由于目前是多任务检测，暂时记录 loss)
            training_logger.log_epoch_end(
                epoch, {'loss': train_results['loss']}, {'loss': val_results['loss']}, current_lr, epoch_time
            )
            
            # TensorBoard日志
            if tensorboard_logger:
                tensorboard_logger.log_scalar('Loss/Train', train_results['loss'], epoch)
                tensorboard_logger.log_scalar('Loss/Val', val_results['loss'], epoch)
                tensorboard_logger.log_scalar('LR', current_lr, epoch)
            
            # 绘制曲线
            visualizer.plot_training_curves(train_losses, val_losses)
            
            # 定义当前验证指标（用于保存检查点）
            current_val_metrics = {'loss': val_results['loss']}
            
            # 仅在epoch>50时进行文件输出与保存
            allow_output = (epoch + 1) > 50
            if allow_output:
                # 保存检查点
                checkpoint_path, is_best = checkpoint_manager.save_checkpoint(
                    model, optimizer, epoch, current_val_metrics, scheduler
                )
                if is_best:
                    training_logger.log_best_model(
                        epoch, checkpoint_manager.best_metric,
                        checkpoint_manager.best_metric_value
                    )
                
                # 生成Grad-CAM和不确定性可视化（检测模型）
                use_detection = getattr(config.model, 'use_detection_head', False)
                if use_detection and (epoch + 1) % config.training.save_freq == 0:
                    try:
                        # 从验证集取一个batch进行可视化
                        model.eval()
                        with torch.no_grad():
                            sample_batch = next(iter(val_loader))
                            sample_data = sample_batch['data']
                            for modality in sample_data:
                                if isinstance(sample_data[modality], torch.Tensor):
                                    sample_data[modality] = sample_data[modality].to(device)
                                elif isinstance(sample_data[modality], list):
                                    for i in range(len(sample_data[modality])):
                                        if isinstance(sample_data[modality][i], torch.Tensor):
                                            sample_data[modality][i] = sample_data[modality][i].to(device)
                            
                            sample_outputs = model(sample_data, training=False)
                            save_detection_visualization(
                                model, sample_data, sample_outputs,
                                dirs['visualizations'], epoch, batch_idx=0
                            )
                    except Exception as e:
                        main_logger.warning(f"生成可视化失败: {e}")
        
        # 训练完成
        total_training_time = time.time() - training_start_time
        # 记录训练完成
        training_logger.log_training_complete(total_training_time, {})
        
        # 保存最终结果（仅当总epoch>50才输出）
        if config.training.epochs > 50:
            main_logger.info("保存训练结果...")
            # 保存指标历史
            try:
                metrics_path = os.path.join(dirs['logs'], 'metrics_history.json')
                import json
                with open(metrics_path, 'w', encoding='utf-8') as f:
                    json.dump(history, f, ensure_ascii=False, indent=2)
            except Exception as e:
                main_logger.warning(f"保存指标历史失败: {e}")
            
            # 生成最终可视化（检测模型：Grad-CAM和不确定性）
            use_detection = getattr(config.model, 'use_detection_head', False)
            if use_detection:
                try:
                    model.eval()
                    with torch.no_grad():
                        sample_batch = next(iter(val_loader))
                        sample_data = sample_batch['data']
                        for modality in sample_data:
                            if isinstance(sample_data[modality], torch.Tensor):
                                sample_data[modality] = sample_data[modality].to(device)
                            elif isinstance(sample_data[modality], list):
                                for i in range(len(sample_data[modality])):
                                    if isinstance(sample_data[modality][i], torch.Tensor):
                                        sample_data[modality][i] = sample_data[modality][i].to(device)
                        
                        sample_outputs = model(sample_data, training=False)
                        save_detection_visualization(
                            model, sample_data, sample_outputs,
                            dirs['visualizations'], config.training.epochs - 1, batch_idx=0
                        )
                except Exception as e:
                    main_logger.warning(f"生成最终可视化失败: {e}")
            # 导出可学习小波参数与频率滤波器
            try:
                wavelet_params = model.get_wavelet_parameters()
                wavelet_path = os.path.join(dirs['logs'], 'wavelet_parameters.json')
                import json
                with open(wavelet_path, 'w', encoding='utf-8') as f:
                    json.dump(wavelet_params, f, ensure_ascii=False, indent=2)
                main_logger.info(f"已导出小波/频率参数: {wavelet_path}")
            except Exception as e:
                main_logger.warning(f"导出小波参数失败: {e}")
        # 保存配置
        config_path = os.path.join(args.save_dir, 'config.json')
        config.save(config_path)
        
        main_logger.info("训练完成!")
        
    except KeyboardInterrupt:
        main_logger.info("训练被用户中断")
        
        # 保存中断时的检查点
        if 'model' in locals() and 'optimizer' in locals():
            interrupt_path = os.path.join(dirs['checkpoints'], 'interrupted_checkpoint.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if 'scheduler' in locals() else None,
            }, interrupt_path)
            main_logger.info(f"中断检查点已保存: {interrupt_path}")
    
    except Exception as e:
        training_logger.log_error("训练过程中发生错误", e)
        raise
    
    finally:
        # 清理资源
        if tensorboard_logger:
            tensorboard_logger.close()

if __name__ == '__main__':
    main()
