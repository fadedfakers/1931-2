# 配置文件 - 管理整个多模态异物检测项目的全局配置参数
# 包括数据路径、模型超参数、训练参数等

import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

@dataclass
class DataConfig:
    """数据配置类"""
    data_root: str = "data"
    modalities: List[str] = None
    image_size: tuple = (256, 256)
    lidar_points: int = 16384
    batch_size: int = 8  # 初始设为 8，跑通后可根据 4090D 显存调整为 16-24
    num_workers: int = 4
    # 可选：仅加载指定场景（文件夹名），用于按场景训练
    scene_filter: Optional[str] = None
    
    def __post_init__(self):
        if self.modalities is None:
            self.modalities = [
                'rgb_center', 'rgb_left', 'rgb_right',
                'ir_center', 'ir_left', 'ir_right', 
                'lidar', 'radar'
            ]

@dataclass
class WaveletConfig:
    """可学习小波变换配置"""
    wavelet_type: str = "learnable"  # 可学习小波类型
    decomposition_levels: int = 3    # 分解层数
    wavelet_dim: int = 64           # 小波特征维度
    learnable_filters: bool = True   # 是否使用可学习滤波器
    init_wavelet: str = "db4"       # 初始化小波基
    
@dataclass
class ModelConfig:
    """模型架构配置"""
    # 特征提取配置
    feature_dim: int = 256          # 特征维度
    hidden_dim: int = 512           # 隐藏层维度
    
    # 模态对齐配置
    alignment_dim: int = 256        # 对齐特征维度
    use_layer_norm: bool = True     # 是否使用LayerNorm
    
    # 交叉注意力配置
    num_heads: int = 8              # 注意力头数
    dropout: float = 0.1            # Dropout率
    
    # 融合配置
    fusion_method: str = "cross_attention"  # 融合方法
    output_classes: int = 2         # 输出类别数（异物/正常）
    
    # 检测配置（新增）
    num_detection_classes: int = 20  # 检测类别数（person, vehicle, track等）
    use_detection_head: bool = True  # 是否使用检测头
    use_segmentation_head: bool = True  # 是否使用分割头（轨道分割）
    anchor_sizes: List[float] = None  # 锚框尺寸
    anchor_ratios: List[float] = None  # 锚框宽高比
    
    def __post_init__(self):
        if self.anchor_sizes is None:
            self.anchor_sizes = [32, 64, 128, 256, 512]  # 多尺度锚框
        if self.anchor_ratios is None:
            self.anchor_ratios = [0.5, 1.0, 2.0]  # 宽高比

@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    
    # 损失函数配置
    focal_loss_alpha: float = 0.25
    focal_loss_gamma: float = 2.0  # 对于背景图多的情况，可设为2.0-3.0
    
    # 多任务损失权重
    lambda_cls: float = 1.0        # 分类损失权重（Focal Loss）
    lambda_box: float = 1.0        # 边界框损失权重（IoU Loss）
    lambda_seg: float = 0.5        # 分割损失权重（Dice Loss）
    lambda_align: float = 0.3     # 对齐损失权重（Contrastive Loss）
    
    # 掩码训练配置
    use_bernoulli_mask: bool = True  # 使用伯努利分布进行mask训练
    mask_probability: float = 0.3    # 每个模态被mask的概率
    
    # 保存和日志配置
    save_dir: str = "checkpoints"
    log_dir: str = "logs"
    save_freq: int = 10
    
    # 数据增强配置
    use_augmentation: bool = True
    mask_ratio: float = 0.15        # 掩码比例（效仿transformer，保留兼容性）

@dataclass
class Config:
    """主配置类"""
    data: DataConfig = None
    wavelet: WaveletConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.wavelet is None:
            self.wavelet = WaveletConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
    
    def save(self, path: str):
        """保存配置到文件"""
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.__dict__, f, indent=2, ensure_ascii=False, default=str)
    
    @classmethod
    def load(cls, path: str):
        """从文件加载配置"""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls(**config_dict)

# 默认配置实例
default_config = Config()
