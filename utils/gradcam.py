# Grad-CAM可视化工具
# 用于可视化模型关注的区域

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

class GradCAM:
    """Grad-CAM可视化类"""
    
    def __init__(self, model: torch.nn.Module, target_layers: List[str]):
        """
        Args:
            model: 模型
            target_layers: 目标层名称列表（如['feature_extractor', 'cross_attention_fusion']）
        """
        self.model = model
        self.target_layers = target_layers
        self.gradients = {}
        self.activations = {}
        
        # 注册hook
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向和反向hook"""
        def forward_hook(name):
            def hook(module, input, output):
                self.activations[name] = output.detach()
            return hook
        
        def backward_hook(name):
            def hook(module, grad_input, grad_output):
                if grad_output[0] is not None:
                    self.gradients[name] = grad_output[0].detach()
            return hook
        
        # 为每个目标层注册hook
        for name, module in self.model.named_modules():
            if any(target in name for target in self.target_layers):
                module.register_forward_hook(forward_hook(name))
                module.register_backward_hook(backward_hook(name))
    
    def generate_cam(self,
                     input_data: Dict[str, torch.Tensor],
                     target_class: Optional[int] = None,
                     layer_name: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        生成Grad-CAM热力图
        Args:
            input_data: 输入数据
            target_class: 目标类别（None表示使用预测类别）
            layer_name: 目标层名称（None表示使用所有层）
        Returns:
            cam_maps: 各层的CAM热力图字典
        """
        self.model.eval()
        self.gradients = {}
        self.activations = {}
        
        # 前向传播
        outputs = self.model(input_data, training=False)
        
        # 确定目标类别
        if target_class is None:
            if 'logits' in outputs:
                target_class = outputs['logits'].argmax(dim=-1)[0].item()
            elif 'predictions' in outputs:
                target_class = outputs['predictions'].argmax(dim=-1)[0].item()
            else:
                target_class = 0
        
        # 反向传播
        if 'logits' in outputs:
            score = outputs['logits'][0, target_class]
        elif 'predictions' in outputs:
            score = outputs['predictions'][0, target_class]
        else:
            score = outputs.get('cls_logits', torch.tensor(0.0))
            if score.dim() > 0:
                score = score[0]
        
        self.model.zero_grad()
        score.backward()
        
        # 生成CAM
        cam_maps = {}
        
        for name, activation in self.activations.items():
            if layer_name is not None and layer_name not in name:
                continue
            
            if name not in self.gradients:
                continue
            
            gradients = self.gradients[name]
            
            # 计算权重（全局平均池化）
            if gradients.dim() == 4:  # [B, C, H, W]
                weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
            elif gradients.dim() == 3:  # [B, C, L]
                weights = torch.mean(gradients, dim=2, keepdim=True)  # [B, C, 1]
            else:
                continue
            
            # 加权求和
            cam = torch.sum(weights * activation, dim=1, keepdim=True)  # [B, 1, H, W] or [B, 1, L]
            
            # ReLU
            cam = F.relu(cam)
            
            # 归一化
            cam = cam.squeeze().cpu().numpy()
            if cam.ndim == 2:
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cam_maps[name] = cam
            elif cam.ndim == 1:
                # 如果是1D，尝试reshape为2D（假设是特征图）
                sqrt_len = int(np.sqrt(cam.shape[0]))
                if sqrt_len * sqrt_len == cam.shape[0]:
                    cam = cam.reshape(sqrt_len, sqrt_len)
                    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                    cam_maps[name] = cam
        
        return cam_maps
    
    @staticmethod
    def visualize(input_image: np.ndarray,
                  cam_map: np.ndarray,
                  alpha: float = 0.4) -> np.ndarray:
        """
        可视化CAM热力图
        Args:
            input_image: [H, W, 3] 输入图像
            cam_map: [H, W] CAM热力图
            alpha: 叠加透明度
        Returns:
            vis_image: 可视化图像
        """
        # 调整CAM大小到图像尺寸
        if cam_map.shape != input_image.shape[:2]:
            cam_map = cv2.resize(cam_map, (input_image.shape[1], input_image.shape[0]))
        
        # 归一化
        cam_map = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min() + 1e-8)
        
        # 转换为热力图
        cam_heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_map),
            cv2.COLORMAP_JET
        )
        cam_heatmap = cv2.cvtColor(cam_heatmap, cv2.COLOR_BGR2RGB)
        
        # 叠加
        vis_image = (alpha * cam_heatmap + (1 - alpha) * input_image).astype(np.uint8)
        
        return vis_image


def save_gradcam_visualization(cam_maps: Dict[str, np.ndarray],
                               input_images: Dict[str, np.ndarray],
                               save_path: str,
                               layer_names: Optional[List[str]] = None):
    """
    保存Grad-CAM可视化结果
    Args:
        cam_maps: CAM热力图字典
        input_images: 输入图像字典（各模态）
        save_path: 保存路径
        layer_names: 要可视化的层名称列表（None表示所有）
    """
    if layer_names is None:
        layer_names = list(cam_maps.keys())
    
    num_layers = len(layer_names)
    num_modalities = len(input_images)
    
    fig, axes = plt.subplots(num_modalities, num_layers, 
                            figsize=(5 * num_layers, 5 * num_modalities))
    
    if num_modalities == 1:
        axes = axes.reshape(1, -1)
    if num_layers == 1:
        axes = axes.reshape(-1, 1)
    
    gradcam = GradCAM(None, [])  # 临时对象用于调用visualize方法
    
    for i, (modality, image) in enumerate(input_images.items()):
        for j, layer_name in enumerate(layer_names):
            if layer_name in cam_maps:
                cam_map = cam_maps[layer_name]
                vis_image = gradcam.visualize(image, cam_map)
                
                axes[i, j].imshow(vis_image)
                axes[i, j].set_title(f'{modality}\n{layer_name}')
                axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

