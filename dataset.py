# 数据加载器 - 处理多模态异物检测数据集的加载和预处理
# 支持RGB、IR、LiDAR、Radar等多种模态数据的统一加载

import torch
from torch.utils.data import Dataset, DataLoader
import json
import os
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import cv2
from typing import Dict, List, Tuple, Any, Optional
import open3d as o3d
import pandas as pd

from data_processing.data_transforms import DataTransforms
from config import Config

class Projector:
    """
    负责 3D LiDAR 到 2D 图像投影的类
    $P_{img} = K \times [R|t] \times P_{lidar}$
    """
    def __init__(self, intrinsic: np.ndarray, extrinsic: np.ndarray, distortion: Optional[np.ndarray] = None):
        self.K = torch.from_numpy(intrinsic).float()
        self.RT = torch.from_numpy(extrinsic).float()
        self.distortion = distortion

    def project(self, points_3d: torch.Tensor) -> torch.Tensor:
        """
        将 [N, 3] 的点云投影到 [N, 2] 的像素坐标
        """
        # 1. 转换为齐次坐标 [N, 4]
        n = points_3d.shape[0]
        points_homo = torch.cat([points_3d, torch.ones((n, 1), device=points_3d.device)], dim=1)
        
        # 2. 相机坐标系转换 P_cam = RT * P_lidar
        points_cam = torch.matmul(self.RT, points_homo.T).T  # [N, 4]
        
        # 3. 投影到归一化平面
        # 仅保留 z > 0 的点（在相机前方）
        mask = points_cam[:, 2] > 0.1
        valid_points_cam = points_cam[mask]
        
        z = valid_points_cam[:, 2:3]
        points_norm = valid_points_cam[:, :3] / z  # [M, 3]
        
        # 4. 内参变换 P_img = K * P_norm
        # K 通常是 3x3，但 RT 可能是 3x4 或 4x4
        # 假设 K 为 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        points_pixel = torch.matmul(self.K, points_norm.T).T  # [M, 3]
        
        # 5. 丢弃 z 轴，保留 (u, v)
        return points_pixel[:, :2], mask

class MultiModalFODDataset(Dataset):
    """多模态异物检测数据集"""
    
    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 config: Config = None,
                 transforms: Optional[DataTransforms] = None):
        super().__init__()
        
        self.data_root = data_root
        self.split = split
        self.config = config or Config()
        self.transforms = transforms or DataTransforms(
            image_size=self.config.data.image_size,
            augment=(split == 'train'),
            normalize=True
        )
        
        # 模态配置
        self.modalities = self.config.data.modalities
        
        # 缓存图像尺寸以减少 IO 瓶颈
        self._img_size_cache = {}
        
        # 加载数据索引
        self.data_samples = self._load_data_index()
        
        print(f"加载 {split} 数据集: {len(self.data_samples)} 个样本")
        
    def _load_data_index(self) -> List[Dict[str, Any]]:
        """
        加载数据索引
        Returns:
            数据样本列表
        """
        samples = []
        
        # 尝试读取诊断报告以做场景过滤（仅对训练集启用）
        diagnosis_path = os.path.join(self.data_root, 'diagnosis_report.json')
        diagnosis = None
        allowed_scenes = None
        if self.split == 'train' and os.path.exists(diagnosis_path):
            try:
                with open(diagnosis_path, 'r', encoding='utf-8') as f:
                    diagnosis = json.load(f)
                # 兼容两种结构：{"scenes": {scene: {...}}} 或 {scene: {...}}
                scenes_dict = diagnosis.get('scenes', diagnosis)
                allowed_scenes = set()
                for scene_name, info in scenes_dict.items():
                    # 允许率字段可能叫 efficiency 或 有效率/valid_ratio
                    eff = None
                    for key in ['效率', '有效率', 'efficiency', 'valid_ratio']:
                        if key in info:
                            eff = info[key]
                            break
                    # 有些报告里是百分数字符串，做个健壮转换
                    if isinstance(eff, str):
                        try:
                            eff = float(eff.strip('%')) / 100.0 if '%' in eff else float(eff)
                        except Exception:
                            eff = None
                    if eff is not None and eff >= 0.5:
                        allowed_scenes.add(scene_name)
            except Exception:
                # 诊断解析失败则不启用过滤
                diagnosis = None
                allowed_scenes = None
        
        # 遍历数据根目录下的所有场景（支持 scene_filter 仅加载指定场景）
        for scene_dir in os.listdir(self.data_root):
            scene_path = os.path.join(self.data_root, scene_dir)
            if not os.path.isdir(scene_path):
                continue
            # 按诊断过滤训练集无效场景
            if allowed_scenes is not None and (scene_dir not in allowed_scenes):
                continue
            # 仅加载特定场景（如果配置了）
            if getattr(self.config.data, 'scene_filter', None):
                if scene_dir != self.config.data.scene_filter:
                    continue
            
            # 查找标签文件
            label_file = None
            for file in os.listdir(scene_path):
                if file.endswith('_labels.json'):
                    label_file = os.path.join(scene_path, file)
                    break
            
            if label_file is None:
                print(f"警告: 场景 {scene_dir} 没有找到标签文件")
                continue
            
            # 加载标签
            scene_samples = self._load_scene_data(scene_path, label_file)
            samples.extend(scene_samples)
        
        # 数据集划分
        samples = self._split_dataset(samples)
        
        # 统计标签分布（用于调试）
        if len(samples) > 0:
            label_counts = {}
            for sample in samples[:min(100, len(samples))]:  # 只检查前100个样本以节省时间
                try:
                    label = self._parse_label(sample.get('label_info', {}))
                    label_counts[label] = label_counts.get(label, 0) + 1
                except:
                    pass
            if label_counts:
                print(f"  {self.split}数据集标签分布（前100个样本）: {label_counts}")
        
        return samples
    
    def _load_scene_data(self, scene_path: str, label_file: str) -> List[Dict[str, Any]]:
        """
        加载单个场景的数据，同时加载标定信息
        """
        # 加载标定信息
        calibration = self._load_calibration(scene_path)
        
        with open(label_file, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)
        
        samples = []
        # ... (保持原本的 openlabel 解析逻辑)
        # 并在 sample 字典中加入 calibration
        
        # 假设这里是原本的解析逻辑...
        if 'openlabel' in labels_data:
            openlabel_data = labels_data['openlabel']
            if 'frames' in openlabel_data:
                for frame_id, frame_data in openlabel_data['frames'].items():
                    available_modalities = self._discover_modalities(scene_path)
                    if self._check_modality_files_by_frame(scene_path, frame_id, available_modalities):
                        samples.append({
                            'scene_path': scene_path,
                            'frame_id': frame_id,
                            'label_info': frame_data,
                            'modalities': available_modalities,
                            'calibration': calibration
                        })
        return samples

    def _load_calibration(self, scene_path: str) -> Dict[str, Any]:
        """
        从场景目录加载标定文件
        """
        calib_file = os.path.join(scene_path, 'calibration.json')
        if not os.path.exists(calib_file):
            # 尝试 txt 格式
            calib_file = os.path.join(scene_path, 'calibration.txt')
            
        if os.path.exists(calib_file):
            try:
                if calib_file.endswith('.json'):
                    with open(calib_file, 'r') as f:
                        return json.load(f)
                else:
                    # 解析 txt 格式的内外参（根据实际格式调整）
                    return {}
            except Exception as e:
                print(f"加载标定文件失败: {e}")
        return {}

    def _discover_modalities(self, scene_path: str) -> List[str]:
        """
        基于文件夹前缀自动发现该场景可用的模态列表
        规则：以 'rgb', 'ir', 'lidar', 'radar', 'novatel' 开头的子目录
        """
        try:
            subdirs = [d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d))]
        except Exception:
            return self.modalities
        prefixes = ('rgb', 'ir', 'lidar', 'radar', 'novatel')
        detected = [d for d in subdirs if d.startswith(prefixes)]
        # 如果未检测到，退回到配置里的 modalities
        return detected if detected else self.modalities
    
    def _check_modality_files(self, scene_path: str, timestamp: str, modalities: Optional[List[str]] = None) -> bool:
        """
        检查所有模态文件是否存在
        Args:
            scene_path: 场景路径
            timestamp: 时间戳
        Returns:
            是否所有文件都存在
        """
        use_modalities = modalities if modalities is not None else self.modalities
        for modality in use_modalities:
            modality_dir = os.path.join(scene_path, modality)
            if not os.path.exists(modality_dir):
                return False
            
            # 检查对应时间戳的文件
            if 'lidar' in modality:
                file_path = os.path.join(modality_dir, f"{timestamp}.pcd")
            elif 'novatel' in modality:
                file_path = os.path.join(modality_dir, f"{timestamp}.csv")
            else:  # 图像模态
                file_path = os.path.join(modality_dir, f"{timestamp}.png")
            
            if not os.path.exists(file_path):
                return False
        
        return True
    
    def _check_modality_files_by_frame(self, scene_path: str, frame_id: str, modalities: Optional[List[str]] = None) -> bool:
        """
        根据帧ID检查模态文件是否存在
        Args:
            scene_path: 场景路径
            frame_id: 帧ID
        Returns:
            是否所有文件都存在
        """
        found_files = 0
        use_modalities = modalities if modalities is not None else self.modalities
        total_modalities = len(use_modalities)
        found_rgb = 0
        
        for modality in use_modalities:
            modality_dir = os.path.join(scene_path, modality)
            if not os.path.exists(modality_dir):
                continue
            
            # 查找包含帧ID的文件
            try:
                files = os.listdir(modality_dir)
            except Exception:
                continue
            
            # 多种匹配方式：
            # 1. 标准格式: frame_id_xxx.png/pcd
            # 2. 文件名包含frame_id（不一定是前缀）
            # 3. 文件名就是frame_id（带扩展名）
            frame_files = []
            
            # 方式1: 前缀匹配
            prefix_matches = [f for f in files if f.startswith(f"{frame_id}_")]
            if prefix_matches:
                frame_files = prefix_matches
            else:
                # 方式2: 包含frame_id（用于处理时间戳等格式）
                contains_matches = [f for f in files if frame_id in f and (f.endswith('.png') or f.endswith('.pcd') or f.endswith('.csv'))]
                if contains_matches:
                    frame_files = contains_matches
                else:
                    # 方式3: 文件名就是frame_id（去掉扩展名后匹配）
                    for f in files:
                        name_without_ext = os.path.splitext(f)[0]
                        if name_without_ext == frame_id or name_without_ext.endswith(f"_{frame_id}") or name_without_ext.startswith(f"{frame_id}_"):
                            frame_files.append(f)
                            break
            
            if frame_files:
                found_files += 1
                if modality.startswith('rgb'):
                    found_rgb += 1
        
        # 要求至少一个 rgb_* 模态存在，同时总模态满足一半的放宽规则
        half_ok = found_files >= max(1, total_modalities // 2)
        return (found_rgb >= 1) and half_ok
    
    def _load_from_filesystem(self, scene_path: str, openlabel_data: dict) -> List[Dict[str, Any]]:
        """
        从文件系统直接加载数据
        Args:
            scene_path: 场景路径
            openlabel_data: OpenLabel数据
        Returns:
            样本列表
        """
        samples = []
        
        # 获取第一个模态的文件列表作为基准
        base_modality = None
        # 该场景下可用的模态（自动发现）
        sample_modalities = self._discover_modalities(scene_path)
        for modality in sample_modalities:
            modality_dir = os.path.join(scene_path, modality)
            if os.path.exists(modality_dir):
                base_modality = modality
                break
        
        if base_modality is None:
            return samples
        
        base_dir = os.path.join(scene_path, base_modality)
        files = os.listdir(base_dir)
        
        for file in files:
            if file.endswith('.png') or file.endswith('.pcd'):
                # 提取帧ID（文件名中下划线前的部分）
                frame_id = file.split('_')[0]
                
                sample = {
                    'scene_path': scene_path,
                    'frame_id': frame_id,
                    'label_info': {},  # 默认无标签
                    'modalities': sample_modalities
                }
                
                # 需要满足至少一个 rgb_* 存在的规则
                if self._check_modality_files_by_frame(scene_path, frame_id, sample_modalities):
                    samples.append(sample)
        
        return samples
    
    def _split_dataset(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        划分数据集 - 优先按场景划分，避免同一场景内相邻帧泄漏到验证/测试集。
        若仅有一个场景，则退化为按帧划分并发出警告。
        """
        if len(samples) == 0:
            return samples
        
        # 收集场景名
        scene_names = [os.path.basename(s['scene_path']) for s in samples]
        unique_scenes = sorted(list(set(scene_names)))
        
        # 固定随机种子，确保可重复
        np.random.seed(42)
        
        if len(unique_scenes) >= 2:
            scene_perm = np.random.permutation(len(unique_scenes))
            num_scenes = len(unique_scenes)
            train_end = int(0.7 * num_scenes)
            val_end = int(0.9 * num_scenes)
            
            if self.split == 'train':
                chosen = set(unique_scenes[i] for i in scene_perm[:train_end])
            elif self.split == 'val':
                chosen = set(unique_scenes[i] for i in scene_perm[train_end:val_end])
            elif self.split == 'test':
                chosen = set(unique_scenes[i] for i in scene_perm[val_end:])
            else:
                chosen = set(unique_scenes)
            
            filtered = [s for s in samples if os.path.basename(s['scene_path']) in chosen]
            
            # 打印场景划分统计
            try:
                from collections import Counter
                c = Counter([os.path.basename(s['scene_path']) for s in filtered])
                print(f"{self.split}场景划分: {dict(c)}")
            except Exception:
                pass
            
            return filtered
        
        # 仅有1个场景，退化为按帧划分
        print("警告: 仅检测到单一场景，退化为按帧划分，验证集可能与训练集高度相似。建议按场景划分以避免泄漏。")
        indices = np.random.permutation(len(samples))
        total_samples = len(samples)
        train_end = int(0.7 * total_samples)
        val_end = int(0.9 * total_samples)
        
        if self.split == 'train':
            split_indices = indices[:train_end]
        elif self.split == 'val':
            split_indices = indices[train_end:val_end]
        elif self.split == 'test':
            split_indices = indices[val_end:]
        else:
            split_indices = indices
        
        return [samples[i] for i in split_indices]
    
    def __len__(self) -> int:
        return len(self.data_samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据样本
        """
        sample_info = self.data_samples[idx]
        
        # 1. 加载多模态数据
        multimodal_data = self._load_multimodal_data(sample_info)
        
        # 2. 解析检测和分割标注 (已修复坐标缩放问题)
        targets = self._parse_detection_targets(sample_info)
        
        # 3. 初始化投影器 (如果标定信息存在)
        projector = None
        if 'calibration' in sample_info and sample_info['calibration']:
            # 假设使用第一个相机的内参
            calib = sample_info['calibration']
            if 'intrinsics' in calib and 'extrinsics' in calib:
                # 简单示例：取第一个流的标定
                stream_id = list(calib['intrinsics'].keys())[0]
                projector = Projector(
                    intrinsic=np.array(calib['intrinsics'][stream_id]['camera_matrix']),
                    extrinsic=np.array(calib['extrinsics'][stream_id])
                )
        
        # 4. 应用数据增强和变换
        if self.transforms:
            multimodal_data = self.transforms(multimodal_data)
            # 如果变换涉及翻转等影响坐标的操作，这里需要同步更新 targets
            # 目前 DataTransforms 尚未实现 bbox 同步变换，暂时保持 targets 不变
            pass
        
        # 4. 转换为张量
        multimodal_tensors = self._convert_to_tensors(multimodal_data)
        
        metadata = {
            'scene': os.path.basename(sample_info['scene_path']),
            'frame_id': sample_info.get('frame_id', 'unknown')
        }
        
        return {
            'data': multimodal_tensors,
            'targets': targets,
            'metadata': metadata
        }

    def _parse_detection_targets(self, sample_info: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        解析检测和分割目标（已修复坐标缩放问题）
        """
        label_info = sample_info.get('label_info', {})
        target_h, target_w = self.config.data.image_size
        
        # 1. 获取原始图像尺寸 (带缓存优化)
        scene_path = sample_info['scene_path']
        scene_name = os.path.basename(scene_path)
        identifier = sample_info.get('frame_id', sample_info.get('timestamp'))
        
        if scene_name in self._img_size_cache:
            orig_w, orig_h = self._img_size_cache[scene_name]
        else:
            # 尝试从 rgb_center 获取原始尺寸
            img_path = os.path.join(scene_path, 'rgb_center', f"{identifier}.png")
            if not os.path.exists(img_path):
                # 严格匹配文件名
                modality_dir = os.path.join(scene_path, 'rgb_center')
                if os.path.exists(modality_dir):
                    all_files = os.listdir(modality_dir)
                    # 前缀匹配或全名匹配，防止 1.png 匹配到 10.png
                    matches = [f for f in all_files if (f.startswith(f"{identifier}_") or f == f"{identifier}.png") and f.endswith('.png')]
                    if matches:
                        img_path = os.path.join(modality_dir, matches[0])
            
            if os.path.exists(img_path):
                with Image.open(img_path) as img:
                    orig_w, orig_h = img.size
                    self._img_size_cache[scene_name] = (orig_w, orig_h)
            else:
                # ⚠️ 警告：默认回退尺寸
                orig_w, orig_h = 1920, 1080 
            
        scale_w = target_w / orig_w
        scale_h = target_h / orig_h
        
        boxes = []
        labels = []
        mask = torch.zeros((target_h, target_w), dtype=torch.float32)
        
        # 类别映射表
        category_map = {
            'person': 1,
            'road_vehicle': 2,
            'bicycle': 3,
            'crowd': 4,
            'animal': 5,
            'debris': 6,
            'obstacle': 7,
            'rail_vehicle': 8,
        }
        
        if 'objects' in label_info:
            for obj_id, obj_data in label_info['objects'].items():
                # OSDaR23 格式: stream__type__id
                obj_type = obj_id.split('__')[2] if '__' in obj_id else 'unknown'
                
                # 1. 解析物体检测框 (2D)
                if obj_type in category_map:
                    obj_label = category_map[obj_type]
                    if 'object_data' in obj_data and 'bbox2d' in obj_data['object_data']:
                        for bbox in obj_data['object_data']['bbox2d']:
                            val = bbox.get('val', [])
                            if len(val) == 4:
                                x, y, bw, bh = val
                                # 应用缩放
                                x1 = x * scale_w
                                y1 = y * scale_h
                                x2 = (x + bw) * scale_w
                                y2 = (y + bh) * scale_h
                                boxes.append([x1, y1, x2, y2])
                                labels.append(obj_label)
                
                # 2. 解析轨道分割 (Poly2d)
                if obj_type == 'track' or 'rail' in obj_type:
                    if 'object_data' in obj_data and 'poly2d' in obj_data['object_data']:
                        for poly in obj_data['object_data']['poly2d']:
                            points = np.array(poly.get('val', [])).reshape(-1, 2)
                            # 缩放多边形点
                            points[:, 0] *= scale_w
                            points[:, 1] *= scale_h
                            cv2.fillPoly(mask.numpy(), [points.astype(np.int32)], 1.0)
        
        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
            
        return {
            'boxes': boxes,
            'labels': labels,
            'masks': mask
        }
    
    def _load_multimodal_data(self, sample_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        加载多模态数据
        Args:
            sample_info: 样本信息
        Returns:
            多模态数据字典
        """
        scene_path = sample_info['scene_path']
        
        # 处理不同的标识符格式
        if 'frame_id' in sample_info:
            identifier = sample_info['frame_id']
            use_frame_format = True
        else:
            identifier = sample_info['timestamp']
            use_frame_format = False
        
        multimodal_data = {}
        
        for modality in self.modalities:
            try:
                if 'rgb' in modality or 'ir' in modality or 'radar' in modality:
                    # 图像数据
                    if use_frame_format:
                        # 查找包含frame_id的文件（多种匹配方式）
                        modality_dir = os.path.join(scene_path, modality)
                        if os.path.exists(modality_dir):
                            all_files = os.listdir(modality_dir)
                            # 方式1: 前缀匹配
                            files = [f for f in all_files if f.startswith(f"{identifier}_") and f.endswith('.png')]
                            if not files:
                                # 方式2: 包含identifier
                                files = [f for f in all_files if identifier in f and f.endswith('.png')]
                            if not files:
                                # 方式3: 文件名去掉扩展名后匹配
                                for f in all_files:
                                    if f.endswith('.png'):
                                        name_without_ext = os.path.splitext(f)[0]
                                        if name_without_ext == identifier or name_without_ext.endswith(f"_{identifier}") or name_without_ext.startswith(f"{identifier}_"):
                                            files = [f]
                                            break
                            if files:
                                file_path = os.path.join(modality_dir, files[0])
                            else:
                                continue
                        else:
                            continue
                    else:
                        file_path = os.path.join(scene_path, modality, f"{identifier}.png")
                    
                    if os.path.exists(file_path):
                        image = Image.open(file_path)
                        
                        if 'ir' in modality:
                            # 红外图像转为灰度
                            image = image.convert('L')
                        else:
                            # RGB图像
                            image = image.convert('RGB')
                        
                        multimodal_data[modality] = image
                    
                elif 'lidar' in modality:
                    # 点云数据
                    if use_frame_format:
                        # 查找包含frame_id的文件（多种匹配方式）
                        modality_dir = os.path.join(scene_path, modality)
                        if os.path.exists(modality_dir):
                            all_files = os.listdir(modality_dir)
                            # 方式1: 前缀匹配
                            files = [f for f in all_files if f.startswith(f"{identifier}_") and f.endswith('.pcd')]
                            if not files:
                                # 方式2: 包含identifier
                                files = [f for f in all_files if identifier in f and f.endswith('.pcd')]
                            if not files:
                                # 方式3: 文件名去掉扩展名后匹配
                                for f in all_files:
                                    if f.endswith('.pcd'):
                                        name_without_ext = os.path.splitext(f)[0]
                                        if name_without_ext == identifier or name_without_ext.endswith(f"_{identifier}") or name_without_ext.startswith(f"{identifier}_"):
                                            files = [f]
                                            break
                            if files:
                                file_path = os.path.join(modality_dir, files[0])
                            else:
                                continue
                        else:
                            continue
                    else:
                        file_path = os.path.join(scene_path, modality, f"{identifier}.pcd")
                    
                    if os.path.exists(file_path):
                        try:
                            point_cloud = o3d.io.read_point_cloud(file_path)
                            points = np.asarray(point_cloud.points)
                            
                            # 检查点云是否为空
                            if len(points) == 0:
                                print(f"警告: {file_path} 是空的点云文件，创建默认点云")
                                points = np.zeros((1000, 3), dtype=np.float32)
                            else:
                                # 如果有颜色信息，也加载
                                if point_cloud.has_colors():
                                    colors = np.asarray(point_cloud.colors)
                                    points = np.concatenate([points, colors], axis=1)
                            
                            multimodal_data[modality] = points
                        except Exception as e:
                            print(f"警告: 无法读取点云文件 {file_path}: {e}")
                            # 创建默认点云数据
                            multimodal_data[modality] = np.zeros((1000, 3), dtype=np.float32)
                    
                elif 'novatel' in modality:
                    # IMU/GPS数据（如果需要的话）
                    if use_frame_format:
                        # 查找包含frame_id的文件（多种匹配方式）
                        modality_dir = os.path.join(scene_path, modality)
                        if os.path.exists(modality_dir):
                            all_files = os.listdir(modality_dir)
                            # 方式1: 前缀匹配
                            files = [f for f in all_files if f.startswith(f"{identifier}_") and f.endswith('.csv')]
                            if not files:
                                # 方式2: 包含identifier
                                files = [f for f in all_files if identifier in f and f.endswith('.csv')]
                            if not files:
                                # 方式3: 文件名去掉扩展名后匹配
                                for f in all_files:
                                    if f.endswith('.csv'):
                                        name_without_ext = os.path.splitext(f)[0]
                                        if name_without_ext == identifier or name_without_ext.endswith(f"_{identifier}") or name_without_ext.startswith(f"{identifier}_"):
                                            files = [f]
                                            break
                            if files:
                                file_path = os.path.join(modality_dir, files[0])
                            else:
                                continue
                        else:
                            continue
                    else:
                        file_path = os.path.join(scene_path, modality, f"{identifier}.csv")
                    
                    if os.path.exists(file_path):
                        imu_data = pd.read_csv(file_path)
                        multimodal_data[modality] = imu_data.values
                    
            except Exception as e:
                print(f"加载模态 {modality} 数据失败: {e}")
                # 创建空数据作为占位符
                if 'lidar' in modality:
                    multimodal_data[modality] = np.zeros((1000, 3))
                else:
                    multimodal_data[modality] = Image.new('RGB', self.config.data.image_size)
        
        return multimodal_data
    
    def _convert_to_tensors(self, multimodal_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        将数据转换为张量
        """
        tensors = {}
        for modality, data in multimodal_data.items():
            if isinstance(data, torch.Tensor):
                tensors[modality] = data
            elif isinstance(data, np.ndarray):
                tensors[modality] = torch.from_numpy(data).float()
            elif isinstance(data, Image.Image):
                import torchvision.transforms as T
                tensors[modality] = T.ToTensor()(data)
        return tensors

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    自定义批处理函数，支持目标检测的变长 Target
    """
    batch_data = [sample['data'] for sample in batch]
    batch_targets = [sample['targets'] for sample in batch]
    batch_metadata = [sample['metadata'] for sample in batch]
    
    # 1. 组合多模态数据
    multimodal_batch = {}
    modalities = set()
    for data in batch_data:
        modalities.update(data.keys())
        
    for modality in modalities:
        modal_samples = []
        for data in batch_data:
            if modality in data:
                modal_samples.append(data[modality])
            else:
                # 缺失模态填充零张量
                pass
        
        if modal_samples:
            if 'lidar' in modality:
                # 点云特殊处理：统一点数（暂定 10000）
                target_points = 10000
                processed = []
                for pts in modal_samples:
                    if pts.shape[0] > target_points:
                        indices = torch.randperm(pts.shape[0])[:target_points]
                        processed.append(pts[indices])
                    elif pts.shape[0] < target_points:
                        if pts.shape[0] > 0:
                            indices = torch.randint(0, pts.shape[0], (target_points,))
                            processed.append(pts[indices])
                        else:
                            processed.append(torch.zeros((target_points, pts.shape[1])))
                    else:
                        processed.append(pts)
                multimodal_batch[modality] = torch.stack(processed)
            else:
                multimodal_batch[modality] = torch.stack(modal_samples)

    # 2. 组合 Targets
    targets_batch = {
        'boxes': [t['boxes'] for t in batch_targets],
        'labels': [t['labels'] for t in batch_targets],
        'masks': torch.stack([t['masks'] for t in batch_targets])
    }
    
    return {
        'data': multimodal_batch,
        'targets': targets_batch,
        'metadata': batch_metadata
    }

def create_dataloaders(config: Config, 
                      transforms_train: Optional[DataTransforms] = None,
                      transforms_val: Optional[DataTransforms] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建数据加载器
    """
    if transforms_train is None:
        transforms_train = DataTransforms(
            image_size=config.data.image_size,
            augment=True,
            normalize=True
        )
    
    if transforms_val is None:
        transforms_val = DataTransforms(
            image_size=config.data.image_size,
            augment=False,
            normalize=True
        )
    
    train_dataset = MultiModalFODDataset(config.data.data_root, 'train', config, transforms_train)
    val_dataset = MultiModalFODDataset(config.data.data_root, 'val', config, transforms_val)
    test_dataset = MultiModalFODDataset(config.data.data_root, 'test', config, transforms_val)
    
    # AutoDL/Linux 环境下可以增加 num_workers
    import platform
    num_workers = 4 if platform.system() != 'Windows' else 0
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.data.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.data.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.data.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader
