import torch
import numpy as np
from dataset import collate_fn
from config import Config

def test_collate_fn():
    print("开始测试 collate_fn...")
    
    # 模拟两个样本
    sample1 = {
        'data': {
            'rgb': torch.randn(3, 256, 256),
            'lidar': torch.randn(5000, 3)
        },
        'targets': {
            'boxes': torch.tensor([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=torch.float32),
            'labels': torch.tensor([1, 2], dtype=torch.long),
            'masks': torch.zeros((256, 256), dtype=torch.float32)
        },
        'metadata': {'scene': 'scene1', 'frame_id': '001'}
    }
    
    sample2 = {
        'data': {
            'rgb': torch.randn(3, 256, 256),
            'lidar': torch.randn(12000, 3)
        },
        'targets': {
            'boxes': torch.tensor([[20, 20, 80, 80]], dtype=torch.float32),
            'labels': torch.tensor([1], dtype=torch.long),
            'masks': torch.zeros((256, 256), dtype=torch.float32)
        },
        'metadata': {'scene': 'scene1', 'frame_id': '002'}
    }
    
    batch = [sample1, sample2]
    
    # 执行 collate_fn
    collated = collate_fn(batch)
    
    # 验证结果
    print("\n验证多模态数据:")
    for mod, data in collated['data'].items():
        print(f"  模态 {mod} 形状: {data.shape}")
        if mod == 'lidar':
            assert data.shape[1] == 10000, "LiDAR 统一点数失败"
    
    print("\n验证 Targets:")
    targets = collated['targets']
    print(f"  Boxes 数量: {[b.shape[0] for b in targets['boxes']]}")
    print(f"  Labels 形状: {[l.shape[0] for l in targets['labels']]}")
    print(f"  Masks 形状: {targets['masks'].shape}")
    
    assert len(targets['boxes']) == 2
    assert targets['boxes'][0].shape[0] == 2
    assert targets['boxes'][1].shape[0] == 1
    assert targets['masks'].shape == (2, 256, 256)
    
    print("\n验证 Metadata:")
    print(f"  Metadata 长度: {len(collated['metadata'])}")
    
    print("\nCollate FN 测试通过!")

if __name__ == "__main__":
    test_collate_fn()
