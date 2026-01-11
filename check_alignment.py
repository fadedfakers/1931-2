import os
import json
import cv2
import numpy as np
import torch
from PIL import Image
from dataset import Projector

def check_alignment(scene_path: str, frame_id: str):
    """
    可视化验证 3D 点云与 2D 图像的投影对齐
    """
    # 1. 加载标定信息
    calib_path = os.path.join(scene_path, 'calibration.json')
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    
    # 2. 加载图像 (假设使用 rgb_center)
    img_path = os.path.join(scene_path, 'rgb_center', f'{frame_id}.png')
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误: 找不到图像 {img_path}")
        return
    
    # 3. 加载点云
    # 注意：OSDaR23 点云可能是 .pcd 格式，这里使用简单的二进制读取或 open3d
    import open3d as o3d
    pcd_path = os.path.join(scene_path, 'lidar', f'{frame_id}.pcd')
    pcd = o3d.io.read_point_cloud(pcd_path)
    points_3d = np.asarray(pcd.points) # [N, 3]
    
    # 4. 初始化投影器
    # 找到 rgb_center 对应的流 ID
    stream_id = 'rgb_center' # 这里需要根据实际 JSON 结构微调
    intrinsic = np.array(calib['intrinsics'][stream_id]['camera_matrix'])
    extrinsic = np.array(calib['extrinsics'][stream_id])
    
    projector = Projector(intrinsic, extrinsic)
    
    # 5. 执行投影
    points_tensor = torch.from_numpy(points_3d).float()
    points_2d, mask = projector.project(points_tensor)
    
    points_2d = points_2d.numpy()
    
    # 6. 渲染到图片上
    for pt in points_2d:
        u, v = int(pt[0]), int(pt[1])
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            # 画一个绿色的小点
            cv2.circle(img, (u, v), 1, (0, 255, 0), -1)
            
    # 7. 保存结果
    output_path = 'alignment_check.png'
    cv2.imwrite(output_path, img)
    print(f"验证完成！请检查 {output_path}。如果点云绿点与物体边缘重合，说明标定正确。")

if __name__ == "__main__":
    # 使用时替换为你的本地路径
    # check_alignment('data/scene_1', '0001')
    print("请在脚本中指定 scene_path 和 frame_id 后运行。")
