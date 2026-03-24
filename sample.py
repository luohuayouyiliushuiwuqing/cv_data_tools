import os
import random
import shutil
from pathlib import Path

def sample_dataset(src_img_dir, src_lab_dir, dest_root, num_samples=3000):
    # 转换为 Path 对象
    src_img_dir = Path(src_img_dir)
    src_lab_dir = Path(src_lab_dir)
    dest_root = Path(dest_root)

    # 创建目标目录
    (dest_root / 'images').mkdir(parents=True, exist_ok=True)
    (dest_root / 'labels').mkdir(parents=True, exist_ok=True)

    # 获取所有图片列表
    all_images = [f for f in os.listdir(src_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(all_images) < num_samples:
        print(f"警告：源目录只有 {len(all_images)} 张图，无法抽取 {num_samples} 张。将全部复制。")
        num_samples = len(all_images)

    # 随机打乱并抽样
    sampled_images = random.sample(all_images, num_samples)

    print(f"正在开始搬运 {num_samples} 组样本...")
    
    copy_count = 0
    for img_name in sampled_images:
        # 定义对应的标签文件名
        label_name = Path(img_name).stem + '.txt'
        
        src_img = src_img_dir / img_name
        src_lab = src_lab_dir / label_name
        
        # 检查标签文件是否存在
        if src_lab.exists():
            # 执行复制
            shutil.copy(src_img, dest_root / 'images' / img_name)
            shutil.copy(src_lab, dest_root / 'labels' / label_name)
            copy_count += 1
        else:
            shutil.copy(src_img, dest_root / 'images' / img_name)
            print(f"pic only：找不到对应的标签文件 {src_lab}")
            copy_count +=1

    print(f"任务完成！成功搬运 {copy_count} 组样本到 {dest_root}")

if __name__ == "__main__":
    # --- 配置区 ---
    SOURCE_IMAGES = "/home/igs/bg_aug/backgrounds"  # 原图大库
    SOURCE_LABELS = "/home/igs/Pictures/Aviation-UAV-Drone/YOLOLabels_Tight"  # 原标签大库
    DESTINATION = Path( SOURCE_IMAGES).parent / "bg_demo_200"        # 目标小型数据集路径

    sample_dataset(SOURCE_IMAGES, SOURCE_LABELS, DESTINATION, num_samples=200)
