import cv2
import os
import glob

def filter_disconnected_foregrounds(fg_dir, output_dir):
    """
    遍历前景图片目录，删除所有存在多个非连通区域（非完整）的无人机图像。
    """
    fg_paths = glob.glob(os.path.join(fg_dir, '*.png'))
    removed_count = 0
    kept_count = 0
    
    os.makedirs(output_dir, exist_ok=True)

    for path in fg_paths:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None or len(img.shape) < 3 or img.shape[2] != 4:
            continue
        
        # 提取 Alpha 通道并二值化 (设定一个小阈值过滤掉半透明的极弱噪点)
        alpha = img[:, :, 3]
        _, binary_mask = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
        
        # 计算连通域
        # connectivity=8 表示八邻域连通（对角线相连也算同一个物体）
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        
        # 统计有效的前景连通域数量 (忽略背景标签 0，且忽略面积极小的噪点)
        valid_components = 0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 2:  # 容忍 10 像素以下的孤立噪点
                valid_components += 1
                
        if valid_components > 1:
            print(f"删除非联通图片: {path} (发现 {valid_components} 个分离的部分)")
            removed_count += 1
        else:
            os.rename(path, os.path.join(output_dir, os.path.basename(path)))  # 保留完整图片
            kept_count += 1
            
    print(f"\n过滤完成！保留了 {kept_count} 张完整图片，删除了 {removed_count} 张非联通图片。")

if __name__ == "__main__":
    # 指向你的前景图片目录
    fg_directory = "./masks_150+_guolv_nofat"
    filter_disconnected_foregrounds(fg_directory, "./outs")