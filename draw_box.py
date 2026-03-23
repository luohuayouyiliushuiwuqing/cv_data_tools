

import cv2
from pathlib import Path
import os

if __name__ == "__main__":

    i = 0
    w= 640
    h=480
    for label_name, image_name in zip(sorted(os.listdir("./data/output_320/labels")), sorted(os.listdir("./data/output_320/images"))):

        label_path = Path("./data/output_320/labels") / label_name
        image_path = Path("./data/output_320/images") / image_name
        
        rois = []
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: 无法读取图像文件: {image_path}")
            continue

        # get roi
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if not line: continue
                    # YOLO 格式: class x_center y_center width height (归一化数值)
                    parts = line.split()
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    roi_x1 = int((x_center - width / 2) * w)
                    roi_y1 = int((y_center - height / 2) * h)
                    roi_x2 = int((x_center + width / 2) * w)
                    roi_y2 = int((y_center + height / 2) * h)
                    rois.append((class_id, roi_x1, roi_y1, roi_x2, roi_y2))
        else:
            print(f"Warning: 标签文件不存在: {label_path}, 将处理整个图像")
            rois.append((0, 0, 0, w, h)) # 如果没有标签，处理整个图像 (类别默认0)              

        # 准备输出图像（在原图上绘制）
        output_image = image.copy()
        for class_id, x1, y1, x2, y2 in rois:
            # 在 ROI 区域绘制边界框
            cv2.rectangle(output_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.imwrite(f"./temp/roi_{i:03d}.jpg", output_image)
        
        i+=1
        if i == 50:
            print("已处理 50 张图像，停止示例运行。")
            break