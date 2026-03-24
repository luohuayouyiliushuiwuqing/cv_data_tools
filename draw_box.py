import cv2
from pathlib import Path
import os

if __name__ == "__main__":

    dir = Path("./output_demo")
    lb = dir / "labels"
    img = dir / "images"
    for image_name in os.listdir(img):

        image_path = img / image_name
        label_path = lb / image_path.with_suffix(".txt").name
        
        rois = []
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"Error: 无法读取图像文件: {image_path}")
            continue

        h, w = image.shape[:2]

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
            print(f"标签不存在:{label_path}")
            rois.append((0, 0, 0, w, h)) # 如果没有标签，处理整个图像 (类别默认0)              

        # 准备输出图像（在原图上绘制）
        output_image = image.copy()
        for class_id, x1, y1, x2, y2 in rois:
            if x1 == 0 and y1 == 0 and x2 == w and y2 == h:
                continue
            else:
                # 在 ROI 区域绘制边界框
                cv2.rectangle(output_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        out = Path("./box") / dir.name
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(out / f"{image_name.split('.')[0]}_box.jpg", output_image)
        