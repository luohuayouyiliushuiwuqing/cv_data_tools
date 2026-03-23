from ultralytics import SAM
import cv2
import numpy as np
import torch
from pathlib import Path
import os

def create_mask(image_path: str, sam_model: SAM):
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Cannot read image: {image_path}")
        return None

    # 获取boxes
    p = Path(image_path)

    # label路径!!
    label_path = p.parents[1] / 'labels'/ f"{p.stem[:-5]}.txt"
    if not label_path.exists():
        print(f"Label file not found: {label_path}")
        return None
    
    with open(label_path, "r") as f:
        lines = f.readlines()
    
    boxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            print(f"Invalid label format in {label_path}: {line}")
            continue
        _, cx, cy, w, h = map(float, parts)
        # 将相对坐标转换为绝对坐标
        img_h, img_w = img.shape[:2]
        x1 = cx*img_w - (w*img_w)/2
        y1 = cy*img_h - (h*img_h)/2
        x2 = cx*img_w + (w*img_w)/2
        y2 = cy*img_h + (h*img_h)/2
        
        if abs(x2 -x1) > 150:
            boxes.append([x1, y1, x2, y2])

    # Generate mask using SAM
    try:
        # 显式使用 GPU 加速
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sam_results = sam_model.predict(img, verbose=False, save=False, bboxes=boxes, device=device)
        if not sam_results or sam_results[0].masks is None:
            print(f"No segmentation results for {image_path}")
            return None
            
        masks = sam_results[0].masks.data
        # 合并所有检测框对应的 mask，并转换为 0 或 255 的 numpy 数组
        mask = torch.any(masks, dim=0).byte().cpu().numpy() * 255
        
        # 确保 mask 尺寸与原图完全一致
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        # 2. 连通域面积过滤：滤除面积（像素数量）小于 50 的孤立背景色块
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean_mask = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > 50:
                clean_mask[labels == i] = 255
        mask = clean_mask

        # # 形态学闭运算：连接狭窄断裂区域
        # kernel = np.ones((10, 10), np.uint8)  # 调整 kernel 大小以适应不同粗细的连接件
        # mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


        # 填充蒙版内部的孔洞（去除内部包含的背景小点），确保蒙版区域为拓扑单连通（无内部空洞）
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None:
            for i in range(len(contours)):
                # hierarchy[0][i][3] 存储了父轮廓的索引，如果不为 -1 说明该轮廓是被前景包裹的“内部孔洞”
                if hierarchy[0][i][3] != -1:
                    # 只填补“小”洞（保留正常的大面积镂空）
                    if cv2.contourArea(contours[i]) < 5:
                        cv2.drawContours(mask, [contours[i]], 0, 255, -1)


        # 转换为 RGBA 格式，并将 Alpha 通道替换为刚才提取的 mask
        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask
        
        return rgba
    except Exception as e:
        print(f"SAM prediction failed for {image_path}: {e}")
        return None
    
if __name__ == "__main__":
    img_dir = "./masks_150+"
    sam_model_path = "/home/igs/CompactObjective/models/sam/sam2.1_b.pt"
    
    # 将模型加载提到循环外，避免每张图片都重新加载模型
    sam_model = SAM(sam_model_path)
    
    # 确保输出目录存在，否则 cv2.imwrite 会静默失败导致没有输出
    out_pth = "./masks_150+_guolv_nofat"
    os.makedirs(out_pth, exist_ok=True)
    
    
    for img_name in os.listdir(img_dir):
        img_path = os.path.join(img_dir, img_name)
        rgba_img = create_mask(img_path, sam_model)
        if rgba_img is not None:
            pic = Path(f"{os.path.splitext(img_name)[0]}_mask.png")
            output_path = out_pth / pic
            cv2.imwrite(output_path, rgba_img)
            print(f"Masked RGBA image saved to {output_path}")
        else:
            print(f"Failed to create mask for {img_path}")
