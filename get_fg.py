from ultralytics import SAM
import cv2
import numpy as np
import torch
from pathlib import Path
import os
from delete_unlinked_fg import filter_disconnected_foregrounds
from logger import get_logger

logger = get_logger()

class FGCreator:
    def __init__(self, image_dir_path: str, sam_model_path: str, output_dir: str = "./uav_fg", nums = np.inf):
        self.sam_model = SAM(sam_model_path)
        self.image_dir_path = image_dir_path
        self.output_dir = output_dir
        self.nums = nums
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        os.makedirs(output_dir, exist_ok=True)


    def get_fg(self, image_path: str):
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            logger.warning(f"Failed to read image: {image_path}")
            return None

        # 获取boxes
        p = Path(image_path)
        # label路径
        label_path = Path(os.path.join("./labels", f"{p.stem}.txt"))
        if not label_path.exists():
            logger.warning(f"Label file not found : {label_path}")
            
            return None
        
        with open(label_path, "r") as f:
            lines = f.readlines()
        
        boxes = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                logger.warning(f"Invalid label format in {label_path}: {line.strip()}")
                continue
            _, cx, cy, w, h = map(float, parts)
            # 将相对坐标转换为绝对坐标
            img_h, img_w = img.shape[:2]
            x1 = cx*img_w - (w*img_w)/2
            y1 = cy*img_h - (h*img_h)/2
            x2 = cx*img_w + (w*img_w)/2
            y2 = cy*img_h + (h*img_h)/2
            
            # 只获取150*150以上的大无人机
            if abs(x2 -x1) > 150 and abs(y2 - y1) > 150:
                boxes.append([x1, y1, x2, y2])

        if not boxes:
         
            return None

        # Generate mask using SAM
        try:
            sam_results = self.sam_model.predict(img, verbose=False, save=False, bboxes=boxes, device=self.device)
            if not sam_results or sam_results[0].masks is None:
                logger.warning(f"SAM failed to generate masks for {image_path}")
             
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
            logger.error(f"Error processing {image_path}: {str(e)}")
            return None
        
    def batch(self):
            success = 0
            fail = 0
            for img_name in os.listdir(self.image_dir_path):
                img_path = os.path.join(self.image_dir_path, img_name)
                rgba_img = self.get_fg(img_path)
                if rgba_img is None:
                    fail+=1
                    continue
                else:
                    # 联通图判断
                    img = rgba_img
                    if img is None or len(img.shape) < 3 or img.shape[2] != 4:
                        fail+=1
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
                        if area > 2:  # 容忍 2 像素以下的孤立噪点
                            valid_components += 1
                            
                    if valid_components > 1:
                        logger.info(f"删除非联通图片: {img_path} (发现 {valid_components} 个分离的部分)")
                        fail += 1
                    else:  
                        img_stem = img_name.split(".")[0]
                        output_path = Path(self.output_dir) / f"{img_stem}_fg.png"
                        cv2.imwrite(str(output_path), rgba_img)
                        success+=1
                        if success >= self.nums:
                            break
            logger.info(f"success:{success} fail:{fail}")
            
    
if __name__ == "__main__":
    img_dir = "./pics/fold_2"
    sam_model_path = "/home/igs/CompactObjective/models/sam/sam2.1_b.pt"
    
    worker = FGCreator(img_dir, sam_model_path)
    worker.batch()