import cv2
import numpy as np
import os
import random
import glob
from pathlib import Path

class DroneDataAugmentor:
    def __init__(self, fg_dir, bg_dir, out_img_dir, out_label_dir, class_id=0):
        self.fg_paths = glob.glob(os.path.join(fg_dir, '*.png')) # 假定前景为带有 Alpha 的 PNG
        self.bg_paths = glob.glob(os.path.join(bg_dir, '*.jpg'))
        self.out_img_dir = Path(out_img_dir)
        self.out_label_dir = Path(out_label_dir)
        self.class_id = class_id
        
        self.out_img_dir.mkdir(parents=True, exist_ok=True)
        self.out_label_dir.mkdir(parents=True, exist_ok=True)

    def _transform_foreground(self, fg_rgba, mask, bg_h, bg_w):
        """对前景和Mask执行严格一致的仿射变换，并基于Mask进行紧凑裁剪"""
        # 1. 尺度约束：确保无人机面积不超过背景面积的 15%
        bg_area = bg_h * bg_w
        fg_area = fg_rgba.shape[0] * fg_rgba.shape[1]
        
        # 计算最大允许缩放比例
        max_scale = np.sqrt((0.05 * bg_area) / fg_area)
        scale = random.uniform(0.1, min(max_scale, 1.0)) # 随机缩放
        
        # 2. 旋转
        angle = random.uniform(-30, 30)
        
        h, w = fg_rgba.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        
        # 计算旋转后的新边界尺寸
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        # 同步变换 FG 和 Mask
        transformed_fg = cv2.warpAffine(fg_rgba, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
        transformed_mask = cv2.warpAffine(mask, M, (new_w, new_h), 
                                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, 
                                          borderValue=0)
        
        # 3. 基于新 Mask 提取最小外接矩形进行紧凑裁剪，丢弃无效黑边
        coords = cv2.findNonZero(transformed_mask)
        if coords is None:
            return None, None
            
        x, y, w_box, h_box = cv2.boundingRect(coords)
        cropped_fg = transformed_fg[y:y+h_box, x:x+w_box]
        cropped_mask = transformed_mask[y:y+h_box, x:x+w_box]
        
        return cropped_fg, cropped_mask

    # def _blend_images(self, bg, fg_crop, mask_crop, x_offset, y_offset):
    #     """图像融合策略：70% 泊松，30% Alpha羽化"""
    #     h_f, w_f = fg_crop.shape[:2]
    #     h_b, w_b = bg.shape[:2]
        
    #     # 提取 RGB
    #     fg_rgb = fg_crop[:, :, :3]
        
    #     # 异常处理：边界越界检查，防止泊松融合崩溃
    #     if x_offset < 0 or y_offset < 0 or x_offset + w_f > w_b or y_offset + h_f > h_b:
    #         raise ValueError("Foreground is out of background bounds.")

    #     roi = bg[y_offset:y_offset+h_f, x_offset:x_offset+w_f]
    #     blended_bg = bg.copy()

    #     rand_prob = random.random()
        
    #     if rand_prob < 0.70:
    #         # 泊松融合 (Seamless Clone)
    #         center = (x_offset + w_f // 2, y_offset + h_f // 2)
    #         try:
    #             # 泊松融合要求 mask 为 8-bit 单通道
    #             blended_bg = cv2.seamlessClone(fg_rgb, bg, mask_crop, center, cv2.NORMAL_CLONE)
    #         except cv2.error:
    #             # 异常降级：如果边缘碰到背景边缘导致泊松失败，退化为 Alpha 融合
    #             blended_bg = self._alpha_blend(bg, fg_rgb, mask_crop, roi, x_offset, y_offset, w_f, h_f)
    #     else:
    #         # Alpha 融合 + 边缘羽化
    #         blended_bg = self._alpha_blend(bg, fg_rgb, mask_crop, roi, x_offset, y_offset, w_f, h_f)
            
    #     return blended_bg

    def _blend_images(self, bg, fg_crop, mask, x_offset, y_offset, edge_width=2):
        """
        仅在边缘带执行润滑处理，保持无人机主体纹理绝对实体化。
        """
        h_f, w_f = fg_crop.shape[:2]
        h_b, w_b = bg.shape[:2]
        
        # 异常处理：边界越界检查，防止由于尺寸问题引起的数组切片失败
        if x_offset < 0 or y_offset < 0 or x_offset + w_f > w_b or y_offset + h_f > h_b:
            raise ValueError("Foreground is out of background bounds.")
            
        # 提取 RGB 和对应背景 ROI
        fg_rgb = fg_crop[:, :, :3]
        bg_roi = bg[y_offset:y_offset+h_f, x_offset:x_offset+w_f]

        # 1. 距离变换：计算Mask内每个点到背景(0)的距离
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        
        # 2. 构建局部Alpha权重图
        # 距离大于 edge_width 的地方权重为1，边缘带从0到1平滑过渡
        alpha = np.clip(dist / edge_width, 0, 1)
        
        # 3. 可选：使用 Sigmoid 使得过渡更自然（消除线性转折感）
        # alpha = 1 / (1 + np.exp(-10 * (alpha - 0.5)))
        
        alpha = np.expand_dims(alpha, axis=-1)

        # 4. 局部融合：主体部分(alpha=1)完全保留fg，背景(alpha=0)完全保留bg
        blended_roi = (fg_rgb * alpha + bg_roi * (1 - alpha)).astype(np.uint8)
        
        # 5. 放回原图
        blended_bg = bg.copy()
        blended_bg[y_offset:y_offset+h_f, x_offset:x_offset+w_f] = blended_roi
        
        return blended_bg

    def _alpha_blend(self, bg, fg_rgb, mask_crop, roi, x_offset, y_offset, w_f, h_f):
        """带羽化的 Alpha 融合"""
        # 高斯模糊实现边缘羽化
        blurred_mask = cv2.GaussianBlur(mask_crop, (5, 5), 0)
        alpha = blurred_mask.astype(np.float32) / 255.0
        alpha = np.expand_dims(alpha, axis=-1)
        
        blended_roi = (fg_rgb * alpha + roi * (1 - alpha)).astype(np.uint8)
        bg_copy = bg.copy()
        bg_copy[y_offset:y_offset+h_f, x_offset:x_offset+w_f] = blended_roi
        return bg_copy

    def _get_yolo_label(self, mask_crop, x_offset, y_offset, bg_w, bg_h):
        """遍历非零像素，计算绝对精准的 YOLO 标签"""
        # 即使使用了紧凑裁剪，内部依然通过 findNonZero 重新确认精确包围盒
        coords = cv2.findNonZero(mask_crop)
        if coords is None:
            return None
            
        x, y, w, h = cv2.boundingRect(coords)
        
        # 映射回全图坐标系
        abs_x = x_offset + x
        abs_y = y_offset + y
        
        # 计算 YOLO 格式的中心点和宽高
        x_center = (abs_x + w / 2.0) / bg_w
        y_center = (abs_y + h / 2.0) / bg_h
        norm_w = w / bg_w
        norm_h = h / bg_h
        
        # 截断限制，防止浮点精度超出 1.0
        x_center, y_center = np.clip([x_center, y_center], 0, 1)
        norm_w, norm_h = np.clip([norm_w, norm_h], 0, 1)
        
        return f"{self.class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"

    def process_batch(self, num_samples):
        """批量生成流水线"""
        success_count = 0
        
        for i in range(num_samples):
            bg_path = random.choice(self.bg_paths)
            fg_path = random.choice(self.fg_paths)
            
            # 读取背景 (RGB) 和 前景 (RGBA)
            bg = cv2.imread(bg_path)
            fg_rgba = cv2.imread(fg_path, cv2.IMREAD_UNCHANGED)
            
            if bg is None or fg_rgba is None or fg_rgba.shape[2] != 4:
                print(f"Skipping Invalid data: BG {bg_path} or FG {fg_path}")
                continue
                
            bg_h, bg_w = bg.shape[:2]
            mask = fg_rgba[:, :, 3] # 提取 Alpha 通道作为原始 Mask
            
            # 1. 仿射变换与裁剪
            fg_crop, mask_crop = self._transform_foreground(fg_rgba, mask, bg_h, bg_w)
            if fg_crop is None: continue
                
            h_f, w_f = fg_crop.shape[:2]
            
            # 2. 空间先验约束：中心点限制在上 2/3 区域
            max_y_center = int(bg_h * 2 / 3)
            
            # 计算合法的粘贴边界，确保整个目标都在背景内，且中心点符合空间先验
            min_y = 0
            max_y_offset = min(bg_h - h_f, max_y_center - h_f // 2)
            max_x_offset = bg_w - w_f
            
            if max_y_offset <= min_y or max_x_offset <= 0:
                continue # 前景过大或背景过小导致无法满足条件
                
            y_offset = random.randint(min_y, max_y_offset)
            x_offset = random.randint(0, max_x_offset)
            
            # 3. 图像融合
            try:
                final_img = self._blend_images(bg, fg_crop, mask_crop, x_offset, y_offset)
            except ValueError as e:
                print(f"Blend error: {e}")
                continue
                
            # 4. 标签计算
            yolo_label = self._get_yolo_label(mask_crop, x_offset, y_offset, bg_w, bg_h)
            if not yolo_label: continue
            
            # 5. 保存输出
            out_name = f"aug_drone_{success_count:06d}"
            cv2.imwrite(str(self.out_img_dir / f"{out_name}.jpg"), final_img)
            
            with open(self.out_label_dir / f"{out_name}.txt", "w") as f:
                f.write(yolo_label + "\n")
                
            success_count += 1
            if success_count % 100 == 0:
                print(f"Successfully generated {success_count} samples...")

# 使用示例
if __name__ == "__main__":
    augmentor = DroneDataAugmentor(
        fg_dir="./masks_150+_guolv_nofat", 
        bg_dir="./bg_demo_200", 
        out_img_dir="./data/output_323/images", 
        out_label_dir="./data/output_323/labels",
        class_id=0
    )
    # 生成 1000 张增强数据
    augmentor.process_batch(100)


    # 单步调试前景变换
    # auger = DroneDataAugmentor(
    #     fg_dir="./masks_150+_guolv_nofat/52_mask_mask.png", 
    #     bg_dir="./bg_demo_200", 
    #     out_img_dir="./data/output_320/images", 
    #     out_label_dir="./data/output_320/labels",
    # )
    # bg = cv2.imread("./bg_demo_200/000120.jpg")
    # fg = cv2.imread("./masks_150+_guolv_nofat/VS_P4455_mask_mask.png",
    #                   cv2.IMREAD_UNCHANGED)
    # bg_h, bg_w = bg.shape[:2]
    # mask = fg[:, :, 3] # 提取 Alpha 通道作为原始 Mask
    # a,b=auger._transform_foreground(fg, mask, bg_h, bg_w)
    # cv2.imwrite("./a.png", a)
    # cv2.imwrite("./b.jpg", b)
    
    # print(a.shape, b.shape)