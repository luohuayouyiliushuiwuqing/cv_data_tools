import cv2
import numpy as np
import os
import random
import glob
from pathlib import Path
from get_bgs_fg import BackgroundForegroundExtractor

class DroneDataAugmentor:
    def __init__(self, fg_dir, bg_dir, out_img_dir, out_label_dir, class_id=0):
        self.fg_paths = glob.glob(os.path.join(fg_dir, '*.png')) # 假定前景为带有 Alpha 的 PNG
        self.bg_paths = glob.glob(os.path.join(bg_dir, '*.jpg'))
        self.out_img_dir = Path(out_img_dir)
        self.out_label_dir = Path(out_label_dir)
        self.class_id = class_id

        # 初始化背景掩码提取器及缓存，避免重复调用模型进行推理
        self.bg_extractor = BackgroundForegroundExtractor()
        self.bg_mask_cache = {}
        
        self.out_img_dir.mkdir(parents=True, exist_ok=True)
        self.out_label_dir.mkdir(parents=True, exist_ok=True)

    def _transform_foreground(self, fg_rgba, mask, bg_h, bg_w):
        """对前景和Mask执行严格一致的仿射变换，并基于Mask进行紧凑裁剪"""
        # 1. 尺度约束：确保无人机面积不超过背景面积的 3%
        bg_area = bg_h * bg_w
        fg_area = fg_rgba.shape[0] * fg_rgba.shape[1]
        
        # 计算最大允许缩放比例
        max_scale = np.sqrt((0.03 * bg_area) / fg_area)
        scale = random.uniform(0.1, min(max_scale, 1.0)) # 随机缩放
        
        # 2. 旋转
        angle = random.uniform(-30, 30)
        
        h, w = fg_rgba.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        
        # 计算旋转后的新边界尺寸
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        # 加入足够的 Padding 以防止运动模糊拖影被截断
        new_w = int((h * sin) + (w * cos)) + 60
        new_h = int((h * cos) + (w * sin)) + 60
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        # 同步变换 FG 和 Mask
        transformed_fg = cv2.warpAffine(fg_rgba, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
        transformed_mask = cv2.warpAffine(mask, M, (new_w, new_h), 
                                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, 
                                          borderValue=0)
        
        # 增加运动模糊 (例如设定 30% 的概率触发)
        if random.random() < 1.0:
            # degree = random.randint(10, 15)  # 模糊强度 (拖影长度)
            degree = 8
            angle_blur = random.uniform(0, 360)
            
            M_blur = cv2.getRotationMatrix2D((degree / 2.0, degree / 2.0), angle_blur, 1)
            motion_blur_kernel = np.zeros((degree, degree), dtype=np.float32)
            motion_blur_kernel[degree // 2, :] = 1.0  # 在核中心生成一条水平直线
            motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M_blur, (degree, degree))
            kernel_sum = np.sum(motion_blur_kernel)
            if kernel_sum > 0:
                motion_blur_kernel = motion_blur_kernel / kernel_sum
                
                # 1. 先将原图 RGB 预乘 Alpha，防止 RGB 模糊时混入黑色背景产生黑边
                fg_float = transformed_fg.astype(np.float32)
                alpha_norm = fg_float[:, :, 3:] / 255.0
                fg_float[:, :, :3] = fg_float[:, :, :3] * alpha_norm
                
                # 2. 对预乘后的图像进行统一模糊
                blurred_fg = cv2.filter2D(fg_float, -1, motion_blur_kernel, borderType=cv2.BORDER_CONSTANT)
                
                # 3. 取消预乘，恢复准确的 RGB 颜色
                blur_rgb = blurred_fg[:, :, :3]
                blur_alpha = blurred_fg[:, :, 3:]
                
                with np.errstate(divide='ignore', invalid='ignore'):
                    unpremultiplied_rgb = np.where(blur_alpha > 0, blur_rgb / (blur_alpha / 255.0), 0)
                
                # 回写处理后的图像
                transformed_fg[:, :, :3] = np.clip(unpremultiplied_rgb, 0, 255).astype(np.uint8)
                transformed_fg[:, :, 3] = np.clip(blur_alpha[:, :, 0], 0, 255).astype(np.uint8)
                transformed_mask = transformed_fg[:, :, 3]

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
        
        # 结合原始 mask 的 Alpha 值，以正确渲染运动模糊带有的半透明拖影
        mask_alpha = mask.astype(np.float32) / 255.0
        alpha = alpha * mask_alpha
        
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
    

    def _environmental_match(self, bg_roi, fg_rgba):
        """
        环境光照与画质自适应对齐模块。
        在执行 Copy-Paste 融合前调用，使前景去适应背景 ROI 的物理成像条件。
        
        :param bg_roi: 已经裁剪好的背景目标区域 (H, W, 3)
        :param fg_rgba: 经过仿射变换的无人机 RGBA 图像 (H, W, 4)
        :return: 处理后的无人机 RGBA 图像
        """
        # 分离 RGB 和 Alpha 通道，并转换为 float32 以防计算溢出
        result_fg = fg_rgba[:, :, :3].copy().astype(np.float32)
        fg_alpha = fg_rgba[:, :, 3:4].copy()
        bg_roi_float = bg_roi.astype(np.float32)

        # ==========================================
        # 1. 安全的光照与色彩匹配 (只匹配均值，保留内部对比度)
        # ==========================================
        # 计算背景的通道均值
        bg_mean = np.mean(bg_roi_float, axis=(0, 1))
        
        # 只提取前景中的有效实体像素（Alpha>0）计算色彩均值，避免被透明黑边拉低均值
        valid_mask = fg_alpha[:, :, 0] > 0
        if np.any(valid_mask):
            fg_mean = np.mean(result_fg[valid_mask], axis=0)
        else:
            fg_mean = np.mean(result_fg, axis=(0, 1))

        # ==========================================
        # 使用 Gamma 校正进行环境光照和色彩匹配
        # ==========================================
        # 归一化均值到 (0, 1) 范围，增加微小偏移避免 log(0) 或 log(1) 导致数学错误
        eps = 1e-5
        bg_mean_norm = np.clip(bg_mean / 255.0, eps, 1.0 - eps)
        fg_mean_norm = np.clip(fg_mean / 255.0, eps, 1.0 - eps)

        # 根据 target = source ^ gamma 推导，计算每个 RGB 通道需要的 gamma 值
        gamma = np.log(bg_mean_norm) / np.log(fg_mean_norm)
        
        # 【工程防御机制】：限制 Gamma 值域（例如 0.4 到 2.5）
        # 避免极端背景下无人机曝光过度泛白或严重欠曝变纯黑
        gamma = np.clip(gamma, 0.4, 2.5) 

        # 将前景归一化后施加 Gamma 校正，再还原回 0-255 范围
        result_fg_norm = np.clip(result_fg / 255.0, 0.0, 1.0)
        result_fg = np.power(result_fg_norm, gamma) * 255.0
        result_fg = np.clip(result_fg, 0, 255).astype(np.uint8)

        # ==========================================
        # 2. 自适应清晰度与退化匹配 (解决突兀的高清边缘)
        # ==========================================
        # 计算背景 ROI 的拉普拉斯方差（用于衡量清晰度/高频信息量）
        bg_gray = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2GRAY)
        bg_laplacian_var = cv2.Laplacian(bg_gray, cv2.CV_64F).var()

        # 清晰度阈值：低于 150 认为存在一定程度的模糊或低分辨率现象
        # （此阈值可根据你的开源风景图库的整体画质进行微调）
        BLUR_THRESHOLD = 150.0

        if bg_laplacian_var < BLUR_THRESHOLD:
            # 计算模糊核大小：背景越模糊 (var 越小)，核越大
            k_size = int(5 - (bg_laplacian_var / BLUR_THRESHOLD) * 4)
            k_size = max(3, k_size | 1) # 位运算保证其永远为奇数，且最小为 3
            
            # 施加高斯模糊，对齐光学离焦感
            result_fg = cv2.GaussianBlur(result_fg, (k_size, k_size), 0)

            # 【极端情况处理】：如果背景极度模糊 (通常是极低分辨率强制拉伸导致)
            # 注入插值伪影 (Interpolation Artifacts) 来模拟低画质
            if bg_laplacian_var < BLUR_THRESHOLD / 3:
                h, w = result_fg.shape[:2]
                # 先粗暴缩小一半，破坏亚像素信息
                down_scale = 0.5
                small_w, small_h = max(1, int(w * down_scale)), max(1, int(h * down_scale))
                temp = cv2.resize(result_fg, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
                # 再用最近邻插值（NEAREST）放大，人为制造颗粒感/锯齿感
                result_fg = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

        # 重新组合 RGB 和 Alpha 返回
        return np.concatenate([result_fg, fg_alpha], axis=2)

    def process_batch(self, num_samples):
        """批量生成流水线"""
        success_count = 0
        fail = 0
        
        for i in range(num_samples):
            bg_path = random.choice(self.bg_paths)
            fg_path = random.choice(self.fg_paths)
            
            # 读取背景 (RGB) 和 前景 (RGBA)
            bg = cv2.imread(bg_path)
            fg_rgba = cv2.imread(fg_path, cv2.IMREAD_UNCHANGED)
            
            if bg is None or fg_rgba is None or fg_rgba.shape[2] != 4:
                print(f"Skipping Invalid data: BG {bg_path} or FG {fg_path}")
                fail += 1
                continue
                
            bg_h, bg_w = bg.shape[:2]
            mask = fg_rgba[:, :, 3] # 提取 Alpha 通道作为原始 Mask

            # 1. 仿射变换与裁剪
            fg_crop, mask_crop = self._transform_foreground(fg_rgba, mask, bg_h, bg_w)
            if fg_crop is None: 
                fail += 1
                print("Warning: 前景变换失败")
                continue
                
            h_f, w_f = fg_crop.shape[:2]
            
            # 2. 空间先验约束：获取背景的前景掩码（使用缓存加速）
            if bg_path not in self.bg_mask_cache:
                self.bg_mask_cache[bg_path] = self.bg_extractor.extract_occlusion_mask(bg_path)
            bg_mask = self.bg_mask_cache[bg_path]
            
            # 提取掩码中为白色（前景）的坐标点
            valid_y, valid_x = np.where(bg_mask > 0)
            
            half_w = w_f // 2
            half_h = h_f // 2
            max_y_center = int(bg_h * 2 / 3) # 去掉原有的上 2/3 约束
            
            # 过滤坐标：中心点不能导致贴图越界，且中心点必须在画面上 2/3 区域
            valid_condition = (valid_y >= half_h) & (valid_y < bg_h - (h_f - half_h)) & \
                            (valid_x >= half_w) & (valid_x < bg_w - (w_f - half_w))
                            # (valid_y <= max_y_center)
                            
            valid_y = valid_y[valid_condition]
            valid_x = valid_x[valid_condition]
            
            if len(valid_y) == 0:
                print("无法获取合法的贴图位置，跳过当前样本")
                fail += 1
                continue # 找不到既在白色掩码区域，又满足边界条件的位置，跳过当前生成
                
            # 从合法的掩码区域随机选取一个中心点，并换算为 top-left 的 offset
            idx = random.randint(0, len(valid_y) - 1)
            y_offset = valid_y[idx] - half_h
            x_offset = valid_x[idx] - half_w
                        
            # 0 环境适应性调整：使前景在色彩和清晰度上更好地融入背景
            roi = bg[y_offset:y_offset+h_f, x_offset:x_offset+w_f]
            fg_crop = self._environmental_match(roi, fg_crop)
            
            # 3. 图像融合
            try:
                final_img = self._blend_images(bg, fg_crop, mask_crop, x_offset, y_offset)
            except ValueError as e:
                print(f"Blend error: {e}")
                fail += 1
                continue
                
            # 4. 标签计算
            yolo_label = self._get_yolo_label(mask_crop, x_offset, y_offset, bg_w, bg_h)
            if not yolo_label: 
                print("Warning: 无法生成有效标签，跳过当前样本")
                fail += 1
                continue
            
            # 5. 保存输出
            out_name = f"aug_drone_{success_count:06d}"
            cv2.imwrite(str(self.out_img_dir / f"{out_name}.jpg"), final_img)
            
            with open(self.out_label_dir / f"{out_name}.txt", "w") as f:
                f.write(yolo_label + "\n")
                
            success_count += 1
            if success_count % 100 == 0:
                print(f"Successfully generated {success_count} samples...")
        print(f"success:{success_count}, fail:{fail}")

# 使用示例
if __name__ == "__main__":
    augmentor = DroneDataAugmentor(
        fg_dir="./outs", 
        bg_dir="./bg_demo_200", 
        out_img_dir="./data/output_323_gamma_blur10/images", 
        out_label_dir="./data/output_323_gamma_blur10/labels",
        class_id=0
    )
    # 生成 1000 张增强数据
    augmentor.process_batch(200)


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