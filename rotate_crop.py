import cv2
import numpy as np

def rotate_and_crop_image(image, mask, angle, crop_size=None):
    """
    对整张粘贴完目标的图像进行旋转，并裁剪以确保目标的bbox位于输出图像中央区域。
    
    :param image: 贴完目标后的完整图像 (H, W, 3)
    :param mask: 贴完目标后的完整 mask (H, W)，用于精确定位bbox
    :param angle: 需要旋转的角度
    :param crop_size: (crop_w, crop_h)，若为None则默认输出与原图尺寸一致
    :return: 确保目标居中的 image_cropped, mask_cropped
    """
    h, w = image.shape[:2]
    
    if crop_size is None:
        crop_w, crop_h = w, h
    else:
        crop_w, crop_h = crop_size
        
    coords = cv2.findNonZero(mask)
    if coords is None:
        # 如果没有目标，默认图片中心
        cx, cy = w / 2.0, h / 2.0
    else:
        x, y, w_box, h_box = cv2.boundingRect(coords)
        cx = x + w_box / 2.0
        cy = y + h_box / 2.0
        
    # 以物体中心作为旋转支点进行矩阵仿射变换
    M_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    
    # 将整个图片沿物体中心旋转
    # 使用BORDER_CONSTANT 并设置灰色背景值 114
    rotated_img = cv2.warpAffine(image, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    rotated_mask = cv2.warpAffine(mask, M_rot, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    # 找到旋转后的物体新的 bbox，准备以此为中心重新裁剪框取
    rot_coords = cv2.findNonZero(rotated_mask)
    if rot_coords is None:
        rcx, rcy = cx, cy
    else:
        rx, ry, rw, rh = cv2.boundingRect(rot_coords)
        rcx = rx + rw / 2.0
        rcy = ry + rh / 2.0
        
    # 计算截取区域的左上角，把物体重新平移到 crop_w, crop_h 的正中心
    start_x = int(rcx - crop_w / 2.0)
    start_y = int(rcy - crop_h / 2.0)
    
    cropped_img = np.full((crop_h, crop_w, 3), 114, dtype=np.uint8)
    cropped_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    
    # 计算需要从 rotated 中复制到 cropped 区域的边界限制
    x1 = max(0, start_x)
    y1 = max(0, start_y)
    x2 = min(w, start_x + crop_w)
    y2 = min(h, start_y + crop_h)
    
    dx1 = max(0, -start_x)
    dy1 = max(0, -start_y)
    # 计算复制的高和宽
    cp_w = x2 - x1
    cp_h = y2 - y1
    
    if cp_w > 0 and cp_h > 0:
        cropped_img[dy1:dy1+cp_h, dx1:dx1+cp_w] = rotated_img[y1:y2, x1:x2]
        cropped_mask[dy1:dy1+cp_h, dx1:dx1+cp_w] = rotated_mask[y1:y2, x1:x2]
        
    return cropped_img, cropped_mask
