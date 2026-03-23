import torch
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import numpy as np
import cv2

class BackgroundForegroundExtractor:
    def __init__(self):
        # 初始化 SegFormer 模型 (B5 是较大模型，精度高，B0速度快)
        # 推荐使用在 ADE20K 协议上训练的模型，该协议包含丰富的室外类别

        # self.processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
        # self.model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
        # self.processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        # self.model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")

        model_path = "/home/igs/bg_aug/models/segformer-b0"
        self.processor = SegformerImageProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        # 定义 ADE20K 中属于"前景遮挡物"的类别 ID
        # 4: 树, 13: 房屋, 17: 植物/草, 29: 遮阳蓬, 43: 摩天大楼...
        self.foreground_classes = [4, 13, 17, 29, 43, 83] 

    def extract_occlusion_mask(self, bg_image_path):
        """输入背景图路径，输出该图的前景遮挡Mask"""
        image = Image.open(bg_image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # 将 logits resize 回原图尺寸
        upsampled_logits = torch.nn.functional.interpolate(
            outputs.logits,
            size=image.size[::-1], # (height, width)
            mode="bilinear",
            align_corners=False,
        )
        
        # 获取每个像素的预测类别
        pred_seg = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
        
        # 生成二值 Mask：如果是指定的前景类别，设为 255，否则为 0
        mask = np.isin(pred_seg, self.foreground_classes).astype(np.uint8) * 255
        return mask

# 使用示例
if __name__ == "__main__":
    extractor = BackgroundForegroundExtractor()
    bg_path = "./bg_demo_200/crash_004_000460.jpg"
    occlusion_mask = extractor.extract_occlusion_mask(bg_path)
    
    # 保存查看效果
    cv2.imwrite("bg_occlusion_mask.png", occlusion_mask)