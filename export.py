import os
# 物理禁止自动安装，防止它再次搞乱环境
os.environ['ULTRALYTICS_AUTOINSTALL'] = 'False'

from ultralytics import YOLO


if __name__ == "__main__":
    # 加载模型
    model = YOLO("/home/igs/CompactObjective/models/yolo/uav.pt")

    # 导出
    # data= 指定你的 yaml 文件进行校准
    # imgsz= 建议设为 640 或更小，适合安卓实时处理
    model.export(
        format="tflite", 
        int8=True, 
        data="/home/igs/yzs_stuff/yzs/data/data.yaml", 
        imgsz=640,
        nms=True  # 建议开启，让 TFLite 直接输出过滤后的框
    )
