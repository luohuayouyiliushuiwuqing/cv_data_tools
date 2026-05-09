# cv-data-tools
Tools for data augmentation related to image visual data

使用步骤：
1. 进入get_fg.py，在文件末尾进入注释手动下载sam模型并更改本地路径

2. 运行download_model.py自动下载segformer模型

3. 运行get_fg.py获取前景（需要yolo格式的label）

4. 运行pipeline.py自动进行前后景融合

5. 运行draw_box.py可视化bbox

小工具：
sample.py可以按规模分离数据集；
get_bgs_fg可以获取背景图像的前景(树、草丛等),已集成进pipeline.py
delete_unlinked_fg.py可以筛除非联通前景图像，已集成进get_fg.py
