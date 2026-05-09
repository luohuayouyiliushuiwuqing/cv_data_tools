# cv-data-tools
Computer vision dataset and video processing toolkit.

## 安装

```bash
pip install -r requirements.txt
pip install -e .
```

安装后可以直接使用 `cvtools` 命令。

## 新增功能

### 1. 抽样生成小数据集

从图片目录和标签目录中随机抽取固定数量样本，生成新的 `images/` 和 `labels/` 结构。

```bash
cvtools sample_dataset \
	--images /path/to/dataset/images \
	--labels /path/to/dataset/labels \
	--output /path/to/output_dataset \
	--num-samples 3000
```

可选参数：
- `--seed`：设置随机种子，默认 `42`
- `--skip-empty-labels`：遇到缺失标签时直接跳过图片，不创建空标签文件

## 现有命令

- `cvtools video2img`：按间隔从视频或视频文件夹抽帧
- `cvtools dataset_split`：将数据集拆分为 train/val/test
- `cvtools separate_empty_labels`：分离空标签图片
- `cvtools count_labels`：统计标签数量
- `cvtools sample_dataset`：随机抽样生成小数据集
- `cvtools draw_boxes`：给图片绘制 YOLO 边框
- `cvtools filter_foregrounds`：过滤断裂的前景图片
- `cvtools background_mask`：为背景图生成前景遮挡 mask

## 使用步骤

1. 运行 `cvtools download_model` 下载所需模型。
2. 运行 `cvtools get_fg` 提取前景，输入需要是 YOLO 格式标签。
3. 运行 `cvtools pipeline` 完成前后景融合。
4. 运行 `cvtools draw_boxes` 查看 bbox 效果。

## 测试资源

统一整理后的测试样例放在 `demo/assets`：

- `demo/assets/images`：测试图片
- `demo/assets/labels`：对应 YOLO label
- `demo/assets/videos`：测试视频

标准数据集样例保留在 `demo/coco128`，结构为 `images/` 和 `labels/`。

## 小工具

- 所有原根目录 demo 已删除，统一通过 `cvtools` 调用。
- `rotate_and_crop_image`、背景 mask、前景过滤等核心逻辑已经迁入包内模块，可复用到其他流程。
