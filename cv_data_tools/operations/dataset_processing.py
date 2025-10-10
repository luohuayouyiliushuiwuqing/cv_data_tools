import os
import random
import shutil
from cv_data_tools.utils.dataset_utils import get_valid_path, img_possible_names, label_possible_names
from cv_data_tools.utils.logger import get_logger


logger = get_logger()


def copy_with_empty_label(src_img, src_label, dst_img, dst_label):
    """复制图片和标签，如果标签不存在则创建空文件"""
    shutil.copy(src_img, dst_img)
    if os.path.exists(src_label):
        shutil.copy(src_label, dst_label)
    else:
        with open(dst_label, "w", encoding="utf-8") as f:
            pass


#     print(f"数据集划分完成：总样本数 {total_count}，训练集 {train_count}，验证集 {val_count}")
def partition_dataset(
    input,
    output,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
):
    # 验证比例之和是否为1
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("训练集、验证集和测试集的比例之和必须为1")

    # 设置随机种子以确保可重复性
    random.seed(seed)

    # 获取实际存在的图像和标签文件夹路径
    new_image_folder, _ = get_valid_path(input, img_possible_names)
    new_label_folder, _ = get_valid_path(input, label_possible_names)

    if not os.path.exists(new_image_folder) or not os.path.exists(new_label_folder):
        logger.error("图像文件夹或标签文件夹不存在")
        return

    # 定义目标文件夹
    train_image_folder = os.path.join(output, "images", "train")
    val_image_folder = os.path.join(output, "images", "val")
    test_image_folder = os.path.join(output, "images", "test")
    train_label_folder = os.path.join(output, "labels", "train")
    val_label_folder = os.path.join(output, "labels", "val")
    test_label_folder = os.path.join(output, "labels", "test")

    # 创建训练集、验证集和测试集文件夹
    os.makedirs(train_image_folder, exist_ok=True)
    os.makedirs(val_image_folder, exist_ok=True)
    os.makedirs(test_image_folder, exist_ok=True)
    os.makedirs(train_label_folder, exist_ok=True)
    os.makedirs(val_label_folder, exist_ok=True)
    os.makedirs(test_label_folder, exist_ok=True)

    # 计数器
    total_count = 0
    train_count = 0
    val_count = 0
    test_count = 0

    # 遍历图片并划分
    for file_name in os.listdir(new_image_folder):
        if not file_name.endswith(".jpg"):
            continue

        total_count += 1
        img_path = os.path.join(new_image_folder, file_name)
        label_name = file_name.replace(".jpg", ".txt")
        label_path = os.path.join(new_label_folder, label_name)

        rand_val = random.random()
        if rand_val < train_ratio:
            # 训练集
            dst_img = os.path.join(train_image_folder, file_name)
            dst_label = os.path.join(train_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            train_count += 1
        elif rand_val < train_ratio + val_ratio:
            # 验证集
            dst_img = os.path.join(val_image_folder, file_name)
            dst_label = os.path.join(val_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            val_count += 1
        else:
            # 测试集
            dst_img = os.path.join(test_image_folder, file_name)
            dst_label = os.path.join(test_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            test_count += 1
    logger.info(f"数据集划分完成：总样本数 {total_count}，训练集 {train_count}，验证集 {val_count}，测试集 {test_count}")
