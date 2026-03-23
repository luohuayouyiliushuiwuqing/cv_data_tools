import os
from huggingface_hub import snapshot_download

# 强制注入镜像站环境变量，无需走代理
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

print("开始从镜像站拉取模型...")

# 使用原生的 snapshot_download 替代 huggingface-cli
snapshot_download(
    repo_id="nvidia/segformer-b0-finetuned-ade-512-512",
    local_dir="/home/igs/bg_aug/models/segformer-b0",
    # 核心工程参数：设为 False 确保下载的是真实文件，而不是指向 ~/.cache 的软链接
    local_dir_use_symlinks=False, 
    resume_download=True,
    max_workers=4 # 开启多线程加速
)

print("模型下载完成！")

