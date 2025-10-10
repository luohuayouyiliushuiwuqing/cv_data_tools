# coding: utf-8
"""
CLI 工具入口
"""
import os

import click

from cv_data_tools.utils.logger import get_logger
from .operations import video_processing


logger = get_logger()


@click.group()
def cli():
    """Data Enhancement Toolkit"""
    pass


@cli.command("video2img")
@click.option("--input", "-i", required=True, type=str, help="输入视频/视频文件夹路径")
@click.option("--output", "-o", required=True, type=str, help="输出图片文件夹")
@click.option("--interval", "-n", default=10, type=int, help="每隔多少帧保存一次")
def video2img(input, output, interval):
    if not os.path.exists(input):
        logger.error("输入路径不存在")
        return
    if os.path.isfile(input):
        """从视频中抽帧保存为图片"""
        video_processing.extract_frames_from_video(input, output, interval)
    elif os.path.isdir(input):
        """从文件夹中所有视频中抽帧保存为图片"""
        video_processing.extract_frames_from_folder(input, output, interval)


if __name__ == "__main__":
    cli()
