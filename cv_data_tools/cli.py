# coding: utf-8
"""
CLI tool entry point
"""
import os

import click

from cv_data_tools.operations import dataset_processing, video_processing
from cv_data_tools.utils.logger import get_logger
from cv_data_tools.utils.shell import run_shell_async
import argparse
import asyncio


logger = get_logger()


@click.group()
def cli():
    """Data Enhancement Toolkit"""
    pass


@cli.command("video2img")
@click.option("--input", "-i", required=True, type=str, help="Input video/video folder path")
@click.option("--output", "-o", required=True, type=str, help="Output image folder")
@click.option("--interval", "-n", default=10, type=int, help="Save every N frames")
def video2img(input, output, interval):
    """Extract frames from video and save as images"""
    if not os.path.exists(input):
        logger.error("Input path does not exist")
        return
    if os.path.isfile(input):
        """Extract frames from video and save as images"""
        video_processing.extract_frames_from_video(input, output, interval)
    elif os.path.isdir(input):
        """Extract frames from all videos in folder and save as images"""
        video_processing.extract_frames_from_folder(input, output, interval)


@cli.command("dataset_split")
@click.option("--input", "-i", required=True, type=str, help="Input dataset folder path")
@click.option("--output", "-o", required=True, type=str, help="Output dataset folder")
@click.option("--train", "-t", default=0.8, type=float, help="Training set ratio")
@click.option("--val", "-v", default=0.0, type=float, help="Validation set ratio")
@click.option("--test", "-e", default=0.0, type=float, help="Test set ratio")
def dataset_split(input, output, train, val, test):
    """Split dataset into training, validation and test sets"""
    if train + val + test != 1.0:
        logger.warning("Training, validation and test set ratios must sum to 1.0")
        val = 1.0 - train
        test = 0.0
        logger.warning(f"Setting training set ratio to {train}")
        logger.warning(f"Setting validation set ratio to {val}")
        logger.warning(f"Setting test set ratio to {test}")

    if not os.path.exists(input):
        logger.error("Input path does not exist")
        return
    if os.path.isdir(input):
        """Split dataset into training, validation and test sets by ratio"""
        dataset_processing.partition_dataset(input, output, train, val, test)
    else:
        logger.error("Input path is not a folder")


@cli.command("separate_empty_labels")
@click.option("--input", "-i", required=True, type=str, help="Input path")
@click.option("--output", "-o", required=True, type=str, help="Output path")
@click.option("--remove", "-r", default="False", type=str, help="remove or move Empty label")
def separate_empty_labels(input, output, remove):
    """Separate empty labels from dataset"""
    dataset_processing.separate_empty_labels(input, output, remove)


@cli.command("count_labels")
@click.option("--input", "-i", required=True, type=str, help="Input path")
def count_labels(input):
    """Count labels in dataset"""
    dataset_processing.count_labels(input)


@cli.command("run-script")
@click.option("--script", "-s", required=True, type=str, help="Script name")
@click.option("--args", "-a", required=True, type=str, help="Arguments")
def run_script(script, args):
    """Run script"""
    asyncio.run(run_shell_async(script, args))


if __name__ == "__main__":
    cli()
