# coding: utf-8
"""CLI tool entry point."""

import asyncio
import os

import click

from cv_data_tools.operations import dataset_processing, sample_processing, video_processing
from cv_data_tools.operations.box_processing import draw_boxes
from cv_data_tools.operations.foreground_generation import FGCreator
from cv_data_tools.operations.foreground_processing import BackgroundForegroundExtractor, filter_disconnected_foregrounds
from cv_data_tools.operations.model_processing import download_segformer_model
from cv_data_tools.operations.pipeline_processing import DroneDataAugmentor
from cv_data_tools.utils.logger import get_logger
from cv_data_tools.utils.shell import run_shell_async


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


@cli.command("sample_dataset")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--output", "-o", required=True, type=str, help="Output dataset folder")
@click.option("--num-samples", "-n", default=3000, type=int, help="Number of samples to copy")
@click.option("--seed", default=42, type=int, help="Random seed")
@click.option("--skip-empty-labels", is_flag=True, help="Skip images without labels instead of creating empty label files")
def sample_dataset(images, labels, output, num_samples, seed, skip_empty_labels):
    """Sample a smaller paired image-label dataset"""
    sample_processing.sample_dataset(
        images,
        labels,
        output,
        num_samples=num_samples,
        seed=seed,
        copy_without_label=not skip_empty_labels,
    )


@cli.command("download_model")
@click.option("--output", "-o", default="./models/segformer-b0", type=str, help="Output model directory")
@click.option(
    "--repo-id",
    default="nvidia/segformer-b0-finetuned-ade-512-512",
    type=str,
    help="Hugging Face repo id",
)
def download_model(output, repo_id):
    """Download the SegFormer model used by background masking"""
    download_segformer_model(output_dir=output, repo_id=repo_id)


@cli.command("get_fg")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--sam-model-path", required=True, type=str, help="Local SAM model path")
@click.option("--output", "-o", default="./uav_fg", type=str, help="Output foreground folder")
@click.option("--num-samples", "-n", default=float("inf"), type=float, help="Number of foregrounds to generate")
@click.option("--min-box-size", default=150, type=int, help="Minimum bounding box size to keep")
def get_fg(images, labels, sam_model_path, output, num_samples, min_box_size):
    """Generate foreground RGBA cutouts from images and YOLO labels"""
    worker = FGCreator(
        image_dir_path=images,
        label_dir_path=labels,
        sam_model_path=sam_model_path,
        output_dir=output,
        nums=num_samples,
        min_box_size=min_box_size,
    )
    worker.batch()


@cli.command("pipeline")
@click.option("--foregrounds", "-f", required=True, type=str, help="Foreground folder path")
@click.option("--backgrounds", "-b", required=True, type=str, help="Background folder path")
@click.option("--output-images", "-i", required=True, type=str, help="Output image folder")
@click.option("--output-labels", "-l", required=True, type=str, help="Output label folder")
@click.option("--class-id", default=0, type=int, help="YOLO class id")
@click.option("--num-samples", "-n", default=10, type=int, help="Number of augmented samples to generate")
@click.option("--model-path", default="./models/segformer-b0", type=str, help="Local SegFormer model path")
def pipeline(foregrounds, backgrounds, output_images, output_labels, class_id, num_samples, model_path):
    """Blend foregrounds and backgrounds to generate augmented samples"""
    augmentor = DroneDataAugmentor(
        fg_dir=foregrounds,
        bg_dir=backgrounds,
        out_img_dir=output_images,
        out_label_dir=output_labels,
        class_id=class_id,
        model_path=model_path,
    )
    augmentor.process_batch(num_samples)


@cli.command("draw_boxes")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--output", "-o", required=True, type=str, help="Output folder for annotated images")
def draw_boxes_command(images, labels, output):
    """Draw YOLO bounding boxes on images"""
    draw_boxes(images, labels, output)


@cli.command("filter_foregrounds")
@click.option("--input", "-i", required=True, type=str, help="Input foreground folder path")
@click.option("--output", "-o", required=True, type=str, help="Output folder for kept foregrounds")
def filter_foregrounds(input, output):
    """Remove disconnected foreground images"""
    filter_disconnected_foregrounds(input, output)


@cli.command("background_mask")
@click.option("--input", "-i", required=True, type=str, help="Input background image path")
@click.option("--output", "-o", required=True, type=str, help="Output mask path")
@click.option("--model-path", default="./models/segformer-b0", type=str, help="Local SegFormer model path")
def background_mask(input, output, model_path):
    """Generate an occlusion mask for a background image"""
    extractor = BackgroundForegroundExtractor(model_path=model_path)
    mask = extractor.extract_occlusion_mask(input)

    import cv2

    if not cv2.imwrite(output, mask):
        logger.error(f"Failed to write mask to {output}")


@cli.command("run-script")
@click.option("--script", "-s", required=True, type=str, help="Script name")
@click.option("--args", "-a", required=True, type=str, help="Arguments")
def run_script(script, args):
    """Run script"""
    asyncio.run(run_shell_async(script, args))


if __name__ == "__main__":
    cli()
