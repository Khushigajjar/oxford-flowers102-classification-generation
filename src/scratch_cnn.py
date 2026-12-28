"""Small CNN utilities for the CPU-only FloraAI deep learning baseline."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn


IMAGE_SIZE = 96
NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)


def letterbox_rgb(source, size=IMAGE_SIZE):
    """Load an image and fit it to a square with reflection padding."""
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    elif isinstance(source, (str, Path)):
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    else:
        array = np.asarray(source)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array).convert("RGB")

    width, height = image.size
    scale = min(size / width, size / height)
    resized_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(resized_size, Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.uint8)
    pad_height = size - resized_size[1]
    pad_width = size - resized_size[0]
    top, left = pad_height // 2, pad_width // 2
    bottom, right = pad_height - top, pad_width - left
    canvas = np.pad(rgb, ((top, bottom), (left, right), (0, 0)), mode="reflect")
    return Image.fromarray(canvas)


def image_to_tensor(source, augment=False, size=IMAGE_SIZE):
    """Convert one image to a tensor with optional mild geometric augmentation."""
    image = letterbox_rgb(source, size=size)
    if augment:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        angle = random.uniform(-8.0, 8.0)
        image = image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(127, 127, 127),
        )
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(NORMALIZATION_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(NORMALIZATION_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


class ConvBlock(nn.Module):
    """Two convolution layers followed by a spatial downsampling step."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class FlowerCNN(nn.Module):
    """Four-block CNN trained from scratch for the selected flower classes."""

    def __init__(self, num_classes=12, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 16),
            ConvBlock(16, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 96),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(96, num_classes),
        )
        self.num_classes = num_classes
        self.dropout = dropout

    def forward(self, inputs):
        x = self.features(inputs)
        x = self.pool(x)
        return self.classifier(x)
