"""EfficientNet-B0 transfer-learning utilities for FloraAI."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


IMAGE_SIZE = 224
NORMALIZATION_MEAN = (0.485, 0.456, 0.406)
NORMALIZATION_STD = (0.229, 0.224, 0.225)


def letterbox_rgb(source, size=IMAGE_SIZE):
    """Load an image and preserve its aspect ratio with reflection padding."""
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
    resized = image.resize(resized_size, Image.Resampling.BICUBIC)
    rgb = np.asarray(resized, dtype=np.uint8)
    pad_height = size - resized_size[1]
    pad_width = size - resized_size[0]
    top, left = pad_height // 2, pad_width // 2
    bottom, right = pad_height - top, pad_width - left
    canvas = np.pad(rgb, ((top, bottom), (left, right), (0, 0)), mode="reflect")
    return Image.fromarray(canvas)


def image_to_tensor(source, augment=False, size=IMAGE_SIZE):
    """Convert one image to normalised EfficientNet input."""
    image = letterbox_rgb(source, size=size)
    if augment:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        angle = random.uniform(-8.0, 8.0)
        image = image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(123, 116, 103),
        )
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(NORMALIZATION_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(NORMALIZATION_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


class EfficientNetB0Classifier(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 with a replaceable class head."""

    def __init__(self, num_classes=12, dropout=0.2, pretrained=False):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = efficientnet_b0(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        feature_count = base.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_count, num_classes),
        )
        self.num_classes = num_classes
        self.dropout = dropout

    def extract_features(self, images):
        x = self.features(images)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, images):
        return self.classifier(self.extract_features(images))
