"""CPU-friendly feature extraction for the Oxford Flowers 102 SVM baseline."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog


IMAGE_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
HSV_BINS = (12, 4, 4)


def load_and_prepare_image(source, size=IMAGE_SIZE):
    """Return aspect-preserving RGB canvas and resized image without padding."""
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
    target_width, target_height = size
    scale = min(target_width / width, target_height / height)
    resized_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    resized = image.resize(resized_size, Image.Resampling.LANCZOS)
    resized_array = np.asarray(resized, dtype=np.uint8)

    pad_height = target_height - resized_size[1]
    pad_width = target_width - resized_size[0]
    top = pad_height // 2
    bottom = pad_height - top
    left = pad_width // 2
    right = pad_width - left
    canvas = np.pad(
        resized_array,
        ((top, bottom), (left, right), (0, 0)),
        mode="reflect",
    )
    return canvas, resized_array


def extract_one_feature_pair(source):
    """Return one HOG vector and one whole-image HSV histogram."""
    canvas, resized = load_and_prepare_image(source)
    gray = rgb2gray(canvas)
    hog_vector = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)

    hsv = rgb2hsv(resized)
    histogram, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=HSV_BINS,
        range=((0, 1), (0, 1), (0, 1)),
    )
    histogram = (histogram / max(1, histogram.sum())).ravel().astype(np.float32)
    return hog_vector, histogram


def extract_feature_sets(sources):
    """Extract HOG and concatenated HOG plus HSV matrices from image sources."""
    pairs = [extract_one_feature_pair(source) for source in sources]
    hog_matrix = np.stack([pair[0] for pair in pairs])
    hsv_matrix = np.stack([pair[1] for pair in pairs])
    combined = np.concatenate((hog_matrix, hsv_matrix), axis=1)
    return {"hog": hog_matrix, "hog_hsv": combined}
