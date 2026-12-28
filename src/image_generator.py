"""CPU-friendly class-conditional VAE utilities for Oxford Flowers 102."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


IMAGE_SIZE = 64
NUM_FLOWER_CLASSES = 102


def letterbox_rgb(source, size=IMAGE_SIZE):
    """Resize an image without changing its aspect ratio, then reflection-pad."""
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
    resized_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    resized = image.resize(resized_size, Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.uint8)

    pad_height = size - resized_size[1]
    pad_width = size - resized_size[0]
    top, left = pad_height // 2, pad_width // 2
    bottom, right = pad_height - top, pad_width - left
    canvas = np.pad(
        pixels,
        ((top, bottom), (left, right), (0, 0)),
        mode="reflect",
    )
    return Image.fromarray(canvas)


def image_to_tensor(source, augment=False, size=IMAGE_SIZE):
    """Convert an image to a CHW float tensor in the range [0, 1]."""
    image = letterbox_rgb(source, size=size)
    if augment:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        image = image.rotate(
            random.uniform(-8.0, 8.0),
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(0, 0, 0),
        )
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1)


class FlowerImageDataset(Dataset):
    """Oxford Flowers images with labels mapped from class IDs 1..102 to 0..101."""

    def __init__(self, frame, image_dir, augment=False):
        self.frame = frame.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.augment = bool(augment)

        class_ids = self.frame["class_id"].astype(int)
        if not class_ids.between(1, NUM_FLOWER_CLASSES).all():
            raise ValueError("Flower class IDs must be in the range 1..102.")
        self.labels = (class_ids - 1).to_numpy(dtype=np.int64)
        self.paths = [
            self.image_dir / filename
            for filename in self.frame["file"].astype(str)
        ]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return (
            image_to_tensor(self.paths[index], augment=self.augment),
            int(self.labels[index]),
        )


class ConditionalVAE(nn.Module):
    """A small 64x64 RGB VAE conditioned on an Oxford Flowers class label."""

    def __init__(
        self,
        num_classes=NUM_FLOWER_CLASSES,
        latent_dim=128,
        embedding_dim=32,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.latent_dim = int(latent_dim)
        self.embedding_dim = int(embedding_dim)
        self.class_embedding = nn.Embedding(self.num_classes, self.embedding_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 192, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(inplace=True),
        )
        self.encoder_projection = nn.Sequential(
            nn.Linear(192 * 4 * 4 + self.embedding_dim, 512),
            nn.SiLU(inplace=True),
        )
        self.mean_head = nn.Linear(512, self.latent_dim)
        self.log_variance_head = nn.Linear(512, self.latent_dim)

        self.decoder_projection = nn.Linear(
            self.latent_dim + self.embedding_dim,
            192 * 4 * 4,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images, labels):
        features = self.encoder(images).flatten(start_dim=1)
        conditioned = torch.cat(
            (features, self.class_embedding(labels)),
            dim=1,
        )
        hidden = self.encoder_projection(conditioned)
        return self.mean_head(hidden), self.log_variance_head(hidden)

    def reparameterize(self, mean, log_variance):
        standard_deviation = torch.exp(0.5 * log_variance)
        return mean + torch.randn_like(standard_deviation) * standard_deviation

    def decode(self, latent, labels):
        conditioned = torch.cat(
            (latent, self.class_embedding(labels)),
            dim=1,
        )
        features = self.decoder_projection(conditioned)
        features = features.view(-1, 192, 4, 4)
        return self.decoder(features)

    def forward(self, images, labels, sample=True):
        mean, log_variance = self.encode(images, labels)
        latent = (
            self.reparameterize(mean, log_variance)
            if sample
            else mean
        )
        reconstruction = self.decode(latent, labels)
        return reconstruction, mean, log_variance


def cvae_loss(reconstruction, images, mean, log_variance, beta=1.0):
    """Return total, reconstruction, and KL losses, averaged per image."""
    batch_size = images.shape[0]
    reconstruction_loss = F.binary_cross_entropy(
        reconstruction,
        images,
        reduction="sum",
    ) / batch_size
    kl_loss = -0.5 * torch.sum(
        1.0 + log_variance - mean.square() - log_variance.exp(),
        dim=1,
    ).mean()
    total_loss = reconstruction_loss + float(beta) * kl_loss
    return total_loss, reconstruction_loss, kl_loss


@torch.inference_mode()
def sample_cvae(model, class_indices, seed=42):
    """Generate one deterministic image for each zero-based class index."""
    device = next(model.parameters()).device
    labels = torch.as_tensor(
        list(class_indices),
        dtype=torch.long,
        device=device,
    )
    if labels.numel() == 0:
        return []
    if ((labels < 0) | (labels >= model.num_classes)).any():
        raise ValueError(
            f"Class indices must be between 0 and {model.num_classes - 1}."
        )

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    latent = torch.randn(
        (labels.shape[0], model.latent_dim),
        generator=generator,
        device=device,
    )
    model.eval()
    generated = model.decode(latent, labels).clamp(0.0, 1.0)
    generated = (
        generated.mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(array) for array in generated]
