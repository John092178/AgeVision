"""Image transforms and data augmentations for training and evaluation."""

from __future__ import annotations

from typing import Any

from torchvision import transforms


def get_train_transforms(config: dict[str, Any]) -> transforms.Compose:
    """Build training augmentations (no vertical flip)."""
    data_cfg = config["data"]
    image_size = int(data_cfg.get("image_size", 224))
    t_cfg = data_cfg.get("transforms", {})

    rotation_deg = float(t_cfg.get("rotation_degrees", 15))
    hflip_prob = float(t_cfg.get("horizontal_flip_prob", 0.5))
    crop_scale = tuple(float(x) for x in t_cfg.get("random_crop_scale", [0.85, 1.0]))
    cj = t_cfg.get("color_jitter", {})
    mean = list(t_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = list(t_cfg.get("std", [0.229, 0.224, 0.225]))

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size=(image_size, image_size), scale=crop_scale),
            transforms.RandomHorizontalFlip(p=hflip_prob),
            transforms.RandomRotation(degrees=rotation_deg),
            transforms.ColorJitter(
                brightness=float(cj.get("brightness", 0.2)),
                contrast=float(cj.get("contrast", 0.2)),
                saturation=float(cj.get("saturation", 0.2)),
                hue=float(cj.get("hue", 0.05)),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(config: dict[str, Any]) -> transforms.Compose:
    """Build deterministic validation/test/inference transforms."""
    data_cfg = config["data"]
    image_size = int(data_cfg.get("image_size", 224))
    t_cfg = data_cfg.get("transforms", {})
    mean = list(t_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = list(t_cfg.get("std", [0.229, 0.224, 0.225]))

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_transforms(config: dict[str, Any], split: str) -> transforms.Compose:
    """Return transforms for ``'train'`` or ``'val'``/``'test'`` splits."""
    if split.lower() == "train":
        return get_train_transforms(config)
    if split.lower() in {"val", "valid", "validation", "test", "eval", "inference"}:
        return get_eval_transforms(config)
    raise ValueError(f"Unsupported split name for transforms: {split}")
