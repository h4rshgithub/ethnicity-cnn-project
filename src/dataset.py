from __future__ import annotations

from pathlib import Path
from typing import Tuple

from torchvision import datasets, transforms


class CenterCropByRatio:
    def __init__(self, ratio: float = 0.72):
        self.ratio = ratio

    def __call__(self, img):
        w, h = img.size
        crop_w = int(w * self.ratio)
        crop_h = int(h * self.ratio)
        left = max((w - crop_w) // 2, 0)
        top = max((h - crop_h) // 2, 0)
        right = left + crop_w
        bottom = top + crop_h
        return img.crop((left, top, right, bottom))


def build_transforms(image_size: int, center_crop_ratio: float):
    train_tfms = transforms.Compose(
        [
            CenterCropByRatio(center_crop_ratio),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_tfms = transforms.Compose(
        [
            CenterCropByRatio(center_crop_ratio),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tfms, eval_tfms


def build_datasets(data_root: str, image_size: int, center_crop_ratio: float):
    train_tfms, eval_tfms = build_transforms(image_size, center_crop_ratio)
    root = Path(data_root)

    train_ds = datasets.ImageFolder(root / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(root / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(root / "test", transform=eval_tfms)
    return train_ds, val_ds, test_ds
