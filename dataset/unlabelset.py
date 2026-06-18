import os
from pathlib import Path
from typing import List

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as albu
from albumentations.pytorch import ToTensorV2


class UnlabelDataset(Dataset):
    """Unlabeled dataset for semi-supervised learning."""

    def __init__(
        self,
        data_dir: str,
        dataset_name: str,
        split: str = "train",
        img_size: int = 224,
        use_weak_aug: bool = True,
        use_strong_aug: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.dataset_name = dataset_name
        self.split = split
        self.img_size = img_size
        self.use_weak_aug = use_weak_aug
        self.use_strong_aug = use_strong_aug

        self.dataset_path = self.data_dir / self.dataset_name

        if self.split in ["train", "infer"]:
            self.img_path = self.dataset_path / "train"
            self.mask_path = None
        else:
            self.img_path = self.dataset_path / self.split / "img"
            self.mask_path = self.dataset_path / self.split / "mask"

        self.img_list = self._get_img_list()

        if self.dataset_name == "LUAD-HistoSeg":
            self.norm_mean = [0.69164956, 0.50502165, 0.73429191]
            self.norm_std = [0.15521939, 0.22774934, 0.18846453]
        elif self.dataset_name == "BCSS-WSSS":
            self.norm_mean = [0.66791496, 0.47791372, 0.70623304]
            self.norm_std = [0.1736589, 0.22564577, 0.19820057]
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

        self._set_transforms()

    def _get_img_list(self) -> List[str]:
        return [f for f in os.listdir(self.img_path) if f.endswith(".png")]

    def _set_transforms(self) -> None:
        self.basic_transform = albu.Compose(
            [
                albu.Normalize(mean=self.norm_mean, std=self.norm_std),
                ToTensorV2(transpose_mask=True),
            ]
        )

        if self.use_weak_aug:
            self.weak_transform = albu.Compose(
                [
                    albu.HorizontalFlip(p=0.5),
                    albu.VerticalFlip(p=0.5),
                    albu.RandomRotate90(p=0.5),
                    albu.RandomScale(scale_limit=(-0.2, 0.2), p=0.5),
                    albu.PadIfNeeded(
                        min_height=self.img_size,
                        min_width=self.img_size,
                        border_mode=0,
                        value=0,
                        p=1.0,
                    ),
                    albu.RandomCrop(height=self.img_size, width=self.img_size, p=1.0),
                ]
            )
        else:
            self.weak_transform = albu.Compose(
                [
                    albu.Resize(height=self.img_size, width=self.img_size),
                ]
            )

        self.strong_transform = albu.Compose(
            [
                albu.OneOf(
                    [
                        albu.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=1.0
                        ),
                    ],
                    p=0.8,
                ),
                albu.ToGray(p=0.2),
                albu.GaussianBlur(blur_limit=(3, 7), p=0.5),
                albu.CoarseDropout(
                    max_holes=1,
                    max_height=int(0.2 * 224),
                    max_width=int(0.2 * 224),
                    min_holes=1,
                    min_height=int(0.05 * 224),
                    min_width=int(0.05 * 224),
                    fill_value="random",
                    p=0.7,
                ),
                albu.CoarseDropout(
                    max_holes=1,
                    max_height=int(0.2 * 224),
                    max_width=int(0.2 * 224),
                    min_holes=1,
                    min_height=int(0.02 * 224),
                    min_width=int(0.02 * 224),
                    fill_value="random",
                    p=0.5,
                ),
                albu.CoarseDropout(
                    max_holes=1,
                    max_height=int(0.2 * 224),
                    max_width=int(0.2 * 224),
                    min_holes=1,
                    min_height=int(0.02 * 224),
                    min_width=int(0.02 * 224),
                    fill_value="random",
                    p=0.3,
                ),
            ]
        )

    def get_patch_label(self, filename: str) -> List[int]:
        """Extract label from filename based on dataset format."""
        if self.dataset_name == "LUAD-HistoSeg":
            label_str = "[" + filename.split("]")[0].split("[")[-1] + "]"
            label_str = label_str.replace(" ", ",")
            label = eval(label_str)
        elif self.dataset_name == "BCSS-WSSS":
            label_str = "[" + filename.split("]")[0].split("[")[-1] + "]"
            label = [int(d) for d in label_str[1:-1]]
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")
        return label

    def __len__(self) -> int:
        return len(self.img_list)

    def __getitem__(self, idx: int):
        img_name = self.img_list[idx]
        img_path = os.path.join(self.img_path, img_name)

        image = np.array(Image.open(img_path).convert("RGB"))

        if self.split == "train":
            label = self.get_patch_label(img_name)

            weak_augmented = self.weak_transform(image=image)["image"]

            if self.use_strong_aug:
                strong_augmented = self.strong_transform(image=weak_augmented)["image"]
            else:
                strong_augmented = weak_augmented

            weak_augmented = self.basic_transform(image=weak_augmented)["image"]
            strong_augmented = self.basic_transform(image=strong_augmented)["image"]
            return (
                img_name,
                weak_augmented,
                strong_augmented,
                torch.tensor(label, dtype=torch.float32),
            )
        elif self.split == "infer":
            label = self.get_patch_label(img_name)
            transformed = self.basic_transform(image=image)
            return img_name, image, transformed["image"], torch.tensor(label, dtype=torch.float32)
        else:
            mask_name = img_name
            mask_path = os.path.join(self.mask_path, mask_name)
            mask = np.array(Image.open(mask_path))
            transformed = self.basic_transform(image=image, mask=mask)
            return img_name, transformed["image"], transformed["mask"]
