import os
import argparse
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from scipy import ndimage
from utils import set_seed

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"


class FakeImageGenerator:
    """Generate synthetic images for weakly supervised semantic segmentation."""

    def __init__(self, args: argparse.Namespace):
        self.mode = args.mode
        self.use_transforms = args.transforms
        self.multiplier = args.multiplier
        self.dataset = args.dataset

        set_seed(args.seed)

        self.image_dir = Path(args.image_dir)
        self.train_image_dir = self.image_dir / self.dataset / "train"
        self.train_image_list = sorted(list(self.train_image_dir.glob("*.png")))
        self.ssn_dir = self.image_dir / self.dataset / "ssn"

        self.save_img_dir = (
            self.image_dir / self.dataset / f"fake_{args.multiplier}_{args.mode}" / "img"
        )
        self.save_mask_dir = (
            self.image_dir / self.dataset / f"fake_{args.multiplier}_{args.mode}" / "mask"
        )
        self._create_output_dirs()

        if self.dataset == "BCSS-WSSS":
            self.category_idx_map = {"TUM": 0, "STR": 1, "LYM": 2, "NEC": 3}
            self.category_list = ["TUM", "STR", "LYM", "NEC"]
        else:
            self.category_idx_map = {"TE": 0, "NEC": 1, "LYM": 2, "TAS": 3}
            self.category_list = ["TE", "NEC", "LYM", "TAS"]

        self.dataset_dict = self._categorize_images()

    def _create_output_dirs(self) -> None:
        """Create output directories if they do not exist."""
        if not self.save_img_dir.exists():
            self.save_img_dir.mkdir(parents=True)
        if not self.save_mask_dir.exists():
            self.save_mask_dir.mkdir(parents=True)

    def _categorize_images(self) -> Dict[str, List[Path]]:
        """Categorize images by their labels.

        Returns:
            Dict[str, List[Path]]: Categorized image dictionary.
        """
        category_images = {category: [] for category in self.category_list}
        single_type_images = []
        multi_type_images = []

        for train_image in self.train_image_list:
            image_label = self.get_patch_label(train_image)
            if np.sum(image_label) == 1:
                single_type_images.append(train_image)
                label_idx = image_label.index(1)
                category = self.category_list[label_idx]
                category_images[category].append(train_image)
            else:
                multi_type_images.append(train_image)

        for category in self.category_list:
            print(f"{category}: {len(category_images[category])} images")
        print(f"Single-type total: {len(single_type_images)}")
        print(f"Multi-type total: {len(multi_type_images)}")

        result_dict = {category: images for category, images in category_images.items()}
        result_dict["single"] = single_type_images
        result_dict["mlt"] = multi_type_images

        return result_dict

    def get_patch_label(self, file: Union[str, Path]) -> List[int]:
        """Extract image-level label from filename.

        Args:
            file: Image file path.

        Returns:
            Multi-hot label vector.
        """
        if isinstance(file, Path):
            file_name = file.name
        else:
            file_name = os.path.basename(file)

        if self.dataset == "LUAD-HistoSeg":
            try:
                label_str = re.search(r"\[(.*?)\]", file_name).group(0)
                label_str = label_str.replace(" ", ",")
                label = eval(label_str)
                return label
            except (AttributeError, SyntaxError):
                print(f"Failed to parse LUAD label: {file_name}")
                return [0, 0, 0, 0]
        elif self.dataset == "BCSS-WSSS":
            try:
                label_str = re.search(r"\[(.*?)\]", file_name).group(0)
                label_digits = label_str[1:-1]
                label = [int(digit) for digit in label_digits]
                return label
            except (AttributeError, ValueError):
                print(f"Failed to parse BCSS label: {file_name}")
                return [0, 0, 0, 0]
        else:
            print(f"Unknown dataset: {self.dataset}")
            return [0, 0, 0, 0]

    def synthesize_and_save(
        self, image: np.ndarray, mask: np.ndarray, index: int, categories: List[str]
    ) -> None:
        """Synthesize and save a fake image with its mask.

        Args:
            image: Synthetic image.
            mask: Synthetic mask.
            index: Image index.
            categories: Categories present in the image.
        """
        image_pil = Image.fromarray(image)
        mask_pil = Image.fromarray(mask, mode="P")

        palette = [0] * 15

        if self.dataset == "BCSS-WSSS":
            palette[0:3] = [255, 0, 0]     # TUM
            palette[3:6] = [0, 255, 0]     # STR
            palette[6:9] = [0, 0, 255]     # LYM
            palette[9:12] = [153, 0, 255]  # NEC
            palette[12:15] = [255, 255, 255]  # Background
        else:
            palette[0:3] = [205, 51, 51]   # TE
            palette[3:6] = [0, 255, 0]     # NEC
            palette[6:9] = [65, 105, 225]  # LYM
            palette[9:12] = [255, 165, 0]  # TAS
            palette[12:15] = [255, 255, 255]  # Background

        mask_pil.putpalette(palette)

        label = [0, 0, 0, 0]
        for category in self.category_list:
            if category in categories:
                label[self.category_list.index(category)] = 1

        image_pil.save(self.save_img_dir / f"{index}-{label}.png")
        mask_pil.save(self.save_mask_dir / f"{index}-{label}.png")

    def get_onelabel_mask(self, category: str, size: int = 224) -> np.ndarray:
        """Generate a mask with a single category.

        Args:
            category: Category name.
            size: Mask size.

        Returns:
            Single-category mask.
        """
        return np.full((size, size), self.category_idx_map[category], dtype=np.uint8)

    def create_fake_image(
        self, categories: List[str], transforms: Optional[bool] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Create a synthetic image from given categories.

        Args:
            categories: Categories to include.
            transforms: Whether to apply spatial transforms.

        Returns:
            Mask only for single-category, (mask, image) for multi-category.
        """
        if transforms is None:
            transforms = self.use_transforms

        if len(categories) == 1:
            mask = self.get_onelabel_mask(categories[0])
            return mask

        base_category = random.choice(categories)
        other_categories = [c for c in categories if c != base_category]

        base_img_path = random.choice(self.dataset_dict[base_category])
        base_img = np.array(Image.open(base_img_path).convert("RGB"))
        base_ssn = np.load(
            self.ssn_dir / Path(base_img_path).name.replace(".png", ".npy")
        )

        final_mask = np.full((224, 224), 4, dtype=np.uint8)
        final_mask[base_ssn > 0] = self.category_idx_map[base_category]

        final_image = base_img.copy()

        for category in other_categories:
            img_path = random.choice(self.dataset_dict[category])
            img = np.array(Image.open(img_path).convert("RGB"))
            ssn = np.load(self.ssn_dir / Path(img_path).name.replace(".png", ".npy"))

            unique_ssn_labels = np.unique(ssn)
            unique_ssn_labels = unique_ssn_labels[unique_ssn_labels > 0]

            if len(unique_ssn_labels) == 0:
                continue

            start_superpixel = np.random.choice(unique_ssn_labels)
            selected_superpixels = [start_superpixel]

            neighbors = self._compute_superpixel_neighbors(ssn, unique_ssn_labels)

            num_superpixels = len(unique_ssn_labels)
            num_selected = max(1, int(num_superpixels * random.uniform(0.3, 0.7)))

            candidates = set(neighbors.get(start_superpixel, []))
            while len(selected_superpixels) < num_selected and candidates:
                next_superpixel = np.random.choice(list(candidates))
                selected_superpixels.append(next_superpixel)
                candidates.update(neighbors.get(next_superpixel, []))
                candidates -= set(selected_superpixels)

            category_mask = np.isin(ssn, selected_superpixels)

            if transforms:
                self._apply_transform_and_update(
                    category, category_mask, img, final_image, final_mask
                )
            else:
                final_image[category_mask] = img[category_mask]
                final_mask[category_mask] = self.category_idx_map[category]

        return final_mask, final_image

    def _compute_superpixel_neighbors(
        self, ssn: np.ndarray, unique_labels: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """Compute adjacency relationships between superpixels.

        Args:
            ssn: Superpixel segmentation map.
            unique_labels: Unique superpixel labels.

        Returns:
            Dict mapping each superpixel to its neighboring labels.
        """
        neighbors = {}
        for label in unique_labels:
            current_mask = ssn == label

            dilated = np.zeros_like(current_mask)
            y_indices, x_indices = np.where(current_mask)
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                y_new, x_new = y_indices + dy, x_indices + dx
                valid = (
                    (y_new >= 0)
                    & (y_new < current_mask.shape[0])
                    & (x_new >= 0)
                    & (x_new < current_mask.shape[1])
                )
                dilated[y_new[valid], x_new[valid]] = True

            neighbor_labels = np.unique(ssn[dilated & ~current_mask])
            neighbor_labels = neighbor_labels[neighbor_labels > 0]
            neighbors[label] = neighbor_labels

        return neighbors

    def _apply_transform_and_update(
        self,
        category: str,
        category_mask: np.ndarray,
        source_img: np.ndarray,
        final_image: np.ndarray,
        final_mask: np.ndarray,
    ) -> None:
        """Apply a random spatial transform and update the composite image.

        Args:
            category: Category name.
            category_mask: Binary mask for the category region.
            source_img: Source image to extract the region from.
            final_image: Composite image to update.
            final_mask: Composite mask to update.
        """
        y_indices, x_indices = np.where(category_mask)
        if len(y_indices) == 0:
            return

        min_y, max_y = np.min(y_indices), np.max(y_indices)
        min_x, max_x = np.min(x_indices), np.max(x_indices)

        region_img = source_img[min_y : max_y + 1, min_x : max_x + 1].copy()
        region_mask = category_mask[min_y : max_y + 1, min_x : max_x + 1].copy()

        transform_type = random.choice(["scale", "flip", "rotate", "translate"])

        region_img, region_mask = self._apply_specific_transform(
            transform_type, region_img, region_mask
        )

        h, w = region_img.shape[:2]
        valid_y = 224 - h
        valid_x = 224 - w

        if valid_y > 0 and valid_x > 0:
            place_y = random.randint(0, valid_y)
            place_x = random.randint(0, valid_x)

            new_category_mask = np.zeros((224, 224), dtype=bool)
            new_category_mask[place_y : place_y + h, place_x : place_x + w] = (
                region_mask
            )

            final_image[new_category_mask] = region_img[region_mask]
            final_mask[new_category_mask] = self.category_idx_map[category]
        else:
            final_image[category_mask] = source_img[category_mask]
            final_mask[category_mask] = self.category_idx_map[category]

    def _apply_specific_transform(
        self, transform_type: str, region_img: np.ndarray, region_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply a specific spatial transform to a region.

        Args:
            transform_type: One of "scale", "flip", "rotate", "translate".
            region_img: Region image.
            region_mask: Region mask.

        Returns:
            Transformed (image, mask) tuple.
        """
        if transform_type == "scale":
            scale_factor = random.uniform(0.9, 1.1)
            new_size = (
                int(region_img.shape[1] * scale_factor),
                int(region_img.shape[0] * scale_factor),
            )
            region_img = cv2.resize(
                region_img, new_size, interpolation=cv2.INTER_LINEAR
            )
            region_mask = cv2.resize(
                region_mask.astype(np.uint8),
                new_size,
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        elif transform_type == "flip":
            if random.random() > 0.5:
                region_img = np.fliplr(region_img)
                region_mask = np.fliplr(region_mask)
            else:
                region_img = np.flipud(region_img)
                region_mask = np.flipud(region_mask)

        elif transform_type == "rotate":
            angle = random.uniform(-45, 45)
            region_img = ndimage.rotate(
                region_img,
                angle,
                reshape=True,
                order=1,
                mode="constant",
                cval=0,
            )
            region_mask = ndimage.rotate(
                region_mask.astype(np.uint8),
                angle,
                reshape=True,
                order=0,
                mode="constant",
                cval=0,
            ).astype(bool)

        elif transform_type == "translate":
            tx = random.randint(-14, 14)
            ty = random.randint(-14, 14)
            translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
            region_img = cv2.warpAffine(
                region_img,
                translation_matrix,
                (region_img.shape[1], region_img.shape[0]),
            )
            region_mask = cv2.warpAffine(
                region_mask.astype(np.uint8),
                translation_matrix,
                (region_mask.shape[1], region_mask.shape[0]),
            ).astype(bool)

        return region_img, region_mask

    def generate(self) -> None:
        """Generate all synthetic images."""
        total_images = self._calculate_total_images()

        pbar = tqdm(total=total_images, desc="Generating fake images")
        img_i = 1

        img_i = self._generate_single_label_images(pbar, img_i)

        if self.mode == "random":
            img_i = self._generate_random_multi_label_images(pbar, img_i)
        elif self.mode == "stable":
            img_i = self._generate_stable_multi_label_images(pbar, img_i)

        pbar.close()
        print(f"Total fake images generated: {img_i - 1}")

    def _calculate_total_images(self) -> int:
        """Calculate the total number of images to generate."""
        single_count = len(self.dataset_dict["single"])
        if self.mode == "single":
            return single_count
        multi_count = len(self.dataset_dict["mlt"]) * self.multiplier
        return single_count + multi_count

    def _generate_single_label_images(self, pbar: tqdm, img_i: int) -> int:
        """Generate single-label images.

        Args:
            pbar: Progress bar.
            img_i: Current image index.

        Returns:
            Updated image index.
        """
        current_idx = img_i
        for category in self.category_list:
            for image_path in self.dataset_dict[category]:
                fake_mask = self.create_fake_image([category])
                fake_image = np.array(Image.open(image_path).convert("RGB"))
                ssn = np.load(
                    self.ssn_dir / Path(image_path).name.replace(".png", ".npy")
                )
                fake_mask[ssn == 0] = 4
                self.synthesize_and_save(fake_image, fake_mask, current_idx, [category])
                pbar.set_postfix({"generated": f"{current_idx}"})
                pbar.update(1)
                current_idx += 1
        return current_idx

    def _generate_random_multi_label_images(self, pbar: tqdm, img_i: int) -> int:
        """Generate multi-label images with random class combinations.

        Args:
            pbar: Progress bar.
            img_i: Current image index.

        Returns:
            Updated image index.
        """
        current_idx = img_i
        num_to_generate = len(self.dataset_dict["mlt"]) * self.multiplier
        for _ in range(num_to_generate):
            num_classes = random.randint(2, 4)
            selected_classes = np.random.choice(
                self.category_list, size=num_classes, replace=False
            )

            fake_mask, fake_image = self.create_fake_image(selected_classes)
            self.synthesize_and_save(
                fake_image, fake_mask, current_idx, selected_classes
            )
            pbar.set_postfix({"generated": f"{current_idx}"})
            pbar.update(1)
            current_idx += 1
        return current_idx

    def _generate_stable_multi_label_images(self, pbar: tqdm, img_i: int) -> int:
        """Generate multi-label images based on existing class combinations.

        Args:
            pbar: Progress bar.
            img_i: Current image index.

        Returns:
            Updated image index.
        """
        current_idx = img_i
        mlt_images = self.dataset_dict["mlt"]
        for mlt_img_path in mlt_images:
            mlt_label = self.get_patch_label(mlt_img_path)
            selected_classes = []
            for idx, is_present in enumerate(mlt_label):
                if is_present == 1:
                    selected_classes.append(self.category_list[idx])

            if len(selected_classes) > 1:
                for _ in range(self.multiplier):
                    fake_mask, fake_image = self.create_fake_image(selected_classes)
                    self.synthesize_and_save(
                        fake_image,
                        fake_mask,
                        current_idx,
                        selected_classes,
                    )
                    pbar.set_postfix({"generated": f"{current_idx}"})
                    pbar.update(1)
                    current_idx += 1
        return current_idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic images for WSSS training")
    parser.add_argument(
        "--mode",
        type=str,
        default="stable",
        choices=["random", "stable", "single"],
        help="Generation mode: random (random class combos), stable (based on existing multi-class images), single (single-label only)",
    )
    parser.add_argument(
        "--transforms", action="store_true", default=True, help="Whether to apply spatial transforms"
    )
    parser.add_argument(
        "--multiplier",
        type=int,
        default=1,
        help="Multiplier for multi-label image generation",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Root directory of image data",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["LUAD-HistoSeg", "BCSS-WSSS"],
        help="Dataset name (LUAD-HistoSeg or BCSS-WSSS)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generator = FakeImageGenerator(args)
    generator.generate()
