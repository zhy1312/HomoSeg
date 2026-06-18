import os
import argparse
import math
import re
from pathlib import Path
from typing import Tuple, List, Optional, Union, Dict

import numpy as np
import torch
from skimage.color import rgb2lab
from skimage.segmentation._slic import _enforce_label_connectivity_cython
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import cv2

from models.ssn import SSNModel


class SuperpixelGenerator:
    """Superpixel segmentation generator."""

    def __init__(self, args: argparse.Namespace):
        self.image_dir = Path(args.image_dir)
        self.dataset = args.dataset
        self.image_path = self.image_dir / self.dataset / "train"
        self.save_path = self.image_dir / self.dataset / "ssn"
        self.model_weights = args.model_weights
        self.deep_feature_dim = args.deep_feature_dim
        self.n_iter = args.n_iter
        self.n_spix = args.n_spix
        self.color_scale = args.color_scale
        self.pos_scale = args.pos_scale
        self.save_visualization = args.save_visualization
        os.makedirs(self.save_path, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._initialize_model()

        if self.dataset == "BCSS-WSSS":
            self.category_idx_map = {"TUM": 0, "STR": 1, "LYM": 2, "NEC": 3}
            self.category_list = ["TUM", "STR", "LYM", "NEC"]
        else:
            self.category_idx_map = {"TE": 0, "NEC": 1, "LYM": 2, "TAS": 3}
            self.category_list = ["TE", "NEC", "LYM", "TAS"]

        self.dataset_dict = list(self.image_path.glob("*.png"))

    def _initialize_model(self) -> SSNModel:
        """Initialize and load the SSN model."""
        model = SSNModel(deep_feature_dim=self.deep_feature_dim, n_iter=self.n_iter).to(
            self.device
        )
        model.load_state_dict(torch.load(self.model_weights))
        model.eval()
        return model

    def _categorize_images(self) -> Dict[str, List[Path]]:
        """Categorize images by their labels.

        Returns:
            Dict[str, List[Path]]: Categorized image dictionary.
        """
        category_images = {category: [] for category in self.category_list}
        single_type_images = []
        multi_type_images = []

        train_image_list = sorted(list(self.image_path.glob("*.png")))

        for train_image in train_image_list:
            image_label = self.get_patch_label(train_image.name)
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

    @torch.no_grad()
    def inference(
        self,
        image_rgb: np.ndarray,
        nspix: int,
        color_scale: float = 0.26,
        pos_scale: float = 2.5,
        enforce_connectivity: bool = True,
        return_feature_vecs: bool = False,
        return_feature_map: bool = False,
    ) -> Union[np.ndarray, Tuple]:
        """Run superpixel segmentation inference.

        Args:
            image_rgb: Input image in RGB format.
            nspix: Desired number of superpixels.
            color_scale: Scaling factor for color features.
            pos_scale: Scaling factor for position features.
            enforce_connectivity: Whether to enforce superpixel connectivity.
            return_feature_vecs: Whether to return feature vectors.
            return_feature_map: Whether to return the feature map.

        Returns:
            Superpixel labels, optionally with feature vectors and/or feature map.
        """
        height, width = image_rgb.shape[:2]

        nspix_per_axis = int(math.sqrt(nspix))
        pos_scale = pos_scale * max(nspix_per_axis / height, nspix_per_axis / width)

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(height, device=self.device),
                torch.arange(width, device=self.device),
                indexing="ij",
            ),
            0,
        )
        coords = coords[None].float()

        image_lab = rgb2lab(image_rgb)
        image_lab = (
            torch.from_numpy(image_lab).permute(2, 0, 1)[None].to(self.device).float()
        )

        inputs = torch.cat([color_scale * image_lab, pos_scale * coords], 1)

        pix_fmaps, Q, labels, spix_fvecs = self.model(x=inputs, nspix=nspix)
        labels = labels.reshape(height, width).cpu().detach().numpy()

        if enforce_connectivity:
            assert not return_feature_vecs, "Cannot enforce connectivity and return feature vectors simultaneously"
            segment_size = height * width / nspix
            min_size = int(0.06 * segment_size)
            max_size = int(3.0 * segment_size)
            labels = _enforce_label_connectivity_cython(
                labels[None], min_size, max_size
            )[0]

        rets = [labels]
        if return_feature_vecs:
            spix_fvecs = spix_fvecs.cpu().detach().numpy()
            rets.append(spix_fvecs)
        if return_feature_map:
            rets.append(pix_fmaps)

        if len(rets) > 1:
            return tuple(rets)
        else:
            return labels

    def process_superpixels(
        self, image: np.ndarray, superpixels: np.ndarray
    ) -> np.ndarray:
        """Filter background regions from superpixel segmentation.

        Args:
            image: Original RGB image.
            superpixels: Raw superpixel segmentation result.

        Returns:
            Processed superpixel labels with background removed.
        """
        img_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        img_med = cv2.medianBlur(img_hsv[:, :, 1], 11)

        _, mask = cv2.threshold(img_med, 15, 255, cv2.THRESH_BINARY)

        ids_initial = np.unique(superpixels, return_counts=True)
        ids_masked = np.unique(mask // 255 * superpixels, return_counts=True)

        ctr = 1
        processed_superpixels = np.zeros_like(superpixels)
        for i in range(len(ids_initial[0])):
            sp_id = ids_initial[0][i]
            if sp_id in ids_masked[0]:
                idx = np.where(sp_id == ids_masked[0])[0]
                ratio = ids_masked[1][idx] / ids_initial[1][i]
                if ratio >= 0.7:
                    processed_superpixels[superpixels == sp_id] = ctr
                    ctr += 1

        return processed_superpixels

    def save_visualizations(
        self, image: np.ndarray, superpixels: np.ndarray, save_path: str
    ) -> None:
        """Save visualization of superpixel segmentation.

        Args:
            image: Original RGB image.
            superpixels: Superpixel labels.
            save_path: Base path for saving (without extension).
        """
        n_labels = len(np.unique(superpixels))
        colors = np.random.randint(0, 255, size=(n_labels, 3), dtype=np.uint8)

        colored_labels = np.zeros_like(image)
        for i in range(1, n_labels):
            colored_labels[superpixels == i] = colors[i]

        mask_image = Image.fromarray(colored_labels)
        mask_image.save(f"{save_path}_mask.png")

        boundaries = mark_boundaries(image, superpixels)
        plt.imsave(f"{save_path}_boundary.png", boundaries)

    def get_patch_label(self, image_name: str) -> List[int]:
        """Extract image-level label from filename based on dataset format.

        Args:
            image_name: Image filename.

        Returns:
            Multi-hot label vector.
        """
        if self.dataset == "LUAD-HistoSeg":
            try:
                label_str = re.search(r"\[(.*?)\]", image_name).group(0)
                label_str = label_str.replace(" ", ",")
                label = eval(label_str)
                return label
            except (AttributeError, SyntaxError):
                print(f"Failed to parse LUAD label: {image_name}")
                return [0, 0, 0, 0]
        elif self.dataset == "BCSS-WSSS":
            try:
                label_str = re.search(r"\[(.*?)\]", image_name).group(0)
                label_digits = label_str[1:-1]
                label = [int(digit) for digit in label_digits]
                return label
            except (AttributeError, ValueError):
                print(f"Failed to parse BCSS label: {image_name}")
                return [0, 0, 0, 0]
        else:
            print(f"Unknown dataset: {self.dataset}")
            return [0, 0, 0, 0]

    def process_images(self) -> None:
        """Process all images and generate superpixel segmentation results."""
        image_list = self.dataset_dict

        for image_path in tqdm(image_list, desc=f"Processing {self.dataset}"):
            image = np.array(Image.open(image_path).convert("RGB"))
            image_name = image_path.name

            superpixels = (
                self.inference(
                    image_rgb=image,
                    nspix=self.n_spix,
                    color_scale=self.color_scale,
                    pos_scale=self.pos_scale,
                    enforce_connectivity=True,
                )
                + 1
            )

            processed_superpixels = self.process_superpixels(image, superpixels)

            save_name = os.path.splitext(image_name)[0]
            save_path = os.path.join(self.save_path, save_name)
            np.save(f"{save_path}.npy", processed_superpixels)

            if self.save_visualization:
                self.save_visualizations(image, processed_superpixels, save_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate superpixel segmentation results")

    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Root directory of image data",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["LUAD-HistoSeg", "BCSS-WSSS"],
        help="Dataset name (LUAD-HistoSeg or BCSS-WSSS)",
    )
    parser.add_argument(
        "--model_weights",
        type=str,
        required=True,
        help="Path to SSN model weights",
    )
    parser.add_argument("--deep_feature_dim", type=int, default=30, help="Embedding feature dimension")
    parser.add_argument("--n_iter", type=int, default=10, help="Number of differentiable SLIC iterations")
    parser.add_argument("--n_spix", type=int, default=100, help="Desired number of superpixels")
    parser.add_argument(
        "--color_scale", type=float, default=0.26, help="Color feature scaling factor"
    )
    parser.add_argument("--pos_scale", type=float, default=13, help="Position feature scaling factor")
    parser.add_argument(
        "--save_visualization",
        default=False,
        action="store_true",
        help="Whether to save visualization results",
    )
    return parser.parse_args()


if __name__ == "__main__":
    torch.cuda.current_device()
    args = parse_args()
    generator = SuperpixelGenerator(args)
    generator.process_images()
