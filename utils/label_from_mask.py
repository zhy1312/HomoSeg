import numpy as np
from PIL import Image


def get_label_from_mask(mask_path, num_classes=4):
    """Compute multi-hot label vector from a segmentation mask image."""
    try:
        mask = np.array(Image.open(mask_path))
        unique_labels = np.unique(mask)

        label_list = [0] * num_classes
        for l in unique_labels:
            if 0 <= int(l) < num_classes:
                label_list[int(l)] = 1
        return label_list
    except Exception as e:
        print(f"Failed to read mask {mask_path}: {e}")
        return [0] * num_classes
