from typing import Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision.utils import make_grid

from src.data_loader import IMAGENET_MEAN, IMAGENET_STD



def _extract_targets(dataset: Dataset) -> List[int]:
    if isinstance(dataset, Subset):
        return [dataset.dataset.targets[idx] for idx in dataset.indices]
    return list(getattr(dataset, "targets", []))


def _extract_class_names(dataset: Dataset) -> Sequence[str]:
    if isinstance(dataset, Subset):
        return dataset.dataset.classes
    return getattr(dataset, "classes", [])


def plot_class_distribution(dataset: Dataset) -> None:
    targets = _extract_targets(dataset)
    class_names = _extract_class_names(dataset)

    if not targets or not class_names:
        raise ValueError("Dataset must provide targets and class names.")

    # Remove OUT, OUTPUT, OUTS classes if present
    classes_to_remove = ['OUT', 'OUTPUT', 'OUTS']
    keep_indices = [i for i, name in enumerate(class_names) if name not in classes_to_remove]
    class_names_filtered = [class_names[i] for i in keep_indices]
    # Remap targets to filtered indices
    index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}
    filtered_targets = [index_map[t] for t in targets if t in keep_indices]
    counts = np.bincount(filtered_targets, minlength=len(class_names_filtered))

    plt.figure(figsize=(10, 4))
    plt.bar(class_names_filtered, counts)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def visualize_augmentation(train_loader: Iterable, max_images: int = 8) -> None:
    batch = next(iter(train_loader))
    images = batch[0][:max_images]

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    images = images * std + mean
    images = images.clamp(0, 1)

    grid = make_grid(images, nrow=min(4, max_images))
    plt.figure(figsize=(8, 6))
    plt.imshow(np.transpose(grid.numpy(), (1, 2, 0)))
    plt.title("Augmented Samples")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
