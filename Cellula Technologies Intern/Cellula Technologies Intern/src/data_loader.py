import os
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from config import Config



IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def _build_transforms(image_size: Tuple[int, int]) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def _resolve_split_dirs(data_dir: str) -> Optional[Tuple[str, str, Optional[str]]]:
    train_candidates = ["train", "training"]
    val_candidates = ["val", "valid", "validation"]
    test_candidates = ["test", "testing"]

    train_dir = next(
        (os.path.join(data_dir, name) for name in train_candidates if os.path.isdir(os.path.join(data_dir, name))),
        None,
    )
    if not train_dir:
        return None

    val_dir = next(
        (os.path.join(data_dir, name) for name in val_candidates if os.path.isdir(os.path.join(data_dir, name))),
        None,
    )
    if not val_dir:
        return None

    test_dir = next(
        (os.path.join(data_dir, name) for name in test_candidates if os.path.isdir(os.path.join(data_dir, name))),
        None,
    )

    return train_dir, val_dir, test_dir


def get_dataloaders(config: Config) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    train_transform, val_transform = _build_transforms(config.IMAGE_SIZE)

    split_dirs = _resolve_split_dirs(config.DATA_DIR)
    def filter_classes(dataset):
        # Remove OUT, OUTPUT, OUTS, OUTPUTS from class_to_idx and samples (case-insensitive)
        classes_to_remove = {'OUT', 'OUTPUT', 'OUTS', 'OUTPUTS'}
        keep_classes = [c for c in dataset.classes if c.upper() not in classes_to_remove]
        keep_indices = [dataset.class_to_idx[c] for c in keep_classes]
        # Build new class_to_idx
        new_class_to_idx = {c: i for i, c in enumerate(keep_classes)}
        # Filter samples
        new_samples = [(path, new_class_to_idx[c]) for path, label in dataset.samples if dataset.classes[label] in keep_classes for c in [dataset.classes[label]]]
        dataset.classes = keep_classes
        dataset.class_to_idx = new_class_to_idx
        dataset.samples = new_samples
        dataset.targets = [label for _, label in new_samples]
        return dataset

    if split_dirs:
        train_dir, val_dir, test_dir = split_dirs
        train_dataset = filter_classes(datasets.ImageFolder(train_dir, transform=train_transform))
        val_dataset = filter_classes(datasets.ImageFolder(val_dir, transform=val_transform))
        test_dataset = (
            filter_classes(datasets.ImageFolder(test_dir, transform=val_transform))
            if test_dir
            else None
        )
    else:
        base_dataset = filter_classes(datasets.ImageFolder(config.DATA_DIR))
        total_size = len(base_dataset)
        val_size = int(total_size * config.VAL_SPLIT)
        train_size = total_size - val_size

        generator = torch.Generator().manual_seed(config.SEED)
        train_subset, val_subset = random_split(base_dataset, [train_size, val_size], generator=generator)

        train_dataset = Subset(
            filter_classes(datasets.ImageFolder(config.DATA_DIR, transform=train_transform)),
            train_subset.indices,
        )
        val_dataset = Subset(
            filter_classes(datasets.ImageFolder(config.DATA_DIR, transform=val_transform)),
            val_subset.indices,
        )
        test_dataset = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
        )

    return train_loader, val_loader, test_loader
