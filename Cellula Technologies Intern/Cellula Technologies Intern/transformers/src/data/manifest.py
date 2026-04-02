import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _natural_int_sort(path: Path):
    stem = path.stem
    if stem.isdigit():
        return int(stem)
    return stem


def build_manifest_from_frame_folders(data_root: Path, min_frames: int = 1) -> List[Dict[str, str]]:
    """
    Expected layout:
    data_root/
      normal/
        video_001/
          0.jpg
          1.jpg
      theft/
        video_002/
          frame_0001.png
    """
    items: List[Dict[str, str]] = []
    class_dirs = [d for d in data_root.iterdir() if d.is_dir()]

    for class_dir in sorted(class_dirs):
        label = class_dir.name
        video_dirs = [d for d in class_dir.iterdir() if d.is_dir()]

        for video_dir in sorted(video_dirs):
            frame_paths = sorted(
                [p for p in video_dir.iterdir() if p.is_file() and _is_image(p)],
                key=_natural_int_sort,
            )
            if len(frame_paths) < min_frames:
                continue

            items.append(
                {
                    "video_id": video_dir.name,
                    "label": label,
                    "frame_paths": json.dumps([str(p.resolve()) for p in frame_paths]),
                }
            )

    return items


def split_manifest(
    items: Sequence[Dict[str, str]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[Dict[str, str]]]:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("Invalid split ratios. Need val + test < 1.")

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for item in items:
        grouped.setdefault(item["label"], []).append(item)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    for _, group_items in grouped.items():
        shuffled = group_items[:]
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_test = int(n * test_ratio)
        n_val = int(n * val_ratio)
        n_train = n - n_test - n_val

        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train : n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val :])

    for split_name in splits:
        rng.shuffle(splits[split_name])

    return splits


def write_manifest_csv(items: Sequence[Dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "label", "frame_paths"])
        writer.writeheader()
        writer.writerows(items)
