import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import ClipTransform


def sample_indices(num_available: int, num_required: int, training: bool) -> List[int]:
    if num_available <= 0:
        raise ValueError("num_available must be > 0")

    if num_available >= num_required:
        if training:
            # Random but ordered sampling for temporal jitter.
            points = torch.rand(num_required) * (num_available - 1)
            return sorted([int(x.item()) for x in points])

        # Uniform deterministic sampling.
        return [int(i) for i in torch.linspace(0, num_available - 1, num_required)]

    # Pad by repeating the last index.
    indices = list(range(num_available))
    indices.extend([num_available - 1] * (num_required - num_available))
    return indices


class VideoFrameDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        label_to_index: Dict[str, int],
        num_frames: int,
        image_size: int,
        training: bool,
    ):
        self.df = pd.read_csv(csv_path)
        self.label_to_index = label_to_index
        self.num_frames = num_frames
        self.transform = ClipTransform(image_size=image_size, training=training)
        self.training = training

        required_columns = {"video_id", "label", "frame_paths"}
        if not required_columns.issubset(set(self.df.columns)):
            raise ValueError(
                f"CSV {csv_path} must have columns: {sorted(required_columns)}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def _read_frames(self, frame_paths_json: str) -> List[Image.Image]:
        frame_paths = json.loads(frame_paths_json)
        indices = sample_indices(
            num_available=len(frame_paths),
            num_required=self.num_frames,
            training=self.training,
        )

        sampled_frames = []
        for idx in indices:
            frame_path = Path(frame_paths[idx])
            with Image.open(frame_path) as img:
                sampled_frames.append(img.copy())

        return sampled_frames

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        frames = self._read_frames(row["frame_paths"])
        clip = self.transform(frames)  # [T, C, H, W]
        label = self.label_to_index[str(row["label"])]
        return clip, label, str(row["video_id"])
