from typing import List, Tuple

import torch
import torchvision.transforms.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode, RandomResizedCrop


class ClipTransform:
    """Apply the same random augmentation to all frames in a clip."""

    def __init__(self, image_size: int, training: bool):
        self.image_size = image_size
        self.training = training
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def _jitter_params(self) -> Tuple[float, float, float, float]:
        b = float(torch.empty(1).uniform_(0.8, 1.2).item())
        c = float(torch.empty(1).uniform_(0.8, 1.2).item())
        s = float(torch.empty(1).uniform_(0.8, 1.2).item())
        h = float(torch.empty(1).uniform_(-0.08, 0.08).item())
        return b, c, s, h

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        if not frames:
            raise ValueError("Empty frame list in ClipTransform")

        frames = [f.convert("RGB") for f in frames]

        if self.training:
            i, j, h, w = RandomResizedCrop.get_params(
                frames[0], scale=(0.7, 1.0), ratio=(0.75, 1.3333)
            )
            flip = bool(torch.rand(1).item() < 0.5)
            b, c, s, h_factor = self._jitter_params()
        else:
            i, j, h, w = 0, 0, frames[0].height, frames[0].width
            flip = False
            b, c, s, h_factor = 1.0, 1.0, 1.0, 0.0

        processed = []
        for frame in frames:
            frame = F.resized_crop(
                frame,
                top=i,
                left=j,
                height=h,
                width=w,
                size=[self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            if flip:
                frame = F.hflip(frame)
            if self.training:
                frame = F.adjust_brightness(frame, b)
                frame = F.adjust_contrast(frame, c)
                frame = F.adjust_saturation(frame, s)
                frame = F.adjust_hue(frame, h_factor)

            tensor = F.to_tensor(frame)
            tensor = F.normalize(tensor, mean=self.mean, std=self.std)
            processed.append(tensor)

        return torch.stack(processed, dim=0)
