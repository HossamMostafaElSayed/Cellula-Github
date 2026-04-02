"""
Model loading and inference utilities
"""
import json
import time
from pathlib import Path
from typing import Tuple, Dict

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18
from django.conf import settings


class ModelManager:
    """Singleton for managing model lifecycle"""
    _instance = None
    _model = None
    _device = None
    _label_to_index = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance

    def initialize(self):
        """Load model and labels on first use"""
        if self._model is not None:
            return

        self._config = settings.MODEL_CONFIG
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load label map
        label_map_path = Path(settings.LABEL_MAP_PATH)
        if label_map_path.exists():
            with open(label_map_path, 'r') as f:
                self._label_to_index = json.load(f)
        else:
            raise FileNotFoundError(f'Label map not found: {label_map_path}')

        # Load model
        self._model = self._build_model(len(self._label_to_index))
        checkpoint_path = Path(settings.MODEL_PATH)
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self._device)
            self._model.load_state_dict(ckpt['model_state_dict'])
        else:
            raise FileNotFoundError(f'Model checkpoint not found: {checkpoint_path}')

        self._model.to(self._device)
        self._model.eval()

    def _build_model(self, num_classes):
        """Build the same wrapper architecture used in the notebook checkpoint."""

        class PretrainedR3D18Classifier(nn.Module):
            def __init__(self, classes):
                super().__init__()
                self.backbone = r3d_18(weights=None)
                in_features = self.backbone.fc.in_features
                self.backbone.fc = nn.Linear(in_features, classes)

            def forward(self, x):
                x = x.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
                return self.backbone(x)

        return PretrainedR3D18Classifier(num_classes)

    def predict_from_image(self, image_path: str) -> Tuple[str, float, Dict[str, float], float]:
        """
        Predict from a single image or video frame.
        For video, provide the path to one of the frames; adjacent frames will be loaded.
        """
        if self._model is None:
            self.initialize()

        start_time = time.perf_counter()

        # Load single image (replicate across frames for model input)
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f'Image not found: {image_path}')

        with Image.open(img_path) as img:
            img = img.convert('RGB')

        # Create frame sequence by repeating the single image
        frames = [img.copy() for _ in range(self._config['NUM_FRAMES'])]

        # Apply transforms (inference mode - no augmentation)
        clip = self._prepare_frames(frames, training=False)
        clip = clip.unsqueeze(0).to(self._device, non_blocking=True)

        # Inference with AMP if GPU available
        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    logits = self._model(clip)
            else:
                logits = self._model(clip)

            probs = torch.softmax(logits, dim=1)[0]

        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

        # Build probabilities dict
        index_to_label = {v: k for k, v in self._label_to_index.items()}
        probabilities = {
            index_to_label[i]: float(probs[i].item())
            for i in range(len(self._label_to_index))
        }

        processing_time_ms = (time.perf_counter() - start_time) * 1000

        return (
            index_to_label[pred_idx],
            confidence,
            probabilities,
            processing_time_ms
        )

    def _prepare_frames(self, frames, training=False):
        """Prepare frames for model input"""
        # Normalize to ImageNet stats
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        out = []
        for frame in frames:
            # Resize to model input size
            frame = frame.resize(
                (self._config['IMAGE_SIZE'], self._config['IMAGE_SIZE']),
                Image.BILINEAR
            )
            # Convert to tensor
            t = F.to_tensor(frame)
            # Normalize
            t = F.normalize(t, mean=mean, std=std)
            out.append(t)

        return torch.stack(out, dim=0)  # [T, C, H, W]

    @property
    def device(self):
        return self._device

    @property
    def label_to_index(self):
        return self._label_to_index
