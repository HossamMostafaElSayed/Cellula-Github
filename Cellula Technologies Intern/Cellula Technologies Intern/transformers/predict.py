import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src.data.dataset import sample_indices
from src.data.transforms import ClipTransform
from src.models import build_model


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on one video folder.")
    parser.add_argument("--video_dir", type=str, required=True, help="Folder containing video frames.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--label_map", type=str, required=True)
    parser.add_argument("--model", type=str, default="transformer", choices=["cnn3d", "cnn_rnn", "transformer"])
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.label_map, "r", encoding="utf-8") as f:
        label_to_index = json.load(f)
    index_to_label = {v: k for k, v in label_to_index.items()}

    frame_paths = sorted(
        [p for p in Path(args.video_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    )
    if not frame_paths:
        raise RuntimeError("No image frames found in video_dir")

    indices = sample_indices(len(frame_paths), args.num_frames, training=False)
    selected = [frame_paths[i] for i in indices]

    pil_frames = []
    for frame_path in selected:
        with Image.open(frame_path) as img:
            pil_frames.append(img.copy())

    transform = ClipTransform(image_size=args.image_size, training=False)
    clip = transform(pil_frames).unsqueeze(0).to(device)  # [1, T, C, H, W]

    model = build_model(args.model, num_classes=len(label_to_index), num_frames=args.num_frames).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(clip)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_idx].item())

    print(f"Prediction: {index_to_label[pred_idx]}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
