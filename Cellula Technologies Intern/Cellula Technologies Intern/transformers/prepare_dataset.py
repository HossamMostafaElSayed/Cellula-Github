import argparse
import json
from pathlib import Path

from src.data.manifest import (
    build_manifest_from_frame_folders,
    split_manifest,
    write_manifest_csv,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare video-frame dataset manifests.")
    parser.add_argument("--data_root", type=str, required=True, help="Root folder with class/video/frame structure.")
    parser.add_argument("--output_dir", type=str, required=True, help="Where train/val/test CSV files will be saved.")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--min_frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)

    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")

    items = build_manifest_from_frame_folders(data_root=data_root, min_frames=args.min_frames)
    if not items:
        raise RuntimeError("No videos found. Check folder layout and min_frames.")

    splits = split_manifest(
        items,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    write_manifest_csv(splits["train"], output_dir / "train.csv")
    write_manifest_csv(splits["val"], output_dir / "val.csv")
    write_manifest_csv(splits["test"], output_dir / "test.csv")

    labels = sorted({item["label"] for item in items})
    label_to_index = {label: idx for idx, label in enumerate(labels)}
    with (output_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_to_index, f, indent=2)

    print("Saved manifests:")
    print(f"- {output_dir / 'train.csv'} ({len(splits['train'])} videos)")
    print(f"- {output_dir / 'val.csv'} ({len(splits['val'])} videos)")
    print(f"- {output_dir / 'test.csv'} ({len(splits['test'])} videos)")
    print(f"Saved label map: {output_dir / 'label_map.json'}")


if __name__ == "__main__":
    main()
