import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import VideoFrameDataset
from src.engine.trainer import fit, run_epoch
from src.models import build_model
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train from-scratch video classifiers.")
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--test_csv", type=str, default="")
    parser.add_argument("--label_map", type=str, required=True)
    parser.add_argument("--model", type=str, default="transformer", choices=["cnn3d", "cnn_rnn", "transformer"])
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    with open(args.label_map, "r", encoding="utf-8") as f:
        label_to_index = json.load(f)

    num_classes = len(label_to_index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = VideoFrameDataset(
        csv_path=args.train_csv,
        label_to_index=label_to_index,
        num_frames=args.num_frames,
        image_size=args.image_size,
        training=True,
    )
    val_ds = VideoFrameDataset(
        csv_path=args.val_csv,
        label_to_index=label_to_index,
        num_frames=args.num_frames,
        image_size=args.image_size,
        training=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(model_name=args.model, num_classes=num_classes, num_frames=args.num_frames).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    output_dir = Path(args.output_dir)
    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        output_dir=output_dir,
    )

    if args.test_csv:
        test_ds = VideoFrameDataset(
            csv_path=args.test_csv,
            label_to_index=label_to_index,
            num_frames=args.num_frames,
            image_size=args.image_size,
            training=False,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        best_ckpt = output_dir / "best.pt"
        checkpoint = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = run_epoch(model, test_loader, criterion, device, optimizer=None)
        print(
            "Test metrics | "
            f"loss={test_metrics['loss']:.4f}, acc={test_metrics['accuracy']:.4f}, f1={test_metrics['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
