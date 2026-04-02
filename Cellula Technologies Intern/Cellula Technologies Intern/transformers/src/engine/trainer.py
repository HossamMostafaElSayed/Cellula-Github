from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.metrics import classification_metrics


def run_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    all_logits = []
    all_targets = []

    for clips, labels, _ in tqdm(dataloader, leave=False):
        clips = clips.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(clips)
        loss = criterion(logits, labels)

        if is_train:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * clips.size(0)
        all_logits.append(logits.detach().cpu())
        all_targets.append(labels.detach().cpu())

    total_samples = len(dataloader.dataset)
    avg_loss = running_loss / max(1, total_samples)

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    num_classes = int(logits_cat.shape[1])
    metric_values = classification_metrics(logits_cat, targets_cat, num_classes=num_classes)

    result = {"loss": float(avg_loss)}
    result.update(metric_values)
    return result


def fit(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)

        if scheduler is not None:
            scheduler.step(val_metrics["loss"])

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f}, train_acc={train_metrics['accuracy']:.4f}, train_f1={train_metrics['macro_f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}, val_f1={val_metrics['macro_f1']:.4f}"
        )

        last_ckpt = output_dir / "last.pt"
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, last_ckpt)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_ckpt = output_dir / "best.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, best_ckpt)
