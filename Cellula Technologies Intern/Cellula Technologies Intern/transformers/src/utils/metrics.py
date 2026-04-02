from typing import Dict

import torch


def classification_metrics(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Dict[str, float]:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    accuracy = correct / max(1, targets.numel())

    eps = 1e-8
    f1_sum = 0.0
    for class_id in range(num_classes):
        tp = ((preds == class_id) & (targets == class_id)).sum().item()
        fp = ((preds == class_id) & (targets != class_id)).sum().item()
        fn = ((preds != class_id) & (targets == class_id)).sum().item()

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        f1_sum += f1

    macro_f1 = f1_sum / max(1, num_classes)
    return {"accuracy": float(accuracy), "macro_f1": float(macro_f1)}
