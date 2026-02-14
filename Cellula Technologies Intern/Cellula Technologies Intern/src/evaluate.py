from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset



def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: Optional[Sequence[str]] = None,
) -> float:
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    accuracy = accuracy_score(y_true, y_pred)

    if class_names is None:
        dataset = test_loader.dataset
        if isinstance(dataset, Subset):
            class_names = dataset.dataset.classes
        else:
            class_names = dataset.classes


    # Remove OUT, OUTPUT, OUTS, OUTPUTS from class_names and y_true/y_pred (case-insensitive)
    classes_to_remove = {'OUT', 'OUTPUT', 'OUTS', 'OUTPUTS'}
    if any(c.upper() in classes_to_remove for c in class_names):
        # Build mapping from old to new indices
        keep_indices = [i for i, name in enumerate(class_names) if name.upper() not in classes_to_remove]
        class_names_filtered = [class_names[i] for i in keep_indices]
        idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}
        # Only keep y_true/y_pred for kept classes
        y_true_filtered = [idx_map[y] for y in y_true if y in keep_indices]
        y_pred_filtered = [idx_map[y] for y in y_pred if y in keep_indices]
        cm = confusion_matrix(y_true_filtered, y_pred_filtered)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names_filtered, yticklabels=class_names_filtered)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.show()
        
        report = classification_report(y_true_filtered, y_pred_filtered, target_names=class_names_filtered)
        print("Classification Report:\n", report)
        print(f"Overall Accuracy: {accuracy_score(y_true_filtered, y_pred_filtered):.4f}")
    else:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.show()
        
        report = classification_report(y_true, y_pred, target_names=class_names)
        print("Classification Report:\n", report)
        print(f"Overall Accuracy: {accuracy:.4f}")

    return accuracy
