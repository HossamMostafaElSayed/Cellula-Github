from typing import Optional, Sequence

import matplotlib.pyplot as plt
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
