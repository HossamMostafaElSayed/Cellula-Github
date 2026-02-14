import torch
from torch import nn, optim

from config import Config
from src.data_loader import get_dataloaders
from src.evaluate import evaluate_model
from src.model import create_model
from src.train import train_model
from src.visualize import plot_class_distribution, visualize_augmentation


def main() -> None:
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    print(f"Model architecture: {config.MODEL_ARCH}")

    train_loader, val_loader, test_loader = get_dataloaders(config)

    plot_class_distribution(train_loader.dataset)
    visualize_augmentation(train_loader)

    # Create model using factory function
    model = create_model(
        model_arch=config.MODEL_ARCH,
        num_classes=config.NUM_CLASSES,
        freeze_backbone=config.FREEZE_BACKBONE
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    # Add weight decay for better regularization
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)

    train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        num_epochs=config.NUM_EPOCHS,
    )

    eval_loader = test_loader if test_loader is not None else val_loader
    evaluate_model(model, eval_loader, device)


if __name__ == "__main__":
    main()
