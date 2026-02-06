import torch
from torch import nn, optim

from config import Config
from src.data_loader import get_dataloaders
from src.evaluate import evaluate_model
from src.model import TeethCNN
from src.train import train_model
from src.visualize import plot_class_distribution, visualize_augmentation


def main() -> None:
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders(config)

    plot_class_distribution(train_loader.dataset)
    visualize_augmentation(train_loader)

    model = TeethCNN(num_classes=config.NUM_CLASSES)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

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
