import torch
import torch.nn as nn


class Conv3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Simple3DCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            Conv3DBlock(3, 32),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            Conv3DBlock(32, 64),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
            Conv3DBlock(64, 128),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x is [B, T, C, H, W], convert for Conv3D.
        x = x.permute(0, 2, 1, 3, 4)
        x = self.stem(x)
        return self.head(x)
