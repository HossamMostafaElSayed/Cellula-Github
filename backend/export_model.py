"""
Export the trained U-Net model for serving.
Run this after training completes in the notebook to save the model and normalization params.

Usage:
    python export_model.py
    
Or run the export cell added at the end of the notebook.
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return x


class UNet(nn.Module):
    def __init__(self, in_channels=12):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(256, 512)

        self.upconv4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = ConvBlock(512, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1 = self.enc1(x)
        p1 = self.pool1(c1)
        c2 = self.enc2(p1)
        p2 = self.pool2(c2)
        c3 = self.enc3(p2)
        p3 = self.pool3(c3)
        c4 = self.enc4(p3)
        p4 = self.pool4(c4)

        bottleneck = self.bottleneck(p4)

        up4 = self.upconv4(bottleneck)
        up4 = torch.cat([up4, c4], dim=1)
        d4 = self.dec4(up4)

        up3 = self.upconv3(d4)
        up3 = torch.cat([up3, c3], dim=1)
        d3 = self.dec3(up3)

        up2 = self.upconv2(d3)
        up2 = torch.cat([up2, c2], dim=1)
        d2 = self.dec2(up2)

        up1 = self.upconv1(d2)
        up1 = torch.cat([up1, c1], dim=1)
        d1 = self.dec1(up1)

        out = torch.sigmoid(self.out(d1))
        return out


class UNetImproved(nn.Module):
    def __init__(self, in_channels=12):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.enc1 = conv_block(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = conv_block(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(256, 512)

        self.upconv4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = conv_block(512, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = conv_block(256, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)

        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1 = self.enc1(x)
        p1 = self.pool1(c1)
        c2 = self.enc2(p1)
        p2 = self.pool2(c2)
        c3 = self.enc3(p2)
        p3 = self.pool3(c3)
        c4 = self.enc4(p3)
        p4 = self.pool4(c4)

        bottleneck = self.bottleneck(p4)

        up4 = self.upconv4(bottleneck)
        up4 = torch.cat([up4, c4], dim=1)
        d4 = self.dec4(up4)

        up3 = self.upconv3(d4)
        up3 = torch.cat([up3, c3], dim=1)
        d3 = self.dec3(up3)

        up2 = self.upconv2(d3)
        up2 = torch.cat([up2, c2], dim=1)
        d2 = self.dec2(up2)

        up1 = self.upconv1(d2)
        up1 = torch.cat([up1, c1], dim=1)
        d1 = self.dec1(up1)

        out = torch.sigmoid(self.out(d1))
        return out


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "saved_model"
    output_dir.mkdir(exist_ok=True)

    # Try to load a trained model checkpoint if it exists
    checkpoint_paths = [
        Path(__file__).parent.parent / "water_seg_model.pth",
        Path(__file__).parent.parent / "model.pth",
    ]

    model = UNet(in_channels=12)
    loaded = False
    for cp in checkpoint_paths:
        if cp.exists():
            model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
            print(f"Loaded model weights from {cp}")
            loaded = True
            break

    if not loaded:
        print("WARNING: No trained checkpoint found. Saving untrained model architecture.")
        print("Please train the model in the notebook first, then add a cell to save it:")
        print('  torch.save(model.state_dict(), "water_seg_model.pth")')

    # Save model weights
    torch.save(model.state_dict(), output_dir / "water_seg_model.pth")

    # Save default normalization params (update these after training)
    norm_params = {
        "band_min": [0.0] * 12,
        "band_max": [255.0] * 12,
        "image_size": [128, 128],
        "num_bands": 12,
        "model_type": "UNet",
    }
    with open(output_dir / "norm_params.json", "w") as f:
        json.dump(norm_params, f, indent=2)

    print(f"Model exported to {output_dir}")
    print(f"Files: {list(output_dir.iterdir())}")
