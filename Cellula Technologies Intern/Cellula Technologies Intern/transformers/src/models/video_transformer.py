import torch
import torch.nn as nn


class TemporalFrameEmbedding(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, emb_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return x.flatten(1)


class VideoTransformerClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        max_frames: int,
        emb_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        mlp_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frame_embed = TemporalFrameEmbedding(emb_dim=emb_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_frames + 1, emb_dim))
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(emb_dim)
        self.head = nn.Linear(emb_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        frame_tokens = self.frame_embed(x).reshape(b, t, -1)

        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, frame_tokens], dim=1)
        tokens = tokens + self.pos_embed[:, : t + 1]
        tokens = self.dropout(tokens)

        encoded = self.transformer(tokens)
        cls_out = self.norm(encoded[:, 0])
        return self.head(cls_out)
