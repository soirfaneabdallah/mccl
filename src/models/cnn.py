
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class CNNOutput:
    logits: torch.Tensor
    global_embed: torch.Tensor


class FashionCNN(nn.Module):
    def __init__(self, latent_dim=128, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, latent_dim),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        features = self.features(x)
        z = self.projector(features)
        logits = self.classifier(z)

        return CNNOutput(
            logits=logits,
            global_embed=z
        )
