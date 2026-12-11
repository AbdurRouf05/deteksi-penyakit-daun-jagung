"""
Arsitektur Model CNN untuk Klasifikasi Penyakit Daun Jagung (5 Kelas).

Mendukung dua pilihan arsitektur:
1. mobilenet_v2 : Transfer Learning CNN (ringan, cepat di CPU, akurasi tinggi, cocok untuk web).
2. custom_cnn   : Arsitektur CNN buatan sendiri (4 blok Conv2D + BatchNorm + MaxPool).
"""

import torch
import torch.nn as nn
from torchvision import models


class CustomCornCNN(nn.Module):
    """Arsitektur CNN klasik 4-blok untuk klasifikasi citra daun jagung."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # Blok 1: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(
    arch: str = "mobilenet_v2",
    num_classes: int = 5,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """
    Membangun model CNN sesuai pilihan arsitektur.

    Args:
        arch: 'mobilenet_v2' atau 'custom_cnn'
        num_classes: Jumlah kelas (default: 5)
        pretrained: Gunakan bobot ImageNet (hanya untuk mobilenet_v2)
        freeze_backbone: Bekukan layer ekstraktor fitur saat awal training agar cepat di CPU
    """
    arch = arch.lower()
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        if freeze_backbone and pretrained:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )
        return model

    if arch == "custom_cnn":
        return CustomCornCNN(num_classes=num_classes)

    raise ValueError(f"Arsitektur tidak dikenal: '{arch}'. Pilih 'mobilenet_v2' atau 'custom_cnn'.")
