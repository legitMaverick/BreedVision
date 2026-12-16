
import torch
import torch.nn as nn
from torchvision import models


class DogBreedClassifier(nn.Module):

    def __init__(self, num_classes=120, pretrained=True):
        super().__init__()

        weights = (
            models.EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        self.model = models.efficientnet_b0(weights=weights)

        in_features = self.model.classifier[1].in_features

        self.model.classifier[1] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)
