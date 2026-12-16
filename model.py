import torch
import torch.nn as nn
from torchvision import models, transforms

class BreedVisionModel(nn.Module):
    def __init__(self, num_species=3, num_breeds=50):
        super(BreedVisionModel, self).__init__()
        
        # Rebuild EfficientNet-B0 backbone
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        # Dual Task Heads
        self.species_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_species)
        )
        
        self.breed_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_breeds)
        )

    def forward(self, x):
        features = self.backbone(x)
        species_logits = self.species_head(features)
        breed_logits = self.breed_head(features)
        return species_logits, breed_logits


def load_trained_model(weights_path: str, num_breeds: int = 50):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BreedVisionModel(num_species=3, num_breeds=num_breeds)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device


# Preprocessing pipeline matching training transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])