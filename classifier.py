"""Load the trained MobileNetV2 and classify panel crops coming from the video."""
import cv2
import torch
from torch import nn
from torchvision import models, transforms

import config

# What the maintenance team must do for each predicted class
ACTION = {
    "Clean": "OK",
    "Dusty": "Cleaning needed",
    "Bird-drop": "Cleaning needed",
    "Snow-Covered": "Cleaning needed",
    "Electrical-damage": "Repair needed",
    "Physical-Damage": "Repair needed",
    "Uncertain": "Manual check",          # damage predicted but not confident enough
}
# One color per action, used both on the video (BGR) and in the app (hex)
HEX = {"OK": "#22c55e", "Cleaning needed": "#f59e0b", "Repair needed": "#ef4444",
       "Manual check": "#a855f7", "Re-fly needed": "#64748b"}
COLOR = {a: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for a, h in HEX.items()}   # "#rrggbb" -> (b, g, r)


class DamageClassifier:
    def __init__(self):
        self.model = models.mobilenet_v2()
        self.model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.model.last_channel, len(config.CLASSES)))
        self.model.load_state_dict(torch.load(config.MODEL_FILE, map_location="cpu"))
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict_panel(self, crop):
        """Return the 6 class probabilities for one panel crop (BGR image from OpenCV)."""
        x = self.tf(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0)    # add batch dimension
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1)[0].numpy()

    def predict_panels(self, crops):
        """Same for several crops at once: one batch is faster than one call per crop."""
        x = torch.stack([self.tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops])
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1).numpy()
