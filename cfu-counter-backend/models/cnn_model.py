"""
CNN Model wrapper for bacterial colony counting and classification.
Matches the VanillaDeepCNN architecture in cnn/cnn_train.py.
"""

import logging
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class VanillaDeepCNN(nn.Module):
    """Multi-task CNN with counting regression and species classification heads."""

    def __init__(
        self,
        in_channels: int = 3,
        num_conv_blocks: int = 8,
        base_filters: int = 32,
        fc_size: int = 512,
        dropout: float = 0.4,
        num_classes: int = 7,
    ):
        super().__init__()
        layers, c, f = [], in_channels, base_filters
        for i in range(num_conv_blocks):
            out_ch = min(f * (2**i), 512)
            layers += [
                nn.Conv2d(c, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(True),
                nn.MaxPool2d(2),
            ]
            c = out_ch
        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.shared_fc = nn.Sequential(
            nn.Linear(c, fc_size),
            nn.ReLU(True),
            nn.Dropout(dropout),
        )
        self.head_count = nn.Sequential(
            nn.Linear(fc_size, fc_size // 2),
            nn.ReLU(True),
            nn.Dropout(dropout / 2),
            nn.Linear(fc_size // 2, 1),
        )
        self.head_class = nn.Sequential(
            nn.Linear(fc_size, fc_size // 2),
            nn.ReLU(True),
            nn.Dropout(dropout / 2),
            nn.Linear(fc_size // 2, num_classes),
        )

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        shared = self.shared_fc(x)
        return self.head_count(shared), self.head_class(shared)


class CNNModel:
    """Wrapper class for CNN inference with preprocessing."""

    DEFAULT_CONFIG: Dict[str, Any] = {
        "num_conv_blocks": 8,
        "base_filters": 32,
        "fc_size": 512,
        "dropout": 0.4,
        "image_size": (224, 224),
        "rgb_input": False,
    }

    def __init__(
        self,
        model_path: str,
        class_names: list[str],
        device: str = "cpu",
        config: Optional[Dict[str, Any]] = None,
    ):
        self.device = torch.device(device)
        self.class_names = class_names
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.model = self._load_model(model_path)

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        logger.info("CNN Model loaded on %s", self.device)

    def _load_model(self, model_path: str) -> nn.Module:
        model = VanillaDeepCNN(
            in_channels=3,
            num_conv_blocks=int(self.config["num_conv_blocks"]),
            base_filters=int(self.config["base_filters"]),
            fc_size=int(self.config["fc_size"]),
            dropout=float(self.config["dropout"]),
            num_classes=len(self.class_names),
        )

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        state_dict = (
            checkpoint["model_state"]
            if isinstance(checkpoint, dict) and "model_state" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        return model

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if self.config.get("rgb_input") else image.copy()
        img = cv2.resize(img, tuple(self.config["image_size"]))
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).float().unsqueeze(0).to(self.device)

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        tensor = self.preprocess(image)
        with torch.no_grad():
            count_pred, class_logits = self.model(tensor)

        count = max(0, round(float(count_pred.item())))
        probs = torch.softmax(class_logits, dim=1).squeeze().cpu().numpy()
        predicted_class_idx = int(np.argmax(probs))
        predicted_class = self.class_names[predicted_class_idx]
        class_probs = {name: float(probs[i]) for i, name in enumerate(self.class_names)}

        return {
            "total_count": count,
            "predicted_class": predicted_class,
            "class_probabilities": class_probs,
            "class_counts": {predicted_class: count},
        }

    def predict_tiled(self, image: np.ndarray, tile_size: int = 224) -> Dict[str, Any]:
        h, w = image.shape[:2]
        total_count = 0.0
        class_counts: Dict[str, float] = {name: 0.0 for name in self.class_names}

        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                tile = image[y : y + tile_size, x : x + tile_size]
                th, tw = tile.shape[:2]
                if th < tile_size or tw < tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[:th, :tw] = tile
                    tile = padded

                tensor = self.preprocess(tile)
                with torch.no_grad():
                    count_pred, class_logits = self.model(tensor)

                c_val = max(0.0, float(count_pred.item()))
                probs = torch.softmax(class_logits, dim=1).squeeze().cpu().numpy()
                cls_name = self.class_names[int(np.argmax(probs))]
                total_count += c_val
                class_counts[cls_name] += c_val

        rounded_total = round(total_count)
        rounded_classes = {k: round(v) for k, v in class_counts.items()}
        dominant_class = (
            max(rounded_classes, key=rounded_classes.__getitem__)
            if rounded_total > 0
            else self.class_names[0]
        )

        return {
            "total_count": rounded_total,
            "predicted_class": dominant_class,
            "class_probabilities": {},
            "class_counts": rounded_classes,
        }

    def warmup(self) -> None:
        dummy = np.zeros((224, 224, 3), dtype=np.uint8)
        self.predict(dummy)
        logger.info("CNN Model warmed up")
