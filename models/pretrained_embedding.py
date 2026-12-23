"""A pretrained CNN (ResNet-18) that turns a picture into a vector of numbers.

ResNet-18 works in four stages, called layer1 to layer4. Early stages react to
simple things such as edges and color changes; later stages react to complex
patterns. The vector can be taken after any stage.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

LAYERS = ("layer1", "layer2", "layer3", "layer4")  # give 64, 128, 256 and 512 numbers


class PretrainedEmbeddingModel:
    """
    ResNet-18 with the classifier removed, cut off after `layer`.

    layer: "layer4" (the last stage) gives the usual 512 numbers.
    input_size: pictures are resized to this many pixels before the network
        sees them. 224 is what it was trained on; smaller is much faster.
    """

    def __init__(self, device: str | None = None, layer: str = "layer4", input_size: int = 224):
        if layer not in LAYERS:
            raise ValueError(f"Unknown layer: {layer!r} (expected one of {', '.join(LAYERS)})")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        stages = [getattr(resnet, name) for name in LAYERS[:LAYERS.index(layer) + 1]]
        self.model = torch.nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            *stages,  # stages after `layer` are left out, so they cost no time
            torch.nn.AdaptiveAvgPool2d(1),  # average each feature map down to one number
            torch.nn.Flatten(),
        )
        # "channels_last" only changes how the numbers are laid out in memory.
        # On a CPU that layout runs faster.
        self.model.to(self.device, memory_format=torch.channels_last)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize(round(input_size * 256 / 224)),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Convert one PIL image into a 1D NumPy feature vector."""
        return self.embed_batch([image])[0]

    def embed_batch(self, images):
        """Convert a list of PIL images into an (N, D) NumPy array."""
        tensors = torch.stack([self.transform(img) for img in images])
        tensors = tensors.to(self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            embeddings = self.model(tensors)
        return embeddings.cpu().numpy().astype(np.float32)
