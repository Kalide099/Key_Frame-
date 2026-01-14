from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm


class CnnEmbedder:
    def __init__(self, device: Literal["cpu", "cuda"] | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device: Literal["cpu", "cuda"] = device

        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        # remove classification head -> 512-dim embedding
        setattr(model, "fc", torch.nn.Identity())
        model.eval()
        self.model: torch.nn.Module = model.to(self.device)

        # Use torchvision's official preprocessing for the selected weights.
        # This is more stable across torchvision versions than reading weights.meta.
        try:
            self.transform = cast(Any, weights.transforms())
        except Exception:
            self.transform = T.Compose(
                [
                    T.Resize(256),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ]
            )

    @torch.inference_mode()
    def embed_images(self, image_paths: list[str], batch_size: int = 64) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        embeddings: list[np.ndarray] = []
        for start in tqdm(range(0, len(image_paths), batch_size), desc="CNN embedding", unit="batch"):
            batch_paths = image_paths[start : start + batch_size]
            images = [self._load_tensor(p) for p in batch_paths]
            batch = torch.stack(images, dim=0).to(self.device, non_blocking=True)
            feats = self.model(batch)
            feats = feats.detach().float().cpu().numpy()
            embeddings.append(feats)

        return np.vstack(embeddings)

    def _load_tensor(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        return cast(torch.Tensor, tensor)
