"""
HealthSync ECG module - "Show where the AI looked" (Grad-CAM).

Grad-CAM (Selvaraju et al., 2017) in simple words:
  1. The model looks at the ECG strip and builds a small map of what it sees (EfficientNet-B0: 10 x 18 squares).
  2. We ask: "if this square changed, how much would the answer (abnormal or normal) change?"
  3. Squares that push the answer the most get a strong glow. The map is made bigger and laid over the ECG.
It uses the same 5 models as the result (H3), on the picture as it is (no TTA), and averages their maps.
It only explains the answer: it does not change the result.
"""
import cv2
import numpy as np
import torch

from ecg_predict import tta_transform


def heatmap(predictor, crop, target="abnormal"):
    """crop = 320x576 RGB uint8 (the ECG grid the AI read). Returns a 0..1 map of the same size."""
    x = tta_transform(0)(crop).unsqueeze(0).to(predictor.device)
    cls = 1 if target == "abnormal" else 0
    maps = []
    for model in predictor.models:
        feats = model.features(x)                           # (1, 1280, 10, 18)
        feats.retain_grad()
        z = torch.flatten(model.pool(feats), 1)
        score = model.head2(z)[0, cls]                     # the Normal / Abnormal answer (dropout is off in eval)
        model.zero_grad()
        score.backward()
        weights = feats.grad.mean(dim=(2, 3), keepdim=True)  # how much each feature matters
        cam = torch.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()
        if cam.max() > 0:
            maps.append(cam / cam.max())
    if not maps:
        return np.zeros(crop.shape[:2], np.float32)
    cam = np.mean(maps, axis=0).astype(np.float32)
    cam = cv2.resize(cam, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = cv2.GaussianBlur(cam, (0, 0), 9)
    cam -= cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(crop, cam, strength=0.65):
    """Soft orange-red glow over the ECG where the map is strong; weak parts stay clear."""
    glow = np.clip((cam - 0.35) / 0.65, 0, 1)[..., None]        # only the top part of the map glows
    colour = np.zeros_like(crop, dtype=np.float32)
    colour[..., 0] = 229                                        # red-orange (RGB)
    colour[..., 1] = 72 + 90 * (1 - glow[..., 0])
    colour[..., 2] = 40
    out = crop.astype(np.float32) * (1 - strength * glow) + colour * (strength * glow)
    return np.clip(out, 0, 255).astype(np.uint8)


def explain(predictor, crop, result):
    """Picture for the app: the ECG with the glow. Normal results show what looked normal to the AI."""
    torch.set_grad_enabled(True)
    cam = heatmap(predictor, crop, "normal" if result == "NORMAL" else "abnormal")
    return overlay(crop, cam)
