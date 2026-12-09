"""Estimativa do FOV horizontal da camera por cena com o MoGe-2 (Microsoft).

O MoGe-2 preve um mapa de pontos 3D e as intrinsecas da camera a partir de uma imagem so.
Com fx normalizado pela largura: FOV_x = 2 * atan(0.5 / fx).

Por cena: alguns frames espalhados (evitando o comeco/fim, onde ha fades), frames escuros
descartados, mediana das estimativas e limite entre --fov-min e --fov-max.
"""
from __future__ import annotations

import math

import numpy as np
import torch


class FovEstimator:
    def __init__(self, model: str = "Ruicheng/moge-2-vitl-normal", device: str = "cuda"):
        try:
            from moge.model.v2 import MoGeModel
        except ImportError as e:
            raise ImportError(f"MoGe nao instalado ({e}). Rode update_deps.bat.") from e
        self.model = MoGeModel.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, frame: np.ndarray) -> float:
        """frame (H,W,3) uint8 RGB -> FOV horizontal em graus."""
        img = torch.from_numpy(frame.copy()).to(self.device).permute(2, 0, 1).float() / 255
        out = self.model.infer(img, use_fp16=self.device == "cuda")
        fx = float(out["intrinsics"][0, 0])
        return math.degrees(2 * math.atan(0.5 / max(fx, 1e-6)))

    def unload(self):
        del self.model
        torch.cuda.empty_cache()


def sample_indices(s: int, e: int, k: int = 5) -> list[int]:
    """k frames espalhados pela cena, sem os 10% do inicio e do fim."""
    n = e - s
    if n <= 2:
        return [s]
    a, b = s + int(0.1 * n), e - 1 - int(0.1 * n)
    return sorted(set(np.linspace(a, b, num=min(k, b - a + 1)).round().astype(int).tolist()))


def scene_fov(estimates: list[float], default: float, lo: float, hi: float) -> float:
    v = [x for x in estimates if math.isfinite(x)]
    if not v:
        return default
    return float(min(max(np.median(v), lo), hi))


def is_dark(frame: np.ndarray, thr: float = 0.06) -> bool:
    return frame.mean() / 255.0 < thr
