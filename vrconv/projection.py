"""Projecao do canvas plano (perspectiva) para equiretangular VR180 / VR360.

O canvas e um plano a frente do espectador cobrindo `canvas_hfov` graus na horizontal.
Fora dele (bordas e, no 360, as costas) entra uma camada ambiente: o canvas muito desfocado,
amostrado pelo angulo e escurecendo com a distancia angular ate a borda do canvas.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def canvas_vfov(canvas_hfov: float, cw: int, ch: int) -> float:
    return math.degrees(2 * math.atan(math.tan(math.radians(canvas_hfov) / 2) * ch / cw))


class Projector:
    def __init__(self, mode: str, eye_res: int, canvas_hfov: float, cw: int, ch: int,
                 device, falloff_deg: float = 25.0, feather: float = 0.04, dtype=torch.float16):
        assert mode in ("180", "360")
        self.mode = mode
        ew = eye_res if mode == "180" else eye_res * 2
        eh = eye_res
        span = math.pi if mode == "180" else 2 * math.pi
        lon = (torch.arange(ew, device=device, dtype=torch.float32) + 0.5) / ew * span - span / 2
        lat = math.pi / 2 - (torch.arange(eh, device=device, dtype=torch.float32) + 0.5) / eh * math.pi
        lat, lon = torch.meshgrid(lat, lon, indexing="ij")
        x = torch.cos(lat) * torch.sin(lon)
        y = torch.sin(lat)
        z = torch.cos(lat) * torch.cos(lon)

        th = math.tan(math.radians(canvas_hfov) / 2)
        tv = th * ch / cw
        zs = z.clamp(min=1e-6)
        u = x / zs / th                     # [-1,1] dentro do canvas
        v = -y / zs / tv
        inside = (z > 0) & (u.abs() <= 1) & (v.abs() <= 1)
        edge = torch.minimum(1 - u.abs(), 1 - v.abs())
        m = torch.where(inside, (edge / feather).clamp(0, 1), torch.zeros_like(u))

        hc = math.radians(canvas_hfov) / 2
        vc = math.radians(canvas_vfov(canvas_hfov, cw, ch)) / 2
        ua = (lon / hc).clamp(-1, 1)
        va = (-lat / vc).clamp(-1, 1)
        excess = torch.maximum(lon.abs() - hc, lat.abs() - vc).clamp(min=0)
        fade = torch.exp(-excess / math.radians(falloff_deg))

        self.grid = torch.stack((u.clamp(-1.5, 1.5), v.clamp(-1.5, 1.5)), -1).unsqueeze(0).to(dtype)
        self.grid_amb = torch.stack((ua, va), -1).unsqueeze(0).to(dtype)
        self.mask = m.view(1, 1, eh, ew).to(dtype)
        self.fade = fade.view(1, 1, eh, ew).to(dtype)
        self.out_hw = (eh, ew)

    @torch.no_grad()
    def __call__(self, eyes: torch.Tensor, bg: torch.Tensor | None = None) -> torch.Tensor:
        """eyes (B,C,Hc,Wc) -> (B,C,eh,ew). Fora do canvas: `bg` (B,C,eh,ew) se dado, senao ambiente."""
        b = eyes.shape[0]
        g = self.grid.expand(b, -1, -1, -1).to(eyes.dtype)
        ga = self.grid_amb.expand(b, -1, -1, -1).to(eyes.dtype)
        sharp = F.grid_sample(eyes, g, mode="bilinear", padding_mode="border", align_corners=False)
        m = self.mask.to(eyes.dtype)
        if bg is not None:
            return sharp * m + bg.to(eyes.dtype) * (1 - m)
        small = F.interpolate(eyes, size=(18, 32), mode="area")
        small = F.avg_pool2d(F.pad(small, (1, 1, 1, 1), mode="replicate"), 3, 1)
        amb = F.grid_sample(small, ga, mode="bilinear", padding_mode="border", align_corners=False)
        amb = amb * self.fade.to(eyes.dtype)
        return sharp * m + amb * (1 - m)


def compose(eyes_eq: torch.Tensor, mode: str) -> torch.Tensor:
    """VR180: lado a lado (LR). VR360: em cima/embaixo (TB, esquerdo em cima)."""
    return torch.cat((eyes_eq[0], eyes_eq[1]), dim=2 if mode == "180" else 1)
