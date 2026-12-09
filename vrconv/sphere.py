"""Periferia gerada por IA direto no equiretangular.

Por que: um canvas plano nao chega a 180 graus (e cobre so ~100 graus na vertical), entao a maior
parte da meia esfera ficava com a camada ambiente borrada. Aqui o gerador recebe o equiretangular
inteiro (meia esfera no VR180, esfera inteira no VR360) com o frame projetado no centro e preenche
todo o resto.

Gerada a cada frame ate --outpaint-fps (30): num video de 24/30 fps, todo frame; num de 60, 1 a cada 2
(o render mistura os vizinhos). O 1o da cena e gerado do zero; os seguintes partem do anterior em
img2img (--outpaint-strength), o que da continuidade e roda menos passos.

Cada quadro-chave ganha profundidade (VDA rodando na sequencia de quadros-chave da cena, alinhada a
profundidade do frame) e passa pelo DIBR: a periferia tambem fica em 3D.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .projection import Projector


def gen_size(mode: str, mp: float, multiple: int) -> tuple[int, int]:
    """(largura, altura) do equiretangular gerado: 1:1 no 180, 2:1 no 360."""
    snap = lambda v: max(multiple, int(round(v / multiple)) * multiple)
    if mode == "180":
        s = snap(math.sqrt(mp * 1e6))
        return s, s
    h = snap(math.sqrt(mp * 1e6 / 2))
    return 2 * h, h


def keyframes(s: int, e: int, every: int) -> list[int]:
    ks = list(range(s, e, max(1, every)))
    if (e - 1) - ks[-1] > every // 2:
        ks.append(e - 1)
    return ks


def frame_size_for(gw: int, mode: str, src_fov: float, aspect: float) -> tuple[int, int]:
    """Tamanho do frame que, projetado, tem ~2x a densidade do equiretangular gerado."""
    span = 180.0 if mode == "180" else 360.0
    fw = int(2 * gw * src_fov / span) // 2 * 2
    return max(16, fw), max(16, int(fw / aspect) // 2 * 2)


def to_pil(t: torch.Tensor):
    from PIL import Image
    a = (t.float().clamp(0, 1) * 255).round().byte()
    if a.dim() == 3:
        return Image.fromarray(a.permute(1, 2, 0).cpu().numpy())
    return Image.fromarray(a.cpu().numpy())


def from_pil(img, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).to(device).permute(2, 0, 1).float() / 255


class SphereGen:
    """Monta a imagem inicial e a mascara do gerador no equiretangular de baixa resolucao."""

    def __init__(self, mode: str, gw: int, gh: int, src_fov: float, fw: int, fh: int, device,
                 inset: float = 0.03):
        self.gw, self.gh = gw, gh
        self.fhw = (fh, fw)
        self.proj = Projector(mode, gh, src_fov, fw, fh, device, feather=0.02, dtype=torch.float32)
        m = self.proj.mask  # (1,1,gh,gw): 1 dentro do frame
        r = max(1, int(inset * gw * src_fov / (180.0 if mode == "180" else 360.0)))
        eroded = -F.max_pool2d(-m, 2 * r + 1, 1, r)          # a mascara do gerador entra um pouco no frame
        self.gen_mask = F.avg_pool2d(1 - eroded, 5, 1, 2).clamp(0, 1)[0, 0]
        self.frame_mask = m[0, 0]

    def proj_frame_hw(self) -> tuple[int, int]:
        return self.fhw

    def init(self, frame: torch.Tensor, prev: torch.Tensor | None) -> torch.Tensor:
        """frame (3,fh,fw) -> (3,gh,gw). Sem `prev`: frame + extensao ambiente; com `prev`: frame sobre o anterior."""
        if prev is None:
            return self.proj(frame[None].float())[0]
        return self.proj(frame[None].float(), bg=prev[None].float())[0]

    def project_disp(self, disp: torch.Tensor) -> torch.Tensor:
        return self.proj(disp[None, None].float().expand(1, 1, -1, -1))[0, 0]


def align_to_frame(bg_disp: torch.Tensor, frame_disp_eq: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
    """Escala/deslocamento da disparidade do fundo para casar com a do frame (minimos quadrados)."""
    sel = frame_mask > 0.9
    if sel.sum() < 64:
        return bg_disp
    a = bg_disp[sel].float()
    b = frame_disp_eq[sel].float()
    A = torch.stack((a, torch.ones_like(a)), 1)
    sol = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.flatten()
    if not torch.isfinite(sol).all():
        return bg_disp
    return (bg_disp.float() * sol[0].clamp(0.2, 5.0) + sol[1]).clamp(0, 1)


class BgEyes:
    """No render: carrega os quadros-chave, aplica o DIBR no fundo e mistura os dois vizinhos."""

    def __init__(self, bg_dir: str, tag: str, eh: int, ew: int, dibr, max_disp, conv: float,
                 swap: bool, device, dtype):
        """max_disp: funcao cena -> paralaxe maxima em px do equiretangular (depende do FOV da cena)."""
        self.dir, self.tag = bg_dir, tag
        self.eh, self.ew = eh, ew
        self.dibr, self.max_disp, self.conv, self.swap = dibr, max_disp, conv, swap
        self.dev, self.dt = device, dtype
        self.cache: dict[tuple[int, int], torch.Tensor] = {}

    def path(self, si: int, k: int, ext: str) -> str:
        return os.path.join(self.dir, f"{self.tag}_{si:05d}_{k:07d}{ext}")

    def eyes(self, si: int, k: int) -> torch.Tensor:
        key = (si, k)
        if key not in self.cache:
            from PIL import Image
            img = from_pil(Image.open(self.path(si, k, ".png")), self.dev)
            img = F.interpolate(img[None], size=(self.eh, self.ew), mode="bicubic", align_corners=False)[0]
            d = torch.from_numpy(np.load(self.path(si, k, "_disp.npy")).astype(np.float32)).to(self.dev)
            d = F.interpolate(d[None, None], size=(self.eh, self.ew), mode="bilinear", align_corners=False)[0, 0]
            e = self.dibr(img.clamp(0, 1), d, self.max_disp(si), self.conv, self.swap).to(self.dt)
            if len(self.cache) >= 3:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = e
        return self.cache[key]

    def at(self, si: int, kfs: list[int], i: int) -> torch.Tensor:
        j = max(0, min(len(kfs) - 1, int(np.searchsorted(kfs, i, side="right")) - 1))
        a = kfs[j]
        if j + 1 >= len(kfs) or i <= a:
            return self.eyes(si, a)
        b = kfs[j + 1]
        t = (i - a) / (b - a)
        return self.eyes(si, a) * (1 - t) + self.eyes(si, b) * t



class SphereChain:
    """Gera a periferia frame a frame (uma passada no equiretangular).

    - 1o quadro-chave da cena, depois de um frame escuro ou de uma mudanca grande: do zero (strength 1);
    - os seguintes: img2img a partir do anterior com o frame novo colado no centro (`strength` < 1).
      Alem de dar continuidade, img2img roda so steps*strength passos (ex.: 20 x 0,5 = 10).
    - frames quase pretos (fades) nao vao para o gerador.
    """

    def __init__(self, sg: SphereGen):
        self.sg = sg
        self.mask_pil = to_pil(sg.gen_mask)
        self.reset()

    def reset(self):
        self.prev = None
        self.prev_thumb = None
        self.prev_dark = True

    def step(self, gen, frame: torch.Tensor, prompt: str, negative: str, seed: int, strength: float,
             change_thr: float = 0.15, dark_thr: float = 0.06) -> torch.Tensor:
        """frame (3,fh,fw) [0,1] (ja no tamanho do SphereGen) -> equiretangular (3,gh,gw)."""
        thumb = F.interpolate(frame.float().mean(0, keepdim=True)[None], size=(18, 32), mode="area")[0, 0]
        dark = thumb.mean().item() < dark_thr
        changed = self.prev_thumb is None or (thumb - self.prev_thumb).abs().mean().item() > change_thr
        fresh = changed or self.prev_dark or self.prev is None
        self.prev_thumb, self.prev_dark = thumb, dark
        if dark:
            self.prev = None
            return self.sg.init(frame, None)
        init = self.sg.init(frame, None if fresh else self.prev)
        out = gen.fill(to_pil(init), self.mask_pil, self.sg.gw, self.sg.gh, prompt, negative, seed,
                       1.0 if fresh else strength)
        eq = self.sg.proj(frame[None].float(), bg=from_pil(out, frame.device)[None])[0]  # frame nitido no centro
        self.prev = eq
        return eq
