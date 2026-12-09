"""Periferia gerada por IA direto no equiretangular.

Por que: um canvas plano nao chega a 180 graus (e cobre so ~100 graus na vertical), entao a maior
parte da meia esfera ficava com a camada ambiente borrada. Aqui o gerador recebe o equiretangular
inteiro (meia esfera no VR180, esfera inteira no VR360) com o frame projetado no centro e preenche
todo o resto.

Quadros-chave varias vezes por segundo (--outpaint-every, padrao 0,5 s):
- o 1o quadro-chave da cena e gerado do zero (strength 1);
- os seguintes partem do anterior com o frame novo colado no centro (img2img, --outpaint-strength):
  a periferia acompanha a cena sem "pular";
- no render, os dois quadros-chave vizinhos sao misturados (transicao suave).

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
        self.proj = Projector(mode, gh, src_fov, fw, fh, device, feather=0.02, dtype=torch.float32)
        m = self.proj.mask  # (1,1,gh,gw): 1 dentro do frame
        r = max(1, int(inset * gw * src_fov / (180.0 if mode == "180" else 360.0)))
        eroded = -F.max_pool2d(-m, 2 * r + 1, 1, r)          # a mascara do gerador entra um pouco no frame
        self.gen_mask = F.avg_pool2d(1 - eroded, 5, 1, 2).clamp(0, 1)[0, 0]
        self.frame_mask = m[0, 0]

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

    def __init__(self, bg_dir: str, tag: str, eh: int, ew: int, dibr, max_disp: float, conv: float,
                 swap: bool, device, dtype):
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
            e = self.dibr(img.clamp(0, 1), d, self.max_disp, self.conv, self.swap).to(self.dt)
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


class TwoStage:
    """Gera um quadro-chave da periferia em duas passadas do gerador:

    1. plano largo (--canvas-fov, 130 graus): o FLUX trabalha numa imagem "normal", sem a distorcao
       do equiretangular, e e onde a qualidade e melhor;
    2. esse plano e projetado no equiretangular, e uma 2a passada preenche so o que falta da esfera
       (laterais alem de 65 graus, ceu e chao), ja com muito contexto em volta.

    A cadeia img2img (quadro-chave anterior como ponto de partida) recomeca do zero quando o frame
    muda muito (corte, fade, movimento brusco) ou quando o anterior era escuro demais; frames quase
    pretos (inicio/fim de fade) nao vao para o gerador.
    """

    def __init__(self, mode: str, gw: int, gh: int, src_fov: float, canvas_fov: float, aspect: float,
                 mp: float, multiple: int, device):
        self.dev = device
        self.gw, self.gh = gw, gh
        canvas_fov = max(canvas_fov, src_fov + 10)
        # plano: mesma area de pixels que o equiretangular
        th = math.tan(math.radians(canvas_fov) / 2)
        ratio = math.tan(math.radians(src_fov) / 2) / th
        cw_over_ch = aspect                       # o canvas cresce igual nas duas direcoes
        snap = lambda v: max(multiple, int(round(v / multiple)) * multiple)
        self.pw = snap(math.sqrt(mp * 1e6 * cw_over_ch))
        self.ph = snap(self.pw / cw_over_ch)
        self.fw = max(16, int(self.pw * ratio) // 2 * 2)
        self.fh = max(16, int(self.fw / aspect) // 2 * 2)
        self.x0, self.y0 = (self.pw - self.fw) // 2, (self.ph - self.fh) // 2
        inset = max(3, int(0.02 * self.fw))
        m = torch.ones(self.ph, self.pw, device=device)
        m[self.y0 + inset:self.y0 + self.fh - inset, self.x0 + inset:self.x0 + self.fw - inset] = 0
        self.mask1 = F.avg_pool2d(m[None, None], 9, 1, 4)[0, 0]
        paste = torch.zeros(self.ph, self.pw, device=device)
        feather = max(2, inset)
        paste[self.y0:self.y0 + self.fh, self.x0:self.x0 + self.fw] = 1
        self.paste = -F.max_pool2d(-paste[None, None], 2 * feather + 1, 1, feather)  # erode
        self.paste = F.avg_pool2d(self.paste, 2 * feather + 1, 1, feather)[0, 0]

        self.proj2 = Projector(mode, gh, canvas_fov, self.pw, self.ph, device, feather=0.03, dtype=torch.float32)
        m2 = self.proj2.mask
        r = max(2, int(0.02 * gw))
        eroded = -F.max_pool2d(-m2, 2 * r + 1, 1, r)
        self.mask2 = F.avg_pool2d(1 - eroded, 5, 1, 2).clamp(0, 1)[0, 0]
        self.prev1 = self.prev2 = None
        self.prev_thumb = None
        self.prev_dark = True

    def _ambient_plane(self, f: torch.Tensor) -> torch.Tensor:
        from .canvas import Geometry, ambient
        g = Geometry(self.pw, self.ph, self.fw, self.fh, self.x0, self.y0)
        d = torch.zeros(self.fh, self.fw, device=self.dev)
        c, _ = ambient(f, d, g, g.frame_mask(self.dev, 1, torch.float32))
        return c

    def reset(self):
        self.prev1 = self.prev2 = None
        self.prev_thumb = None

    def step(self, gen, frame_lo: torch.Tensor, prompt: str, negative: str, seed: int, strength: float,
             change_thr: float = 0.15, dark_thr: float = 0.06) -> torch.Tensor:
        """frame_lo (3,h,w) [0,1] em qualquer tamanho -> equiretangular (3,gh,gw)."""
        f = F.interpolate(frame_lo[None].float(), size=(self.fh, self.fw), mode="area")[0].clamp(0, 1)
        thumb = F.interpolate(f.mean(0, keepdim=True)[None], size=(18, 32), mode="area")[0, 0]
        dark = thumb.mean().item() < dark_thr
        changed = self.prev_thumb is None or (thumb - self.prev_thumb).abs().mean().item() > change_thr
        fresh = changed or self.prev_dark or self.prev1 is None
        self.prev_thumb, self.prev_dark = thumb, dark

        if dark:  # frame quase preto: periferia escura, sem gerador; o proximo recomeca do zero
            plane = self._ambient_plane(f)
            self.prev1 = self.prev2 = None
            return self.proj2(plane[None])[0]

        s = 1.0 if fresh else strength
        # 1) plano largo
        if fresh:
            init1 = self._ambient_plane(f)
        else:
            init1 = self.prev1.clone()
            sl = (slice(None), slice(self.y0, self.y0 + self.fh), slice(self.x0, self.x0 + self.fw))
            init1[sl] = f
        out1 = from_pil(gen.fill(to_pil(init1), to_pil(self.mask1), self.pw, self.ph, prompt, negative, seed, s),
                        self.dev)
        sl = (slice(None), slice(self.y0, self.y0 + self.fh), slice(self.x0, self.x0 + self.fw))
        plane = out1.clone()
        plane[sl] = f
        plane = plane * self.paste + out1 * (1 - self.paste)   # frame original com costura suave
        self.prev1 = plane

        # 2) esfera: preenche o que o plano nao cobre
        init2 = self.proj2(plane[None])[0] if fresh or self.prev2 is None else \
            self.proj2(plane[None], bg=self.prev2[None])[0]
        out2 = from_pil(gen.fill(to_pil(init2), to_pil(self.mask2), self.gw, self.gh, prompt, negative,
                                 seed + 7, s), self.dev)
        eq = self.proj2(plane[None], bg=out2[None])[0]      # onde o plano existe, ele vence (mais nitido)
        self.prev2 = eq
        return eq
