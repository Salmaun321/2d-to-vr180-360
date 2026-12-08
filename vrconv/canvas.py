"""Monta o canvas ampliado (frame no centro + periferia) e a disparidade correspondente."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Geometry:
    cw: int          # canvas
    ch: int
    fw: int          # area do frame dentro do canvas
    fh: int
    x0: int
    y0: int

    @staticmethod
    def build(src_w: int, src_h: int, src_hfov: float, canvas_hfov: float, eye_res: int,
              mode: str, max_canvas_w: int = 6144) -> "Geometry":
        """Tamanho do canvas pela densidade de pixels que o equiretangular precisa no centro."""
        canvas_hfov = max(canvas_hfov, src_hfov)
        px_per_rad = eye_res / math.pi                       # 180 e 360 tem a mesma densidade
        cw = 2 * px_per_rad * math.tan(math.radians(canvas_hfov) / 2)
        cw = min(cw, max_canvas_w)
        ratio = math.tan(math.radians(src_hfov) / 2) / math.tan(math.radians(canvas_hfov) / 2)
        fw = cw * ratio
        fh = fw * src_h / src_w
        ch = fh / ratio
        ev = lambda v: max(2, int(round(v / 2)) * 2)
        cw, ch, fw, fh = ev(cw), ev(ch), ev(fw), ev(fh)
        return Geometry(cw, ch, fw, fh, (cw - fw) // 2, (ch - fh) // 2)

    def frame_mask(self, device, feather_px: int, dtype=torch.float16) -> torch.Tensor:
        """1 dentro do frame, rampa suave de `feather_px` para dentro das bordas."""
        ys = torch.arange(self.ch, device=device).float()
        xs = torch.arange(self.cw, device=device).float()
        dy = torch.minimum(ys - self.y0, self.y0 + self.fh - 1 - ys)
        dx = torch.minimum(xs - self.x0, self.x0 + self.fw - 1 - xs)
        d = torch.minimum(dy.view(-1, 1), dx.view(1, -1))
        return ((d + 1) / max(feather_px, 1)).clamp(0, 1).to(dtype)


def _blur_small(t: torch.Tensor, size) -> torch.Tensor:
    s = F.interpolate(t, size=size, mode="area")
    return F.avg_pool2d(F.pad(s, (1, 1, 1, 1), mode="replicate"), 3, 1)


@torch.no_grad()
def ambient(frame: torch.Tensor, disp: torch.Tensor, g: Geometry, mask: torch.Tensor,
            bg_push: float = 0.6):
    """Extensao ambiente (sem IA): bordas esticadas e desfocadas, como a extensao do depth3d.

    frame (3,fh,fw), disp (fh,fw) -> canvas (3,ch,cw), cdisp (ch,cw)
    A disparidade da periferia vai sendo empurrada para o fundo (`bg_push`) com a distancia.
    """
    dev, dt = frame.device, frame.dtype
    ys = (torch.arange(g.ch, device=dev).float() - g.y0 + 0.5) / g.fh * 2 - 1
    xs = (torch.arange(g.cw, device=dev).float() - g.x0 + 0.5) / g.fw * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    over = torch.maximum(gx.abs() - 1, gy.abs() - 1).clamp(min=0)       # distancia fora do frame
    grid = torch.stack((gx.clamp(-1, 1), gy.clamp(-1, 1)), -1).unsqueeze(0).to(dt)

    x = torch.cat((frame, disp.unsqueeze(0).to(dt)), 0).unsqueeze(0)
    near = F.grid_sample(_blur_small(x, (g.fh // 16, g.fw // 16)), grid, padding_mode="border",
                         align_corners=False)
    far = F.grid_sample(_blur_small(x, (9, 16)), grid, padding_mode="border", align_corners=False)
    t = (over * 2).clamp(0, 1).to(dt).view(1, 1, g.ch, g.cw)
    per = near * (1 - t) + far * t
    per_d = per[0, 3] * (1 - bg_push * (over * 1.5).clamp(0, 1).to(dt))

    canvas = per[0, :3].clone()
    cdisp = per_d.clone()
    sl = (slice(g.y0, g.y0 + g.fh), slice(g.x0, g.x0 + g.fw))
    m = mask[sl]
    canvas[:, sl[0], sl[1]] = frame * m + canvas[:, sl[0], sl[1]] * (1 - m)
    cdisp[sl] = disp.to(dt) * m + cdisp[sl] * (1 - m)
    return canvas, cdisp


@torch.no_grad()
def with_background(frame: torch.Tensor, disp: torch.Tensor, g: Geometry, mask: torch.Tensor,
                    bg: torch.Tensor, bg_disp: torch.Tensor):
    """Frame colado sobre um fundo gerado (outpaint por cena)."""
    canvas = bg.to(frame.dtype).clone()
    cdisp = bg_disp.to(frame.dtype).clone()
    sl = (slice(g.y0, g.y0 + g.fh), slice(g.x0, g.x0 + g.fw))
    m = mask[sl]
    canvas[:, sl[0], sl[1]] = frame * m + canvas[:, sl[0], sl[1]] * (1 - m)
    cdisp[sl] = disp.to(frame.dtype) * m + cdisp[sl] * (1 - m)
    return canvas, cdisp


@torch.no_grad()
def black(frame: torch.Tensor, disp: torch.Tensor, g: Geometry, mask: torch.Tensor):
    canvas = torch.zeros(3, g.ch, g.cw, device=frame.device, dtype=frame.dtype)
    cdisp = torch.zeros(g.ch, g.cw, device=frame.device, dtype=frame.dtype)
    return with_background(frame, disp, g, mask, canvas, cdisp)


def align_disp(bg_disp: torch.Tensor, frame_disp: torch.Tensor, g: Geometry, ring: int = 24) -> torch.Tensor:
    """Ajusta escala/deslocamento da disparidade do fundo gerado para casar com a do frame
    numa faixa junto a borda do frame (minimos quadrados)."""
    sl = (slice(g.y0, g.y0 + g.fh), slice(g.x0, g.x0 + g.fw))
    a = bg_disp[sl].float()
    b = frame_disp.float()
    sel = torch.ones_like(b, dtype=torch.bool)
    sel[ring:-ring, ring:-ring] = False
    A = torch.stack((a[sel], torch.ones_like(a[sel])), 1)
    sol = torch.linalg.lstsq(A, b[sel].unsqueeze(1)).solution.flatten()
    scale = sol[0].clamp(0.2, 5.0)
    return (bg_disp.float() * scale + sol[1]).clamp(0, 1)
