"""DIBR (depth image based rendering) em PyTorch.

Porte vetorizado dos kernels kWarp/kFill do depth3d (server/src/kernels.cu):
- warp com z-buffer: chave int64 = profundidade (16 bits, mais perto vence) | deslocamento (float);
- a cor NAO e gravada no warp: o preenchimento amostra a imagem na posicao fracionaria exata;
- pixel de fundo colado num buraco usa a cor ~2,5 px para dentro do fundo (sem contorno escuro);
- oclusoes sao preenchidas sempre pelo lado do FUNDO, com desfoque vertical crescente (sem espelho).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_LOW = 0xFFFFFFFF


def _float_bits(s: torch.Tensor) -> torch.Tensor:
    return s.float().contiguous().view(torch.int32).to(torch.int64) & _LOW


def _bits_float(k: torch.Tensor) -> torch.Tensor:
    low = k & _LOW
    low = torch.where(low >= 2**31, low - 2**32, low)
    return low.to(torch.int32).view(torch.float32)


def _sample(img: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    """img (B,C,H,W); sx, sy (B,H,W) em pixels -> (B,C,H,W), bilinear, borda repetida."""
    _, _, h, w = img.shape
    grid = torch.stack(((sx + 0.5) / w * 2 - 1, (sy + 0.5) / h * 2 - 1), dim=-1)
    return F.grid_sample(img, grid.to(img.dtype), mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def render_stereo(img: torch.Tensor, disp: torch.Tensor, max_disp: float, conv: float = 0.0,
                  swap: bool = False, edge_shift: float = 2.5) -> torch.Tensor:
    """Gera o par estereo.

    img:  (3,H,W) float em [0,1]
    disp: (H,W) disparidade normalizada em [0,1] (1 = mais perto)
    max_disp: paralaxe maxima em pixels (entre os dois olhos)
    conv: disparidade que fica no plano zero. Em VR use 0 (fundo no infinito).
    Retorna (2,3,H,W): [olho esquerdo, olho direito].
    """
    _, h, w = img.shape
    dev = img.device
    d = disp.float().clamp(0, 1)
    sign = -1.0 if swap else 1.0
    s = 0.5 * max_disp * (d - conv) * sign                       # (H,W)
    key = ((d * 65535).round().to(torch.int64) + 1) << 32 | _float_bits(s)

    x = torch.arange(w, device=dev).view(1, w).expand(h, w)
    y = torch.arange(h, device=dev).view(h, 1).expand(h, w)
    buf = torch.zeros(2, h * w, dtype=torch.int64, device=dev)
    for e, xt in enumerate(((x + s).round().long(), (x - s).round().long())):
        ok = (xt >= 0) & (xt < w)
        buf[e].scatter_reduce_(0, (y * w + xt)[ok], key[ok], reduce="amax")
    k = buf.view(2, h, w)

    valid = k > 0
    dk = k >> 32
    sk = _bits_float(k)
    eye = torch.tensor([-1.0, 1.0], device=dev).view(2, 1, 1)    # esquerdo: x - s ; direito: x + s
    xf = x.float().unsqueeze(0)
    max_s = int(abs(max_disp) * 0.5 * max(1.0, 1.0 - conv)) + 4

    # vizinho valido mais proximo a esquerda (L) e a direita (R)
    xi = x.unsqueeze(0).expand(2, h, w)
    L = torch.cummax(torch.where(valid, xi, torch.full_like(xi, -1)), dim=-1).values
    R = torch.where(valid, xi, torch.full_like(xi, w)).flip(-1)
    R = torch.cummin(R, dim=-1).values.flip(-1)

    def at(t, idx):
        return torch.gather(t, -1, idx.clamp(0, w - 1))

    # --- pixels validos ---
    sx = xf + eye * sk
    # buraco a ate 2 px: hd = +1 (buraco a direita) / -1 (a esquerda), mesma ordem do kernel
    hole = ~valid
    def sh(t, o):  # t deslocado: valor em x+o (fora = False)
        out = torch.zeros_like(t)
        if o > 0:
            out[..., :-o] = t[..., o:]
        else:
            out[..., -o:] = t[..., :o]
        return out
    hd = torch.zeros_like(dk)
    for o in (2, -2, 1, -1):  # aplicado do mais fraco ao mais forte
        hd = torch.where(sh(hole, o), torch.full_like(hd, 1 if o > 0 else -1), hd)
    Rn = torch.cat((R[..., 1:], torch.full_like(R[..., :1], w)), -1)     # 1o valido > x
    Ln = torch.cat((torch.full_like(L[..., :1], -1), L[..., :-1]), -1)   # 1o valido < x
    oi = torch.where(hd > 0, Rn, Ln)
    o_ok = (oi >= 0) & (oi < w) & ((oi - xi).abs() <= max_s + 3)
    ko = torch.where(o_ok, at(dk, oi), torch.zeros_like(dk))
    is_bg = valid & (hd != 0) & ((ko == 0) | (ko > dk))
    sx = torch.where(is_bg, sx - hd.float() * edge_shift, sx)

    # --- oclusoes: lado do fundo ---
    l_ok = (L >= 0) & (xi - L <= max_s)
    r_ok = (R < w) & (R - xi <= max_s)
    dl = torch.where(l_ok, at(dk, L), torch.full_like(dk, 2**40))
    dr = torch.where(r_ok, at(dk, R), torch.full_like(dk, 2**40))
    use_l = l_ok & (~r_ok | (dl < dr))
    use_r = r_ok & ~use_l
    xb = torch.where(use_l, L, torch.where(use_r, R, xi))
    found = use_l | use_r
    away = torch.where(xb < xi, -1.0, 1.0)
    sx_h = xb.float() + eye * at(sk, xb) + away * edge_shift
    sx_h = torch.where(found, sx_h, xf.expand_as(sx_h))
    dist = (xb - xi).abs().float()

    fill = hole
    sx = torch.where(fill, sx_h, sx)
    rad = torch.where(fill, 1.0 + dist * 0.4, torch.zeros_like(dist))

    src = img.unsqueeze(0).expand(2, -1, -1, -1)
    yf = y.float().unsqueeze(0).expand(2, h, w)
    acc = 0
    wsum = 0.0
    for j in (-2, -1, 0, 1, 2):
        wt = 3.0 - abs(j)
        acc = acc + wt * _sample(src, sx, yf + j * rad)
        wsum += wt
    return (acc / wsum).clamp(0, 1)
