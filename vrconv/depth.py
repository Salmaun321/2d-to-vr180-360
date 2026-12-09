"""Profundidade com Video Depth Anything, por cena, em blocos com sobreposicao.

O VDA ja e temporalmente consistente dentro de cada bloco. Entre blocos da mesma cena,
o bloco novo e alinhado (escala + deslocamento) ao anterior nos frames sobrepostos.
Nos cortes de cena o alinhamento recomeca: profundidade de uma cena nao vaza para a outra.

Saida: cache .npy (memmap) float16 (N, dh, dw) com a disparidade relativa crua.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def _sdpa_attention(self, x, attn_bias=None):
    """Atencao do DINOv2 via scaled_dot_product_attention (Flash/mem-efficient do PyTorch).
    Sem xFormers, o VDA monta a matriz de atencao inteira (32 frames x 16 cabecas x ~2400^2):
    ~6 GB por camada, estoura a VRAM e o Windows passa a usar a RAM pelo PCIe (~50x mais lento)."""
    assert attn_bias is None
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))


def _patch_vda():
    import logging
    logging.getLogger("dinov2").setLevel(logging.ERROR)  # "xFormers not available"
    from video_depth_anything.dinov2_layers import attention as att
    import video_depth_anything.video_depth as vd
    if not getattr(att, "XFORMERS_AVAILABLE", False):
        att.Attention.forward = _sdpa_attention
        att.MemEffAttention.forward = _sdpa_attention
    vd.tqdm = lambda it, *a, **k: it  # esconde a barra interna do VDA


class VDA:
    def __init__(self, repo: str, encoder: str = "vitl", ckpt: str | None = None,
                 input_size: int = 518, device: str = "cuda", fp32: bool = False, trt: bool = True):
        repo = os.path.abspath(repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        try:
            import contextlib
            import io
            import logging
            logging.getLogger("dinov2").setLevel(logging.ERROR)
            with contextlib.redirect_stdout(io.StringIO()):  # o VDA faz print("xFormers not available")
                from video_depth_anything.video_depth import VideoDepthAnything
            _patch_vda()
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] in ("video_depth_anything", "utils"):
                raise SystemExit(f"Nao achei o Video-Depth-Anything em '{repo}'. Rode install.bat. ({e})")
            raise SystemExit(f"Falta o pacote Python '{e.name}'. Rode: .venv\\Scripts\\pip install {e.name}")
        ckpt = ckpt or os.path.join(repo, "checkpoints", f"video_depth_anything_{encoder}.pth")
        if not os.path.isfile(ckpt):
            raise SystemExit(f"Checkpoint nao encontrado: {ckpt}")
        self.model = VideoDepthAnything(**CONFIGS[encoder])
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        self.model = self.model.to(device).eval()
        if trt and device == "cuda":
            from . import trt_vda
            if trt_vda.available():
                import tensorrt
                tag = f"{encoder}_trt{tensorrt.__version__.split('.')[0]}{tensorrt.__version__.split('.')[1]}_v2"
                trt_vda.attach(self.model, os.path.join(os.path.dirname(repo), "engines"), tag)
            else:
                print("      (TensorRT nao instalado: profundidade em PyTorch)")
        self.device, self.input_size, self.fp32 = device, input_size, fp32

    @torch.no_grad()
    def infer(self, frames: np.ndarray, fps: float) -> np.ndarray:
        """frames (N,H,W,3) uint8 RGB -> (N,H,W) float32 disparidade relativa."""
        n = len(frames)
        if n < 4:  # o modelo trabalha em janelas; clipes muito curtos sao repetidos
            frames = np.concatenate([frames] * (4 // n + 1))[: max(4, n)]
        with np.errstate(invalid="ignore", divide="ignore"):
            d, _ = self.model.infer_video_depth(frames, fps, input_size=self.input_size,
                                                device=self.device, fp32=self.fp32)
        return _finite(np.asarray(d, dtype=np.float32)[:n])


def _finite(d: np.ndarray) -> np.ndarray:
    """Troca NaN/inf (frame a frame) pela mediana valida do frame, ou do bloco se o frame todo estiver ruim."""
    bad = ~np.isfinite(d)
    if not bad.any():
        return d
    good = d[~bad]
    fill = float(np.median(good)) if good.size else 0.0
    for i in range(len(d)):
        b = bad[i]
        if b.any():
            ok = d[i][~b]
            d[i][b] = float(np.median(ok)) if ok.size > 0.5 * b.size else fill
    return d


def fit_affine(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    s = src[..., ::4, ::4].reshape(-1).astype(np.float64)
    t = dst[..., ::4, ::4].reshape(-1).astype(np.float64)
    A = np.stack((s, np.ones_like(s)), 1)
    (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
    if not np.isfinite(a) or a <= 0:
        return 1.0, 0.0
    return float(a), float(b)


class SceneDepthWriter:
    """Recebe os frames em ordem, gera a profundidade por cena e grava no memmap."""

    def __init__(self, vda: VDA, out: np.memmap, scenes: list[tuple[int, int]], fps: float,
                 chunk: int = 96, overlap: int = 16):
        self.vda, self.out, self.fps = vda, out, fps
        self.starts = {s for s, _ in scenes}
        self.chunk, self.overlap = chunk, overlap
        self.buf: list[np.ndarray] = []
        self.buf_start = 0
        self.prev_tail: np.ndarray | None = None   # depth dos ultimos `overlap` frames gravados
        self.idx = 0

    def _flush(self, final_of_scene: bool):
        if not self.buf:
            return
        frames = np.stack(self.buf)
        d = self.vda.infer(frames, self.fps)
        dh, dw = self.out.shape[1:]
        if d.shape[1:] != (dh, dw):
            d = F.interpolate(torch.from_numpy(d)[:, None], size=(dh, dw), mode="area")[:, 0].numpy()
        start = self.buf_start
        ov = 0
        if self.prev_tail is not None:
            ov = len(self.prev_tail)
            a, b = fit_affine(d[:ov], self.prev_tail)
            d = d * a + b
            w = np.linspace(0, 1, ov + 2, dtype=np.float32)[1:-1].reshape(-1, 1, 1)
            self.out[start:start + ov] = (self.prev_tail * (1 - w) + d[:ov] * w).astype(np.float16)
        self.out[start + ov:start + len(d)] = d[ov:].astype(np.float16)
        if final_of_scene:
            self.buf, self.prev_tail = [], None
            self.buf_start = start + len(d)
        else:
            keep = self.overlap
            self.prev_tail = d[-keep:].copy()
            self.buf = self.buf[-keep:]
            self.buf_start = start + len(d) - keep

    def push(self, frame: np.ndarray):
        if self.idx in self.starts and self.idx > 0:
            self._flush(final_of_scene=True)
            self.buf_start = self.idx
        self.buf.append(frame)
        self.idx += 1
        if len(self.buf) >= self.chunk:
            self._flush(final_of_scene=False)

    def close(self):
        self._flush(final_of_scene=True)
        if hasattr(self.out, "flush"):
            self.out.flush()


def scene_ranges(raw: np.memmap, scenes, lo: float = 2.0, hi: float = 98.0) -> list[tuple[float, float]]:
    """Percentis por cena (amostrados): a normalizacao fica fixa dentro da cena, sem 'respirar'."""
    res = []
    for s, e in scenes:
        idx = np.linspace(s, e - 1, num=min(24, e - s)).astype(int)
        v = np.asarray(raw[idx], dtype=np.float32)[:, ::2, ::2]
        a, b = np.nanpercentile(v, [lo, hi])
        res.append((float(a), float(max(b, a + 1e-6))))
    return res


@torch.no_grad()
def guided_upsample(lo: torch.Tensor, guide: torch.Tensor, out_hw, sigma_c: float = 0.08) -> torch.Tensor:
    """Upsample guiado pela cor (porte do kUpsample do depth3d): vizinhanca 4x4 da baixa resolucao,
    pesos espacial (sigma 1 px baixa-res) x cor (sigma 0.08).
    lo (lh,lw) float; guide (3,H,W) imagem na resolucao de saida -> (H,W)."""
    lh, lw = lo.shape
    h, w = out_hw
    dev = lo.device
    g_hi = guide.float() if guide.shape[1:] == (h, w) else \
        F.interpolate(guide[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0]
    g_lo = F.interpolate(g_hi[None], size=(lh, lw), mode="area")[0]
    fy = (torch.arange(h, device=dev).float() + 0.5) * lh / h - 0.5
    fx = (torch.arange(w, device=dev).float() + 0.5) * lw / w - 0.5
    iy, ix = fy.floor().long(), fx.floor().long()
    inv = 1.0 / (2 * sigma_c * sigma_c)
    lo_f = lo.float().reshape(-1)
    g_lo_f = g_lo.reshape(3, -1)
    s = torch.zeros(h, w, device=dev)
    ws = torch.zeros(h, w, device=dev)
    for j in range(-1, 3):
        py = (iy + j).clamp(0, lh - 1)
        dy = (py.float() - fy).view(-1, 1)
        for i in range(-1, 3):
            px = (ix + i).clamp(0, lw - 1)
            dx = (px.float() - fx).view(1, -1)
            idx = py.view(-1, 1) * lw + px.view(1, -1)
            wsp = torch.exp(-(dx * dx + dy * dy) * 0.5)
            c = g_lo_f[:, idx] - g_hi
            wr = torch.exp(-(c * c).sum(0) * inv)
            wt = wsp * wr + 1e-6
            s += wt * lo_f[idx]
            ws += wt
    return s / ws
