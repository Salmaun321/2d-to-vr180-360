"""Deteccao de cortes de cena em miniaturas 64x36 cinza (rapido, sem dependencias)."""
from __future__ import annotations

import numpy as np


def detect(thumbs, threshold: float = 0.35, min_len: int = 12) -> tuple[list[tuple[int, int]], int]:
    """thumbs: iteravel de (36,64,1) uint8. Retorna ([(inicio, fim)], total_de_frames).

    Corte = diferenca grande no histograma E na imagem ao mesmo tempo (evita cortes falsos
    em flashes e movimentos rapidos)."""
    cuts = [0]
    prev_h = prev_i = None
    n = 0
    for f in thumbs:
        img = f[..., 0].astype(np.float32) / 255.0
        hist = np.histogram(img, bins=32, range=(0, 1))[0].astype(np.float32)
        hist /= hist.sum()
        if prev_h is not None:
            dh = 0.5 * np.abs(hist - prev_h).sum()
            di = np.abs(img - prev_i).mean() * 4
            if min(dh, 1.0) * 0.5 + min(di, 1.0) * 0.5 > threshold and n - cuts[-1] >= min_len:
                cuts.append(n)
        prev_h, prev_i = hist, img
        n += 1
    edges = cuts + [n]
    return [(edges[i], edges[i + 1]) for i in range(len(cuts)) if edges[i + 1] > edges[i]], n
