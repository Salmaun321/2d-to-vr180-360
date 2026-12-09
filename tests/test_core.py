"""Testes na CPU (rodam no CI sem GPU)."""
import numpy as np
import torch

from vrconv import canvas as cv
from vrconv.depth import SceneDepthWriter, guided_upsample
from vrconv.projection import Projector, compose
from vrconv.scenes import detect
from vrconv.stereo import render_stereo
from vrconv.video_io import rgb_to_yuv420


def test_stereo_flat_is_identity():
    img = torch.rand(3, 32, 64)
    out = render_stereo(img, torch.zeros(32, 64), 20, 0.0)
    assert (out - img).abs().max() < 1e-5


def test_stereo_near_object_shifts_opposite_and_fills_background():
    h, w = 40, 100
    d = torch.zeros(h, w); d[10:30, 40:60] = 1
    img = torch.zeros(3, h, w); img[:, 10:30, 40:60] = 1
    out = render_stereo(img, d, 20, 0.0)
    L = (out[0, 0, 20] > 0.5).nonzero().flatten()
    R = (out[1, 0, 20] > 0.5).nonzero().flatten()
    assert L[0] == 50 and R[0] == 30            # paralaxe cruzada: +10 / -10 px
    assert out[0, 0, 20, 40:50].max() < 0.1     # oclusao preenchida com o fundo, nao com o objeto


def test_stereo_swap():
    d = torch.zeros(20, 60); d[5:15, 20:40] = 1
    img = torch.zeros(3, 20, 60); img[:, 5:15, 20:40] = 1
    a = render_stereo(img, d, 10)
    b = render_stereo(img, d, 10, swap=True)
    assert torch.allclose(a[0], b[1]) and torch.allclose(a[1], b[0])


def test_geometry_and_projection_center():
    g = cv.Geometry.build(1920, 1080, 90, 130, 512, "180")
    assert g.fw < g.cw and g.fh < g.ch and g.cw % 2 == 0
    p = Projector("180", 512, 130, g.cw, g.ch, "cpu", dtype=torch.float32)
    eyes = torch.zeros(2, 3, g.ch, g.cw)
    eyes[:, :, g.ch // 2 - 2:g.ch // 2 + 2, g.cw // 2 - 2:g.cw // 2 + 2] = 1
    eq = p(eyes)
    assert eq.shape == (2, 3, 512, 512)
    assert eq[0, 0, 256, 256] > 0.5              # centro do canvas -> centro do equiretangular
    assert eq[0, 0, 0, 0] < 0.05                 # canto (fora do canvas) escuro
    assert compose(eq, "180").shape == (3, 512, 1024)


def test_projection_360_shape():
    p = Projector("360", 128, 130, 400, 300, "cpu", dtype=torch.float32)
    eq = p(torch.rand(2, 3, 300, 400))
    assert eq.shape == (2, 3, 128, 256)
    assert compose(eq, "360").shape == (3, 256, 256)


def test_ambient_keeps_frame_and_extends():
    g = cv.Geometry.build(320, 180, 90, 130, 256, "180")
    m = g.frame_mask("cpu", 4, torch.float32)
    f = torch.rand(3, g.fh, g.fw)
    d = torch.rand(g.fh, g.fw)
    c, cd = cv.ambient(f, d, g, m)
    assert c.shape == (3, g.ch, g.cw) and cd.shape == (g.ch, g.cw)
    inner = c[:, g.y0 + 8:g.y0 + g.fh - 8, g.x0 + 8:g.x0 + g.fw - 8]
    assert torch.allclose(inner, f[:, 8:-8, 8:-8])
    assert c[:, 0, 0].sum() > 0                  # periferia nao e preta


def test_align_disp_recovers_affine():
    g = cv.Geometry.build(320, 180, 90, 130, 256, "180")
    bg = torch.rand(g.ch, g.cw) * 0.5
    fd = (bg[g.y0:g.y0 + g.fh, g.x0:g.x0 + g.fw] * 1.5 + 0.1).clamp(0, 1)
    out = cv.align_disp(bg, fd, g)
    assert (out[g.y0:g.y0 + g.fh, g.x0:g.x0 + g.fw] - fd).abs().mean() < 1e-3


def test_guided_upsample_preserves_edges():
    lo = torch.zeros(8, 16); lo[:, 8:] = 1
    guide = torch.zeros(3, 64, 128); guide[:, :, 64:] = 1
    hi = guided_upsample(lo, guide, (64, 128))
    assert hi[:, :60].max() < 0.1 and hi[:, 68:].min() > 0.9


def test_yuv_sizes():
    rgb = torch.rand(3, 16, 32)
    assert rgb_to_yuv420(rgb, False).numel() == 16 * 32 * 3 // 2
    assert rgb_to_yuv420(rgb, True).numel() == 16 * 32 * 3          # 2 bytes por amostra
    white = rgb_to_yuv420(torch.ones(3, 2, 2), True).view(torch.int16).to(torch.int32) & 0xFFFF
    assert white[0] == 940 << 6


def test_scene_detect():
    a = np.zeros((36, 64, 1), np.uint8)
    b = np.full((36, 64, 1), 255, np.uint8)
    frames = [a] * 20 + [b] * 20 + [a] * 5   # o corte so exige a cena ANTERIOR >= min_len
    sc, n = detect(frames, min_len=12)
    assert n == 45 and sc == [(0, 20), (20, 40), (40, 45)]


class _FakeVDA:
    def infer(self, frames, fps):
        return frames[..., 0].astype(np.float32) / 255 * 3 + 1


def test_scene_depth_writer_chunks_and_scenes():
    n = 50
    out = np.zeros((n, 4, 8), np.float16)
    frames = [np.full((4, 8, 3), i * 4, np.uint8) for i in range(n)]
    wr = SceneDepthWriter(_FakeVDA(), out, [(0, 30), (30, 50)], 24, chunk=12, overlap=4)
    for f in frames:
        wr.push(f)
    wr.close()
    expect = np.array([i * 4 / 255 * 3 + 1 for i in range(n)])
    assert np.abs(out[:, 0, 0] - expect).max() < 0.02


def test_sphere_chain_skips_dark_frames_and_resets():
    from PIL import Image
    from vrconv.sphere import SphereChain, SphereGen

    calls = []

    class Gen:
        def fill(self, img, mask, w, h, prompt, negative, seed, strength):
            calls.append(strength)
            return Image.new("RGB", (w, h), (200, 30, 30))

    sg = SphereGen("180", 128, 128, 90, 64, 36, "cpu")
    ch = SphereChain(sg)
    black = torch.zeros(3, 36, 64)
    scene = torch.rand(3, 36, 64) * 0.5 + 0.3
    other = torch.full((3, 36, 64), 0.95)
    eq = ch.step(Gen(), black, "", "", 0, 0.5)            # inicio preto: nada vai para o gerador
    assert calls == [] and eq.shape == (3, 128, 128)
    ch.step(Gen(), scene, "", "", 0, 0.5)                 # depois do preto: do zero
    eq = ch.step(Gen(), scene, "", "", 0, 0.5)            # mesma cena: img2img
    ch.step(Gen(), other, "", "", 0, 0.5)                 # mudou muito: do zero
    assert calls == [1.0, 0.5, 1.0]
    assert eq[0, 64, 5] > 0.7 and eq[1, 64, 5] < 0.2      # periferia veio do gerador (vermelho)


def test_fov_helpers():
    from vrconv.fov import sample_indices, scene_fov
    idx = sample_indices(100, 200)
    assert len(idx) == 5 and idx[0] >= 110 and idx[-1] <= 189
    assert sample_indices(5, 6) == [5]
    assert scene_fov([50, 60, 200, float("nan")], 90, 40, 120) == 60   # mediana, sem NaN
    assert scene_fov([20, 25], 90, 40, 120) == 40                      # limite inferior
    assert scene_fov([], 90, 40, 120) == 90                            # sem estimativa: padrao


def test_fov_arg():
    from vrconv.config import parse
    assert parse(["x.mp4"]).src_fov == 0.0
    assert parse(["x.mp4", "--src-fov", "auto"]).src_fov == 0.0
    assert parse(["x.mp4", "--src-fov", "70"]).src_fov == 70.0
