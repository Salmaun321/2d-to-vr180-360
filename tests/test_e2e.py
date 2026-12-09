"""Ponta a ponta na CPU com um VDA falso (profundidade = brilho) e libx265. Precisa do ffmpeg."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from vrconv import pipeline
from vrconv.config import parse
from vrconv.video_io import probe

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="sem ffmpeg")


class FakeVDA:
    def __init__(self, *a, **k):
        pass

    def infer(self, frames, fps):
        return frames.mean(-1).astype(np.float32) / 255


@pytest.mark.parametrize("mode,rate", [("180", 12), ("360", 12), ("180", 60)])
def test_end_to_end(tmp_path, monkeypatch, mode, rate):
    src = str(tmp_path / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}:duration=2",
                    "-f", "lavfi", "-i", "sine=duration=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    src], check=True)
    monkeypatch.setattr(pipeline, "VDA", FakeVDA)
    out = str(tmp_path / f"out_{mode}.mp4")
    cfg = parse([src, "-o", out, "--mode", mode, "--eye-res", "256", "--no-hwaccel", "--codec", "libx265",
                 "--depth-width", "64", "--depth-infer-width", "160", "--depth-chunk", "8", "--depth-overlap", "2",
                 "--src-fov", "90"])
    assert pipeline.Converter(cfg).run() == 0
    info = probe(out)
    assert (info.w, info.h) == ((512, 256) if mode == "180" else (512, 512))
    assert info.has_audio
    depth = np.load(os.path.join(os.path.splitext(out)[0] + ".vrcache", "depth.npy"), mmap_mode="r")
    assert len(depth) == (2 * rate if rate <= 30 else 2 * rate // 2)   # 60 fps -> profundidade a 30
    assert probe_frames(out) == 2 * rate
    sd = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data",
                         "-of", "compact", out], capture_output=True, text=True).stdout
    assert ("side by side" if mode == "180" else "top and bottom") in sd and "equirectangular" in sd


def probe_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_frames", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


def test_end_to_end_flux_backend(tmp_path, monkeypatch):
    """--outpaint flux com um gerador falso que pinta de vermelho a area mascarada:
    a periferia do VR180 inteira (nao so uma borda) tem que vir do gerador."""
    from PIL import Image
    from vrconv import outpaint

    calls = []

    class FakeFlux:
        def __init__(self, *a, **k):
            pass

        def fill(self, img, mask, w, h, prompt, negative, seed, strength):
            assert img.size == (w, h) == mask.size and w % 16 == 0
            calls.append(strength)
            a = np.asarray(img).astype(np.float32)
            m = np.asarray(mask).astype(np.float32)[..., None] / 255
            red = np.zeros_like(a); red[..., 0] = 255
            return Image.fromarray((a * (1 - m) + red * m).astype(np.uint8))

        def unload(self):
            pass

    src = str(tmp_path / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=12:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", src], check=True)
    monkeypatch.setattr(pipeline, "VDA", FakeVDA)
    monkeypatch.setattr(outpaint, "FluxOutpainter", FakeFlux)
    out = str(tmp_path / "out.mp4")
    class FakeFov:      # FOV "estimado" de 80 graus, sem baixar o MoGe-2
        def __init__(self, *a, **k):
            pass

        def __call__(self, frame):
            return 80.0

        def unload(self):
            pass

    from vrconv import fov
    monkeypatch.setattr(fov, "FovEstimator", FakeFov)
    cfg = parse([src, "-o", out, "--eye-res", "256", "--no-hwaccel", "--codec", "libx265", "--outpaint", "flux",
                 "--outpaint-mp", "0.05", "--depth-width", "64", "--depth-infer-width", "160", "--cq", "10"])
    assert pipeline.Converter(cfg).run() == 0
    assert json.load(open(tmp_path / "out.vrcache" / "fov.json"))["fov"] == [80.0]
    assert len(calls) == 24                         # 12 fps <= 30: periferia gerada em todo frame
    assert calls[0] == 1.0 and any(s < 1.0 for s in calls[1:])   # 1o do zero, depois img2img
    png = str(tmp_path / "f.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-vf", "select=eq(n\\,12)", "-frames:v", "1", png],
                   check=True)
    f = np.asarray(Image.open(png).convert("RGB")).astype(int)   # 512x256, olho esquerdo = 0..255
    for y, x in [(128, 15), (128, 240), (15, 128), (240, 128), (30, 30)]:   # laterais a 80 graus, polos, canto
        r, gg, b = f[y, x]
        assert r > 150 and gg < 90 and b < 90, (y, x, f[y, x])
    assert abs(f[128, 128] - [255, 0, 0]).sum() > 100      # centro e o video, nao o vermelho
