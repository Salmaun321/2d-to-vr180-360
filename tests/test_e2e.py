"""Ponta a ponta na CPU com um VDA falso (profundidade = brilho) e libx265. Precisa do ffmpeg."""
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


@pytest.mark.parametrize("mode", ["180", "360"])
def test_end_to_end(tmp_path, monkeypatch, mode):
    src = str(tmp_path / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=12:duration=2",
                    "-f", "lavfi", "-i", "sine=duration=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    src], check=True)
    monkeypatch.setattr(pipeline, "VDA", FakeVDA)
    out = str(tmp_path / f"out_{mode}.mp4")
    cfg = parse([src, "-o", out, "--mode", mode, "--eye-res", "256", "--no-hwaccel", "--codec", "libx265",
                 "--depth-width", "64", "--depth-infer-width", "160", "--depth-chunk", "8", "--depth-overlap", "2"])
    assert pipeline.Converter(cfg).run() == 0
    info = probe(out)
    assert (info.w, info.h) == ((512, 256) if mode == "180" else (512, 512))
    assert info.has_audio
    assert os.path.isfile(os.path.join(os.path.splitext(out)[0] + ".vrcache", "depth.npy"))
