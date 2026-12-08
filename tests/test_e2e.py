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


@pytest.mark.parametrize("mode,rate", [("180", 12), ("360", 12), ("180", 60)])
def test_end_to_end(tmp_path, monkeypatch, mode, rate):
    src = str(tmp_path / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}:duration=2",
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
