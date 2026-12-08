"""Leitura e escrita de video via ffmpeg (NVDEC na entrada, NVENC na saida).

O frame final sai ja em YUV (convertido na GPU) para o pipe nao virar gargalo:
um SBS 5760x2880 em RGB tem 50 MB; em yuv420p tem 25 MB.
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F


def need(tool: str) -> str:
    p = shutil.which(tool)
    if not p:
        raise SystemExit(f"'{tool}' nao encontrado no PATH. Instale o ffmpeg (ex.: winget install Gyan.FFmpeg).")
    return p


@dataclass
class VideoInfo:
    w: int
    h: int
    fps: Fraction
    frames: int | None
    has_audio: bool


def probe(path: str) -> VideoInfo:
    out = subprocess.run([need("ffprobe"), "-v", "error", "-show_streams", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"]
    v = next(s for s in st if s["codec_type"] == "video")
    fps = Fraction(v.get("avg_frame_rate") or v["r_frame_rate"])
    if fps == 0:
        fps = Fraction(v["r_frame_rate"])
    n = int(v["nb_frames"]) if v.get("nb_frames", "").isdigit() else None
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []):
        rot = int(sd.get("rotation", 0) or 0)
    if abs(rot) == 90:
        w, h = h, w
    return VideoInfo(w, h, fps, n, any(s["codec_type"] == "audio" for s in st))


class Reader:
    """Frames RGB uint8 (H,W,3) em uma thread de leitura com fila."""

    def __init__(self, path: str, w: int, h: int, fps: Fraction, hwaccel: bool = True,
                 gray: bool = False, prefetch: int = 8, limit: int = 0, every: int = 1):
        self.w, self.h = w, h
        self.c = 1 if gray else 3
        cmd = [need("ffmpeg"), "-v", "error", "-nostdin"]
        if hwaccel:
            cmd += ["-hwaccel", "cuda"]
        vf = f"fps={fps.numerator}/{fps.denominator}"
        if every > 1:  # so 1 a cada N frames (ex.: profundidade a 30 fps num video de 60)
            vf += f",select=not(mod(n\\,{every}))"
            limit = -(-limit // every) if limit else 0
        vf += f",scale={w}:{h}:flags=area"
        cmd += ["-i", path, "-map", "0:v:0", "-vf", vf, "-f", "rawvideo",
                "-pix_fmt", "gray" if gray else "rgb24"]
        if every > 1:
            cmd += ["-fps_mode", "passthrough"]
        if limit:
            cmd += ["-frames:v", str(limit)]
        cmd.append("-")
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * self.c * 4)
        self.q: queue.Queue = queue.Queue(prefetch)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        n = self.w * self.h * self.c
        while True:
            b = self.p.stdout.read(n)
            if len(b) < n:
                break
            self.q.put(np.frombuffer(b, np.uint8).reshape(self.h, self.w, self.c))
        self.q.put(None)

    def __iter__(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            yield f
        self.p.wait()


@torch.no_grad()
def rgb_to_yuv420(rgb: torch.Tensor, ten_bit: bool) -> torch.Tensor:
    """rgb (3,H,W) [0,1] -> bytes na GPU: yuv420p (8 bits) ou p010le (10 bits), BT.709 faixa limitada."""
    r, g, b = rgb.float().clamp(0, 1)
    y = 16 + 219 * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    u = 128 + 224 * (-0.1146 * r - 0.3854 * g + 0.5 * b)
    v = 128 + 224 * (0.5 * r - 0.4542 * g - 0.0458 * b)
    uv = F.avg_pool2d(torch.stack((u, v))[None], 2)[0]
    if not ten_bit:
        return torch.cat((y.round().clamp(0, 255).to(torch.uint8).flatten(),
                          uv.round().clamp(0, 255).to(torch.uint8).flatten()))
    y10 = ((y * 4).round().clamp(0, 1023).to(torch.int32) << 6)
    uv10 = ((uv * 4).round().clamp(0, 1023).to(torch.int32) << 6).permute(1, 2, 0)  # intercalado
    words = torch.cat((y10.flatten(), uv10.flatten()))
    words = torch.where(words >= 32768, words - 65536, words).to(torch.int16)  # mesmos bits do uint16
    return words.view(torch.uint8)


class Writer:
    """Pipe para o ffmpeg com hevc_nvenc. Copia o audio do arquivo original."""

    def __init__(self, path: str, w: int, h: int, fps: Fraction, src: str | None, ten_bit: bool,
                 cq: int, preset: str, maxrate_mbps: int, mode: str, codec: str = "hevc_nvenc", prefetch: int = 4,
                 duration: float = 0.0):
        pix = "p010le" if ten_bit else "yuv420p"
        cmd = [need("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix,
               "-s", f"{w}x{h}", "-r", f"{fps.numerator}/{fps.denominator}", "-i", "-"]
        if src:
            if duration:  # preview: corta o audio no tamanho do video
                cmd += ["-t", f"{duration:.3f}"]
            cmd += ["-i", src, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        if codec == "hevc_nvenc":
            cmd += ["-c:v", codec, "-preset", preset, "-tune", "hq", "-rc", "vbr", "-cq", str(cq),
                    "-b:v", "0", "-maxrate", f"{maxrate_mbps}M", "-bufsize", f"{maxrate_mbps * 2}M",
                    "-profile:v", "main10" if ten_bit else "main"]
        else:  # ex.: libx265 (sem GPU NVIDIA; lento)
            cmd += ["-c:v", codec, "-crf", str(cq), "-preset", "medium"]
        cmd += ["-pix_fmt", pix,
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-color_range", "tv", "-tag:v", "hvc1"]
        if path.lower().endswith(".mkv"):
            cmd += ["-metadata:s:v:0", f"stereo_mode={'left_right' if mode == '180' else 'top_bottom'}"]
        else:
            cmd += ["-movflags", "+faststart"]
        cmd.append(path)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(prefetch)
        self.err: Exception | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            b = self.q.get()
            if b is None:
                break
            try:
                self.p.stdin.write(memoryview(b))
            except Exception as e:  # ffmpeg morreu: guarda o erro e drena a fila
                self.err = e
        self.p.stdin.close()

    def write(self, gpu_bytes: torch.Tensor):
        if self.err:
            raise RuntimeError(f"ffmpeg (encoder) falhou: {self.err}")
        self.q.put(gpu_bytes.cpu().numpy())

    def close(self) -> int:
        self.q.put(None)
        self.t.join()
        return self.p.wait()
