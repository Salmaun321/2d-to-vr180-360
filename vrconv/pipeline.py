"""Orquestra as passadas. Tudo que e caro fica em cache e e reaproveitado:

1. cenas      -> cache/scenes.json   (miniaturas 64x36, segundos)
2. profundidade -> cache/depth.npy   (Video Depth Anything por cena; a parte mais lenta)
3. fundos SD  -> cache/bg/*.png + *_disp.npy  (so com --outpaint sd; 1 imagem por cena)
4. render     -> canvas -> DIBR -> projecao -> NVENC

Mudou forca 3D, FOV, resolucao ou modo 180/360? So a passada 4 roda de novo.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import canvas as cv
from .config import Config
from .depth import VDA, SceneDepthWriter, guided_upsample, scene_ranges
from .projection import Projector, compose
from .scenes import detect
from .stereo import render_stereo
from .video_io import Reader, Writer, need, probe, rgb_to_yuv420


def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def _load_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save_json(p, obj):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def grab_frame(path: str, t: float, w: int, h: int) -> np.ndarray:
    cmd = [need("ffmpeg"), "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
           "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    b = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(b[: w * h * 3], np.uint8).reshape(h, w, 3)


class Converter:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cpu":
            print(f"AVISO: CUDA indisponivel (torch {torch.__version__}), rodando na CPU (MUITO lento).")
            if "+cpu" in torch.__version__ and os.name == "nt":
                raise SystemExit("O PyTorch instalado e a versao sem CUDA. Rode:\n  .venv\\Scripts\\pip install --force-reinstall "
                                 "torch torchvision --index-url https://download.pytorch.org/whl/cu128")
        else:
            print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
        self.dt = torch.float16 if self.dev == "cuda" else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.info = probe(cfg.input)
        self.cache = cfg.cache or os.path.splitext(cfg.output)[0] + ".vrcache"
        os.makedirs(self.cache, exist_ok=True)
        print(f"Entrada: {self.info.w}x{self.info.h} @ {float(self.info.fps):.3f} fps | cache: {self.cache}")

    # ---------------------------------------------------------------- 1. cenas
    def scenes(self):
        p = os.path.join(self.cache, "scenes.json")
        key = {"src": os.path.abspath(self.cfg.input), "size": os.path.getsize(self.cfg.input),
               "thr": self.cfg.scene_threshold, "limit": self.cfg.max_frames}
        old = _load_json(p)
        if old and old.get("key") == key:
            return [tuple(s) for s in old["scenes"]], old["frames"]
        print("[1/4] Detectando cortes de cena...")
        r = Reader(self.cfg.input, 64, 36, self.info.fps, hwaccel=self.cfg.hwaccel, gray=True, prefetch=256,
                   limit=self.cfg.max_frames)
        sc, n = detect(tqdm(r, total=self.cfg.max_frames or self.info.frames, unit="f", leave=False),
                       self.cfg.scene_threshold, self.cfg.scene_min_len)
        if self.cfg.sd_max_scene > 0:  # cenas longas viram varias (um fundo SD a cada N frames)
            out = []
            for s, e in sc:
                for a in range(s, e, self.cfg.sd_max_scene):
                    out.append((a, min(e, a + self.cfg.sd_max_scene)))
            sc = out
        _save_json(p, {"key": key, "scenes": sc, "frames": n})
        print(f"      {len(sc)} cenas, {n} frames")
        return sc, n

    # ---------------------------------------------------------------- 2. profundidade
    def depth(self, scenes, n):
        c = self.cfg
        dw = c.depth_width
        dh = _even(dw * self.info.h / self.info.w)
        p = os.path.join(self.cache, "depth.npy")
        meta_p = os.path.join(self.cache, "depth.json")
        key = {"encoder": c.encoder, "dw": dw, "iw": c.depth_infer_width, "frames": n,
               "scenes": len(scenes), "input_size": c.input_size}
        if (_load_json(meta_p) or {}).get("key") == key and os.path.isfile(p):
            return np.load(p, mmap_mode="r")
        print(f"[2/4] Profundidade (Video Depth Anything {c.encoder}, {dw}x{dh} em cache)...")
        vda = VDA(c.vda_repo, c.encoder, c.vda_ckpt, c.input_size, self.dev, c.fp32)
        out = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n, dh, dw))
        iw = min(c.depth_infer_width, self.info.w)
        ih = _even(iw * self.info.h / self.info.w)
        wr = SceneDepthWriter(vda, out, scenes, float(self.info.fps), c.depth_chunk, c.depth_overlap)
        t0 = time.time()
        for f in tqdm(Reader(c.input, iw, ih, self.info.fps, hwaccel=c.hwaccel, prefetch=64, limit=c.max_frames),
                      total=n, unit="f", leave=False):
            wr.push(f)
        wr.close()
        print(f"      {n / max(time.time() - t0, 1e-6):.1f} fps")
        del vda, out
        torch.cuda.empty_cache()
        _save_json(meta_p, {"key": key})
        return np.load(p, mmap_mode="r")

    # ---------------------------------------------------------------- 3. fundos SD
    def backgrounds(self, scenes, raw, ranges, g: cv.Geometry, fmask):
        c = self.cfg
        bg_dir = os.path.join(self.cache, "bg")
        os.makedirs(bg_dir, exist_ok=True)
        tag = f"{g.cw}x{g.ch}_{g.fw}_{c.sd_seed}_{hashlib.md5(f"{c.sd_model}|{c.sd_prompt}|{c.sd_negative}|{c.sd_lightning}|{c.sd_steps}".encode()).hexdigest()[:8]}"
        todo = [i for i in range(len(scenes))
                if not os.path.isfile(os.path.join(bg_dir, f"{tag}_{i:05d}_disp.npy"))]
        if not todo:
            return bg_dir, tag
        print(f"[3/4] Outpainting SD em {len(todo)} cenas...")
        from PIL import Image
        from .outpaint import SDOutpainter

        sd = SDOutpainter(c.sd_model, c.sd_steps, c.sd_guidance, c.sd_lightning, self.dev, c.sd_compile)
        fps = float(self.info.fps)
        for i in tqdm(todo, unit="cena", leave=False):
            s, e = scenes[i]
            k = (s + e) // 2
            fr = grab_frame(c.input, k / fps, g.fw, g.fh)
            f = torch.from_numpy(fr.copy()).to(self.dev).permute(2, 0, 1).float() / 255
            d = self._disp(raw, k, ranges[i], f)
            bg = sd.generate(f, d, g, c.sd_prompt, c.sd_negative, c.sd_seed + i)
            Image.fromarray((bg * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(
                os.path.join(bg_dir, f"{tag}_{i:05d}.png"))
        sd.unload()

        print("      profundidade dos fundos...")
        vda = VDA(c.vda_repo, c.encoder, c.vda_ckpt, c.input_size, self.dev, c.fp32)
        for i in tqdm(todo, unit="cena", leave=False):
            s, e = scenes[i]
            k = (s + e) // 2
            img = np.asarray(Image.open(os.path.join(bg_dir, f"{tag}_{i:05d}.png")).convert("RGB"))
            small_w = min(c.depth_infer_width * 2, g.cw)
            small_h = _even(small_w * g.ch / g.cw)
            t = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float()
            small = F.interpolate(t, size=(small_h, small_w), mode="area")[0].permute(1, 2, 0).byte().numpy()
            bd = vda.infer(small[None], float(self.info.fps))[0]
            a, b = np.percentile(bd, [2, 98])
            bd = torch.from_numpy(np.clip((bd - a) / max(b - a, 1e-6), 0, 1)).to(self.dev)
            bd = F.interpolate(bd[None, None], size=(g.ch, g.cw), mode="bilinear", align_corners=False)[0, 0]
            fr = torch.from_numpy(img.copy()).to(self.dev).permute(2, 0, 1).float()[
                :, g.y0:g.y0 + g.fh, g.x0:g.x0 + g.fw] / 255
            fd = self._disp(raw, k, ranges[i], fr)
            bd = cv.align_disp(bd, fd, g)
            np.save(os.path.join(bg_dir, f"{tag}_{i:05d}_disp.npy"),
                    F.interpolate(bd[None, None], scale_factor=0.25, mode="area")[0, 0].half().cpu().numpy())
        del vda
        torch.cuda.empty_cache()
        return bg_dir, tag

    # ---------------------------------------------------------------- utilitarios
    def _disp(self, raw, i, rng, frame_hi):
        a, b = rng
        d = torch.from_numpy(np.asarray(raw[i], dtype=np.float32)).to(self.dev)
        d = ((d - a) / (b - a)).clamp(0, 1) ** self.cfg.depth_curve
        return guided_upsample(d, frame_hi, frame_hi.shape[1:]).clamp(0, 1)

    # ---------------------------------------------------------------- 4. render
    def run(self):
        c = self.cfg
        scenes, n = self.scenes()
        raw = self.depth(scenes, n)
        ranges = scene_ranges(raw, scenes)
        starts = [s for s, _ in scenes]

        g = cv.Geometry.build(self.info.w, self.info.h, c.src_fov, c.canvas_fov, c.eye_res, c.mode,
                              c.max_canvas_w)
        fmask = g.frame_mask(self.dev, max(4, int(g.fw * c.feather)), self.dt)
        print(f"Canvas {g.cw}x{g.ch} (frame {g.fw}x{g.fh}) | FOV {c.src_fov} -> {c.canvas_fov} graus")

        bg_dir = tag = None
        if c.outpaint == "sd":
            bg_dir, tag = self.backgrounds(scenes, raw, ranges, g, fmask)

        proj = Projector(c.mode, c.eye_res, c.canvas_fov if c.canvas_fov > c.src_fov else c.src_fov,
                         g.cw, g.ch, self.dev, c.falloff, dtype=self.dt)
        eh, ew = proj.out_hw
        ow, oh = (ew * 2, eh) if c.mode == "180" else (ew, eh * 2)
        print(f"[4/4] Render VR{c.mode} {ow}x{oh} -> {c.output}")
        wr = Writer(c.output, ow, oh, self.info.fps, c.input if self.info.has_audio else None,
                    c.ten_bit, c.cq, c.nvenc_preset, c.maxrate, c.mode, c.codec)
        max_disp = c.divergence / 100.0 * g.fw
        total = min(n, c.max_frames) if c.max_frames else n

        cur_scene, bg, bg_disp = -1, None, None
        t0 = time.time()
        rd = Reader(c.input, self.info.w, self.info.h, self.info.fps, hwaccel=c.hwaccel, limit=c.max_frames)
        with torch.inference_mode():
            for i, fr in enumerate(tqdm(rd, total=total, unit="f")):
                if i >= total:
                    break
                si = bisect.bisect_right(starts, i) - 1
                f = torch.from_numpy(fr.copy()).to(self.dev, non_blocking=True).permute(2, 0, 1).to(self.dt) / 255
                f = F.interpolate(f[None], size=(g.fh, g.fw), mode="bicubic", align_corners=False,
                                  antialias=g.fw < self.info.w)[0].clamp(0, 1)
                d = self._disp(raw, min(i, n - 1), ranges[si], f).to(self.dt)

                if c.outpaint == "sd":
                    if si != cur_scene:
                        from PIL import Image
                        cur_scene = si
                        bg = torch.from_numpy(np.asarray(Image.open(
                            os.path.join(bg_dir, f"{tag}_{si:05d}.png")).convert("RGB")).copy()).to(
                            self.dev).permute(2, 0, 1).to(self.dt) / 255
                        bg_disp = torch.from_numpy(np.load(os.path.join(bg_dir, f"{tag}_{si:05d}_disp.npy"))).to(
                            self.dev)
                        bg_disp = F.interpolate(bg_disp[None, None].float(), size=(g.ch, g.cw), mode="bilinear",
                                                align_corners=False)[0, 0].to(self.dt)
                    canv, cd = cv.with_background(f, d, g, fmask, bg, bg_disp)
                elif c.outpaint == "ambient":
                    canv, cd = cv.ambient(f, d, g, fmask)
                else:
                    canv, cd = cv.black(f, d, g, fmask)

                eyes = render_stereo(canv, cd, max_disp, c.convergence, c.swap)
                out = compose(proj(eyes.to(self.dt)), c.mode)
                wr.write(rgb_to_yuv420(out, c.ten_bit))
        code = wr.close()
        dt = time.time() - t0
        print(f"Pronto: {total} frames em {dt:.0f} s ({total / max(dt, 1e-6):.1f} fps). ffmpeg={code}")
        _save_json(os.path.join(self.cache, "last_render.json"), asdict(c))
        return code
