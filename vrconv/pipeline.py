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
import math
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
from .stereo_cuda import get_dibr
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


def from_png(path, device):
    from PIL import Image

    from .sphere import from_pil
    return from_pil(Image.open(path), device)


def to_pil_save(t, path):
    from .sphere import to_pil
    to_pil(t).save(path)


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
        step, m, sub = self.step, self.m, self.sub_scenes
        key = {"encoder": c.encoder, "dw": dw, "iw": c.depth_infer_width, "frames": n,
               "scenes": len(scenes), "input_size": c.input_size, "step": step}
        if (_load_json(meta_p) or {}).get("key") == key and os.path.isfile(p):
            cached = np.load(p, mmap_mode="r")
            idx = np.linspace(0, len(cached) - 1, num=min(64, len(cached))).astype(int)
            if np.isfinite(np.asarray(cached[idx], dtype=np.float32)).all():
                return cached
            print("      cache de profundidade com valores invalidos (NaN): recalculando")
            del cached
        dfps = float(self.info.fps) / step
        print(f"[2/4] Profundidade (Video Depth Anything {c.encoder}, {dw}x{dh}, {dfps:.2f} fps"
              f"{' (1 a cada ' + str(step) + ' frames, interpolado no render)' if step > 1 else ''})...")
        vda = VDA(c.vda_repo, c.encoder, c.vda_ckpt, c.input_size, self.dev, c.fp32, trt=c.trt)
        out = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(m, dh, dw))
        iw = min(c.depth_infer_width, self.info.w)
        ih = _even(iw * self.info.h / self.info.w)
        wr = SceneDepthWriter(vda, out, sub, dfps, c.depth_chunk, c.depth_overlap)
        t0 = time.time()
        for f in tqdm(Reader(c.input, iw, ih, self.info.fps, hwaccel=c.hwaccel, prefetch=64,
                             limit=c.max_frames, every=step), total=m, unit="f", leave=False):
            wr.push(f)
        wr.close()
        dt = max(time.time() - t0, 1e-6)
        print(f"      {m / dt:.1f} fps de profundidade ({n / dt:.1f} fps do video)")
        del vda, out
        torch.cuda.empty_cache()
        _save_json(meta_p, {"key": key})
        return np.load(p, mmap_mode="r")

    # ---------------------------------------------------------------- 2b. FOV por cena (MoGe-2)
    def fovs(self, scenes) -> list[float]:
        c = self.cfg
        if c.src_fov > 0:
            return [float(c.src_fov)] * len(scenes)
        from .fov import FovEstimator, is_dark, sample_indices, scene_fov
        p = os.path.join(self.cache, "fov.json")
        key = {"src": os.path.abspath(c.input), "size": os.path.getsize(c.input), "scenes": scenes,
               "model": c.fov_model, "lo": c.fov_min, "hi": c.fov_max}
        old = _load_json(p)
        if old and old.get("key") == key:
            return old["fov"]
        try:
            est = FovEstimator(c.fov_model, self.dev)
        except Exception as e:
            print(f"AVISO: MoGe-2 indisponivel ({str(e).splitlines()[0]}); usando FOV de {c.fov_default} graus.")
            return [float(c.fov_default)] * len(scenes)
        print("[2b] FOV por cena (MoGe-2)...")
        want: dict[int, int] = {}
        for si, (s, e) in enumerate(scenes):
            for i in sample_indices(s, e):
                want[i] = si
        last = max(want)
        w = min(960, self.info.w)
        h = _even(w * self.info.h / self.info.w)
        res: list[list[float]] = [[] for _ in scenes]
        for i, fr in enumerate(tqdm(Reader(c.input, w, h, self.info.fps, hwaccel=c.hwaccel, prefetch=64,
                                           limit=last + 1), total=last + 1, unit="f", leave=False)):
            if i in want and not is_dark(fr):
                res[want[i]].append(est(fr))
        est.unload()
        fov = [scene_fov(r, c.fov_default, c.fov_min, c.fov_max) for r in res]
        _save_json(p, {"key": key, "fov": fov, "raw": res})
        txt = ", ".join(f"{v:.0f}" for v in fov[:12]) + (" ..." if len(fov) > 12 else "")
        print(f"      FOV por cena (graus): {txt}")
        return fov

    # ---------------------------------------------------------------- 3. periferia gerada (FLUX/SD)
    def backgrounds(self, scenes, raw, fovs):
        """Periferia no equiretangular, gerada a cada frame ate --outpaint-fps.
        Uma passada so pelo video: decodifica, gera, e a cada bloco calcula a profundidade da periferia."""
        from PIL import Image

        from .sphere import SphereChain, SphereGen, align_to_frame, frame_size_for, gen_size, keyframes

        c = self.cfg
        bg_dir = os.path.join(self.cache, "bg")
        os.makedirs(bg_dir, exist_ok=True)
        mult = 16 if c.outpaint == "flux" else 64
        gw, gh = gen_size(c.mode, c.outpaint_mp, mult)
        fps = float(self.info.fps)
        every = max(1, int(math.ceil(fps / c.outpaint_fps - 1e-6))) if c.outpaint_fps > 0 else 1
        kfs = [keyframes(s, e, every) for s, e in scenes]
        if c.outpaint == "flux":
            spec = f"flux|{c.flux_model}|{c.flux_quant}|{c.flux_steps}|{c.flux_guidance}"
        else:
            spec = f"sd|{c.sd_model}|{c.sd_negative}|{c.sd_lightning}|{c.sd_steps}|{c.sd_guidance}"
        spec += f"|{c.sd_prompt}|{c.mode}|{gw}x{gh}|{every}|{c.outpaint_strength}|{c.sd_seed}|v3"
        tag = "eq_" + hashlib.md5(spec.encode()).hexdigest()[:10]
        P = lambda si, k, ext: os.path.join(bg_dir, f"{tag}_{si:05d}_{k:07d}_f{fovs[si]:.1f}{ext}")
        self._bgpath = P

        want = {k: si for si in range(len(scenes)) for k in kfs[si] if not os.path.isfile(P(si, k, "_disp.npy"))}
        if not want:
            return bg_dir, tag, kfs
        name = "FLUX.1 Fill" if c.outpaint == "flux" else "SDXL"
        print(f"[3/4] Periferia {name}: {len(want)} frames (1 a cada {every}) em {gw}x{gh}...")
        from .outpaint import FluxOutpainter, SDOutpainter
        if c.outpaint == "flux":
            gen = FluxOutpainter(c.flux_model, c.flux_steps, c.flux_guidance, c.flux_quant, self.dev)
        else:
            gen = SDOutpainter(c.sd_model, c.sd_steps, c.sd_guidance, c.sd_lightning, self.dev, c.sd_compile)
        vda = VDA(c.vda_repo, c.encoder, c.vda_ckpt, c.input_size, self.dev, c.fp32, trt=False)

        aspect = self.info.w / self.info.h
        dw, dh = frame_size_for(gw, c.mode, max(fovs), aspect)       # decodifica no maior tamanho necessario
        sgs: dict[float, SphereGen] = {}
        chains: dict[int, SphereChain] = {}
        buf: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []   # (si, k, eq, fd_eq, mask)

        def flush():
            if not buf:
                return
            imgs = np.stack([(e.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy() for _, _, e, _, _ in buf])
            ds = vda.infer(imgs, fps / every)
            lo, hi = np.percentile(ds[:, ::2, ::2], [2, 98])
            for (si, k, _, fd, fm), d in zip(buf, ds):
                bd = torch.from_numpy(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)).to(self.dev)
                bd = align_to_frame(bd, fd, fm)
                np.save(P(si, k, "_disp.npy"), bd.half().cpu().numpy())
            buf.clear()

        t0 = time.time()
        done = 0
        bar = tqdm(total=len(want), unit="f", leave=False)
        last = max(want)
        with torch.inference_mode():
            for i, fr in enumerate(Reader(c.input, dw, dh, self.info.fps, hwaccel=c.hwaccel, prefetch=16,
                                          limit=last + 1)):
                if i not in want:
                    continue
                si = want[i]
                fv = round(fovs[si], 1)
                if fv not in sgs:
                    fw, fh = frame_size_for(gw, c.mode, fv, aspect)
                    sgs[fv] = SphereGen(c.mode, gw, gh, fv, fw, fh, self.dev)
                sg = sgs[fv]
                if si not in chains:
                    if buf and buf[-1][0] != si:
                        flush()
                    chains.clear()
                    chains[si] = SphereChain(sg)
                ch = chains[si]
                f = torch.from_numpy(fr.copy()).to(self.dev).permute(2, 0, 1).float() / 255
                f = F.interpolate(f[None], size=(sg.proj_frame_hw()), mode="area")[0]
                if os.path.isfile(P(si, i, ".png")):
                    eq = from_png(P(si, i, ".png"), self.dev)
                    ch.reset()
                else:
                    eq = ch.step(gen, f, c.sd_prompt, c.sd_negative, c.sd_seed + si, c.outpaint_strength)
                    to_pil_save(eq, P(si, i, ".png"))
                fd = sg.project_disp(self._disp(raw, i, si, f))
                buf.append((si, i, eq, fd, sg.frame_mask))
                if len(buf) >= 48:
                    flush()
                done += 1
                bar.update(1)
            flush()
        bar.close()
        gen.unload()
        del vda
        torch.cuda.empty_cache()
        print(f"      {(time.time() - t0) / max(done, 1):.2f} s por frame de periferia")
        return bg_dir, tag, kfs

    # ---------------------------------------------------------------- utilitarios
    def _plan_depth(self, scenes, n):
        """Profundidade a no maximo --depth-fps: 1 a cada `step` frames, interpolada no render."""
        fps = float(self.info.fps)
        self.step = max(1, int(np.ceil(fps / self.cfg.depth_fps - 1e-6))) if self.cfg.depth_fps > 0 else 1
        st = self.step
        self.m = (n + st - 1) // st
        self.scene_sub = []          # por cena original: (a, b) no indice reduzido
        subs = []
        for s, e in scenes:
            a, b = -(-s // st), min(-(-e // st), self.m)
            if b <= a:               # cena mais curta que o passo: usa o slot mais proximo
                a = min(a, self.m - 1)
                b = a + 1
            elif not subs or a >= subs[-1][1]:
                subs.append((a, b))
            self.scene_sub.append((a, b))
        self.sub_scenes = subs

    def _raw_at(self, raw, i, si):
        a, b = self.scene_sub[si]
        t = i / self.step
        lo = int(t)
        w = t - lo
        i0 = min(max(lo, a), b - 1)
        i1 = min(max(lo + 1, a), b - 1)
        d0 = np.asarray(raw[i0], dtype=np.float32)
        if w < 1e-3 or i1 == i0:
            return d0
        return d0 * (1 - w) + np.asarray(raw[i1], dtype=np.float32) * w

    def _disp(self, raw, i, si, frame_hi):
        a, b = self.ranges[si]
        d = torch.nan_to_num(torch.from_numpy(self._raw_at(raw, i, si)).to(self.dev), nan=a)
        d = ((d - a) / (b - a)).clamp(0, 1) ** self.cfg.depth_curve
        return guided_upsample(d, frame_hi, frame_hi.shape[1:]).clamp(0, 1)

    # ---------------------------------------------------------------- 4. render
    def run(self):
        c = self.cfg
        scenes, n = self.scenes()
        self._plan_depth(scenes, n)
        raw = self.depth(scenes, n)
        sub_r = scene_ranges(raw, self.sub_scenes)
        starts_sub = [a for a, _ in self.sub_scenes]
        self.ranges = [sub_r[max(0, bisect.bisect_right(starts_sub, a) - 1)] for a, _ in self.scene_sub]
        ranges = self.ranges
        starts = [s for s, _ in scenes]

        gen_mode = c.outpaint in ("sd", "flux")
        fovs = self.fovs(scenes)
        self.scene_fov = fovs

        bg_dir = tag = kfs = None
        if gen_mode:
            bg_dir, tag, kfs = self.backgrounds(scenes, raw, fovs)

        # geometria por FOV (canvas, mascara, projetor), criada sob demanda e reaproveitada
        geo: dict[float, tuple] = {}

        def geometry(fov: float):
            fv = round(fov, 1)
            if fv not in geo:
                cfov = fv if gen_mode else max(c.canvas_fov, fv)       # periferia gerada: canvas = so o frame
                g = cv.Geometry.build(self.info.w, self.info.h, fv, cfov, c.eye_res, c.mode, c.max_canvas_w)
                fmask = g.frame_mask(self.dev, max(4, int(g.fw * c.feather)), self.dt)
                proj = Projector(c.mode, c.eye_res, max(cfov, fv), g.cw, g.ch, self.dev, c.falloff, dtype=self.dt)
                geo[fv] = (g, fmask, proj)
                if len(geo) > 4:
                    geo.pop(next(iter(geo)))
            return geo[fv]

        eh = c.eye_res
        ew = eh if c.mode == "180" else eh * 2
        ow, oh = (ew * 2, eh) if c.mode == "180" else (ew, eh * 2)
        print(f"[4/4] Render VR{c.mode} {ow}x{oh} -> {c.output}")
        wr = Writer(c.output, ow, oh, self.info.fps, c.input if self.info.has_audio else None,
                    c.ten_bit, c.cq, c.nvenc_preset, c.maxrate, c.mode, c.codec,
                    duration=c.max_frames / float(self.info.fps) if c.max_frames else 0.0)
        total = min(n, c.max_frames) if c.max_frames else n

        dibr = get_dibr(c.dibr)
        bgs = None
        if gen_mode:
            from .sphere import BgEyes
            disp_eq = lambda si: c.divergence / 100.0 * (c.eye_res / math.pi) * math.radians(fovs[si])
            bgs = BgEyes(bg_dir, tag, eh, ew, dibr, disp_eq, c.convergence, c.swap, self.dev, self.dt)
            bgs.path = lambda si, k, ext: self._bgpath(si, k, ext)
        t0 = time.time()
        rd = Reader(c.input, self.info.w, self.info.h, self.info.fps, hwaccel=c.hwaccel, limit=c.max_frames)
        with torch.inference_mode():
            for i, fr in enumerate(tqdm(rd, total=total, unit="f")):
                if i >= total:
                    break
                si = bisect.bisect_right(starts, i) - 1
                g, fmask, proj = geometry(fovs[si])
                f = torch.from_numpy(fr.copy()).to(self.dev, non_blocking=True).permute(2, 0, 1).to(self.dt) / 255
                f = F.interpolate(f[None], size=(g.fh, g.fw), mode="bicubic", align_corners=False,
                                  antialias=g.fw < self.info.w)[0].clamp(0, 1)
                d = self._disp(raw, min(i, n - 1), si, f).to(self.dt)
                if c.outpaint == "none":
                    canv, cd = cv.black(f, d, g, fmask)
                else:
                    canv, cd = cv.ambient(f, d, g, fmask)
                eyes = dibr(canv, cd, c.divergence / 100.0 * g.fw, c.convergence, c.swap)
                bg = bgs.at(si, kfs[si], i) if bgs is not None else None
                out = compose(proj(eyes.to(self.dt), bg=bg), c.mode)
                wr.write(rgb_to_yuv420(out, c.ten_bit))
        code = wr.close()
        if code == 0 and c.output.lower().endswith((".mp4", ".mov")):
            from .spatial import inject
            ok = inject(c.output, c.mode)
            print(f"Metadados esfericos VR{c.mode} {'gravados' if ok else 'NAO gravados (formato inesperado)'}")
        dt = time.time() - t0
        print(f"Pronto: {total} frames em {dt:.0f} s ({total / max(dt, 1e-6):.1f} fps). ffmpeg={code}")
        _save_json(os.path.join(self.cache, "last_render.json"), asdict(c))
        return code
