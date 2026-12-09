from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    input: str = ""
    output: str = ""
    mode: str = "180"                 # 180 (SBS) | 360 (TB)
    eye_res: int = 2880               # altura do equiretangular por olho
    src_fov: float = 0.0              # FOV horizontal do video; 0 = estimar por cena com o MoGe-2
    fov_default: float = 90.0         # usado se o MoGe-2 nao estiver disponivel ou a cena for toda escura
    fov_min: float = 40.0
    fov_max: float = 120.0
    fov_model: str = "Ruicheng/moge-2-vitl-normal"
    canvas_fov: float = 130.0         # FOV horizontal do canvas ampliado (frame + periferia)
    max_canvas_w: int = 6144
    feather: float = 0.03             # costura frame/periferia (fracao da largura do frame)
    falloff: float = 25.0             # graus para a periferia escurecer fora do canvas
    outpaint: str = "ambient"         # none | ambient | sd | flux
    outpaint_mp: float = 0.6          # megapixels do equiretangular gerado (antes de ampliar)
    outpaint_fps: float = 30.0        # periferia gerada a cada frame ate este fps (60 fps -> 1 a cada 2)
    outpaint_strength: float = 0.5    # img2img a partir do frame anterior (1 = gera do zero; menor = mais rapido)
    # 3D
    divergence: float = 3.0           # paralaxe maxima, % da largura do frame
    convergence: float = 0.0          # 0 = fundo no infinito (recomendado em VR)
    depth_curve: float = 1.0
    swap: bool = False
    # profundidade
    encoder: str = "vitl"
    vda_repo: str = os.path.join(ROOT, "third_party", "Video-Depth-Anything")
    vda_ckpt: str | None = None
    input_size: int = 518
    fp32: bool = False
    trt: bool = True                  # VDA em TensorRT FP16 (volta ao PyTorch se falhar)
    dibr: str = "auto"                # auto | cuda | torch
    depth_width: int = 512            # resolucao guardada no cache
    depth_infer_width: int = 960      # resolucao dos frames entregues ao VDA
    depth_fps: float = 30.0           # teto de fps da profundidade (0 = todos os frames)
    depth_chunk: int = 96
    depth_overlap: int = 16
    scene_threshold: float = 0.35
    scene_min_len: int = 12
    # SD
    sd_model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    sd_steps: int = 20
    sd_guidance: float = 6.0
    sd_lightning: bool = False
    sd_compile: bool = False
    sd_prompt: str = "seamless continuation of the same scene, same lighting, same style, highly detailed"
    sd_negative: str = "frame, border, text, watermark, people, blurry, distorted"
    sd_seed: int = 1234
    flux_model: str = "black-forest-labs/FLUX.1-Fill-dev"
    flux_steps: int = 20
    flux_guidance: float = 30.0
    flux_quant: str = "nf4"           # nf4 (cabe na 4090) | bf16 (offload, mais lento)
    sd_max_scene: int = 0             # >0: quebra cenas longas (novo fundo a cada N frames)
    # saida
    ten_bit: bool = False
    cq: int = 20
    maxrate: int = 150
    nvenc_preset: str = "p5"
    codec: str = "hevc_nvenc"
    hwaccel: bool = True
    cache: str | None = None
    max_frames: int = 0


def _fov_arg(v: str) -> float:
    return 0.0 if str(v).lower() == "auto" else float(v)


def parse(argv=None) -> Config:
    d = Config()
    p = argparse.ArgumentParser("vrconv", description="Converte video 2D em VR180/VR360 estereo.")
    p.add_argument("input")
    p.add_argument("-o", "--output", default=None, help="padrao: <nome>_180_LR.mp4 / <nome>_360_TB.mp4")
    a = p.add_argument
    a("--mode", choices=["180", "360"], default=d.mode)
    a("--eye-res", type=int, default=d.eye_res, help="altura por olho (2880 -> 5760x2880 no 180)")
    a("--src-fov", type=_fov_arg, default=d.src_fov,
      help="FOV horizontal do video em graus, ou 'auto' (MoGe-2, um valor por cena)")
    a("--fov-default", type=float, default=d.fov_default)
    a("--fov-min", type=float, default=d.fov_min, help="limite inferior do FOV estimado")
    a("--fov-max", type=float, default=d.fov_max, help="limite superior do FOV estimado")
    a("--fov-model", default=d.fov_model, help="Ruicheng/moge-2-vitl-normal | -vitb-normal | -vits-normal")
    a("--canvas-fov", type=float, default=d.canvas_fov, help="graus cobertos pelo canvas ampliado")
    a("--max-canvas-w", type=int, default=d.max_canvas_w)
    a("--feather", type=float, default=d.feather)
    a("--falloff", type=float, default=d.falloff)
    a("--outpaint", choices=["none", "ambient", "sd", "flux"], default=d.outpaint)
    a("--divergence", type=float, default=d.divergence, help="forca 3D, %% da largura do frame")
    a("--convergence", type=float, default=d.convergence)
    a("--depth-curve", type=float, default=d.depth_curve)
    a("--swap", action="store_true")
    a("--encoder", choices=["vits", "vitb", "vitl"], default=d.encoder)
    a("--vda-repo", default=d.vda_repo)
    a("--vda-ckpt", default=None)
    a("--input-size", type=int, default=d.input_size)
    a("--fp32", action="store_true")
    a("--no-trt", dest="trt", action="store_false", help="profundidade em PyTorch puro")
    a("--dibr", choices=["auto", "cuda", "torch"], default=d.dibr, help="DIBR em kernel CUDA (CuPy) ou PyTorch")
    a("--depth-width", type=int, default=d.depth_width)
    a("--depth-infer-width", type=int, default=d.depth_infer_width)
    a("--depth-fps", type=float, default=d.depth_fps, help="teto de fps da profundidade; o resto e interpolado (0 = todos)")
    a("--depth-chunk", type=int, default=d.depth_chunk)
    a("--depth-overlap", type=int, default=d.depth_overlap)
    a("--scene-threshold", type=float, default=d.scene_threshold)
    a("--scene-min-len", type=int, default=d.scene_min_len)
    a("--sd-model", default=d.sd_model)
    a("--sd-steps", type=int, default=d.sd_steps)
    a("--sd-guidance", type=float, default=d.sd_guidance)
    a("--sd-lightning", action="store_true", help="LoRA SDXL-Lightning 8 passos (mais rapido)")
    a("--sd-compile", action="store_true", help="torch.compile no UNet (1a cena lenta, depois mais rapido)")
    a("--prompt", "--sd-prompt", dest="sd_prompt", default=d.sd_prompt, help="descricao do cenario (SD e FLUX)")
    a("--sd-negative", default=d.sd_negative)
    a("--sd-seed", type=int, default=d.sd_seed)
    a("--outpaint-mp", type=float, default=d.outpaint_mp, help="megapixels do equiretangular gerado")
    a("--outpaint-fps", type=float, default=d.outpaint_fps, help="teto de fps da periferia gerada (0 = todo frame)")
    a("--outpaint-strength", type=float, default=d.outpaint_strength,
      help="0..1: quanto cada frame da periferia muda em relacao ao anterior (menor = mais estavel e rapido)")
    a("--flux-model", default=d.flux_model)
    a("--flux-steps", type=int, default=d.flux_steps)
    a("--flux-guidance", type=float, default=d.flux_guidance)
    a("--flux-quant", choices=["nf4", "bf16"], default=d.flux_quant)
    a("--sd-max-scene", type=int, default=d.sd_max_scene)
    a("--10bit", dest="ten_bit", action="store_true", help="HEVC Main10")
    a("--cq", type=int, default=d.cq)
    a("--maxrate", type=int, default=d.maxrate, help="Mbps")
    a("--nvenc-preset", default=d.nvenc_preset)
    a("--codec", default=d.codec, help="hevc_nvenc (padrao) ou libx265")
    a("--no-hwaccel", dest="hwaccel", action="store_false")
    a("--cache", default=None)
    a("--max-frames", type=int, default=0, help="renderiza so os N primeiros frames (teste)")
    ns = vars(p.parse_args(argv))
    if not ns["output"]:
        base = os.path.splitext(ns["input"])[0]
        ns["output"] = f"{base}_{ns['mode']}_{'LR' if ns['mode'] == '180' else 'TB'}.mp4"
    names = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in ns.items() if k in names})
