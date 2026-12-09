"""Geradores de outpainting (FLUX.1 Fill / SDXL). O uso fica em sphere.py: o fundo e gerado direto
no equiretangular (meia esfera ou esfera inteira), em quadros-chave varias vezes por segundo.

`generate()` (canvas plano, um fundo por cena) e o modo antigo, mantido so por compatibilidade.

Backends:
- flux: FLUX.1 Fill [dev] (Black Forest Labs). Muito melhor que o SDXL para expansoes grandes:
        mantem luz, textura e perspectiva. Transformer em NF4 (bitsandbytes) para caber na 4090.
- sd:   SDXL inpainting (mais rapido, qualidade menor).

Por que por cena e nao por frame: modelos de imagem quadro a quadro cintilam e sao lentos.
No render, o frame atual e colado no centro do fundo da cena. Em travellings longos o fundo
fica parado: use --sd-max-scene N para gerar um fundo novo a cada N frames.

O fundo e gerado em ~1,5-2 MP e ampliado: a periferia no headset e vista de canto de olho.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .canvas import Geometry, ambient


def _snap(v: float, m: int) -> int:
    return max(m, int(round(v / m)) * m)


def prepare(frame: torch.Tensor, disp: torch.Tensor, g: Geometry, target_mp: float, multiple: int):
    """Canvas reduzido para o gerador: imagem inicial (extensao ambiente), mascara e tamanho."""
    from PIL import Image

    s = math.sqrt(target_mp * 1e6 / (g.cw * g.ch))
    sw, sh = _snap(g.cw * s, multiple), _snap(g.ch * s, multiple)
    k = sw / g.cw
    fw, fh = max(2, int(g.fw * k) // 2 * 2), max(2, int(g.fh * k) // 2 * 2)
    gs = Geometry(sw, sh, fw, fh, (sw - fw) // 2, (sh - fh) // 2)
    f = F.interpolate(frame[None].float(), size=(fh, fw), mode="area")[0]
    d = F.interpolate(disp[None, None].float(), size=(fh, fw), mode="area")[0, 0]
    init, _ = ambient(f, d, gs, gs.frame_mask(f.device, 1, torch.float32))

    inset = max(4, int(0.02 * fw))  # a mascara entra 2% no frame: costura mais natural
    m = torch.ones(sh, sw, device=f.device)
    m[gs.y0 + inset:gs.y0 + fh - inset, gs.x0 + inset:gs.x0 + fw - inset] = 0
    m = F.avg_pool2d(m[None, None], 9, 1, 4)[0, 0]
    img = Image.fromarray((init.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
    mask = Image.fromarray((m * 255).round().byte().cpu().numpy())
    return img, mask, sw, sh


def finish(pil, g: Geometry, device) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(pil.convert("RGB")).copy()).to(device).permute(2, 0, 1).float() / 255
    return F.interpolate(t[None], size=(g.ch, g.cw), mode="bicubic", align_corners=False)[0].clamp(0, 1)


class SDOutpainter:
    multiple = 64

    def __init__(self, model: str, steps: int, guidance: float, lightning: bool, device: str = "cuda",
                 compile_unet: bool = False):
        try:
            from diffusers import AutoPipelineForInpainting, EulerDiscreteScheduler
        except ImportError as e:
            raise SystemExit(f"diffusers nao instalado ({e}). Rode install.bat.")
        self.pipe = AutoPipelineForInpainting.from_pretrained(
            model, torch_dtype=torch.float16, variant="fp16" if "inpainting-0.1" in model else None)
        if lightning:
            from huggingface_hub import hf_hub_download
            self.pipe.load_lora_weights(hf_hub_download("ByteDance/SDXL-Lightning",
                                                        "sdxl_lightning_8step_lora.safetensors"))
            self.pipe.fuse_lora()
            self.pipe.scheduler = EulerDiscreteScheduler.from_config(
                self.pipe.scheduler.config, timestep_spacing="trailing")
            steps, guidance = 8, 1.0
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        if compile_unet:
            self.pipe.unet = torch.compile(self.pipe.unet, mode="max-autotune", fullgraph=False)
        self.steps, self.guidance, self.device = steps, guidance, device

    @torch.no_grad()
    def generate(self, frame, disp, g: Geometry, prompt: str, negative: str, seed: int,
                 target_mp: float = 1.5) -> torch.Tensor:
        img, mask, sw, sh = prepare(frame, disp, g, target_mp, self.multiple)
        out = self.pipe(prompt=prompt, negative_prompt=negative or None, image=img, mask_image=mask,
                        width=sw, height=sh, strength=0.99, num_inference_steps=self.steps,
                        guidance_scale=self.guidance,
                        generator=torch.Generator(self.device).manual_seed(seed)).images[0]
        return finish(out, g, frame.device)

    @torch.no_grad()
    def fill(self, img, mask, w: int, h: int, prompt: str, negative: str, seed: int, strength: float):
        return self.pipe(prompt=prompt, negative_prompt=negative or None, image=img, mask_image=mask,
                         width=w, height=h, strength=min(strength, 0.99), num_inference_steps=self.steps,
                         guidance_scale=self.guidance,
                         generator=torch.Generator(self.device).manual_seed(seed)).images[0]

    def unload(self):
        del self.pipe
        torch.cuda.empty_cache()


class FluxOutpainter:
    multiple = 16

    def __init__(self, model: str, steps: int, guidance: float, quant: str, device: str = "cuda",
                 offload: bool = True):
        try:
            from diffusers import FluxFillPipeline, FluxTransformer2DModel
        except ImportError as e:
            raise SystemExit(f"diffusers sem FluxFillPipeline ({e}). Rode: .venv\\Scripts\\pip install -U diffusers")
        kw = {}
        try:
            if quant == "nf4":
                from diffusers import BitsAndBytesConfig
                q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16)
                print("      FLUX: carregando transformer em NF4 (1a vez baixa ~30 GB do Hugging Face)...")
                kw["transformer"] = FluxTransformer2DModel.from_pretrained(
                    model, subfolder="transformer", quantization_config=q, torch_dtype=torch.bfloat16)
            self.pipe = FluxFillPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, **kw)
        except Exception as e:
            msg = str(e)
            if any(t in msg for t in ("401", "403", "gated", "Gated", "restricted", "token")):
                raise SystemExit(
                    "O FLUX.1 Fill [dev] e um modelo com acesso restrito. Faca uma vez:\n"
                    f"  1. aceite a licenca em https://huggingface.co/{model}\n"
                    "  2. crie um token (Read) em https://huggingface.co/settings/tokens\n"
                    "  3. rode: .venv\\Scripts\\hf auth login   (ou huggingface-cli login)")
            if "bitsandbytes" in msg:
                raise SystemExit("Falta o bitsandbytes. Rode: .venv\\Scripts\\pip install -U bitsandbytes")
            raise
        if offload:  # T5 (9 GB) + transformer revezam na GPU: cabe com folga nos 24 GB
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.guidance, self.device = steps, guidance, device

    @torch.no_grad()
    def generate(self, frame, disp, g: Geometry, prompt: str, negative: str, seed: int,
                 target_mp: float = 1.5) -> torch.Tensor:
        img, mask, sw, sh = prepare(frame, disp, g, target_mp, self.multiple)
        out = self.pipe(prompt=prompt, image=img, mask_image=mask, width=sw, height=sh,
                        num_inference_steps=self.steps, guidance_scale=self.guidance, max_sequence_length=512,
                        generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        return finish(out, g, frame.device)

    @torch.no_grad()
    def fill(self, img, mask, w: int, h: int, prompt: str, negative: str, seed: int, strength: float):
        return self.pipe(prompt=prompt, image=img, mask_image=mask, width=w, height=h, strength=strength,
                         num_inference_steps=self.steps, guidance_scale=self.guidance, max_sequence_length=512,
                         generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    def unload(self):
        del self.pipe
        torch.cuda.empty_cache()
