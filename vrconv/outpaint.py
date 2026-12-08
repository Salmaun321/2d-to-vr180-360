"""Outpainting por cena com SDXL inpainting (diffusers).

Por que por cena e nao por frame: SD quadro a quadro cintila e e lento. Aqui cada cena
gera UM fundo a partir do frame do meio; no render o frame atual e colado no centro.
Funciona muito bem com camera parada ou pouco movimento; em travellings longos, o fundo
fica parado (use --outpaint ambient nessas cenas, ou cenas mais curtas com --sd-max-scene).

O fundo e gerado em resolucao baixa (~1.5 MP, o tamanho nativo do SDXL) e ampliado:
a periferia no headset e vista de canto de olho, entao nao precisa de detalhe fino.
"""
from __future__ import annotations

import math

import numpy as np

import torch
import torch.nn.functional as F

from .canvas import Geometry, ambient


def _snap(v: float, m: int = 64) -> int:
    return max(m, int(round(v / m)) * m)


class SDOutpainter:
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
    def generate(self, frame: torch.Tensor, disp: torch.Tensor, g: Geometry, prompt: str,
                 negative: str, seed: int, target_mp: float = 1.5) -> torch.Tensor:
        """frame (3,fh,fw) [0,1] -> fundo (3,ch,cw) [0,1] na resolucao do canvas."""
        from PIL import Image

        s = math.sqrt(target_mp * 1e6 / (g.cw * g.ch))
        sw, sh = _snap(g.cw * s), _snap(g.ch * s)
        k = sw / g.cw
        gs = Geometry(sw, sh, max(2, int(g.fw * k) // 2 * 2), max(2, int(g.fh * k) // 2 * 2), 0, 0)
        gs.x0, gs.y0 = (sw - gs.fw) // 2, (sh - gs.fh) // 2

        f = F.interpolate(frame[None].float(), size=(gs.fh, gs.fw), mode="area")[0]
        d = F.interpolate(disp[None, None].float(), size=(gs.fh, gs.fw), mode="area")[0, 0]
        init, _ = ambient(f, d, gs, gs.frame_mask(f.device, 1, torch.float32))

        # mascara: tudo fora do frame + 2% para dentro (costura), borda suave
        inset = max(4, int(0.02 * gs.fw))
        m = torch.ones(gs.ch, gs.cw, device=f.device)
        m[gs.y0 + inset:gs.y0 + gs.fh - inset, gs.x0 + inset:gs.x0 + gs.fw - inset] = 0
        m = F.avg_pool2d(m[None, None], 9, 1, 4)[0, 0]

        to_pil = lambda t: Image.fromarray((t.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy())
        mask_pil = Image.fromarray((m * 255).byte().cpu().numpy())
        gen = torch.Generator(self.device).manual_seed(seed)
        out = self.pipe(prompt=prompt, negative_prompt=negative or None, image=to_pil(init),
                        mask_image=mask_pil, width=sw, height=sh, strength=0.99,
                        num_inference_steps=self.steps, guidance_scale=self.guidance,
                        generator=gen).images[0]
        t = torch.from_numpy(np.asarray(out).copy()).to(f.device).permute(2, 0, 1).float() / 255
        # devolve exatamente o frame original na area interna (a costura e feita no render)
        return F.interpolate(t[None], size=(g.ch, g.cw), mode="bicubic", align_corners=False)[0].clamp(0, 1)

    def unload(self):
        del self.pipe
        torch.cuda.empty_cache()
