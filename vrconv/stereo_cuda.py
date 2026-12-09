"""DIBR em kernels CUDA (porte direto do kWarp/kFill do depth3d), compilados pelo NVRTC via CuPy.

Nao precisa de Visual Studio nem do CUDA Toolkit: o CuPy compila o kernel em tempo de execucao.
Mesmo algoritmo e mesmos resultados da versao PyTorch (stereo.py), que fica como referencia:
na 1a chamada os dois sao comparados numa imagem de teste e, se divergirem, usa-se o PyTorch.
"""
from __future__ import annotations

import torch

SRC = r"""
extern "C" {

__device__ __forceinline__ float sat(float v) { return fminf(fmaxf(v, 0.f), 1.f); }

// chave = (profundidade 16 bits + 1) << 32 | bits do deslocamento s (igual ao stereo.py)
__global__ void kWarp(const float* __restrict__ disp, int w, int h, unsigned long long* buf,
                      float k1, float conv, float sign) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float d = sat(disp[y * w + x]);
    float s = (k1 * (d - conv)) * sign;
    unsigned long long key = ((unsigned long long)((unsigned int)rintf(d * 65535.f) + 1u) << 32) |
                             (unsigned long long)__float_as_uint(s);
    int xl = __float2int_rn((float)x + s);
    int xr = __float2int_rn((float)x - s);
    size_t row = (size_t)y * w;
    if (xl >= 0 && xl < w) atomicMax(&buf[row + xl], key);
    if (xr >= 0 && xr < w) atomicMax(&buf[(size_t)w * h + row + xr], key);
}

__device__ __forceinline__ float bilin(const float* p, int w, int h, float x, float y) {
    // igual ao grid_sample(align_corners=False, padding_mode="border")
    x = fminf(fmaxf(x, 0.f), (float)(w - 1));
    y = fminf(fmaxf(y, 0.f), (float)(h - 1));
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float ax = x - x0, ay = y - y0;
    float a = p[(size_t)y0 * w + x0], b = p[(size_t)y0 * w + x1];
    float c = p[(size_t)y1 * w + x0], d = p[(size_t)y1 * w + x1];
    return (a * (1.f - ax) + b * ax) * (1.f - ay) + (c * (1.f - ax) + d * ax) * ay;
}

__global__ void kFill(const float* __restrict__ img, const unsigned long long* __restrict__ buf,
                      int w, int h, float* __restrict__ out, int maxS, float edge) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int e = blockIdx.z;                        // 0 = esquerdo, 1 = direito
    if (x >= w || y >= h) return;
    const float eye = e == 0 ? -1.f : 1.f;     // origem: esquerdo x - s, direito x + s
    const unsigned long long* row = buf + (size_t)e * w * h + (size_t)y * w;
    auto dep = [](unsigned long long k) { return (unsigned int)(k >> 32); };
    auto sof = [](unsigned long long k) { return __uint_as_float((unsigned int)(k & 0xffffffffull)); };

    const unsigned long long k = row[x];
    float sx, rad = 0.f;
    if (k) {
        sx = (float)x + eye * sof(k);
        // buraco a ate 2 px (mesma prioridade do stereo.py: x-1, x+1, x-2, x+2)
        int hd = 0;
        if (x - 1 >= 0 && !row[x - 1]) hd = -1;
        else if (x + 1 < w && !row[x + 1]) hd = 1;
        else if (x - 2 >= 0 && !row[x - 2]) hd = -1;
        else if (x + 2 < w && !row[x + 2]) hd = 1;
        if (hd) {
            unsigned long long ko = 0;
            for (int i = 1; i <= maxS + 3 && !ko; ++i) {
                int p = x + hd * i;
                if (p < 0 || p >= w) break;
                ko = row[p];
            }
            if (!ko || dep(ko) > dep(k)) sx -= hd * edge;   // o outro lado e mais perto: este e o fundo
        }
    } else {
        // oclusao: continua o FUNDO (lado mais distante), sem espelho, com desfoque vertical
        unsigned long long kl = 0, kr = 0;
        int il = 0, ir = 0;
        for (int i = 0; i <= maxS && x - i >= 0; ++i) if (row[x - i]) { kl = row[x - i]; il = i; break; }
        for (int i = 0; i <= maxS && x + i < w; ++i) if (row[x + i]) { kr = row[x + i]; ir = i; break; }
        int xb = x;
        unsigned long long kb = 0;
        if (kl && (!kr || dep(kl) < dep(kr))) { kb = kl; xb = x - il; }
        else if (kr) { kb = kr; xb = x + ir; }
        if (kb) {
            float away = xb < x ? -1.f : 1.f;
            sx = (float)xb + eye * sof(kb) + away * edge;
        } else {
            sx = (float)x;
        }
        rad = 1.f + fabsf((float)(xb - x)) * 0.4f;
    }
    const size_t plane = (size_t)w * h;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, ws = 0.f;
    for (int j = -2; j <= 2; ++j) {
        float wt = 3.f - fabsf((float)j);
        float sy = (float)y + j * rad;
        acc0 += wt * bilin(img, w, h, sx, sy);
        acc1 += wt * bilin(img + plane, w, h, sx, sy);
        acc2 += wt * bilin(img + 2 * plane, w, h, sx, sy);
        ws += wt;
    }
    float* o = out + (size_t)e * 3 * plane + (size_t)y * w + x;
    o[0] = sat(acc0 / ws);
    o[plane] = sat(acc1 / ws);
    o[2 * plane] = sat(acc2 / ws);
}

}
"""


class CudaDIBR:
    def __init__(self):
        import cupy as cp
        self.cp = cp
        mod = cp.RawModule(code=SRC, options=("--std=c++14",))
        self.k_warp = mod.get_function("kWarp")
        self.k_fill = mod.get_function("kFill")

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, disp: torch.Tensor, max_disp: float, conv: float = 0.0,
                 swap: bool = False, edge_shift: float = 2.5) -> torch.Tensor:
        cp = self.cp
        _, h, w = img.shape
        im = img.float().contiguous()
        d = disp.float().contiguous()
        buf = torch.zeros(2, h, w, dtype=torch.int64, device=img.device)
        out = torch.empty(2, 3, h, w, dtype=torch.float32, device=img.device)
        sign = -1.0 if swap else 1.0
        max_s = int(abs(max_disp) * 0.5 * max(1.0, 1.0 - conv)) + 4
        blk = (32, 8, 1)
        grid = ((w + 31) // 32, (h + 7) // 8, 1)
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            P = lambda t: cp.from_dlpack(t)
            self.k_warp(grid, blk, (P(d), cp.int32(w), cp.int32(h), P(buf), cp.float32(0.5 * max_disp),
                                    cp.float32(conv), cp.float32(sign)))
            self.k_fill((grid[0], grid[1], 2), blk, (P(im), P(buf), cp.int32(w), cp.int32(h), P(out),
                                                     cp.int32(max_s), cp.float32(edge_shift)))
        return out


_impl = None


def get_dibr(mode: str = "auto"):
    """Devolve a funcao de DIBR. 'auto': CUDA se compilar E passar no auto-teste; senao PyTorch."""
    global _impl
    from .stereo import render_stereo
    if mode == "torch" or not torch.cuda.is_available():
        return render_stereo
    if _impl is not None:
        return _impl
    try:
        k = CudaDIBR()
        g = torch.Generator(device="cuda").manual_seed(0)
        img = torch.rand(3, 96, 160, device="cuda", generator=g)
        d = torch.zeros(96, 160, device="cuda")
        d[20:70, 40:90] = 0.9
        d[50:90, 100:150] = 0.5
        d += torch.rand(96, 160, device="cuda", generator=g) * 0.05
        a = k(img, d, 24.0)
        b = render_stereo(img, d, 24.0)
        bad = ((a - b).abs() > 0.05).float().mean().item()
        if bad > 0.002:
            raise RuntimeError(f"diverge da referencia em {bad * 100:.2f}% dos pixels")
        print(f"DIBR: kernel CUDA ativo (auto-teste ok, {bad * 100:.3f}% de pixels diferentes)")
        _impl = k
    except Exception as e:
        if mode == "cuda":
            raise
        print(f"AVISO: DIBR CUDA indisponivel, usando PyTorch. Motivo: {e}")
        _impl = render_stereo
    return _impl
