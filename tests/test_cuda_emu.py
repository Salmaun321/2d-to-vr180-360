"""Compila o kernel CUDA do DIBR como C++ (emulando blocos/threads na CPU) e compara com o PyTorch.
Garante que a logica do kernel e a mesma da referencia, sem precisar de GPU."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest
import torch

from vrconv.stereo import render_stereo
from vrconv.stereo_cuda import SRC

PRE = r'''
#include <cmath>
#include <cstring>
#include <cstddef>
#include <algorithm>
using std::min; using std::max;
struct D3 { int x, y, z; };
static D3 blockIdx, threadIdx, blockDim;
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
static inline unsigned int __float_as_uint(float f){unsigned int u; memcpy(&u,&f,4); return u;}
static inline float __uint_as_float(unsigned int u){float f; memcpy(&f,&u,4); return f;}
static inline int __float2int_rn(float f){return (int)nearbyintf(f);}
static inline unsigned long long atomicMax(unsigned long long* p, unsigned long long v){unsigned long long o=*p; if(v>o)*p=v; return o;}
'''
POST = r'''
extern "C" void run(const float* disp, const float* img, int w, int h, unsigned long long* buf, float* out,
                    float k1, float conv, float sign, int maxS, float edge) {
  blockDim = {32, 8, 1};
  int gx = (w + 31) / 32, gy = (h + 7) / 8;
  for (int by = 0; by < gy; ++by) for (int bx = 0; bx < gx; ++bx) { blockIdx = {bx, by, 0};
    for (int ty = 0; ty < 8; ++ty) for (int tx = 0; tx < 32; ++tx) { threadIdx = {tx, ty, 0}; kWarp(disp, w, h, buf, k1, conv, sign); } }
  for (int z = 0; z < 2; ++z) for (int by = 0; by < gy; ++by) for (int bx = 0; bx < gx; ++bx) { blockIdx = {bx, by, z};
    for (int ty = 0; ty < 8; ++ty) for (int tx = 0; tx < 32; ++tx) { threadIdx = {tx, ty, 0}; kFill(img, buf, w, h, out, maxS, edge); } }
}
'''


@pytest.mark.skipif(not shutil.which("g++"), reason="sem g++")
@pytest.mark.parametrize("conv,swap,noise", [(0.0, False, 0.05), (0.3, False, 0.05), (0.0, False, 0.4), (0.3, True, 0.4)])
def test_kernel_matches_torch(tmp_path, conv, swap, noise):
    src = tmp_path / "k.cpp"
    so = tmp_path / "k.so"
    src.write_text(PRE + SRC + POST)
    subprocess.run(["g++", "-O1", "-std=c++14", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    g = torch.Generator().manual_seed(0)
    h, w, md = 96, 160, 24.0
    img = torch.rand(3, h, w, generator=g)
    d = torch.zeros(h, w); d[20:70, 40:90] = 0.9; d[50:90, 100:150] = 0.5
    d += torch.rand(h, w, generator=g) * noise
    buf = np.zeros((2, h, w), np.uint64)
    out = np.zeros((2, 3, h, w), np.float32)
    im = np.ascontiguousarray(img.numpy())
    dd = np.ascontiguousarray(d.numpy())
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.run(P(dd), P(im), w, h, P(buf), P(out), ctypes.c_float(0.5 * md), ctypes.c_float(conv),
            ctypes.c_float(-1.0 if swap else 1.0), int(md * 0.5 * max(1.0, 1.0 - conv)) + 4, ctypes.c_float(2.5))
    ref = render_stereo(img, d, md, conv, swap)
    assert (torch.from_numpy(out) - ref).abs().max() < 1e-3
