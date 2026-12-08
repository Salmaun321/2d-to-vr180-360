"""Injeta metadados esfericos (Spherical Video V2) no MP4: caixas st3d + sv3d na entrada da
amostra de video (hvc1/hev1/avc1).

- st3d: modo estereo (1 = em cima/embaixo, 2 = lado a lado)
- sv3d/proj/equi: projecao equiretangular; no VR180 os limites esquerdo/direito cortam 25% cada
  (o video cobre so a metade da frente da esfera)

E o mesmo que o Spatial Media Metadata Injector do Google faz. Players como o do Pico, DeoVR,
Skybox, HereSphere e o YouTube usam isso para saber que e VR180/360 estereo (e nao um SBS plano).
O ffmpeg nao tem opcao de linha de comando para gravar essas caixas, por isso o pos-processo.
"""
from __future__ import annotations

import os
import shutil
import struct

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}
VIDEO_ENTRIES = {b"hvc1", b"hev1", b"avc1", b"avc3"}


def _box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + typ + payload


def _full(typ: bytes, payload: bytes, version: int = 0, flags: int = 0) -> bytes:
    return _box(typ, struct.pack(">I", (version << 24) | flags) + payload)


def spherical_boxes(mode: str) -> bytes:
    st3d = _full(b"st3d", bytes([2 if mode == "180" else 1]))
    svhd = _full(b"svhd", b"vrconv\x00")
    prhd = _full(b"prhd", struct.pack(">iii", 0, 0, 0))
    q = 0x40000000 if mode == "180" else 0  # 0.32 fixo: 0.25 de cada lado
    equi = _full(b"equi", struct.pack(">IIII", 0, 0, q, q))
    sv3d = _box(b"sv3d", svhd + _box(b"proj", prhd + equi))
    return st3d + sv3d


def _children(buf: bytes, start: int, end: int):
    p = start
    while p + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[p:p + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[p + 8:p + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - p
        if size < hdr or p + size > end:
            raise ValueError(f"caixa invalida '{typ!r}' em {p}")
        yield p, size, hdr, typ
        p += size


def _top_level(path: str):
    with open(path, "rb") as f:
        f.seek(0, 2)
        total = f.tell()
        p = 0
        while p + 8 <= total:
            f.seek(p)
            size, typ = struct.unpack(">I4s", f.read(8))
            hdr = 8
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
                hdr = 16
            elif size == 0:
                size = total - p
            yield p, size, hdr, typ
            p += size


def _find_video_entry(moov: bytes):
    """Caminho [(offset, hdr)] de moov ate a entrada de video dentro do stsd do trak de video."""
    for tp, tsz, thdr, ttyp in _children(moov, 8, len(moov)):
        if ttyp != b"trak":
            continue
        path = [(tp, thdr)]
        is_video = False
        found = None
        node = (tp, tsz, thdr)  # desce trak -> mdia -> (hdlr) minf -> stbl -> stsd
        for want in (b"mdia", b"minf", b"stbl", b"stsd"):
            nxt = None
            for cp, csz, chdr, ctyp in _children(moov, node[0] + node[2], node[0] + node[1]):
                if ctyp == b"hdlr" and moov[cp + chdr + 8:cp + chdr + 12] == b"vide":
                    is_video = True
                if ctyp == want:
                    nxt = (cp, csz, chdr)
            if not nxt:
                break
            path.append((nxt[0], nxt[2]))
            node = nxt
        else:
            stsd_p, stsd_sz, stsd_hdr = node
            for ep, esz, ehdr, etyp in _children(moov, stsd_p + stsd_hdr + 8, stsd_p + stsd_sz):
                if etyp in VIDEO_ENTRIES:
                    found = (ep, esz, ehdr, etyp)
                    break
        if is_video and found:
            return path, found
    return None, None


def inject(path: str, mode: str) -> bool:
    """Reescreve `path` com as caixas esfericas. Retorna False se nao foi possivel."""
    tops = list(_top_level(path))
    moov_t = next((t for t in tops if t[3] == b"moov"), None)
    mdat_t = next((t for t in tops if t[3] == b"mdat"), None)
    if not moov_t or moov_t[2] != 8:
        return False
    with open(path, "rb") as f:
        f.seek(moov_t[0])
        moov = bytearray(f.read(moov_t[1]))

    path_boxes, entry = _find_video_entry(bytes(moov))
    if not entry:
        return False
    ep, esz, ehdr, etyp = entry
    # remove caixas esfericas antigas da entrada (se rodar 2x)
    vis_start = ep + ehdr + 78  # campos fixos da VisualSampleEntry
    keep = bytearray()
    removed = 0
    for cp, csz, chdr, ctyp in _children(bytes(moov), vis_start, ep + esz):
        if ctyp in (b"st3d", b"sv3d"):
            removed += csz
        else:
            keep += moov[cp:cp + csz]
    add = spherical_boxes(mode)
    new_entry = moov[ep:vis_start] + keep + add
    delta = len(new_entry) - esz
    moov[ep:ep + esz] = new_entry

    # ajusta o tamanho da entrada e de todos os ancestrais (moov, trak, mdia, minf, stbl, stsd)
    def bump(off):
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        moov[off:off + 4] = struct.pack(">I", sz + delta)
    bump(ep)
    bump(0)
    for off, _ in path_boxes:
        bump(off)

    # moov antes do mdat (faststart): os offsets dos chunks andam `delta` bytes
    if mdat_t and moov_t[0] < mdat_t[0] and delta:
        def fix_offsets(start, end):
            for cp, csz, chdr, ctyp in _children(bytes(moov), start, end):
                if ctyp in CONTAINERS:
                    fix_offsets(cp + chdr, cp + csz)
                elif ctyp in (b"stco", b"co64"):
                    n = struct.unpack(">I", moov[cp + chdr + 4:cp + chdr + 8])[0]
                    base = cp + chdr + 8
                    if ctyp == b"stco":
                        for i in range(n):
                            o = base + 4 * i
                            moov[o:o + 4] = struct.pack(">I", struct.unpack(">I", moov[o:o + 4])[0] + delta)
                    else:
                        for i in range(n):
                            o = base + 8 * i
                            moov[o:o + 8] = struct.pack(">Q", struct.unpack(">Q", moov[o:o + 8])[0] + delta)
        fix_offsets(8, len(moov))

    tmp = path + ".tmp"
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(_limited(src, moov_t[0]), dst)
        dst.write(moov)
        src.seek(moov_t[0] + moov_t[1])
        shutil.copyfileobj(src, dst, 16 << 20)
    os.replace(tmp, path)
    return True


class _limited:
    def __init__(self, f, n):
        self.f, self.n = f, n
        f.seek(0)

    def read(self, k=-1):
        if self.n <= 0:
            return b""
        k = self.n if k < 0 else min(k, self.n)
        b = self.f.read(k)
        self.n -= len(b)
        return b
