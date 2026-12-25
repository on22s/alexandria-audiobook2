#!/usr/bin/env python3
"""Generate deterministic 1-bit indexed PNG alpha masks for the #4002 progress bars.

Pure Python standard library (Python 3.10+ and 3.14+ compatible, zero third-party
dependencies) so bare-Python CI and unit tests can regenerate every mask in memory
and verify byte-for-byte determinism without Pillow or NumPy.

Usage:
    python tools/progress_bars/make_masks.py           # write masks to app/static/img/progress/
    python tools/progress_bars/make_masks.py --check   # verify on-disk masks match byte-for-byte
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import random
import struct
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "app" / "static" / "img" / "progress"
TILE_W = 256


# ---------------------------------------------------------------------------
# Minimal deterministic 1-bit indexed PNG encoder (pure stdlib)
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_1bit_mask_png(rows: list[list[int]]) -> bytes:
    """Encode a 2D boolean/0-1 grid as a deterministic 1-bit indexed PNG.

    Palette index 0 is transparent (alpha 0); index 1 is opaque white (alpha 255),
    for use as a CSS ``mask-image`` alpha mask.
    """
    height = len(rows)
    if height == 0:
        raise ValueError("mask height must be positive")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("mask must be non-empty and rectangular")

    packed = bytearray()
    for row in rows:
        packed.append(0)  # PNG filter type 0 (None)
        byte_val = 0
        bit_pos = 7
        for px in row:
            if px:
                byte_val |= 1 << bit_pos
            bit_pos -= 1
            if bit_pos < 0:
                packed.append(byte_val)
                byte_val = 0
                bit_pos = 7
        if bit_pos != 7:
            packed.append(byte_val)

    ihdr = struct.pack(">IIBBBBB", width, height, 1, 3, 0, 0, 0)
    plte = bytes([0, 0, 0, 255, 255, 255])
    trns = bytes([0])
    idat = zlib.compress(bytes(packed), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"PLTE", plte)
        + _png_chunk(b"tRNS", trns)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Deterministic mathematical dither matrices (Bayer 8x8, Ulichney 32x32, Atkinson)
# ---------------------------------------------------------------------------


def make_bayer8() -> list[list[float]]:
    """Exact 8x8 ordered Bayer threshold matrix in (0, 1)."""
    mat = [[0, 2], [3, 1]]
    for _ in range(2):
        n = len(mat)
        nxt = [[0] * (2 * n) for _ in range(2 * n)]
        for y in range(n):
            for x in range(n):
                v = 4 * mat[y][x]
                nxt[y][x] = v
                nxt[y][x + n] = v + 2
                nxt[y + n][x] = v + 3
                nxt[y + n][x + n] = v + 1
        mat = nxt
    return [[(v + 0.5) / 64.0 for v in row] for row in mat]


def make_blue_noise_32() -> list[list[float]]:
    """Deterministic toroidal Ulichney (1993) Void-and-Cluster 32x32 blue-noise matrix.

    Uses incremental periodic Gaussian energy updates (sigma = 1.5) with a fixed
    Mersenne Twister seed so the 32x32 threshold matrix is 100% reproducible
    across Python 3.10 and Python 3.14 with zero third-party dependencies.
    """
    n = 32
    size = n * n
    sigma = 1.5
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    # Precompute toroidal 1D Gaussian weights and flat 2D shifted kernel rows
    g1 = [math.exp(-(min(d, n - d) ** 2) * inv_2s2) for d in range(n)]
    kernel_flat: list[list[float]] = []
    for py in range(n):
        for px in range(n):
            row_k = [0.0] * size
            idx = 0
            for y in range(n):
                gy = g1[(y - py) & 31]
                for x in range(n):
                    row_k[idx] = gy * g1[(x - px) & 31]
                    idx += 1
            kernel_flat.append(row_k)

    def add_point(energy: list[float], idx: int, sign: float) -> None:
        krow = kernel_flat[idx]
        if sign > 0.0:
            for i in range(size):
                energy[i] += krow[i]
        else:
            for i in range(size):
                energy[i] -= krow[i]

    def max_one(pat: list[int], energy: list[float]) -> int:
        best_i = -1
        best_v = -1e30
        for i in range(size):
            if pat[i] and energy[i] > best_v:
                best_v = energy[i]
                best_i = i
        return best_i

    def min_zero(pat: list[int], energy: list[float]) -> int:
        best_i = -1
        best_v = 1e30
        for i in range(size):
            if not pat[i] and energy[i] < best_v:
                best_v = energy[i]
                best_i = i
        return best_i

    rng = random.Random(1993)
    n_ones = 102  # ~10% initial seed density
    pat = [0] * size
    energy = [0.0] * size
    for idx in rng.sample(range(size), n_ones):
        pat[idx] = 1
        add_point(energy, idx, 1.0)

    # Initial relaxation: swap tightest cluster with largest void until stable
    for _ in range(240):
        ci = max_one(pat, energy)
        pat[ci] = 0
        add_point(energy, ci, -1.0)
        vi = min_zero(pat, energy)
        pat[vi] = 1
        add_point(energy, vi, 1.0)
        if vi == ci:
            break

    rank = [0] * size

    # Phase 1: remove initial ones down to 0
    p1 = list(pat)
    e1 = list(energy)
    for r in range(n_ones - 1, -1, -1):
        ci = max_one(p1, e1)
        p1[ci] = 0
        add_point(e1, ci, -1.0)
        rank[ci] = r

    # Phase 2: insert ones up to half density
    p2 = list(pat)
    e2 = list(energy)
    half = size // 2
    for r in range(n_ones, half):
        vi = min_zero(p2, e2)
        p2[vi] = 1
        add_point(e2, vi, 1.0)
        rank[vi] = r

    # Phase 3: rank remaining pixels by removing clusters from inverted pattern
    p3 = [1 - v for v in p2]
    total_k = sum(kernel_flat[0])
    e3 = [total_k - v for v in e2]
    for r in range(half, size):
        ci = max_one(p3, e3)
        p3[ci] = 0
        add_point(e3, ci, -1.0)
        rank[ci] = r

    return [
        [(rank[y * n + x] + 0.5) / float(size) for x in range(n)]
        for y in range(n)
    ]


def atkinson_dither_2d(field: list[list[float]]) -> list[list[int]]:
    """Bill Atkinson (1984) 1-bit error diffusion (1/8 to 6 neighbors, 2/8 dropped)."""
    h = len(field)
    w = len(field[0])
    buf = [list(row) for row in field]
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        row = buf[y]
        out_row = out[y]
        for x in range(w):
            old = row[x]
            val = 1.0 if old >= 0.5 else 0.0
            out_row[x] = 1 if val > 0.5 else 0
            err = (old - val) * 0.125
            if x + 1 < w:
                row[x + 1] += err
            if x + 2 < w:
                row[x + 2] += err
            if y + 1 < h:
                r1 = buf[y + 1]
                if x > 0:
                    r1[x - 1] += err
                r1[x] += err
                if x + 1 < w:
                    r1[x + 1] += err
            if y + 2 < h:
                buf[y + 2][x] += err
    return out


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------------------
# 7 Bespoke Hybrid Craft Plane Generators
# ---------------------------------------------------------------------------


def build_guilloche_masks(
    bn: list[list[float]], h: int = 24
) -> dict[str, list[list[int]]]:
    """1. #script-progress-bar: Illuminated Guilloche & Quill Frieze (D + A hybrid)."""
    w = TILE_W
    mid = (h - 1) * 0.5
    amp = max(3.5, (h - 6) * 0.42)

    bed = [[0] * w for _ in range(h)]
    cross = [[0] * w for _ in range(h)]
    wave_a = [[0] * w for _ in range(h)]
    wave_b = [[0] * w for _ in range(h)]
    pause_bed = [[0] * w for _ in range(h)]
    fail_bed = [[0] * w for _ in range(h)]

    for x in range(w):
        u = x / float(w)
        theta = 2.0 * math.pi * u * 8.0
        yw1 = mid + amp * (0.78 * math.sin(theta) + 0.22 * math.sin(3.0 * theta))
        yw2 = mid - amp * (0.78 * math.sin(theta) + 0.22 * math.sin(3.0 * theta))
        yw3 = mid + amp * 0.62 * math.cos(theta * 2.0 + 0.5 * math.pi)
        yw4 = mid - amp * 0.56 * math.sin(theta + 0.5 * math.pi)
        lo = min(yw1, yw2)
        hi = max(yw1, yw2)
        for y in range(h):
            d1 = abs(y - yw1)
            d2 = abs(y - yw2)
            d3 = abs(y - yw3)
            d4 = abs(y - yw4)
            rib_a = (d1 <= 0.65) or (d2 <= 0.65)
            rib_b = (d3 <= 0.60) or (d4 <= 0.55)
            comp = ((abs(d1 - 2.0) <= 0.50) or (abs(d2 - 2.0) <= 0.50)) and (not rib_a)
            in_med = (y > lo + 1.0) and (y < hi - 1.0)
            near_ctr = abs(y - mid) <= max(2.0, amp * 0.35)
            crosshatch = ((x + y) % 4 == 0) or ((x - y) % 4 == 0)
            diamond = ((x + y) % 4 == 0) and ((x - y) % 4 == 0)
            # Laid rag-paper bokashi tooth blended into horizontal burin bed
            tooth = bn[y & 31][x & 31] < 0.96
            bed[y][x] = 1 if (tooth and ((y % 2 == 0) or in_med or d1 <= 2.6 or d2 <= 2.6)) else 0
            cross[y][x] = 1 if ((in_med and crosshatch) or comp or ((not in_med) and ((x + y) % 6 == 0))) else 0
            wave_a[y][x] = 1 if (rib_a or (in_med and near_ctr and diamond)) else 0
            nodes = (d1 <= 1.2) and (d2 <= 1.2)
            wave_b[y][x] = 1 if ((rib_b and not rib_a) or nodes) else 0
            pause_bed[y][x] = 1 if ((x + y) % 3 != 2) else 0
            fail_bed[y][x] = 1 if (((x + y) % 4 == 0) or ((x - y) % 6 == 0)) else 0

    return {
        "guilloche_bed": bed,
        "guilloche_cross": cross,
        "guilloche_wave_a": wave_a,
        "guilloche_wave_b": wave_b,
        "guilloche_pause": pause_bed,
        "guilloche_fail": fail_bed,
    }


def build_playbill_masks(
    bn: list[list[float]], b8: list[list[float]], h: int = 22
) -> dict[str, list[list[int]]]:
    """2. #casting-review-progress: Playbill & Spotlight Letterpress."""
    w = TILE_W
    mid = (h - 1) * 0.5

    bed = [[0] * w for _ in range(h)]
    ribbon_field = [[0.0] * w for _ in range(h)]
    rosette = [[0] * w for _ in range(h)]
    ribbon_b8 = [[0] * w for _ in range(h)]
    fail = [[0] * w for _ in range(h)]

    # Periodic spotlight centers every 64px along playbill ribbon
    spots = [(32.0, mid - 2.5), (96.0, mid + 2.5), (160.0, mid - 2.5), (224.0, mid + 2.5)]

    for y in range(h):
        v = y / float(max(1, h - 1))
        for x in range(w):
            u = x / float(w)
            t_bn = bn[y & 31][x & 31]
            t_b8 = b8[y & 7][x & 7]
            # Subtle woven letterpress paper stock
            bed[y][x] = 1 if (t_bn < 0.965 or ((x + y) % 4 == 0)) else 0

            # Woven diagonal halftone curtain ribbon
            diag_wave = 0.50 + 0.34 * math.sin(2.0 * math.pi * (u * 4.0 + 0.42 * v))
            ribbon_field[y][x] = _clip(diag_wave, 0.08, 0.92)
            ribbon_b8[y][x] = 1 if (ribbon_field[y][x] > t_b8) else 0

            # Spotlight bokeh rosettes (concentric stippled circles + diamond glints)
            best_d = 999.0
            for sx, sy in spots:
                dx = abs(x - sx)
                dx = min(dx, w - dx)
                d = math.hypot(dx * 0.72, y - sy)
                if d < best_d:
                    best_d = d
            in_ring = abs(best_d - 6.2) <= 0.75
            in_halo = (best_d < 5.2) and (t_bn < (0.72 - best_d * 0.10))
            in_star = (best_d <= 1.5) and (((x + y) & 1) == 0)
            rosette[y][x] = 1 if (in_ring or in_halo or in_star) else 0

            # Double-struck cancellation stripes for failed state
            fail[y][x] = 1 if (((x - y) % 8) in (0, 1, 3)) else 0

    ribbon = atkinson_dither_2d(ribbon_field)
    return {
        "playbill_bed": bed,
        "playbill_ribbon": ribbon,
        "playbill_ribbon_b8": ribbon_b8,
        "playbill_rosette": rosette,
        "playbill_fail": fail,
    }


def build_atlas_masks(
    bn: list[list[float]], b8: list[list[float]], h: int = 22
) -> dict[str, list[list[int]]]:
    """3. #preparer-progress-bar: Topographic Copperplate Atlas (C + D hybrid)."""
    w = TILE_W
    elev = [[0.0] * w for _ in range(h)]
    lo = 1e9
    hi = -1e9
    for y in range(h):
        v = (y / float(max(1, h - 1))) * 2.0 - 1.0
        for x in range(w):
            u = x / float(w)
            val = (
                0.50
                + 0.22 * math.sin(2.0 * math.pi * u * 2.0 + 0.6) * math.cos(1.55 * v)
                + 0.16 * math.cos(2.0 * math.pi * u * 3.0 - 1.45 * v + 0.5)
                + 0.11 * math.sin(2.0 * math.pi * u * 5.0 + 2.1 * v)
                + 0.07 * math.cos(2.0 * math.pi * u * 7.0 - 1.2 * v)
                - 0.10 * (v * v)
            )
            elev[y][x] = val
            if val < lo:
                lo = val
            if val > hi:
                hi = val

    span = max(1e-6, hi - lo)
    for y in range(h):
        for x in range(w):
            elev[y][x] = (elev[y][x] - lo) / span

    def quantize_bands(thresh_mat: list[list[float]], mask_mod: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        b1 = [[0] * w for _ in range(h)]
        b2 = [[0] * w for _ in range(h)]
        b3 = [[0] * w for _ in range(h)]
        for y in range(h):
            trow = thresh_mat[y & mask_mod]
            for x in range(w):
                scaled = _clip(elev[y][x] * 3.0, 0.0, 2.9999)
                base = int(scaled)
                frac = scaled - base
                band = base + (1 if frac > trow[x & mask_mod] else 0)
                if band >= 1:
                    b1[y][x] = 1
                if band >= 2:
                    b2[y][x] = 1
                if band >= 3:
                    b3[y][x] = 1
        return b1, b2, b3

    bn1, bn2, bn3 = quantize_bands(bn, 31)
    b8_1, b8_2, b8_3 = quantize_bands(b8, 7)

    # Exact 1px marching-edge topographic iso-contours
    iso = [[0] * w for _ in range(h)]
    levels = (0.24, 0.44, 0.64, 0.82)
    for y in range(h):
        y_dn = y + 1 if y + 1 < h else y
        for x in range(w):
            e_cur = elev[y][x]
            e_rt = elev[y][(x + 1) % w]
            e_dn = elev[y_dn][x]
            for lv in levels:
                if (e_cur >= lv) != (e_rt >= lv) or (e_cur >= lv) != (e_dn >= lv):
                    iso[y][x] = 1
                    break

    # Jagged fault-line contour distortion for failed state
    fail = [[0] * w for _ in range(h)]
    for y in range(h):
        v = (y / float(max(1, h - 1))) * 2.0 - 1.0
        for x in range(w):
            u = x / float(w)
            fval = _clip(elev[y][x] + 0.22 * math.sin(2.0 * math.pi * (u * 8.0 + 0.65 * v)), 0.0, 1.0)
            if (int(fval * 6.0) % 2 == 0) and ((x - y) % 4 != 2):
                fail[y][x] = 1

    return {
        "atlas_bn1": bn1,
        "atlas_bn2": bn2,
        "atlas_bn3": bn3,
        "atlas_b8_1": b8_1,
        "atlas_b8_2": b8_2,
        "atlas_b8_3": b8_3,
        "atlas_iso": iso,
        "atlas_fail": fail,
    }


def build_blueprint_masks(
    bn: list[list[float]], b8: list[list[float]], h: int = 22
) -> dict[str, list[list[int]]]:
    """4. #dsb-progress-bar: Blueprint & Vernier Punch-Card."""
    w = TILE_W
    grid = [[0] * w for _ in range(h)]
    bands = [[0] * w for _ in range(h)]
    bands_b8 = [[0] * w for _ in range(h)]
    punch = [[0] * w for _ in range(h)]
    fail = [[0] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            t_bn = bn[y & 31][x & 31]
            t_b8 = b8[y & 7][x & 7]
            # Architectural blueprint drafting bed with crisp 8px registration lines
            is_sprocket = (y <= 1 or y >= h - 2) and (x % 8 in (2, 3, 4))
            if not is_sprocket:
                grid[y][x] = 1 if (t_bn < 0.94 or (x % 8 == 0) or (y % 8 == 0)) else 0

            # Multi-ink stipple-hatched batch bands across 16px punch-card columns
            col_idx = x // 16
            in_col_body = (x % 16) not in (0, 15) and (3 <= y <= h - 4)
            hatch = ((x + y) % 4 == 0) if (col_idx % 2 == 0) else ((x - y) % 4 == 0)
            density = 0.58 if (col_idx % 2 == 0) else 0.34
            if in_col_body and (hatch or t_bn < density):
                bands[y][x] = 1
            if in_col_body and (hatch or t_b8 < density):
                bands_b8[y][x] = 1

            # Deterministic Hollerith punch-card slots (3 rows of crisp rectangular cards)
            slot_col = x % 16
            if 4 <= slot_col <= 11:
                row_code = ((col_idx * 5 + 3) % 7)
                if (row_code & 1) and (5 <= y <= 7):
                    punch[y][x] = 1
                if (row_code & 2) and (10 <= y <= 12):
                    punch[y][x] = 1
                if (row_code & 4) and (15 <= y <= 17):
                    punch[y][x] = 1
            # Vernier micro-index ticks along inner top/bottom rails
            if (y == 2 or y == h - 3) and (x % 4 == 0):
                punch[y][x] = 1

            # Redline revision diagonal slashes for failed state
            fail[y][x] = 1 if (((x + y) % 6) in (0, 1)) else 0

    return {
        "blueprint_grid": grid,
        "blueprint_bands": bands,
        "blueprint_bands_b8": bands_b8,
        "blueprint_punch": punch,
        "blueprint_fail": fail,
    }


def build_risograph_masks(
    bn: list[list[float]], b8: list[list[float]], h: int = 24
) -> dict[str, list[list[int]]]:
    """5. #vl-progress-bar: Risograph & Woodblock Acoustic Press (A + C hybrid)."""
    w = TILE_W
    base = [[0] * w for _ in range(h)]
    swell1_f = [[0.0] * w for _ in range(h)]
    swell2_f = [[0.0] * w for _ in range(h)]
    harmonic = [[0] * w for _ in range(h)]
    b8_d1 = [[0] * w for _ in range(h)]
    b8_d2 = [[0] * w for _ in range(h)]
    fail = [[0] * w for _ in range(h)]

    for y in range(h):
        v = y / float(max(1, h - 1))
        for x in range(w):
            u = x / float(w)
            t_bn = bn[y & 31][x & 31]
            t_b8 = b8[y & 7][x & 7]
            tooth = 0.972 - 0.028 * abs(math.sin(2.0 * math.pi * u * 4.0 + 0.9 * v))
            b_px = 1 if t_bn < tooth else 0
            base[y][x] = b_px

            grain = 0.09 * math.sin(2.0 * math.pi * (y / 5.0) + 2.0 * math.sin(2.0 * math.pi * u * 2.0))
            s1 = (
                0.50
                + 0.36 * math.sin(2.0 * math.pi * (u * 1.5 - 0.10) + 1.15 * v)
                + 0.14 * math.cos(2.0 * math.pi * (u * 3.5 + 0.55 * v))
            )
            s2 = (
                0.38
                + 0.36 * math.sin(2.0 * math.pi * (u * 2.0 + 0.22) - 1.35 * v)
                + 0.14 * math.sin(2.0 * math.pi * (u * 4.0 - 0.45 * v))
            )
            f1 = _clip(s1 + grain, 0.06, 0.94)
            f2 = _clip(s2 - 0.5 * grain, 0.04, 0.88)
            swell1_f[y][x] = f1
            swell2_f[y][x] = f2
            b8_d1[y][x] = 1 if (b_px and f1 > t_b8) else 0
            b8_d2[y][x] = 1 if (b_px and f2 > t_b8) else 0

            # 1px interlaced acoustic harmonic contour curves + woodblock crest glints
            y_h1 = (h - 1) * (0.5 + 0.34 * math.sin(2.0 * math.pi * u * 3.0))
            y_h2 = (h - 1) * (0.5 + 0.24 * math.sin(2.0 * math.pi * u * 6.0 + 0.9))
            on_h = (abs(y - y_h1) <= 0.55) or (abs(y - y_h2) <= 0.50)
            ridge = math.exp(-((s2 - 0.66) ** 2) / 0.0065)
            harmonic[y][x] = 1 if (b_px and (on_h or (ridge > 0.64 and t_bn < 0.78))) else 0

            diag = (x + y) % 8
            fail[y][x] = 1 if (b_px and (diag < 4 or t_bn < 0.28)) else 0

    d1_raw = atkinson_dither_2d(swell1_f)
    d2_raw = atkinson_dither_2d(swell2_f)
    drum1 = [[1 if (base[y][x] and d1_raw[y][x]) else 0 for x in range(w)] for y in range(h)]
    # Deliberate +1px Risograph overprint registration shift
    drum2 = [[1 if (base[y][x] and d2_raw[y][(x - 1) % w]) else 0 for x in range(w)] for y in range(h)]

    # 16x24 feathered Atkinson wet-ink roller frontier (airy left -> solid track paper right)
    edge_field = [
        [0.14 + (0.81 * x / 15.0) for x in range(16)]
        for _ in range(h)
    ]
    edge = atkinson_dither_2d(edge_field)

    return {
        "riso_base": base,
        "riso_drum1": drum1,
        "riso_drum2": drum2,
        "riso_b8_1": b8_d1,
        "riso_b8_2": b8_d2,
        "riso_harmonic": harmonic,
        "riso_fail": fail,
        "riso_edge": edge,
    }


def build_phosphor_masks(
    bn: list[list[float]], b8: list[list[float]], h: int = 22
) -> dict[str, list[list[int]]]:
    """6. #lora-progress-bar: Phosphor Lattice & Epoch Trace (matte, zero gloss)."""
    w = TILE_W
    mid = (h - 1) * 0.5
    amp = max(4.0, (h - 5) * 0.44)

    bed = [[0] * w for _ in range(h)]
    braid1_f = [[0.0] * w for _ in range(h)]
    braid1_b8 = [[0] * w for _ in range(h)]
    braid2 = [[0] * w for _ in range(h)]
    fail = [[0] * w for _ in range(h)]

    for x in range(w):
        u = x / float(w)
        # Phase-locked Lissajous harmonic braid (3:2 and 5:4 ratios)
        y1 = mid + amp * math.sin(2.0 * math.pi * u * 4.0)
        y2 = mid + amp * math.sin(2.0 * math.pi * u * 6.0 + math.pi * 0.5)
        y3 = mid + amp * 0.72 * math.cos(2.0 * math.pi * u * 4.0 + math.pi * 0.25)
        for y in range(h):
            t_b8 = b8[y & 7][x & 7]
            # Fine matte scan-lattice ground (even rows + micro-column dot lattice)
            bed[y][x] = 1 if ((y % 2 == 0) or (x % 4 != 3)) else 0

            d1 = min(abs(y - y1), abs(y - y2))
            halo = math.exp(-(d1 * d1) / 5.5)
            braid1_f[y][x] = _clip(0.14 + 0.84 * halo, 0.05, 0.96)
            braid1_b8[y][x] = 1 if (braid1_f[y][x] > t_b8) else 0

            # Crisp 1px Lissajous core curves + phase-lock intersection nodes
            on_core = (abs(y - y1) <= 0.60) or (abs(y - y3) <= 0.55)
            node = (abs(y - y1) <= 1.2) and (abs(y - y2) <= 1.2)
            braid2[y][x] = 1 if (on_core or node) else 0

            # Clipped harmonic dropout slices for failed state
            fail[y][x] = 1 if (((x // 6) % 3 != 1) and ((y % 3 == 0) or abs(y - mid) <= 1.0)) else 0

    braid1 = atkinson_dither_2d(braid1_f)
    return {
        "phosphor_bed": bed,
        "phosphor_braid1": braid1,
        "phosphor_braid1_b8": braid1_b8,
        "phosphor_braid2": braid2,
        "phosphor_fail": fail,
    }


def build_vfd_masks(
    bn: list[list[float]], h: int = 18
) -> dict[str, list[list[int]]]:
    """7. #full-progress-bar: Precision Hi-Fi Mastering Deck VFD Console + tp-sm shuttle."""
    w = TILE_W
    mid = (h - 1) * 0.5

    cell = [[0] * w for _ in range(h)]
    rms = [[0] * w for _ in range(h)]
    peak = [[0] * w for _ in range(h)]
    fail = [[0] * w for _ in range(h)]

    for x in range(w):
        col_ok = (x % 4) != 3
        col_idx = x // 4
        t = col_idx / 64.0
        phrase = 0.52 + 0.48 * math.sin(2.0 * math.pi * t * 3.0 + 0.35)
        syllables = (
            0.46
            + 0.32 * math.sin(2.0 * math.pi * t * 11.0 + 1.1)
            + 0.22 * math.cos(2.0 * math.pi * t * 17.0 - 0.6)
            + 0.14 * math.sin(2.0 * math.pi * t * 27.0 + 2.1)
        )
        amp = _clip(0.16 + 0.82 * _clip(phrase, 0.14, 1.0) * _clip(syllables, 0.12, 1.0), 0.16, 0.98)
        fail_amp = 0.16 if (col_idx % 9) < 2 else 0.92
        for y in range(h):
            row_ok = (y % 3) != 2
            dist = abs(y - mid) / max(1.0, mid)
            t_bn = bn[y & 31][x & 31]

            if col_ok and row_ok:
                cell[y][x] = 1
                in_rms = dist <= amp * 0.78
                fringe = (amp * 0.78 < dist <= amp * 0.94) and (t_bn < 0.52)
                if in_rms or fringe:
                    rms[y][x] = 1
                in_fail = dist <= fail_amp * 0.82
                if in_fail and y not in (int(mid), int(mid) - 1):
                    fail[y][x] = 1

            # Inner vocal-formant core + Nakamichi floating peak-hold dots
            if col_ok:
                in_core = dist <= amp * 0.38
                peak_hold = (amp > 0.62) and (abs(dist - min(0.98, amp + 0.08)) < 0.09)
                if in_core or peak_hold:
                    peak[y][x] = 1

    # 16x18 Atkinson phosphor-bloom playhead apron (bright right -> feathered left)
    bloom_field = [
        [0.12 + (0.84 * x / 15.0) for x in range(16)]
        for _ in range(h)
    ]
    bloom_raw = atkinson_dither_2d(bloom_field)
    bloom = [
        [1 if (bloom_raw[y][x] and (x % 4 != 3) and (y % 3 != 2)) else 0 for x in range(16)]
        for y in range(h)
    ]

    return {
        "vfd_cell": cell,
        "vfd_rms": rms,
        "vfd_peak": peak,
        "vfd_bloom": bloom,
        "vfd_fail": fail,
    }


def generate_all_masks() -> dict[str, bytes]:
    """Generate every deterministic 1-bit PNG alpha mask and return {filename: png_bytes}."""
    b8 = make_bayer8()
    bn = make_blue_noise_32()
    planes: dict[str, list[list[int]]] = {}
    planes.update(build_guilloche_masks(bn))
    planes.update(build_playbill_masks(bn, b8))
    planes.update(build_atlas_masks(bn, b8))
    planes.update(build_blueprint_masks(bn, b8))
    planes.update(build_risograph_masks(bn, b8))
    planes.update(build_phosphor_masks(bn, b8))
    planes.update(build_vfd_masks(bn))
    return {f"{name}.png": encode_1bit_mask_png(grid) for name, grid in sorted(planes.items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing files under app/static/img/progress/ match regenerated bytes.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Target directory for generated PNG masks.",
    )
    args = parser.parse_args(argv)
    masks = generate_all_masks()
    out_dir: Path = args.out_dir

    if args.check:
        missing = []
        mismatched = []
        extra = []
        if not out_dir.is_dir():
            print(f"ERROR: mask directory missing: {out_dir}", file=sys.stderr)
            return 1
        existing = {p.name for p in out_dir.glob("*.png")}
        for name, expected in masks.items():
            target = out_dir / name
            if not target.is_file():
                missing.append(name)
            elif target.read_bytes() != expected:
                mismatched.append(name)
        extra = sorted(existing - set(masks))
        if missing or mismatched or extra:
            if missing:
                print(f"Missing masks: {', '.join(missing)}", file=sys.stderr)
            if mismatched:
                print(f"Mismatched masks: {', '.join(mismatched)}", file=sys.stderr)
            if extra:
                print(f"Unexpected masks: {', '.join(extra)}", file=sys.stderr)
            return 1
        total_bytes = sum(len(b) for b in masks.values())
        print(f"OK: {len(masks)} masks verified ({total_bytes} bytes total).")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale generated PNGs no longer produced by the manifest
    for old in sorted(out_dir.glob("*.png")):
        if old.name not in masks:
            old.unlink()
    for name, raw in masks.items():
        (out_dir / name).write_bytes(raw)
    total_bytes = sum(len(b) for b in masks.values())
    digest = hashlib.sha256(b"".join(masks[k] for k in sorted(masks))).hexdigest()[:16]
    print(f"Wrote {len(masks)} deterministic 1-bit PNG masks ({total_bytes} bytes, sha256:{digest}) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
