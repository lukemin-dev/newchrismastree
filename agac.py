#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agac.py — a 3D ASCII christmas tree that spins.

    민영이 전용 크리스마스 트리  ·  Merry Christmas, 민영!

The whole thing is a point cloud (a cone, a star, a dotted floor and its
reflection), rotated with a little trigonometry, projected through a pinhole
camera and stamped back onto the screen as characters — one glyph per cell,
nearest point wins. No engines, no shaders, just numpy + pillow.

Usage
-----
    python3 agac.py                     # render christmas_tree_gift.mp4 (10s, 720x1280, 30fps)
    python3 agac.py --still 4.2         # save a single frame as PNG (seconds into the clip)
    python3 agac.py --terminal          # spin the tree inside your terminal (no video, no ffmpeg)
    python3 agac.py --out tree.mp4      # choose the output file
    python3 agac.py --list-fonts        # show which fonts were found

Requires: python 3.9+, numpy, pillow; ffmpeg (or the `imageio-ffmpeg` wheel,
which ships a static binary) for mp4 output.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
# the postcard
# ─────────────────────────────────────────────────────────────────────────────
W, H = 720, 1280           # mobile portrait, 9:16
FPS = 30
SECONDS = 10
FRAMES = FPS * SECONDS
NAME = "민영"              # who the tree is for

# camera (world: y up, tree base at y=0, camera looks down -z... almost)
EYE_Y, EYE_Z = 1.72, 4.20
PITCH = 0.135             # tilting the head down a touch
FOCAL = 1080.0
CX, CY = W / 2.0, 524.0

TREE_H, TREE_R = 2.26, 1.12
SCENE_BOTTOM = 958         # characters are clipped above the HUD

# the character grid the whole scene is drawn on
CW, CH = 8, 11
COLS, ROWS = W // CW, H // CH

CHARS = "·.*+#@01"
CH_WEIGHTS = np.array([0.30, 0.36, 0.21, 0.09, 0.03, 0.0, 0.005, 0.005])
CROWN_WEIGHTS = np.array([0.04, 0.14, 0.36, 0.24, 0.18, 0.03, 0.005, 0.005])

PALETTE_GREEN = np.array([16, 56, 36], float)
PALETTE_MID = np.array([66, 184, 108], float)
PALETTE_LIT = np.array([170, 255, 198], float)
PALETTE_WHITE = np.array([236, 243, 239], float)

LIGHT_COLORS = [(255, 214, 96), (255, 92, 92), (108, 168, 255), (255, 255, 255), (140, 255, 190)]

FONT_CANDIDATES_MONO = [
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]
FONT_CANDIDATES_MONO_BOLD = [
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consolab.ttf",
]
FONT_CANDIDATES_KR = [
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]


def load_font(paths, size, fallback_size=None):
    """First font that exists (and opens) wins; PIL's bitmap font is the last resort."""
    for p in paths:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=fallback_size or size)
    except TypeError:
        return ImageFont.load_default()


# ─────────────────────────────────────────────────────────────────────────────
# geometry helpers
# ─────────────────────────────────────────────────────────────────────────────
def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blank_points():
    return {k: [] for k in ("x", "y", "z", "nx", "ny", "nz", "f", "ch", "ph", "rnd")}


def stack(d):
    return {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}


# ─────────────────────────────────────────────────────────────────────────────
# the scene
# ─────────────────────────────────────────────────────────────────────────────
class Scene:
    def __init__(self):
        rng = np.random.default_rng(20261225)
        self.rng = rng
        self.tree = self._build_tree(rng)
        self.floor = self._build_floor(rng)
        self.lights = self._build_lights(rng)
        self.snow_back, self.snow_front = self._build_snow(rng)
        self.bg = self._build_background()

        self.glyph_font = load_font(FONT_CANDIDATES_MONO_BOLD, 12)
        self.mono = load_font(FONT_CANDIDATES_MONO, 15)
        self.mono_s = load_font(FONT_CANDIDATES_MONO, 13)
        self.code_font = load_font(FONT_CANDIDATES_MONO, 18)
        self.code_bold = load_font(FONT_CANDIDATES_MONO_BOLD, 18)
        self.kr = load_font(FONT_CANDIDATES_KR, 26)
        self.kr_s = load_font(FONT_CANDIDATES_KR, 15)

    # ── the tree: a cone built out of tilted rings ───────────────────────────
    def _build_tree(self, rng):
        P = blank_points()
        rings = 112
        slope = TREE_R / TREE_H
        for i in range(rings):
            f = i / (rings - 1)                       # 0 = base, 1 = tip
            y = 0.045 + f * (TREE_H - 0.09)
            r = TREE_R * (0.145 + 0.855 * (1.0 - f) ** 1.30)
            n = int(round(30 + 360 * (1.0 - f) ** 0.88))
            twist = i * 0.61
            for k in range(n):
                a = 2 * math.pi * k / n + twist + rng.normal(0, 0.012)
                rr = max(r * (1.0 + rng.normal(0, 0.022)), 0.004)
                nx, ny, nz = math.cos(a), slope, math.sin(a)
                nl = math.hypot(nx, ny, nz)
                P["x"].append(rr * math.cos(a))
                P["y"].append(y + rng.normal(0, 0.006))
                P["z"].append(rr * math.sin(a))
                P["nx"].append(nx / nl)
                P["ny"].append(ny / nl)
                P["nz"].append(nz / nl)
                P["f"].append(f)
                if f > 0.845:
                    P["ch"].append(int(rng.choice(len(CHARS), p=CROWN_WEIGHTS)))
                else:
                    P["ch"].append(int(rng.choice(len(CHARS), p=CH_WEIGHTS)))
                P["ph"].append(rng.random() * 2 * math.pi)
                P["rnd"].append(rng.random())
        # the little disc on top, where the star sits
        for k in range(220):
            a = 2 * math.pi * k / 220
            rr = 0.162 * math.sqrt(rng.random())
            P["x"].append(rr * math.cos(a))
            P["y"].append(TREE_H - 0.012)
            P["z"].append(rr * math.sin(a))
            P["nx"].append(0.0); P["ny"].append(1.0); P["nz"].append(0.0)
            P["f"].append(1.0)
            P["ch"].append(int(rng.choice(len(CHARS), p=CH_WEIGHTS)))
            P["ph"].append(rng.random() * 2 * math.pi)
            P["rnd"].append(rng.random())

        # a stubby trunk so the cone has something to stand on
        for k in range(140):
            a = rng.random() * 2 * math.pi
            rr = 0.075 * math.sqrt(rng.random())
            P["x"].append(rr * math.cos(a))
            P["y"].append(rng.random() * 0.10)
            P["z"].append(rr * math.sin(a))
            P["nx"].append(math.cos(a))
            P["ny"].append(0.0)
            P["nz"].append(math.sin(a))
            P["f"].append(0.0)
            P["ch"].append(3)
            P["ph"].append(rng.random() * 2 * math.pi)
            P["rnd"].append(0.5)
        return stack(P)

    # ── the floor: a dotted slice of graph paper ─────────────────────────────
    def _build_floor(self, rng):
        P = blank_points()
        step = 0.075
        for gx in np.arange(-4.0, 4.0, step):
            for gz in np.arange(-2.6, 4.0, step):
                x = gx + rng.normal(0, 0.006)
                z = gz + rng.normal(0, 0.006)
                r = math.hypot(x, z)
                P["x"].append(x)
                P["y"].append(0.0)
                P["z"].append(z)
                P["nx"].append(0.0)
                P["ny"].append(1.0)
                P["nz"].append(0.0)
                P["f"].append(0.0)
                P["ch"].append(1 if rng.random() < 0.85 else 0)
                P["ph"].append(rng.random() * 2 * math.pi)
                P["rnd"].append(rng.random())
        return stack(P)

    # ── light bulbs wound through the branches ───────────────────────────────
    def _build_lights(self, rng):
        n = 48
        f = 1.0 - np.sqrt(rng.random(n))          # dense where the tree is wide
        f = np.clip(f, 0.06, 0.965)
        ang = rng.random(n) * 2 * math.pi
        r = TREE_R * (1 - f) ** 1.02 * 1.012
        period = rng.choice([2.0, 2.5, 10.0 / 3.0, 5.0], size=n)   # all divide 10s
        color = np.array([LIGHT_COLORS[i] for i in rng.integers(0, len(LIGHT_COLORS), n)], float)
        return dict(
            x=r * np.cos(ang), y=(0.05 + f * (TREE_H - 0.10)).astype(float), z=r * np.sin(ang),
            period=period, phase=rng.random(n) * 2 * math.pi, color=color,
        )

    # ── snow: two parallax layers, wrapped so the clip loops ─────────────────
    def _build_snow(self, rng):
        def layer(n, vmin, vmax, rmin, rmax, amin, amax):
            return dict(
                x=rng.random(n) * W,
                y0=rng.random(n),
                v=rng.integers(vmin, vmax + 1, n).astype(float),
                r=rng.uniform(rmin, rmax, n),
                a=rng.uniform(amin, amax, n),
                ph=rng.random(n) * 2 * math.pi,
            )
        return layer(150, 1, 2, 0.7, 1.6, 45, 105), layer(46, 2, 3, 1.6, 2.9, 90, 165)

    # ── static background: gradient, a faint halo, a vignette ────────────────
    def _build_background(self):
        yy = np.linspace(0.0, 1.0, H)[:, None, None]
        top = np.array([5, 8, 12], float)
        bot = np.array([10, 15, 19], float)
        bg = np.repeat(top + (bot - top) * yy, W, axis=1)
        gy, gx = np.mgrid[0:H, 0:W]
        halo = np.clip(1.0 - np.sqrt(((gx - CX) / 320.0) ** 2 + ((gy - 500) / 400.0) ** 2), 0, 1) ** 2.2
        bg = bg + halo[..., None] * np.array([9, 26, 21], float)
        vig = np.clip(1.0 - (((gx - CX) / 540.0) ** 2 + ((gy - 560.0) / 720.0) ** 2) * 0.6, 0, 1)
        bg = bg * (0.6 + 0.4 * vig[..., None])
        return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB")

    # ── projection: rotate about y, then poke through the pinhole ────────────
    def _project(self, P, theta):
        ct, st = math.cos(theta), math.sin(theta)
        X = P["x"] * ct + P["z"] * st
        Z = -P["x"] * st + P["z"] * ct
        dy = P["y"] - EYE_Y
        dz = Z - EYE_Z
        ca, sa = math.cos(PITCH), math.sin(PITCH)
        Yc = dy * ca - dz * sa
        Zc = np.maximum(-(dy * sa + dz * ca), 0.25)
        return CX + FOCAL * X / Zc, CY - FOCAL * Yc / Zc, Zc, X, Z

    # ── stamp a pile of glyphs into the character grid (nearest point wins) ──
    def _stamp(self, buf, bufcol, sx, sy, depth, chars, colors, bottom=SCENE_BOTTOM):
        cols = (sx / CW).astype(np.int32)
        rows = (sy / CH).astype(np.int32)
        keep = (
            (cols >= 0) & (cols < COLS) & (rows >= 0) & (rows < ROWS)
            & (sy < bottom) & (sy > 2) & (depth > 0.2)
        )
        if not keep.any():
            return 0
        c, r_, z = cols[keep], rows[keep], depth[keep]
        order = np.argsort(-z)                    # far first, near overwrites
        cell = r_[order] * COLS + c[order]
        buf[cell] = chars[keep][order]
        bufcol[cell] = colors[keep][order]
        return len(cell)

    def _paint(self, draw, buf, bufcol, min_lum=10):
        ids = np.nonzero(buf >= 0)[0]
        font = self.glyph_font
        drawn = 0
        for i in ids:
            col = bufcol[i]
            if int(col[0]) + int(col[1]) + int(col[2]) < min_lum:
                continue
            x = (i % COLS) * CW + CW / 2
            y = (i // COLS) * CH + CH / 2
            draw.text(
                (x, y), CHARS[buf[i]], font=font, anchor="mm",
                fill=(int(col[0]), int(col[1]), int(col[2])),
            )
            drawn += 1
        return drawn

    # ── one frame ────────────────────────────────────────────────────────────
    def render(self, t):
        theta = math.radians(20.0) + 2.0 * math.pi * (t / SECONDS)
        img = self.bg.copy()
        glow = Image.new("RGB", (W // 4, H // 4), (0, 0, 0))
        gdraw = ImageDraw.Draw(glow)

        self._snow(img, t, front=False)
        letters = 0

        buf = np.full(ROWS * COLS, -1, np.int16)
        bufcol = np.zeros((ROWS * COLS, 3), np.uint8)

        # 1. reflection — the same tree, upside down, half remembered
        src = self.tree
        M = dict(src)
        M["y"] = -src["y"] * 0.92
        sx, sy, z, _, _ = self._project(M, theta)
        fade = np.clip(1.0 + M["y"] * 2.6, 0.10, 1.0) ** 1.5
        col = PALETTE_MID * (fade[:, None] * 0.38)
        self._stamp(buf, bufcol, sx, sy, z + 0.9, src["ch"], col.clip(0, 255).astype(np.uint8))

        # 2. floor dots — a grid of tiny ink, breathing slowly
        sx, sy, z, _, _ = self._project(self.floor, theta)
        r = np.hypot(self.floor["x"], self.floor["z"])
        wave = 0.6 + 0.4 * np.sin(r * 4.2 - t * 2.0)
        lum = 0.62 * np.exp(-((r / 3.1) ** 2)) * wave
        lum += 0.16 * np.exp(-((r / 1.5) ** 2))            # brighter right under the tree
        lum *= np.where(r < 1.05, 0.45 + 0.55 * (r / 1.05), 1.0)   # soft shadow at the foot
        col = (np.array([50, 100, 78]) * lum[:, None] * 3.0).clip(0, 255)
        fbuf = np.full(ROWS * COLS, -1, np.int16)
        fcol = np.zeros((ROWS * COLS, 3), np.uint8)
        self._stamp(fbuf, fcol, sx, sy, z, self.floor["ch"], col.astype(np.uint8))

        # 3. the tree itself
        sx, sy, z, _, _ = self._project(self.tree, theta)
        ct, st = math.cos(theta), math.sin(theta)
        nX = self.tree["nx"] * ct + self.tree["nz"] * st
        nZ = -self.tree["nx"] * st + self.tree["nz"] * ct
        L = np.array([-0.42, 0.42, 0.80]); L /= np.linalg.norm(L)
        diff = np.clip(nX * L[0] + self.tree["ny"] * L[1] + nZ * L[2], 0, 1)
        rim = (1 - np.abs(nZ)) ** 2.5 * np.clip(-nX * 1.3, 0, 1) * 0.45
        ridge = 0.74 + 0.26 * np.cos(2 * math.pi * self.tree["f"] * 26.0)
        twinkle = (0.88 + 0.12 * np.sin(2 * math.pi * (t / 2.5) + self.tree["ph"])
                   + 0.08 * np.sin(2 * math.pi * (t / 5.0) + self.tree["f"] * 5.0))
        b = (0.34 + 1.12 * diff ** 1.05 + rim) * twinkle * ridge
        b = np.where(self.tree["f"] > 0.855, np.maximum(b, 0.70), b)
        b = np.where(self.tree["f"] > 0.855, b * 0.90 + 0.14, b)
        b *= 0.92 + 0.08 * np.clip(z / 4.6, 0, 1)
        sparkle = np.clip(np.sin(2 * math.pi * t / 2.5 + self.tree["ph"] * 1.7), 0, 1) ** 16
        sparkle *= (self.tree["rnd"] > 0.982)

        k = np.clip(b, 0, 1.2)[:, None]
        col = PALETTE_GREEN + (PALETTE_MID - PALETTE_GREEN) * np.clip(k * 2.0, 0, 1)
        col = col + (PALETTE_LIT - col) * np.clip((k - 0.50) * 2.6, 0, 1)
        wmix = smoothstep(0.845, 0.905, self.tree["f"])[:, None] * 0.97
        col = col * (1 - wmix) + PALETTE_WHITE * wmix
        col = col + (np.array([255, 255, 250], float) - col) * sparkle[:, None]
        self._stamp(buf, bufcol, sx, sy, z, self.tree["ch"], col.clip(0, 255).astype(np.uint8))

        # 5. bulbs — a bright glyph plus a small warm blob on the glow plate
        L_ = self.lights
        LX = L_["x"] * ct + L_["z"] * st
        LZ = -L_["x"] * st + L_["z"] * ct
        dy = L_["y"] - EYE_Y
        dz = LZ - EYE_Z
        ca, sa = math.cos(PITCH), math.sin(PITCH)
        Yc = dy * ca - dz * sa
        Zc = np.maximum(-(dy * sa + dz * ca), 0.25)
        lx = CX + FOCAL * LX / Zc
        ly = CY - FOCAL * Yc / Zc

        inten = (0.55 + 0.45 * np.sin(2 * math.pi * t / L_["period"] + L_["phase"])) ** 1.35
        lit = inten > 0.44
        d = ImageDraw.Draw(img)
        n_bulbs = 0
        for i in np.nonzero(lit)[0]:
            I = float(inten[i])
            c = L_["color"][i]
            x = (int(lx[i]) // CW) * CW + CW / 2
            y = (int(ly[i]) // CH) * CH + CH / 2
            if not (6 < x < W - 6 and 6 < y < SCENE_BOTTOM):
                continue
            d.text((x, y), "●", font=self.glyph_font, anchor="mm",
                   fill=tuple(int(v) for v in (c * (0.55 + 0.45 * I)).clip(0, 255)))
            n_bulbs += 1
            rr = 0.5 + 1.15 * I
            gdraw.ellipse([lx[i] / 4 - rr, ly[i] / 4 - rr, lx[i] / 4 + rr, ly[i] / 4 + rr],
                          fill=tuple(int(v) for v in (c * (0.30 + 0.55 * I)).clip(0, 255)))
        lights_on = int(n_bulbs)

        # 6. paint glyphs: floor first, then the tree grid on top of it
        letters_floor = self._paint(d, fbuf, fcol, min_lum=16)
        letters_tree = self._paint(d, buf, bufcol)

        # 7. the star on top
        st_x, st_y, _, _, _ = self._project(
            dict(x=np.array([0.0]), y=np.array([TREE_H + 0.09]), z=np.array([0.0])), theta
        )
        star_glyphs = self._star(img, gdraw, float(st_x[0]), float(st_y[0]), t)

        # 8. glow plate: blur, then add light
        glow = glow.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.2))
        img = ImageChops.add(img, glow)

        # 9. a few fat flakes in front of everything
        self._snow(img, t, front=True)

        letters = letters_tree + letters_floor + star_glyphs + lights_on
        self._ui(img, t, letters, lights_on, round(math.degrees(theta) % 360, 2))
        return img

    def _star(self, img, gdraw, x, y, t):
        d = ImageDraw.Draw(img)
        pulse = 0.72 + 0.28 * math.sin(2 * math.pi * t / 2.5)
        ring = [(0, 0, "*", (255, 252, 232)), (-1, 0, "+", (255, 240, 186)), (1, 0, "+", (255, 240, 186)),
                (0, -1, "+", (255, 240, 186)), (0, 1, "+", (255, 236, 180)),
                (-1, -1, ".", (255, 228, 168)), (1, -1, ".", (255, 228, 168)),
                (-1, 1, ".", (255, 222, 158)), (1, 1, ".", (255, 222, 158)),
                (-2, 0, "·", (246, 220, 150)), (2, 0, "·", (246, 220, 150)),
                (0, -2, "·", (246, 220, 150))]
        for dx, dy, ch, col in ring:
            d.text((x + dx * CW, y + dy * CH), ch, font=self.glyph_font, anchor="mm",
                   fill=tuple(int(v * (0.6 + 0.4 * pulse)) for v in col))
        rr = 3.6 * pulse
        gdraw.ellipse([x / 4 - rr, y / 4 - rr, x / 4 + rr, y / 4 + rr], fill=(120, 98, 44))
        gdraw.ellipse([x / 4 - rr * 0.45, y / 4 - rr * 0.45, x / 4 + rr * 0.45, y / 4 + rr * 0.45], fill=(228, 198, 118))
        return 11

    def _snow(self, img, t, front=False):
        layer = self.snow_front if front else self.snow_back
        d = ImageDraw.Draw(img, "RGBA")
        x = layer["x"] + 7.0 * np.sin(2 * math.pi * t / 5.0 + layer["ph"])
        y = ((layer["y0"] + layer["v"] * t / SECONDS) % 1.0) * SCENE_BOTTOM
        for i in range(len(x)):
            xx, yy, rr = float(x[i]), float(y[i]), float(layer["r"][i])
            a = int(layer["a"][i])
            d.ellipse([xx - rr, yy - rr, xx + rr, yy + rr], fill=(206, 220, 236, a))

    # ── HUD + code panel, an editor that never had an editor ─────────────────
    def _ui(self, img, t, letters, lights_on, deg):
        d = ImageDraw.Draw(img, "RGBA")

        # header: who this tree is for
        segs = [("for ", self.kr, (120, 136, 152)), (NAME, self.kr, (255, 208, 128)),
                ("  ·  Merry Christmas", self.kr, (226, 234, 243))]
        total = sum(d.textlength(s, font=f) for s, f, _ in segs) + 30
        x = CX - total / 2
        for s, f, c in segs:
            d.text((x, 34), s, font=f, fill=c, anchor="la")
            x += d.textlength(s, font=f)
        self._tree_icon(d, x + 14, 44, 22)
        d.text((CX, 78), f"{NAME}이 전용 크리스마스 트리", font=self.kr_s, fill=(104, 120, 136), anchor="ma")

        # HUD line
        d.line([(36, 964), (W - 36, 964)], fill=(28, 39, 50, 255), width=1)
        hx, hy = 36, 976
        parts = [("rotation ", (98, 114, 130), self.mono),
                 (f"{deg:06.2f}°", (196, 214, 230), self.mono),
                 ("     lights ", (98, 114, 130), self.mono),
                 (f"{lights_on}", (196, 214, 230), self.mono),
                 ("     letters ", (98, 114, 130), self.mono),
                 (f"{letters:,}", (196, 214, 230), self.mono)]
        for s, c, f in parts:
            d.text((hx, hy), s, font=f, fill=c, anchor="la")
            hx += d.textlength(s, font=f)
        d.text((W - 36, hy), "running · 30 fps", font=self.mono, fill=(98, 114, 130), anchor="ra")

        # file tab
        d.ellipse([38, 1002, 44, 1008], fill=(88, 196, 148, 255))
        d.text((50, 996), "py agac.py", font=self.mono_s, fill=(140, 158, 174), anchor="la")

        # code panel
        top, bot = 1020, 1232
        d.rounded_rectangle([36, top, W - 36, bot], radius=10, fill=(9, 13, 18, 255),
                            outline=(25, 35, 46, 255), width=1)
        lines = [
            ("78", "def shade(y, Y0, Y1):"),
            ("79", "    f = np.clip((y - Y0) / (Y1 - Y0), 0, 1)"),
            ("80", "    return 0.03 + 0.84 * (1 - f) ** 1.08"),
            ("81", ""),
            ("82", "# merry christmas, minyoung — 300 frames"),
            ("83", "tree = [shade(y, 0, TREE_H) for y in rows]"),
        ]
        y = top + 14
        for num, src in lines:
            if src:
                d.text((44, y + 4), num, font=self.mono_s, fill=(58, 74, 90), anchor="la")
                self._code_line(d, 84, y, src)
            y += 28

        d.text((W / 2, 1250), "#  python3 agac.py --terminal", font=self.mono_s,
               fill=(58, 74, 90), anchor="ma")

    def _code_line(self, d, x, y, src):
        """A five-colour approximation of a syntax highlighter."""
        import re
        pattern = re.compile(r"(#.*$)|('[^']*'|\"[^\"]*\")|(\b(?:def|return|for|in|import|as|if|else|None|True|False)\b)|(\b(?:np|math)\b)|(\b[A-Za-z_]\w*(?=\())|(\b\d+\.?\d*\b)")
        colors = {
            1: (112, 132, 148),   # comment
            2: (168, 214, 255),   # string
            3: (255, 128, 118),   # keyword
            4: (122, 196, 255),   # module
            5: (206, 168, 255),   # call
            6: (128, 200, 255),   # number
        }
        pos = 0
        for m in pattern.finditer(src):
            if m.start() > pos:
                d.text((x, y), src[pos:m.start()], font=self.code_font, fill=(198, 210, 222), anchor="la")
                x += d.textlength(src[pos:m.start()], font=self.code_font)
            gid = next(i for i in range(1, 7) if m.group(i) is not None)
            txt = m.group(0)
            d.text((x, y), txt, font=self.code_font, fill=colors[gid], anchor="la")
            x += d.textlength(txt, font=self.code_font)
            pos = m.end()
        if pos < len(src):
            d.text((x, y), src[pos:], font=self.code_font, fill=(198, 210, 222), anchor="la")

    def _tree_icon(self, d, x, y, h):
        """A four-row tree, drawn rather than typed, so no font can break it."""
        green = (120, 214, 150)
        for i, wd in enumerate((0.42, 0.62, 0.86)):
            yy = y + i * h * 0.26
            d.polygon([(x, yy), (x - wd * h * 0.5, yy + h * 0.4), (x + wd * h * 0.5, yy + h * 0.4)], fill=green)
        d.rectangle([x - h * 0.06, y + h * 0.86, x + h * 0.06, y + h], fill=(150, 112, 78))
        d.ellipse([x - 2, y - 4, x + 2, y], fill=(255, 214, 116))


# ─────────────────────────────────────────────────────────────────────────────
# output
# ─────────────────────────────────────────────────────────────────────────────
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render_mp4(out_path, scene=None):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit("ffmpeg not found — install ffmpeg or `pip install imageio-ffmpeg`.")
    scene = scene or Scene()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path,
    ]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(FRAMES):
        frame = scene.render(i / FPS)
        proc.stdin.write(frame.tobytes())
        if i % 30 == 0:
            print(f"  frame {i:3d}/{FRAMES}  ({time.time() - t0:5.1f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"wrote {out_path}  ({os.path.getsize(out_path) / 1e6:.2f} MB, {time.time() - t0:.1f}s)")


def save_still(t, path):
    Scene().render(t).save(path)
    print(f"wrote {path}")


# ─────────────────────────────────────────────────────────────────────────────
# terminal mode — same tree, no video file
# ─────────────────────────────────────────────────────────────────────────────
def terminal(seconds=600, width=76, height=42):
    """The same cloud, rasterised into terminal cells with 256-colour ink."""
    scene = Scene()
    tree, floor = scene.tree, scene.floor
    rows = height - 2
    tree_ch = tree["ch"].astype(int)
    floor_ch = floor["ch"].astype(int)
    total = f"{len(tree['x']) + len(floor['x']):,}"
    try:
        t0 = time.time()
        while True:
            t = time.time() - t0
            if t > seconds:
                break
            theta = 2 * math.pi * (t / SECONDS)

            buf = np.full(rows * width, -1, np.int16)
            lum = np.zeros(rows * width, np.float32)
            warm = np.zeros(rows * width, bool)

            for P, chs, is_tree in ((floor, floor_ch, False), (tree, tree_ch, True)):
                sx, sy, z, _, _ = scene._project(P, theta)
                c = (sx / W * width).astype(np.int32)
                r = ((sy - 70.0) / (SCENE_BOTTOM - 70.0) * rows).astype(np.int32)
                keep = (c >= 0) & (c < width) & (r >= 0) & (r < rows) & (sy > 0) & (sy < SCENE_BOTTOM)
                if not keep.any():
                    continue
                order = np.argsort(-z[keep])
                cell = (r[keep] * width + c[keep])[order]
                buf[cell] = chs[keep][order]
                v = np.clip(1.0 - (z[keep][order] - 2.6) / 2.2, 0.08, 1.0)
                lum[cell] = v if is_tree else v * 0.28
                warm[cell] = is_tree

            lines = ["\033[H", f"\033[97m  for {NAME} · Merry Christmas\033[0m"
                     f"\033[90m   rotation {math.degrees(theta) % 360:6.2f}°  ·  {total} letters\033[0m"]
            for r in range(rows):
                out, cur = [], None
                for c in range(width):
                    i = r * width + c
                    ch = buf[i]
                    if ch < 0:
                        if cur is not None:
                            out.append("\033[0m")
                            cur = None
                        out.append(" ")
                        continue
                    col = (22 + int(lum[i] * 6)) if warm[i] else 237
                    if col != cur:
                        out.append("\033[38;5;%dm" % col)
                        cur = col
                    out.append(CHARS[ch])
                lines.append("".join(out) + "\033[0m")
            sys.stdout.write("\n".join(lines) + "\033[0m\n")
            sys.stdout.flush()
            time.sleep(1 / 24)
    except KeyboardInterrupt:
        pass
    print("\033[0m\n  merry christmas, " + NAME + " — the tree is in christmas_tree_gift.mp4\n")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=f"3D ASCII christmas tree for {NAME}")
    ap.add_argument("--out", default=os.path.join(here, "christmas_tree_gift.mp4"))
    ap.add_argument("--still", type=float, default=None, metavar="SECONDS",
                    help="write one frame as PNG instead of a video")
    ap.add_argument("--png", default=None, help="path for --still")
    ap.add_argument("--terminal", action="store_true", help="spin in the terminal")
    ap.add_argument("--seconds", type=float, default=600, help="terminal mode duration")
    ap.add_argument("--list-fonts", action="store_true")
    args = ap.parse_args()

    if args.list_fonts:
        for label, cands in (("mono", FONT_CANDIDATES_MONO), ("mono-bold", FONT_CANDIDATES_MONO_BOLD),
                             ("korean", FONT_CANDIDATES_KR)):
            found = next((p for p in cands if os.path.exists(p)), None)
            print(f"{label:10s} {found or '— none, falling back —'}")
        return

    if args.still is not None:
        path = args.png or os.path.join(here, f"still_{args.still:05.2f}.png")
        save_still(args.still, path)
        return

    if args.terminal:
        terminal(args.seconds)
        return

    render_mp4(args.out)


if __name__ == "__main__":
    main()
