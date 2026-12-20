# SPDX-License-Identifier: AGPL-3.0-only
# Additional Terms: see LICENSE-ADDITIONAL_TERMS-zh-CN.md (v1.6.7-r4)
"""Self-owned procedural synthetic game-scene renderer with exact ground truth.

Generates 2D/2.5D game-like frames (cel-shaded articulated characters, parallax
environment, particles, quantized color, low-resolution internal rendering and a
crisp static HUD drawn with an in-code 5x7 pixel font) without any third-party
media. Every rigid part has an analytic affine pose, so midpoint-to-A / midpoint-
to-B optical flow, source visibility masks and static HUD masks are exact by
construction.

Conventions:
  * World / output coordinates are in output pixels, origin top-left, x right, y down.
  * Flow channels are ``(fxA, fyA, fxB, fyB)`` in output-pixel units. For a GT pixel
    ``p`` at time ``t``, backward sampling uses ``A[p + flow[:2]]`` and
    ``B[p + flow[2:]]``, matching ``frameflow.ops.backward_warp``.
  * Images returned by this module are RGB uint8 ``[H, W, 3]``. Dataset wrappers
    convert to BGR float tensors as required by the GameFI model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable
import numpy as np
from PIL import Image, ImageDraw

Affine = np.ndarray
PoseFn = Callable[[float], Affine]

GENERATOR_VERSION = "synth-game-v2"


# --------------------------------------------------------------------------------------
# Affine helpers
# --------------------------------------------------------------------------------------
def _aff(tx: float = 0.0, ty: float = 0.0, rot: float = 0.0,
         sx: float = 1.0, sy: float | None = None) -> Affine:
    if sy is None:
        sy = sx
    c, s = math.cos(rot), math.sin(rot)
    return np.array(
        [[c * sx, -s * sy, tx], [s * sx, c * sy, ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _mul(*mats: Affine) -> Affine:
    out = mats[0]
    for m in mats[1:]:
        out = out @ m
    return out


def _inv(m: Affine) -> Affine:
    a, b, tx = m[0]
    c, d, ty = m[1]
    det = a * d - b * c
    inv_det = 1.0 / det if abs(det) > 1e-12 else 0.0
    ia, ib = d * inv_det, -b * inv_det
    ic, id_ = -c * inv_det, a * inv_det
    return np.array(
        [[ia, ib, -(ia * tx + ib * ty)], [ic, id_, -(ic * tx + id_ * ty)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _apply(m: Affine, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]


def _transform_pts(m: Affine, pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = m[0, 0] * pts[:, 0] + m[0, 1] * pts[:, 1] + m[0, 2]
    out[:, 1] = m[1, 0] * pts[:, 0] + m[1, 1] * pts[:, 1] + m[1, 2]
    return out


# --------------------------------------------------------------------------------------
# Polygon helpers
# --------------------------------------------------------------------------------------
def _circle_poly(r: float, cx: float = 0.0, cy: float = 0.0, n: int = 16) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)


def _capsule_poly(length: float, width: float, n: int = 7) -> np.ndarray:
    """Capsule from (0, 0) to (0, length), pivot at the top cap center."""
    r = width * 0.5
    top_ang = np.linspace(math.pi, 2.0 * math.pi, n)
    bot_ang = np.linspace(0.0, math.pi, n)
    top = np.stack([r * np.cos(top_ang), r * np.sin(top_ang)], axis=1)
    bot = np.stack([r * np.cos(bot_ang), length + r * np.sin(bot_ang)], axis=1)
    return np.vstack([top, bot])


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _line_poly(x0: float, y0: float, x1: float, y1: float, width: float) -> np.ndarray:
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        return _rect_poly(x0, y0, x0 + width, y0 + width)
    nx, ny = -dy / ln * width * 0.5, dx / ln * width * 0.5
    return np.array(
        [[x0 + nx, y0 + ny], [x1 + nx, y1 + ny], [x1 - nx, y1 - ny], [x0 - nx, y0 - ny]],
        dtype=np.float64,
    )


def _clamp_rgb(rgb, f: float = 1.0) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(c * f)))) for c in rgb)


def _mix_rgb(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] * (1.0 - t) + b[i] * t)) for i in range(3))


# --------------------------------------------------------------------------------------
# In-code 5x7 pixel font (self-owned, deterministic across environments)
# --------------------------------------------------------------------------------------
_FONT_5X7: dict[str, list[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    " ": ["00000"] * 7,
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    ":": ["00000", "00110", "00110", "00000", "00110", "00110", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
}


def _draw_pixel_text(draw: ImageDraw.ImageDraw, x: float, y: float, text: str,
                     scale: int, color: tuple[int, int, int, int],
                     shadow: tuple[int, int, int, int] | None = None) -> int:
    """Draw uppercase pixel text; returns the advance width in pixels."""
    cx = float(x)
    for ch in text.upper():
        rows = _FONT_5X7.get(ch)
        if rows is None:
            cx += 4 * scale
            continue
        for ry, row in enumerate(rows):
            for rx, bit in enumerate(row):
                if bit != "1":
                    continue
                px = int(round(cx + rx * scale))
                py = int(round(y + ry * scale))
                if shadow is not None:
                    draw.rectangle([px + scale, py + scale, px + scale * 2 - 1, py + scale * 2 - 1], fill=shadow)
                draw.rectangle([px, py, px + scale - 1, py + scale - 1], fill=color)
        cx += 6 * scale
    return int(cx - x)


# --------------------------------------------------------------------------------------
# Scene data structures
# --------------------------------------------------------------------------------------
@dataclass
class GradientLayer:
    pid: int
    pose: PoseFn
    top: tuple[int, int, int]
    bottom: tuple[int, int, int]
    y_top: float
    y_bottom: float
    bands: int = 0
    band_strength: float = 0.0


@dataclass
class ShapeSpec:
    pts: np.ndarray
    fill: tuple[int, int, int] | None = None
    outline: tuple[int, int, int] | None = None
    width: float = 1.0          # outline width in output pixels
    mask: bool = True           # contributes to the part-ID silhouette


@dataclass
class RigidPart:
    pid: int
    pose: PoseFn
    shapes: list[ShapeSpec] = field(default_factory=list)


THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "forest_night": {
        "sky_top": (16, 24, 54), "sky_bottom": (48, 76, 116),
        "far": (28, 54, 78), "mid": (34, 78, 74), "ground": (42, 70, 54),
        "ground_alt": (30, 52, 42), "prop": (64, 104, 88),
        "accent": (232, 198, 118), "outline": (14, 16, 26),
        "hud_panel": (16, 22, 34), "hud_border": (216, 224, 240),
        "bar_a": (76, 214, 112), "bar_b": (84, 152, 236),
    },
    "ruins_sunset": {
        "sky_top": (54, 38, 86), "sky_bottom": (232, 138, 96),
        "far": (96, 62, 102), "mid": (132, 82, 92), "ground": (112, 94, 110),
        "ground_alt": (82, 68, 88), "prop": (148, 122, 132),
        "accent": (255, 214, 130), "outline": (26, 18, 28),
        "hud_panel": (26, 20, 26), "hud_border": (250, 232, 208),
        "bar_a": (236, 116, 84), "bar_b": (112, 196, 224),
    },
    "dungeon": {
        "sky_top": (14, 14, 28), "sky_bottom": (48, 40, 72),
        "far": (38, 32, 62), "mid": (58, 46, 84), "ground": (66, 54, 84),
        "ground_alt": (46, 38, 62), "prop": (96, 80, 122),
        "accent": (156, 236, 146), "outline": (10, 8, 18),
        "hud_panel": (20, 16, 34), "hud_border": (206, 196, 236),
        "bar_a": (132, 232, 124), "bar_b": (116, 148, 248),
    },
    "sky_city": {
        "sky_top": (22, 52, 96), "sky_bottom": (126, 190, 226),
        "far": (52, 102, 140), "mid": (62, 128, 132), "ground": (84, 130, 122),
        "ground_alt": (60, 100, 104), "prop": (156, 196, 190),
        "accent": (255, 236, 150), "outline": (18, 24, 38),
        "hud_panel": (14, 26, 42), "hud_border": (224, 240, 252),
        "bar_a": (96, 224, 160), "bar_b": (120, 180, 250),
    },
    "snow_field": {
        "sky_top": (52, 78, 118), "sky_bottom": (196, 216, 236),
        "far": (120, 148, 188), "mid": (152, 176, 204), "ground": (214, 224, 236),
        "ground_alt": (174, 190, 214), "prop": (108, 134, 168),
        "accent": (255, 204, 112), "outline": (24, 30, 48),
        "hud_panel": (24, 32, 48), "hud_border": (236, 244, 252),
        "bar_a": (88, 214, 156), "bar_b": (120, 172, 246),
    },
}

THEME_NAMES = tuple(THEMES.keys())


# --------------------------------------------------------------------------------------
# Character rig
# --------------------------------------------------------------------------------------
class _CharacterRig:
    """Articulated 2D cel-shaded character built from affine rigid parts."""

    def __init__(self, rng: np.random.Generator, pid_start: int, width: int, height: int,
                 unit: float, cam: PoseFn, duration: float, t_ref: float,
                 motion_scale: float, palette: dict, action: str, direction: float,
                 x0: float, y0: float, size_factor: float, phase: float) -> None:
        self.rng = rng
        self.pid = pid_start
        self.cam = cam
        self.duration = duration
        self.t_ref = t_ref
        self.action = action
        self.direction = direction
        self.scale = unit * size_factor
        self.unit = unit
        self.x0 = x0
        self.y0 = y0
        self.phase = phase
        self.motion_scale = max(0.05, motion_scale)
        self.palette = palette
        self.parts: list[RigidPart] = []
        self._cache: dict[float, dict[str, Affine]] = {}

        # Palette derived colors
        outfit = palette["outfit"]
        self.col = {
            "skin": palette["skin"],
            "skin_shade": _clamp_rgb(palette["skin"], 0.82),
            "hair": palette["hair"],
            "hair_shade": _clamp_rgb(palette["hair"], 0.72),
            "outfit": outfit,
            "outfit_shade": _clamp_rgb(outfit, 0.72),
            "outfit_hi": _clamp_rgb(outfit, 1.18),
            "skirt": palette["skirt"],
            "skirt_shade": _clamp_rgb(palette["skirt"], 0.72),
            "boot": palette["boot"],
            "boot_shade": _clamp_rgb(palette["boot"], 0.7),
            "outline": palette["outline"],
            "accent": palette["accent"],
            "metal": palette.get("metal", (216, 224, 236)),
            "metal_shade": (142, 154, 174),
        }
        self.outline_w = max(1.0, 1.35 * self.scale)
        self.freq = self._pick_frequency(action)
        self.vx = self._pick_velocity(action)
        self.jump_h = float(rng.uniform(18.0, 42.0) * self.scale * min(2.5, self.motion_scale))

        self._build_shapes()
        self.bounds_x = self.x0

    def _pick_frequency(self, action: str) -> float:
        m = self.motion_scale
        base = {
            "run": self.rng.uniform(1.7, 2.5),
            "walk": self.rng.uniform(0.9, 1.4),
            "jump": self.rng.uniform(0.9, 1.4),
            "slash": self.rng.uniform(1.4, 2.4),
            "dash": self.rng.uniform(1.0, 1.6),
            "idle": self.rng.uniform(0.25, 0.55),
            "spin": self.rng.uniform(0.9, 1.5),
        }.get(action, 1.6)
        # Keep gait/action oscillations below ~0.3 cycles per frame interval to avoid
        # temporal aliasing (GT must remain a smooth in-between of A and B).
        return float(min(base * m, 0.30 / max(self.duration, 1e-4)))

    def _pick_velocity(self, action: str) -> float:
        # direction is +1/-1 in local screen x; multiplied by motion scale later
        frac = {
            "run": self.rng.uniform(0.22, 0.55),
            "walk": self.rng.uniform(0.08, 0.22),
            "jump": self.rng.uniform(0.12, 0.38),
            "slash": self.rng.uniform(0.03, 0.22),
            "dash": self.rng.uniform(0.45, 0.9),
            "idle": self.rng.uniform(0.0, 0.03),
            "spin": self.rng.uniform(0.0, 0.08),
        }.get(action, 0.2)
        return float(self.direction * frac)

    @property
    def next_pid(self) -> int:
        return self.pid

    def _add(self, name: str, shapes: list[ShapeSpec]) -> None:
        pid = self.pid
        self.pid += 1
        self.parts.append(RigidPart(pid=pid, pose=lambda t, n=name: self._matrix(n, t), shapes=shapes))

    def _shade_shape(self, pts: np.ndarray, fill: tuple[int, int, int], shade: tuple[int, int, int],
                     mask: bool = False) -> ShapeSpec:
        return ShapeSpec(pts=pts, fill=shade, mask=mask)

    def _limb_shapes(self, length: float, width: float, fill, shade, hi) -> list[ShapeSpec]:
        base = _capsule_poly(length, width)
        shapes = [
            ShapeSpec(pts=base, fill=fill, outline=self.col["outline"], width=self.outline_w, mask=True),
            ShapeSpec(pts=_rect_poly(-0.5, 1.0, width * 0.28, max(1.0, length - 1.0)), fill=shade, mask=False),
        ]
        if hi is not None:
            shapes.append(ShapeSpec(pts=_rect_poly(-width * 0.36, 1.2, -width * 0.22, max(1.5, length * 0.6)),
                                    fill=hi, mask=False))
        return shapes

    def _build_shapes(self) -> None:
        u = self.unit
        ow = self.outline_w
        c = self.col

        # Back hair / ponytail (three rigid segments)
        self._add("hair_tail_0", self._limb_shapes(12 * u, 7.5 * u, c["hair"], c["hair_shade"], c["outfit_hi"]))
        self._add("hair_tail_1", self._limb_shapes(11 * u, 6.0 * u, c["hair"], c["hair_shade"], None))
        self._add("hair_tail_2", self._limb_shapes(9 * u, 4.2 * u, c["hair"], c["hair_shade"], None))

        # Back arm
        self._add("arm_back_upper", self._limb_shapes(10.5 * u, 5.2 * u, c["outfit_shade"], c["outfit_shade"], None))
        self._add("arm_back_lower", self._limb_shapes(9.5 * u, 4.4 * u, c["skin_shade"], c["skin_shade"], None))

        # Back leg
        self._add("leg_back_thigh", self._limb_shapes(12.5 * u, 6.2 * u, c["outfit_shade"], c["outfit_shade"], None))
        self._add("leg_back_shin", self._limb_shapes(11.5 * u, 5.0 * u, c["boot_shade"], c["boot_shade"], None))
        foot = _rect_poly(-2.8 * u, -1.0 * u, 5.2 * u, 3.2 * u)
        self._add("leg_back_foot", [
            ShapeSpec(foot, fill=c["boot_shade"], outline=c["outline"], width=ow, mask=True),
        ])

        # Skirt panels (back)
        self._add("skirt_b0", self._skirt_shapes(7.5 * u, 11.5 * u, c["skirt_shade"], c["skirt_shade"]))
        self._add("skirt_b1", self._skirt_shapes(8.0 * u, 12.0 * u, c["skirt"], c["skirt_shade"]))

        # Torso
        torso = np.array([[-8.5, -22], [8.0, -22], [7.0, -4.0], [-7.0, -4.0]], dtype=np.float64) * u
        collar = np.array([[-4.5, -22], [4.0, -22], [0.0, -16.5]], dtype=np.float64) * u
        belt = _rect_poly(-7.2 * u, -7.5 * u, 7.0 * u, -4.0 * u)
        self._add("torso", [
            ShapeSpec(torso, fill=c["outfit"], outline=c["outline"], width=ow, mask=True),
            ShapeSpec(belt, fill=c["outfit_shade"], mask=False),
            ShapeSpec(collar, fill=c["outfit_hi"], mask=False),
            ShapeSpec(_circle_poly(1.6 * u, 0.0, -11.5 * u, n=8), fill=c["accent"], mask=False),
        ])

        # Front leg
        self._add("leg_front_thigh", self._limb_shapes(12.5 * u, 6.4 * u, c["outfit"], c["outfit_shade"], c["outfit_hi"]))
        self._add("leg_front_shin", self._limb_shapes(11.5 * u, 5.2 * u, c["boot"], c["boot_shade"], None))
        foot_f = _rect_poly(-2.8 * u, -1.0 * u, 5.6 * u, 3.4 * u)
        self._add("leg_front_foot", [
            ShapeSpec(foot_f, fill=c["boot"], outline=c["outline"], width=ow, mask=True),
            ShapeSpec(_rect_poly(-1.8 * u, 0.8 * u, 4.6 * u, 2.0 * u), fill=c["boot_shade"], mask=False),
        ])

        # Skirt panels (front)
        self._add("skirt_f0", self._skirt_shapes(8.2 * u, 12.5 * u, c["skirt"], c["skirt_shade"]))
        self._add("skirt_f1", self._skirt_shapes(7.5 * u, 11.5 * u, c["skirt"], c["skirt_shade"]))

        # Head with hair cap and face details
        head_base = _circle_poly(9.6 * u, 0.0, 0.0, n=18)
        hair_cap = np.array([
            [-10.2, -1.0], [-8.2, -8.5], [-2.0, -11.5], [6.0, -10.0],
            [10.2, -4.5], [9.8, 0.5], [5.0, -4.2], [-1.0, -5.4], [-6.2, -3.2], [-8.8, 1.6],
        ], dtype=np.float64) * u
        face_side = np.array([[3.0, -1.5], [8.0, 0.5], [7.0, 6.4], [2.0, 7.2], [0.0, 2.0]], dtype=np.float64) * u
        eye = _rect_poly(3.3 * u, -1.0 * u, 5.0 * u, 2.2 * u)
        self._add("head", [
            ShapeSpec(head_base, fill=c["skin"], outline=c["outline"], width=ow, mask=True),
            ShapeSpec(face_side, fill=c["skin_shade"], mask=False),
            ShapeSpec(hair_cap, fill=c["hair"], outline=c["outline"], width=ow * 0.8, mask=False),
            ShapeSpec(eye, fill=c["outline"], mask=False),
            ShapeSpec(_rect_poly(4.6 * u, 4.4 * u, 7.2 * u, 5.2 * u), fill=c["skin_shade"], mask=False),
        ])

        # Front arm (dominant) and optional weapon
        self._add("arm_front_upper", self._limb_shapes(10.5 * u, 5.6 * u, c["outfit"], c["outfit_shade"], c["outfit_hi"]))
        self._add("arm_front_lower", self._limb_shapes(9.5 * u, 4.8 * u, c["skin"], c["skin_shade"], None))
        hand = _circle_poly(2.7 * u, 0.0, 0.0, n=8)
        self._add("hand_front", [
            ShapeSpec(hand, fill=c["skin"], outline=c["outline"], width=ow, mask=True),
        ])

        if self.action == "slash" or self.rng.random() < 0.35:
            blade = np.array([
                [-2.3, -2.5], [2.3, -2.5], [1.8, 24.0], [0.0, 29.5], [-1.8, 24.0],
            ], dtype=np.float64) * u
            guard = _rect_poly(-4.5 * u, -4.8 * u, 4.5 * u, -1.6 * u)
            hilt = _rect_poly(-1.3 * u, -8.0 * u, 1.3 * u, -3.6 * u)
            self._add("weapon", [
                ShapeSpec(blade, fill=c["metal"], outline=c["outline"], width=ow, mask=True),
                ShapeSpec(_rect_poly(-0.4 * u, -1.0 * u, 0.7 * u, 21.0 * u), fill=c["metal_shade"], mask=False),
                ShapeSpec(guard, fill=c["accent"], outline=c["outline"], width=ow * 0.8, mask=False),
                ShapeSpec(hilt, fill=c["boot"], mask=False),
            ])

    def _skirt_shapes(self, w: float, h: float, fill, shade) -> list[ShapeSpec]:
        u = self.unit
        panel = np.array([
            [-w * 0.35, 0.0], [w * 0.35, 0.0], [w * 0.78, h], [0.0, h + 1.5 * u], [-w * 0.78, h],
        ], dtype=np.float64)
        trim = np.array([[-w * 0.72, h - 1.6 * u], [w * 0.74, h - 1.6 * u], [0.0, h + 1.2 * u]], dtype=np.float64)
        return [
            ShapeSpec(panel, fill=fill, outline=self.col["outline"], width=self.outline_w, mask=True),
            ShapeSpec(trim, fill=self.col["outfit_hi"], mask=False),
        ]

    # ------------------------------------------------------------------ skeleton
    def _matrix(self, name: str, t: float) -> Affine:
        mats = self._cache.get(t)
        if mats is None:
            mats = self._skeleton(t)
            self._cache = {t: mats}
        return mats[name]

    def _skeleton(self, t: float) -> dict[str, Affine]:
        dt = t - self.t_ref
        u = self.unit
        action = self.action
        phase = self.phase + 2.0 * math.pi * self.freq * dt
        mscale = self.motion_scale

        # Root trajectory (linear around t_ref, bounded in clips via velocity clamp at build)
        x = self.x0 + self.vx * self.width_ref * dt
        y = self.y0

        if action == "jump":
            y -= self.jump_h * (0.5 - 0.5 * math.cos(phase))
            lean = 0.06 * math.sin(phase * 0.5)
        elif action == "run":
            y -= 2.2 * u * abs(math.sin(phase))
            lean = 0.16 + 0.05 * math.sin(phase * 2.0)
        elif action == "walk":
            y -= 1.0 * u * abs(math.sin(phase))
            lean = 0.05 + 0.03 * math.sin(phase)
        elif action == "slash":
            lunge = 0.35 * math.sin(phase * 2.0)
            x += lunge * 10.0 * u * self.direction
            lean = 0.10 + 0.12 * math.sin(phase)
        elif action == "dash":
            lean = 0.34 + 0.04 * math.sin(phase * 2.0)
            y += 1.6 * u * math.sin(phase * 2.0)
        elif action == "spin":
            lean = 0.06
            y -= 2.0 * u * abs(math.sin(phase))
        else:  # idle
            y -= 1.0 * u * (0.5 + 0.5 * math.sin(phase))
            lean = 0.02 * math.sin(phase)

        root_rot = phase if action == "spin" else 0.0
        facing = 1.0 if self.direction >= 0 else -1.0
        if action == "spin":
            # Spin around the root in place, independent of travel direction.
            facing = 1.0
        root = _mul(
            self.cam(t),
            _aff(x, y, 0.0),
            _aff(0.0, 0.0, root_rot),
            _aff(0.0, 0.0, lean),
            _aff(0.0, 0.0, 0.0, sx=facing * self.scale, sy=self.scale),
        )

        # Gait parameters
        amp_leg = {"run": 0.95, "walk": 0.55, "jump": 0.42, "slash": 0.35, "dash": 0.55, "spin": 0.35,
                   "idle": 0.05}.get(action, 0.5)
        amp_arm = {"run": 0.85, "walk": 0.45, "jump": 0.9, "slash": 1.35, "dash": 0.55, "spin": 0.55,
                   "idle": 0.08}.get(action, 0.5)
        swing = math.sin(phase)

        # Legs (attached to pelvis/root)
        thigh_back_ang = swing * amp_leg * (-0.9 if action != "spin" else -0.5)
        thigh_front_ang = -swing * amp_leg * (0.9 if action != "spin" else 0.5)
        knee_back = max(0.0, -math.sin(phase - 0.7)) * amp_leg * 1.15
        knee_front = max(0.0, math.sin(phase - 0.4)) * amp_leg * 1.25
        if action == "jump":
            thigh_back_ang = -0.35 - 0.25 * math.sin(phase)
            thigh_front_ang = -0.55 - 0.20 * math.sin(phase)
            knee_back = 0.75 + 0.25 * math.sin(phase)
            knee_front = 0.95 + 0.20 * math.sin(phase)
        elif action == "dash":
            thigh_back_ang = 0.75
            thigh_front_ang = -0.65
            knee_back = 0.55
            knee_front = 0.85
        elif action == "idle":
            thigh_back_ang = 0.04
            thigh_front_ang = -0.04
            knee_back = 0.05
            knee_front = 0.08

        # Arms
        arm_back_ang = -swing * amp_arm
        arm_front_ang = swing * amp_arm
        elbow_back = 0.45 + 0.35 * max(0.0, -swing) * amp_arm
        elbow_front = 0.55 + 0.35 * max(0.0, swing) * amp_arm
        if action == "slash":
            # Fast sweeping slash with the front arm and weapon.
            arm_front_ang = -1.85 + 1.75 * (0.5 + 0.5 * math.sin(phase))
            arm_back_ang = 0.35 - 0.35 * math.sin(phase)
            elbow_front = 0.15 + 0.25 * max(0.0, math.cos(phase))
            elbow_back = 0.6
        elif action == "jump":
            arm_back_ang = -0.7 - 0.35 * math.sin(phase)
            arm_front_ang = 0.8 + 0.35 * math.sin(phase)
            elbow_back = 0.5
            elbow_front = 0.45
        elif action == "dash":
            arm_front_ang = -0.35
            arm_back_ang = 0.85
            elbow_front = 0.35
            elbow_back = 0.3
        elif action == "idle":
            arm_front_ang = 0.10 + 0.04 * math.sin(phase)
            arm_back_ang = -0.08 - 0.04 * math.sin(phase)
            elbow_front = 0.35
            elbow_back = 0.3

        torso = _mul(root, _aff(0.0, 0.0, 0.05 * math.sin(phase * 0.5)))
        # Head bobbing/nod
        nod = 0.04 * math.sin(phase + 0.6)
        head = _mul(torso, _aff(0.0, -35.0 * u, 0.0), _aff(0.0, 0.0, nod))

        hip_b = (-4.3 * u, 1.5 * u)
        hip_f = (4.3 * u, 1.5 * u)
        leg_back_thigh = _mul(root, _aff(*hip_b), _aff(0.0, 0.0, thigh_back_ang))
        leg_back_shin = _mul(leg_back_thigh, _aff(0.0, 12.5 * u), _aff(0.0, 0.0, knee_back))
        leg_back_foot = _mul(leg_back_shin, _aff(0.0, 11.5 * u), _aff(0.0, 0.0, -knee_back * 0.35))
        leg_front_thigh = _mul(root, _aff(*hip_f), _aff(0.0, 0.0, thigh_front_ang))
        leg_front_shin = _mul(leg_front_thigh, _aff(0.0, 12.5 * u), _aff(0.0, 0.0, knee_front))
        leg_front_foot = _mul(leg_front_shin, _aff(0.0, 11.5 * u), _aff(0.0, 0.0, -knee_front * 0.35))

        sh_b = (-7.0 * u, -20.0 * u)
        sh_f = (7.0 * u, -20.0 * u)
        arm_back_upper = _mul(torso, _aff(*sh_b), _aff(0.0, 0.0, arm_back_ang))
        arm_back_lower = _mul(arm_back_upper, _aff(0.0, 10.5 * u), _aff(0.0, 0.0, elbow_back))
        arm_front_upper = _mul(torso, _aff(*sh_f), _aff(0.0, 0.0, arm_front_ang))
        arm_front_lower = _mul(arm_front_upper, _aff(0.0, 10.5 * u), _aff(0.0, 0.0, elbow_front))
        hand_front = _mul(arm_front_lower, _aff(0.0, 9.5 * u), _aff(0.0, 0.0, 0.1))

        # Skirt panels flutter with a phase lag relative to gait.
        flutter = math.sin(phase - 0.8) * (0.10 + 0.10 * abs(swing)) * min(2.0, mscale)
        b_ang = 0.12 + flutter + 0.18
        f_ang = -0.06 + flutter * 0.8
        skirt_b0 = _mul(torso, _aff(-4.0 * u, -5.0 * u), _aff(0.0, 0.0, 0.55 + b_ang))
        skirt_b1 = _mul(torso, _aff(0.0, -5.5 * u), _aff(0.0, 0.0, 0.05 + b_ang))
        skirt_f0 = _mul(torso, _aff(3.5 * u, -5.0 * u), _aff(0.0, 0.0, -0.42 + f_ang))
        skirt_f1 = _mul(torso, _aff(-1.5 * u, -5.2 * u), _aff(0.0, 0.0, -0.16 + f_ang))

        # Hair ponytail chain attached to back of head.
        hair_sway = math.sin(phase - 1.0) * (0.16 + 0.14 * min(2.5, mscale))
        hair_base = _mul(head, _aff(-6.0 * u, -3.0 * u), _aff(0.0, 0.0, -2.15 + 0.25 * math.sin(phase)))
        hair_t0 = _mul(hair_base, _aff(0.0, 0.0, hair_sway * 0.5))
        hair_t1 = _mul(hair_t0, _aff(0.0, 11.0 * u), _aff(0.0, 0.0, 0.35 + hair_sway))
        hair_t2 = _mul(hair_t1, _aff(0.0, 10.0 * u), _aff(0.0, 0.0, 0.40 + hair_sway * 1.2))

        weapon = _mul(hand_front, _aff(0.0, 1.0 * u), _aff(0.0, 0.0, 0.5 + 0.15 * math.sin(phase * 2.0)))

        return {
            "hair_tail_0": hair_t0, "hair_tail_1": hair_t1, "hair_tail_2": hair_t2,
            "arm_back_upper": arm_back_upper, "arm_back_lower": arm_back_lower,
            "leg_back_thigh": leg_back_thigh, "leg_back_shin": leg_back_shin, "leg_back_foot": leg_back_foot,
            "skirt_b0": skirt_b0, "skirt_b1": skirt_b1,
            "torso": torso,
            "leg_front_thigh": leg_front_thigh, "leg_front_shin": leg_front_shin, "leg_front_foot": leg_front_foot,
            "skirt_f0": skirt_f0, "skirt_f1": skirt_f1,
            "head": head,
            "arm_front_upper": arm_front_upper, "arm_front_lower": arm_front_lower, "hand_front": hand_front,
            "weapon": weapon,
        }

    # Store width for root velocity scaling; populated by scene builder after construction.
    width_ref: float = 480.0


# --------------------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------------------
def _make_camera(width: int, height: int, duration: float, t_ref: float,
                 pan_vx: float, pan_vy: float,
                 zoom_amp: float, zoom_freq: float, zoom_phase: float,
                 rot_amp: float, rot_freq: float, rot_phase: float,
                 shake_amp: float, shake_freq: float, shake_phase: float) -> PoseFn:
    def cam_layer(t: float, p: float) -> Affine:
        dt = t - t_ref
        pan_x = pan_vx * dt + 0.04 * width * (math.sin(2.0 * math.pi * zoom_freq * dt + zoom_phase) - math.sin(zoom_phase))
        pan_y = pan_vy * dt
        zoom = 1.0 + zoom_amp * (math.sin(2.0 * math.pi * zoom_freq * dt + zoom_phase) - math.sin(zoom_phase))
        rot = rot_amp * (math.sin(2.0 * math.pi * rot_freq * dt + rot_phase) - math.sin(rot_phase))
        sx_off = shake_amp * width * (math.sin(2.0 * math.pi * shake_freq * dt + shake_phase) - math.sin(shake_phase))
        sy_off = shake_amp * height * (math.cos(2.0 * math.pi * shake_freq * 1.13 * dt + shake_phase) - math.cos(shake_phase))
        pp = p
        z = 1.0 + pp * (zoom - 1.0)
        shift_x = pp * pan_x + (pp ** 1.5) * sx_off
        shift_y = pp * pan_y + (pp ** 1.5) * sy_off
        return _mul(
            _aff(shift_x, shift_y, 0.0),
            _aff(width * 0.5, height * 0.5, 0.0),
            _aff(0.0, 0.0, pp * rot, z, z),
            _aff(-width * 0.5 - pp * pan_x, -height * 0.5 - pp * pan_y, 0.0),
        )
    return cam_layer


class ProceduralGameScene:
    """A deterministic synthetic game scene that can be rendered at arbitrary times."""

    def __init__(self, seed: int, width: int = 480, height: int = 288,
                 duration: float = 1.0 / 30.0, t_ref: float | None = None,
                 motion_scale: float = 1.0, render_scale: float | None = None,
                 hud: bool = True, hud_prob: float = 0.95,
                 quantize: bool = True, theme: str | None = None,
                 second_character: bool | None = None) -> None:
        if width < 32 or height < 32:
            raise ValueError("width and height must be at least 32")
        self.seed = int(seed)
        self.width = int(width)
        self.height = int(height)
        self.duration = float(max(duration, 1e-4))
        self.t_ref = self.duration * 0.5 if t_ref is None else float(t_ref)
        self.motion_scale = float(max(0.05, motion_scale))
        self.second_character = second_character
        self.unit = self.height / 288.0
        self.rng = np.random.default_rng(self.seed)

        # Internal render resolution (authentic low-res game frame upscaled to output).
        if render_scale is None:
            r = self.rng.random()
            render_scale = 1.0 if r < 0.35 else (0.75 if r < 0.7 else 0.5)
        render_scale = float(min(1.0, max(0.25, render_scale)))
        self.render_scale = render_scale
        self.iw = max(16, int(round(self.width * render_scale)))
        self.ih = max(16, int(round(self.height * render_scale)))
        self.upsample_mode = Image.Resampling.NEAREST if self.rng.random() < 0.55 else Image.Resampling.BILINEAR
        self.use_bilinear_upscale = self.upsample_mode == Image.Resampling.BILINEAR

        self.theme_name = theme if theme in THEMES else THEME_NAMES[int(self.rng.integers(0, len(THEME_NAMES)))]
        self.palette = THEMES[self.theme_name]

        # Color quantization / dithering (stylised 16-bit-ish game output).
        if quantize:
            self.quantize_bits = int(self.rng.choice([5, 6, 6]))
            self.dither = bool(self.rng.random() < 0.45)
        else:
            self.quantize_bits = 0
            self.dither = False
        bayer = np.array([
            [0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5],
        ], dtype=np.float32) / 16.0 - 0.5
        self._bayer = np.tile(bayer, (self.height // 4 + 1, self.width // 4 + 1))[: self.height, : self.width]

        # Sampling parameters
        w, h, u = self.width, self.height, self.unit
        m = self.motion_scale
        self._build_camera(m)
        self.gradients: list[GradientLayer] = []
        self.parts: list[RigidPart] = []
        self.rig_freqs: list[float] = []
        self._pid = 1
        self._build_environment()
        self._build_entities(w, h, u, m)
        self.sky_pid = 1

        # Static HUD overlay (screen space, identical on every frame)
        self.hud_overlay: Image.Image | None = None
        self.hud_mask = np.zeros((h, w), dtype=np.float32)
        if hud and self.rng.random() < hud_prob:
            self._build_hud()

    # ------------------------------------------------------------------ camera
    def _build_camera(self, m: float) -> None:
        w, h = self.width, self.height
        rng = self.rng
        action_bias = 1.0
        self.pan_vx = float(rng.uniform(-0.18, 0.18) * w * m)
        self.pan_vy = float(rng.uniform(-0.05, 0.05) * h * m)
        self.zoom_amp = float(rng.uniform(0.0, 0.055) * min(2.5, m))
        self.rot_amp = float(rng.uniform(0.0, 0.015) * min(2.5, m))
        self.shake_amp = float(rng.uniform(0.0, 0.006) * min(3.0, m)) * action_bias
        # Oscillation frequencies scale sub-linearly with motion_scale and are capped
        # at 0.30 cycles per frame interval; otherwise large motion_scale values would
        # alias (A and B near same phase while GT is at another) and GT would no longer
        # be an in-between frame. Amplitude scaling still produces large pixel motion.
        max_f = 0.30 / max(self.duration, 1e-4)
        freq_m = min(m, 2.0)
        self.zoom_freq = float(min(rng.uniform(0.5, 1.6) * freq_m, max_f))
        self.rot_freq = float(min(rng.uniform(0.4, 1.2) * freq_m, max_f))
        self.shake_freq = float(min(rng.uniform(3.0, 7.0) * freq_m, max_f))
        self._cam_params = dict(
            pan_vx=self.pan_vx, pan_vy=self.pan_vy,
            zoom_amp=self.zoom_amp, zoom_freq=self.zoom_freq, zoom_phase=float(rng.uniform(0, 2 * math.pi)),
            rot_amp=self.rot_amp, rot_freq=self.rot_freq, rot_phase=float(rng.uniform(0, 2 * math.pi)),
            shake_amp=self.shake_amp, shake_freq=self.shake_freq, shake_phase=float(rng.uniform(0, 2 * math.pi)),
        )

    def _cam_layer(self, t: float, p: float = 1.0) -> Affine:
        return _make_camera(self.width, self.height, self.duration, self.t_ref, **self._cam_params)(t, p)

    # ------------------------------------------------------------------ environment
    def _next_pid(self) -> int:
        pid = self._pid
        self._pid += 1
        if self._pid >= 250:
            raise RuntimeError("scene exceeded part-id budget")
        return pid

    def _add_gradient(self, pose: PoseFn, top, bottom, y_top: float, y_bottom: float,
                      bands: int = 0, band_strength: float = 0.0) -> int:
        pid = self._next_pid()
        self.gradients.append(GradientLayer(pid, pose, top, bottom, y_top, y_bottom, bands, band_strength))
        return pid

    def _add_part(self, pose: PoseFn, shapes: list[ShapeSpec]) -> int:
        pid = self._next_pid()
        self.parts.append(RigidPart(pid=pid, pose=pose, shapes=shapes))
        return pid

    def _build_environment(self) -> None:
        rng = self.rng
        w, h, u = self.width, self.height, self.unit
        pal = self.palette
        ow = max(1.0, 1.2 * u)
        outline = pal["outline"]
        horizon = h * rng.uniform(0.50, 0.62)

        # Sky gradient (far parallax, almost static)
        sky_pose = lambda t: self._cam_layer(t, 0.05)
        self.sky_pid = self._add_gradient(
            sky_pose, pal["sky_top"], pal["sky_bottom"], 0.0, h * 1.05,
            bands=int(rng.integers(0, 4)), band_strength=float(rng.uniform(0.0, 0.08)),
        )

        # Sun / moon disc on far layer
        if rng.random() < 0.8:
            cx = rng.uniform(0.12, 0.88) * w
            cy = rng.uniform(0.12, 0.38) * h
            rad = rng.uniform(10.0, 22.0) * u
            disc = _circle_poly(rad, 0.0, 0.0, n=18)
            halo = _circle_poly(rad * 1.35, 0.0, 0.0, n=18)
            pose = lambda t, x=cx, y=cy: _mul(self._cam_layer(t, 0.08), _aff(x, y))
            self._add_part(pose, [
                ShapeSpec(halo, fill=_mix_rgb(pal["accent"], pal["sky_bottom"], 0.65), mask=False),
                ShapeSpec(disc, fill=pal["accent"], mask=True),
            ])

        # Far ridge / skyline (parallax 0.22)
        far_shapes: list[ShapeSpec] = []
        n_far = 12
        xs = np.linspace(-w * 0.8, w * 1.8, n_far)
        if self.theme_name == "sky_city":
            for i, x0 in enumerate(xs):
                bw = rng.uniform(0.06, 0.13) * w
                bh = rng.uniform(0.12, 0.36) * h
                top = horizon - bh
                far_shapes.append(ShapeSpec(_rect_poly(x0, top, x0 + bw, h), fill=pal["far"]))
                if rng.random() < 0.6:
                    wy = top + rng.uniform(0.03, 0.08) * h
                    for k in range(int(rng.integers(1, 4))):
                        xx = x0 + rng.uniform(0.15, 0.75) * bw
                        yy = top + rng.uniform(0.08, 0.8) * bh
                        far_shapes.append(ShapeSpec(
                            _rect_poly(xx, yy, xx + 2.2 * u, yy + 3.0 * u),
                            fill=_mix_rgb(pal["accent"], pal["far"], 0.35), mask=False,
                        ))
        else:
            ridge = []
            for i, x in enumerate(xs):
                y = horizon - rng.uniform(0.04, 0.33) * h * (0.5 + 0.5 * math.sin(i * 1.3 + rng.uniform(0, 1)))
                ridge.append([x, y])
            ridge_poly = np.vstack([
                np.array([[xs[0], h + 20.0], [xs[0], horizon]]),
                np.array(ridge),
                np.array([[xs[-1], horizon], [xs[-1], h + 20.0]]),
            ])
            far_shapes.append(ShapeSpec(
                _rect_poly(-w, horizon - 4 * u, 2 * w, h + 30.0),
                fill=_mix_rgb(pal["sky_bottom"], pal["far"], 0.55), mask=True,
            ))
            far_shapes.append(ShapeSpec(ridge_poly, fill=pal["far"], mask=True))
        far_pose = lambda t: self._cam_layer(t, 0.22)
        self._add_part(far_pose, far_shapes)

        # Mid layer (parallax 0.5): hills / walls / structures
        mid_shapes: list[ShapeSpec] = []
        if self.theme_name == "sky_city":
            xs2 = np.linspace(-w * 0.5, w * 1.5, 9)
            for x0 in xs2:
                bw = rng.uniform(0.05, 0.10) * w
                bh = rng.uniform(0.16, 0.30) * h
                top = horizon + 0.03 * h - bh
                mid_shapes.append(ShapeSpec(_rect_poly(x0, top, x0 + bw, h), fill=pal["mid"],
                                            outline=outline, width=ow * 0.7))
                for k in range(int(rng.integers(1, 4))):
                    xx = x0 + rng.uniform(0.15, 0.7) * bw
                    yy = top + rng.uniform(0.2, 0.8) * bh
                    mid_shapes.append(ShapeSpec(_rect_poly(xx, yy, xx + 2.6 * u, yy + 3.4 * u),
                                                fill=_mix_rgb(pal["accent"], pal["mid"], 0.45), mask=False))
        else:
            # Rolling midground silhouettes
            xs2 = np.linspace(-w * 0.6, w * 1.6, 10)
            pts_top = [[x, horizon + 0.06 * h + rng.uniform(-0.07, 0.04) * h] for x in xs2]
            mid_poly = np.vstack([
                np.array([[xs2[0], h + 20.0]]),
                np.array(pts_top),
                np.array([[xs2[-1], h + 20.0]]),
            ])
            mid_shapes.append(ShapeSpec(mid_poly, fill=pal["mid"], outline=outline, width=ow * 0.6))
        mid_pose = lambda t: self._cam_layer(t, 0.5)
        self._add_part(mid_pose, mid_shapes)

        # Ground plane with perspective grid / tiles (parallax 1.0)
        ground_shapes: list[ShapeSpec] = []
        ground_poly = np.array([
            [-w, horizon], [2 * w, horizon], [2 * w, 2 * h], [-w, 2 * h],
        ], dtype=np.float64)
        ground_shapes.append(ShapeSpec(ground_poly, fill=pal["ground"], mask=True))
        vp_x = w * rng.uniform(0.38, 0.62)
        vp_y = horizon - rng.uniform(0.01, 0.06) * h
        grid_col = _mix_rgb(pal["ground_alt"], pal["outline"], 0.25)
        grid_w = max(1.0, 1.1 * u)
        # Horizontal depth lines
        for k in range(1, 9):
            frac = (k / 9.0) ** 1.8
            yy = horizon + (h * 1.02 - horizon) * frac
            ground_shapes.append(ShapeSpec(_line_poly(-w, yy, 2 * w, yy, grid_w), fill=grid_col, mask=True))
        # Perspective lines to vanishing point
        for k in range(-9, 12):
            xb = vp_x + (k + rng.uniform(-0.15, 0.15)) * w * 0.22
            ground_shapes.append(ShapeSpec(_line_poly(vp_x, vp_y, xb, h * 1.04, grid_w), fill=grid_col, mask=True))

        # Midground props: pillars / trees / crystals placed along the horizon
        n_props = int(rng.integers(2, 5))
        for _ in range(n_props):
            px = rng.uniform(0.05, 0.95) * w
            base_y = horizon + rng.uniform(0.02, 0.12) * h
            if self.theme_name in ("forest_night", "snow_field"):
                th = rng.uniform(0.18, 0.34) * h
                tw = rng.uniform(6.0, 11.0) * u
                trunk = _rect_poly(-tw * 0.35, -th * 0.25, tw * 0.35, 0.0)
                crown = np.array([
                    [-tw * 1.5, -th * 0.2], [-tw * 0.8, -th * 0.62], [-tw * 0.35, -th * 0.55],
                    [0.0, -th], [tw * 0.4, -th * 0.58], [tw * 0.9, -th * 0.66], [tw * 1.45, -th * 0.2],
                ], dtype=np.float64)
                shapes = [
                    ShapeSpec(trunk, fill=_clamp_rgb(pal["prop"], 0.55), outline=outline, width=ow * 0.8, mask=True),
                    ShapeSpec(crown, fill=pal["prop"], outline=outline, width=ow, mask=True),
                    ShapeSpec(crown * np.array([0.55, 0.6]) + np.array([0.0, -th * 0.25]),
                              fill=_clamp_rgb(pal["prop"], 1.18), mask=False),
                ]
            else:
                ph = rng.uniform(0.18, 0.38) * h
                pw = rng.uniform(7.0, 14.0) * u
                body = _rect_poly(-pw * 0.5, -ph, pw * 0.5, 0.0)
                cap = _rect_poly(-pw * 0.72, -ph - 4.0 * u, pw * 0.72, -ph + 2.0 * u)
                shapes = [
                    ShapeSpec(body, fill=pal["prop"], outline=outline, width=ow, mask=True),
                    ShapeSpec(_rect_poly(-pw * 0.5, -ph, -pw * 0.12, 0.0),
                              fill=_clamp_rgb(pal["prop"], 0.72), mask=False),
                    ShapeSpec(cap, fill=_clamp_rgb(pal["prop"], 1.15), outline=outline, width=ow * 0.8, mask=True),
                ]
            shift = _aff(px, base_y)
            pose = lambda t, s=shift: _mul(self._cam_layer(t, 1.0), s)
            self._add_part(pose, shapes)

        ground_pose = lambda t: self._cam_layer(t, 1.0)
        self._add_part(ground_pose, ground_shapes)

        # Foreground dark frame (parallax 1.25) for occlusion / fast motion boundaries
        if rng.random() < 0.6:
            fg_shapes: list[ShapeSpec] = []
            for _ in range(int(rng.integers(1, 3))):
                side = int(rng.choice([-1, 1]))
                fw = rng.uniform(0.10, 0.22) * w
                fh = rng.uniform(0.16, 0.30) * h
                y0 = h - fh
                pts = np.array([
                    [0.0, h + 10.0], [0.0, y0 + fh * 0.35], [fw * 0.25, y0 + fh * 0.1],
                    [fw * 0.55, y0], [fw, y0 + fh * 0.3], [fw, h + 10.0],
                ], dtype=np.float64)
                if side > 0:
                    pts[:, 0] = fw - pts[:, 0]
                    pts[:, 0] += w - fw
                fg_shapes.append(ShapeSpec(pts, fill=_clamp_rgb(pal["outline"], 1.35),
                                           outline=outline, width=ow * 1.2, mask=True))
            fg_pose = lambda t: self._cam_layer(t, 1.25)
            self._add_part(fg_pose, fg_shapes)

    # ------------------------------------------------------------------ entities
    def _char_palette(self, rng) -> dict:
        hair_choices = [(232, 122, 152), (96, 152, 232), (244, 196, 96), (168, 116, 228),
                        (232, 232, 238), (112, 208, 174), (236, 132, 84)]
        outfit_choices = [(64, 96, 156), (132, 64, 118), (196, 84, 96), (54, 134, 122),
                          (86, 82, 136), (176, 122, 72)]
        skirt_choices = [(226, 172, 186), (150, 104, 196), (232, 208, 132), (116, 168, 224),
                         (198, 226, 228), (236, 186, 146)]
        boot_choices = [(68, 52, 76), (128, 70, 62), (52, 72, 96), (96, 84, 58)]
        hair = hair_choices[int(rng.integers(0, len(hair_choices)))]
        outfit = outfit_choices[int(rng.integers(0, len(outfit_choices)))]
        skirt = skirt_choices[int(rng.integers(0, len(skirt_choices)))]
        boot = boot_choices[int(rng.integers(0, len(boot_choices)))]
        return {
            "hair": hair, "skin": (248, 216, 192), "outfit": outfit, "skirt": skirt,
            "boot": boot, "accent": self.palette["accent"], "outline": self.palette["outline"],
            "metal": (222, 230, 242),
        }

    def _build_entities(self, w: int, h: int, u: float, m: float) -> None:
        rng = self.rng
        actions = ["run", "run", "slash", "jump", "walk", "dash", "idle", "spin"]
        action = actions[int(rng.integers(0, len(actions)))]
        self.primary_action = action
        motion = self.motion_scale

        # Camera shake stronger for impactful actions
        if action in ("slash", "dash", "jump"):
            self._cam_params["shake_amp"] *= 1.8
            self._cam_params["shake_freq"] = min(
                self._cam_params["shake_freq"] * 1.2, 0.30 / max(self.duration, 1e-4)
            )

        # --- back particles (behind characters)
        self._add_particles(w, h, u, motion, z_layer="back", count=int(rng.integers(0, 4)))

        # --- characters (one or two)
        n_chars = 2 if (bool(self.second_character) if self.second_character is not None
                        else rng.random() < 0.45) else 1
        char_specs = []
        for ci in range(n_chars):
            if ci == 0:
                direction = float(rng.choice([-1.0, 1.0]))
                x0 = w * rng.uniform(0.34, 0.62)
                y0 = h * rng.uniform(0.62, 0.74)
                size_factor = rng.uniform(0.9, 1.25)
                act = action
                palette = self._char_palette(rng)
            else:
                direction = -char_specs[0]["direction"] if rng.random() < 0.6 else float(rng.choice([-1.0, 1.0]))
                x0 = w * (0.20 if char_specs[0]["x0"] > w * 0.5 else 0.80) + rng.uniform(-0.08, 0.08) * w
                y0 = h * rng.uniform(0.58, 0.68)
                size_factor = rng.uniform(0.72, 1.0)
                act = actions[int(rng.integers(0, len(actions)))]
                if act == "spin":
                    act = "idle"
                palette = self._char_palette(rng)
            char_specs.append({"direction": direction, "x0": x0, "y0": y0,
                               "size_factor": size_factor, "action": act, "palette": palette})

        # Spawn behind character first when multiple, for cross-character occlusion.
        created = []
        for spec in char_specs:
            rig = _CharacterRig(
                rng=rng, pid_start=self._pid, width=w, height=h, unit=u,
                cam=lambda t: self._cam_layer(t, 1.0), duration=self.duration,
                t_ref=self.t_ref, motion_scale=motion, palette=spec["palette"],
                action=spec["action"], direction=spec["direction"],
                x0=spec["x0"], y0=spec["y0"], size_factor=spec["size_factor"],
                phase=float(rng.uniform(0.0, 2.0 * math.pi)),
            )
            rig.width_ref = float(w)
            self.rig_freqs.append(rig.freq)
            # Clamp travel so clips stay on screen
            max_v = 0.75 * w / max(self.duration, 1e-4)
            rig.vx = float(np.clip(rig.vx, -max_v, max_v))
            self.parts.extend(rig.parts)
            self._pid = rig.next_pid
            created.append(rig)

        # --- front particles (in front of characters)
        self._add_particles(w, h, u, motion, z_layer="front", count=int(rng.integers(1, 6)))

    def _add_particles(self, w: int, h: int, u: float, m: float,
                       z_layer: str, count: int) -> None:
        rng = self.rng
        if count <= 0:
            return
        for _ in range(count):
            x0 = rng.uniform(0.08, 0.92) * w
            y0 = rng.uniform(0.18, 0.82) * h
            ang = rng.uniform(0.0, 2.0 * math.pi)
            speed = rng.uniform(0.15, 0.9) * max(w, h) * m
            vx, vy = math.cos(ang) * speed, math.sin(ang) * speed
            # Clamp projectiles so clips stay on screen (pairs are unaffected)
            max_v = 0.8 * w / max(self.duration, 1e-4)
            vx = float(np.clip(vx, -max_v, max_v))
            vy = float(np.clip(vy, -max_v, max_v))
            rad = rng.uniform(2.0, 5.5) * u
            kind = int(rng.integers(0, 3))
            spin = rng.uniform(-8.0, 8.0) * m
            pulse = rng.uniform(0.0, 0.35)
            pulse_f = rng.uniform(1.0, 3.0) * m
            color = (255, 224, 128) if rng.random() < 0.5 else (128, 236, 255)
            outline = self.palette["outline"]

            def pose(t: float, x0=x0, y0=y0, vx=vx, vy=vy, rad=rad, kind=kind,
                     spin=spin, pulse=pulse, pulse_f=pulse_f) -> Affine:
                dt = t - self.t_ref
                x = x0 + vx * dt
                y = y0 + vy * dt
                s = 1.0 + pulse * math.sin(2.0 * math.pi * pulse_f * dt)
                rot = spin * dt
                return _mul(self._cam_layer(t, 1.0), _aff(x, y, rot), _aff(0.0, 0.0, 0.0, s, s))

            if kind == 0:
                shapes = [
                    ShapeSpec(_circle_poly(rad, n=12), fill=color, outline=outline, width=max(1.0, 1.0 * u), mask=True),
                    ShapeSpec(_circle_poly(rad * 0.45, n=10), fill=(255, 252, 236), mask=False),
                ]
            elif kind == 1:
                diamond = np.array([[0, -rad * 1.4], [rad, 0], [0, rad * 1.4], [-rad, 0]], dtype=np.float64)
                shapes = [
                    ShapeSpec(diamond, fill=color, outline=outline, width=max(1.0, 1.0 * u), mask=True),
                    ShapeSpec(diamond * 0.45, fill=(255, 252, 236), mask=False),
                ]
            else:
                streak = np.array([[-rad * 2.2, -rad * 0.35], [rad * 2.2, -rad * 0.35],
                                   [rad * 2.2, rad * 0.35], [-rad * 2.2, rad * 0.35]], dtype=np.float64)
                shapes = [
                    ShapeSpec(streak, fill=color, outline=outline, width=max(1.0, 0.9 * u), mask=True),
                    ShapeSpec(streak * 0.5, fill=(255, 252, 236), mask=False),
                ]
            self._add_part(pose, shapes)

    # ------------------------------------------------------------------ HUD
    def _build_hud(self) -> None:
        rng = self.rng
        w, h = self.width, self.height
        # Keep HUD geometry legible even for tiny smoke-test resolutions.
        u = max(self.unit, 0.5)
        pal = self.palette
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        panel = (*pal["hud_panel"], 214)
        border = (*pal["hud_border"], 255)
        dark = (12, 14, 22, 230)
        white = (244, 246, 252, 255)
        shadow = (0, 0, 0, 150)
        fscale = max(1, int(round(2.0 * u)))
        bw = max(1, int(round(1.4 * u)))
        rad = max(2, int(round(3.0 * u)))

        widgets = ["status", "minimap", "skill", "timer"]
        rng.shuffle(widgets)
        chosen = widgets[: int(rng.integers(3, 5))]

        for widget in chosen:
            if widget == "status":
                x0, y0 = 10 * u, 10 * u
                pw, ph = 128 * u, 38 * u
                d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=rad, fill=panel, outline=border, width=bw)
                # portrait box
                px0, py0, px1, py1 = x0 + 5 * u, y0 + 5 * u, x0 + 32 * u, y0 + ph - 5 * u
                d.rectangle([px0, py0, px1, py1], fill=(40, 52, 82, 255), outline=border, width=bw)
                cr = (px1 - px0) * 0.28
                d.ellipse([px0 + (px1 - px0) * 0.25, py0 + 4 * u,
                           px1 - (px1 - px0) * 0.25, py0 + 4 * u + cr * 2], fill=(248, 216, 192, 255),
                          outline=dark, width=bw)
                d.polygon([(px0 + 4 * u, py1 - 4 * u), (px0 + (px1 - px0) * 0.5, py0 + cr * 1.55),
                           (px1 - 4 * u, py1 - 4 * u)], fill=(96, 132, 204, 255))
                # bars
                bx0 = x0 + 38 * u
                bar_w = pw - 44 * u
                for i, (label, col, frac) in enumerate([
                    ("HP", pal["bar_a"], rng.uniform(0.45, 0.95)),
                    ("MP", pal["bar_b"], rng.uniform(0.3, 0.9)),
                ]):
                    by = y0 + (7 + i * 12) * u
                    d.rectangle([bx0, by, bx0 + bar_w, by + 8 * u], fill=dark, outline=border, width=max(1, int(u)))
                    d.rectangle([bx0 + bw, by + bw, bx0 + bw + (bar_w - 2 * bw) * frac, by + 8 * u - bw],
                                fill=(*col, 255))
                    _draw_pixel_text(d, bx0 + 2 * u, by + 1 * u, label, max(1, fscale - 0 if h >= 400 else fscale),
                                     white, shadow)
                _draw_pixel_text(d, bx0, y0 + 30 * u, "LV.%d" % int(rng.integers(1, 99)), fscale,
                                 (*pal["accent"], 255), shadow)

            elif widget == "minimap":
                size = 54 * u
                x0, y0 = w - size - 12 * u, 10 * u
                d.rounded_rectangle([x0, y0, x0 + size, y0 + size], radius=rad, fill=panel, outline=border, width=bw)
                d.rectangle([x0 + 4 * u, y0 + 4 * u, x0 + size - 4 * u, y0 + size - 4 * u],
                            fill=(22, 48, 42, 235), outline=(110, 196, 160, 255), width=max(1, int(u)))
                inner = max(2.0 * u, size - 10.0 * u)
                for _ in range(int(rng.integers(2, 5))):
                    lx0 = x0 + rng.uniform(4.0 * u, max(4.5 * u, inner))
                    ly0 = y0 + rng.uniform(4.0 * u, max(4.5 * u, inner))
                    d.line([lx0, ly0, lx0 + rng.uniform(-min(12 * u, inner * 0.4), min(12 * u, inner * 0.4)),
                            ly0 + rng.uniform(-min(12 * u, inner * 0.4), min(12 * u, inner * 0.4))],
                           fill=(80, 144, 128, 255), width=max(1, int(1.2 * u)))
                for _ in range(int(rng.integers(2, 4))):
                    dx = x0 + rng.uniform(5.0 * u, max(5.5 * u, inner))
                    dy = y0 + rng.uniform(5.0 * u, max(5.5 * u, inner))
                    d.ellipse([dx - 2.2 * u, dy - 2.2 * u, dx + 2.2 * u, dy + 2.2 * u],
                              fill=(255, 224, 120, 255), outline=dark)
                mx = x0 + size * 0.5
                my = y0 + size * 0.55
                d.polygon([(mx, my - 4 * u), (mx - 3.2 * u, my + 3 * u), (mx + 3.2 * u, my + 3 * u)],
                          fill=(255, 96, 132, 255), outline=white)

            elif widget == "skill":
                pw, ph = 126 * u, 30 * u
                x0, y0 = w - pw - 12 * u, h - ph - 12 * u
                d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=rad, fill=panel, outline=border, width=bw)
                d.rectangle([x0 + 4 * u, y0 + 4 * u, x0 + pw - 4 * u, y0 + ph - 4 * u],
                            fill=(48, 156, 84, 235), outline=(210, 246, 214, 255), width=max(1, int(u)))
                d.rectangle([x0 + 7 * u, y0 + 7 * u, x0 + pw - 7 * u, y0 + 12 * u],
                            fill=(126, 214, 144, 255))
                _draw_pixel_text(d, x0 + 18 * u, y0 + 10 * u, "SPECIAL", fscale, white, shadow)
                _draw_pixel_text(d, x0 + 18 * u, y0 + 20 * u, "LV.%d" % int(rng.integers(1, 5)), max(1, fscale - 1),
                                 (232, 252, 224, 255), shadow)

            elif widget == "timer":
                pw, ph = 86 * u, 20 * u
                x0, y0 = w * 0.5 - pw * 0.5, 10 * u
                d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=rad, fill=panel, outline=border, width=bw)
                secs = int(rng.integers(10, 599))
                _draw_pixel_text(d, x0 + 8 * u, y0 + 6 * u, "%02d:%02d" % (secs // 60, secs % 60),
                                 fscale, (*pal["accent"], 255), shadow)

        self.hud_overlay = overlay
        alpha = np.asarray(overlay.getchannel("A"), dtype=np.uint8)
        self.hud_mask = (alpha >= 96).astype(np.float32)

    # ------------------------------------------------------------------ rendering
    def _sky_image(self, time_s: float) -> Image.Image:
        iw, ih = self.iw, self.ih
        sx, sy = iw / self.width, ih / self.height
        g = self.gradients[0]
        m = g.pose(time_s)
        inv = _inv(m)
        xs = (np.arange(iw, dtype=np.float64) + 0.5) * sx - 0.5
        ys = (np.arange(ih, dtype=np.float64) + 0.5) * sy - 0.5
        X, Y = np.meshgrid(xs, ys)
        u, v = _apply(inv, X, Y)
        t = (v - g.y_top) / max(1e-6, g.y_bottom - g.y_top)
        t = np.clip(t, 0.0, 1.0)
        if g.bands > 1 and g.band_strength > 0:
            tq = np.floor(t * g.bands) / g.bands
            t = t * (1.0 - g.band_strength) + tq * g.band_strength
        top = np.array(g.top, dtype=np.float32)
        bot = np.array(g.bottom, dtype=np.float32)
        img = top[None, None, :] * (1.0 - t[:, :, None]) + bot[None, None, :] * t[:, :, None]
        return Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8), mode="RGB")

    def _render_world(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        iw, ih = self.iw, self.ih
        sx, sy = iw / self.width, ih / self.height
        img = self._sky_image(time_s)
        id_img = Image.new("L", (iw, ih), int(self.gradients[0].pid))
        draw = ImageDraw.Draw(img)
        id_draw = ImageDraw.Draw(id_img)
        for part in self.parts:
            m = part.pose(time_s)
            for sh in part.shapes:
                pts = _transform_pts(m, sh.pts)
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                xy = [tuple(p) for p in pts.tolist()]
                if sh.fill is not None or sh.outline is not None:
                    width = max(1, int(round(sh.width * sx))) if sh.outline is not None else 0
                    draw.polygon(xy, fill=sh.fill, outline=sh.outline, width=width)
                if sh.mask:
                    id_draw.polygon(xy, fill=int(part.pid))

        if (iw, ih) != (self.width, self.height):
            img = img.resize((self.width, self.height), self.upsample_mode)
            id_img = id_img.resize((self.width, self.height), Image.Resampling.NEAREST)
        rgb = np.asarray(img, dtype=np.uint8)
        ids = np.asarray(id_img, dtype=np.uint8)
        return rgb, ids

    def _postprocess(self, rgb: np.ndarray) -> np.ndarray:
        if self.quantize_bits <= 0:
            return rgb
        levels = float((1 << self.quantize_bits) - 1)
        arr = rgb.astype(np.float32)
        if self.dither:
            arr = arr + self._bayer[:, :, None] * (255.0 / levels)
        arr = np.clip(arr, 0.0, 255.0)
        q = np.rint(arr * (levels / 255.0))
        arr = q * (255.0 / levels)
        return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)

    def _apply_hud(self, rgb: np.ndarray) -> np.ndarray:
        if self.hud_overlay is None:
            return rgb
        base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        comp = Image.alpha_composite(base, self.hud_overlay).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)

    def render_frame(self, time_s: float) -> np.ndarray:
        """Render one RGB uint8 frame ``[H, W, 3]`` at absolute scene time ``time_s``."""
        rgb, _ = self._render_world(time_s)
        rgb = self._apply_hud(rgb)
        return self._postprocess(rgb)

    def _compute_flow(self, ids_a: np.ndarray, ids_mid: np.ndarray, ids_b: np.ndarray,
                      t_mid: float) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.height, self.width
        xs = np.arange(w, dtype=np.float64)
        ys = np.arange(h, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys)
        flow = np.zeros((4, h, w), dtype=np.float32)
        vis = np.zeros((2, h, w), dtype=np.float32)

        entries: list[tuple[int, PoseFn]] = [(g.pid, g.pose) for g in self.gradients]
        entries += [(p.pid, p.pose) for p in self.parts]

        def sample_id_match(id_map: np.ndarray, src_x: np.ndarray, src_y: np.ndarray,
                            pid_values: np.ndarray) -> np.ndarray:
            x0 = np.floor(src_x).astype(np.int64)
            y0 = np.floor(src_y).astype(np.int64)
            x1 = x0 + 1
            y1 = y0 + 1
            inb = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
            cx0 = np.clip(x0, 0, w - 1)
            cx1 = np.clip(x1, 0, w - 1)
            cy0 = np.clip(y0, 0, h - 1)
            cy1 = np.clip(y1, 0, h - 1)
            match = (
                (id_map[cy0, cx0] == pid_values)
                & (id_map[cy0, cx1] == pid_values)
                & (id_map[cy1, cx0] == pid_values)
                & (id_map[cy1, cx1] == pid_values)
            )
            return inb & match

        for pid, pose in entries:
            mask = ids_mid == pid
            if not mask.any():
                continue
            m_mid = pose(t_mid)
            m_a = pose(0.0)
            m_b = pose(self.duration)
            inv = _inv(m_mid)
            px = X[mask]
            py = Y[mask]
            lu, lv = _apply(inv, px, py)
            ax, ay = _apply(m_a, lu, lv)
            bx, by = _apply(m_b, lu, lv)
            flow[0, mask] = (ax - px).astype(np.float32)
            flow[1, mask] = (ay - py).astype(np.float32)
            flow[2, mask] = (bx - px).astype(np.float32)
            flow[3, mask] = (by - py).astype(np.float32)

        pid_mid = ids_mid.astype(np.int64)
        ax = X + flow[0].astype(np.float64)
        ay = Y + flow[1].astype(np.float64)
        bx = X + flow[2].astype(np.float64)
        by = Y + flow[3].astype(np.float64)
        vis[0] = sample_id_match(ids_a, ax, ay, pid_mid).astype(np.float32)
        vis[1] = sample_id_match(ids_b, bx, by, pid_mid).astype(np.float32)
        return flow, vis

    def render_triplet(self, t: float = 0.5) -> dict:
        """Render A / GT(t) / B with exact flow, visibility and HUD masks."""
        t = float(t)
        if not (0.0 < t < 1.0):
            raise ValueError("t must be in (0, 1)")
        times = (0.0, t * self.duration, self.duration)
        frames = [self._render_world(ts) for ts in times]
        (rgb_a, ids_a), (rgb_gt, ids_mid), (rgb_b, ids_b) = frames
        flow, vis = self._compute_flow(ids_a, ids_mid, ids_b, times[1])

        hud_mask = self.hud_mask
        if self.hud_overlay is not None:
            rgb_a = self._apply_hud(rgb_a)
            rgb_gt = self._apply_hud(rgb_gt)
            rgb_b = self._apply_hud(rgb_b)
            has_hud = hud_mask > 0.5
            flow[:, has_hud] = 0.0
            vis[:, has_hud] = 1.0

        rgb_a = self._postprocess(rgb_a)
        rgb_gt = self._postprocess(rgb_gt)
        rgb_b = self._postprocess(rgb_b)

        mag_a = np.hypot(flow[0], flow[1])
        mag_b = np.hypot(flow[2], flow[3])
        valid = (vis[0] > 0.5) | (vis[1] > 0.5)
        mean_mag = float(np.mean(np.maximum(mag_a, mag_b)[valid])) if valid.any() else 0.0
        p95_mag = float(np.percentile(np.maximum(mag_a, mag_b)[valid], 95)) if valid.any() else 0.0
        stats = {
            "t": t,
            "mean_flow_px": round(mean_mag, 3),
            "p95_flow_px": round(p95_mag, 3),
            "max_flow_px": round(float(np.max(np.maximum(mag_a, mag_b))), 3),
            "occluded_a": round(float(1.0 - np.mean(vis[0])), 4),
            "occluded_b": round(float(1.0 - np.mean(vis[1])), 4),
            "hud_fraction": round(float(np.mean(hud_mask)), 4),
            "internal_size": [int(self.iw), int(self.ih)],
            "upsample": "bilinear" if self.use_bilinear_upscale else "nearest",
            "theme": self.theme_name,
            "action": getattr(self, "primary_action", "custom"),
        }
        meta = {
            "generator": GENERATOR_VERSION,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "duration_s": self.duration,
            "motion_scale": self.motion_scale,
            "render_scale": self.render_scale,
            "quantize_bits": self.quantize_bits,
            "dither": self.dither,
            "hud": self.hud_overlay is not None,
            **stats,
        }
        return {
            "A": rgb_a,
            "GT": rgb_gt,
            "B": rgb_b,
            "flow_gt": flow,
            "vis_gt": vis,
            "hud_mask": hud_mask,
            "meta": meta,
        }


def render_synthetic_game_triplet(seed: int, width: int = 480, height: int = 288,
                                  t: float = 0.5, duration: float = 1.0 / 30.0,
                                  motion_scale: float = 1.0,
                                  render_scale: float | None = None,
                                  hud: bool = True,
                                  quantize: bool = True,
                                  theme: str | None = None) -> dict:
    """Convenience wrapper: build a scene from ``seed`` and render one triplet."""
    scene = ProceduralGameScene(
        seed=seed, width=width, height=height, duration=duration,
        motion_scale=motion_scale, render_scale=render_scale, hud=hud,
        quantize=quantize, theme=theme,
    )
    return scene.render_triplet(t)


def materialize_triplets(out_dir: str | Path, split: str, count: int, *,
                         seed: int = 1000, width: int = 480, height: int = 288,
                         t_values: tuple[float, ...] = (0.5, 1.0 / 3.0),
                         duration: float = 1.0 / 30.0,
                         motion_scales: tuple[float, ...] = (0.6, 1.0, 1.6, 2.4),
                         hud: bool = True, quantize: bool = True,
                         progress: bool = True) -> list[dict]:
    """Write ``count`` synthetic triplets to ``out_dir/split`` and return metadata."""
    from PIL import Image

    out = Path(out_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for i in range(count):
        rng = np.random.default_rng(seed * 100003 + (0 if split == "train" else 7777) + i)
        t = float(t_values[i % len(t_values)])
        mscale = float(motion_scales[int(rng.integers(0, len(motion_scales)))])
        sample_seed = int(rng.integers(0, 2**31 - 1))
        data = render_synthetic_game_triplet(
            sample_seed, width=width, height=height, t=t, duration=duration,
            motion_scale=mscale, hud=hud, quantize=quantize,
        )
        stem = f"sample_{i:06d}"
        Image.fromarray(data["A"], mode="RGB").save(out / f"{stem}_A.png")
        Image.fromarray(data["GT"], mode="RGB").save(out / f"{stem}_GT.png")
        Image.fromarray(data["B"], mode="RGB").save(out / f"{stem}_B.png")
        np.savez_compressed(
            out / f"{stem}_gt.npz",
            flow_gt=data["flow_gt"].astype(np.float16),
            vis_gt=(data["vis_gt"] > 0.5).astype(np.uint8),
            hud_mask=(data["hud_mask"] > 0.5).astype(np.uint8),
        )
        meta = dict(data["meta"])
        meta.update({"sample": stem, "split": split, "index": i})
        records.append(meta)
        if progress and (i + 1 == count or (i + 1) % max(1, count // 10) == 0):
            print(f"[synth-game] {split}: {i + 1}/{count} ({meta['theme']}, "
                  f"mean_flow={meta['mean_flow_px']}px)", flush=True)
    return records
