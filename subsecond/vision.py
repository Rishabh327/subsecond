"""Cheap pixel work: change detection, staleness checks, model-image encoding.

Everything here must be far cheaper than a model call; it runs at 30 FPS.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

from .core import Frame

THUMB_W, THUMB_H = 128, 72  # 16:9 thumbnail used only for change detection
CELL = 8  # thumbnail pixels per grid cell -> 16 x 9 grid
GRID_W, GRID_H = THUMB_W // CELL, THUMB_H // CELL


def make_thumb(pixels: np.ndarray) -> np.ndarray:
    """Area-averaged grayscale thumbnail (~1-3 ms for 1080p, in C via PIL)."""
    img = Image.fromarray(pixels).convert("L").resize((THUMB_W, THUMB_H), Image.BOX)
    return np.asarray(img, dtype=np.int16)


def _cells(mask: np.ndarray) -> np.ndarray:
    """Fraction of changed thumb pixels per grid cell -> (GRID_H, GRID_W)."""
    return mask.reshape(GRID_H, CELL, GRID_W, CELL).mean(axis=(1, 3))


@dataclass
class Change:
    significant: bool
    score: int  # number of significant cells
    frac: float  # fraction of the screen that changed
    cells: Optional[np.ndarray] = None


@dataclass
class ChangeDetector:
    """Decides whether a new frame is worth the model's attention.

    * Compares against the last *published* frame (not the previous frame), so
      slow drifts accumulate and eventually trigger.
    * Learns a per-cell "noise rate" (how often a cell changes frame-to-frame).
      Cells that change constantly (spinners, video, blinking carets, clocks)
      are masked so they cannot burn inference credits, unless a large part of
      the screen changes at once (navigation), which always triggers.
    """

    pixel_thresh: int = 14
    activity_thresh: int = 2  # noise learning is more sensitive than triggering: a slow
    # spinner sampled at high FPS moves less than pixel_thresh per frame yet drifts
    # past it against the reference, so sub-threshold motion must still count as noise
    cell_thresh: float = 0.04
    min_cells: int = 1
    noise_alpha: float = 0.15  # EMA weight per frame (fast learning, ~0.2-0.4 s memory)
    noise_level: float = 0.45  # cells changing in >45% of recent frames are noise
    big_change_frac: float = 0.25
    ref: Optional[np.ndarray] = None
    prev: Optional[np.ndarray] = None
    rate: np.ndarray = field(default_factory=lambda: np.zeros((GRID_H, GRID_W), np.float32))

    def update(self, thumb: np.ndarray) -> Change:
        if self.ref is None:
            self.ref = thumb
            self.prev = thumb
            return Change(True, GRID_W * GRID_H, 1.0)
        # frame-to-frame activity feeds the noise model
        # (any changed pixel counts as activity: a small spinner moves only a few
        # pixels per frame but sweeps a large area over time)
        moving = _cells(np.abs(thumb - self.prev) > self.activity_thresh) > 0
        self.rate = self.rate * (1 - self.noise_alpha) + moving.astype(np.float32) * self.noise_alpha
        self.prev = thumb
        # change since the frame the model last saw
        changed = _cells(np.abs(thumb - self.ref) > self.pixel_thresh) > self.cell_thresh
        frac = float(changed.mean())
        noisy = self.rate > self.noise_level
        sig = changed if frac >= self.big_change_frac else (changed & ~noisy)
        score = int(sig.sum())
        if score >= self.min_cells:
            self.ref = thumb
            return Change(True, score, frac, sig)
        return Change(False, score, frac, None)

    @property
    def noisy_cells(self) -> int:
        return int((self.rate > self.noise_level).sum())


def region_diff(a: Frame, b: Frame, x: int, y: int, radius: int = 28) -> float:
    """Mean absolute gray difference of the patch around (x, y) between two
    full-resolution frames. Used to veto a click whose target moved while the
    model was still generating its coordinates."""
    if a is b or a.id == b.id:
        return 0.0
    if a.pixels.shape != b.pixels.shape:
        return 255.0
    h, w = a.h, a.w
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return 255.0
    pa = a.pixels[y0:y1, x0:x1].astype(np.int16)
    pb = b.pixels[y0:y1, x0:x1].astype(np.int16)
    return float(np.abs(pa - pb).mean())


def fit_size(w: int, h: int, max_side: int, max_tokens: int = 1568, patch: int = 28) -> tuple[int, int]:
    """Largest aspect-preserving size within `max_side` and a visual-token
    budget, so the provider never has to resize server-side (which would
    silently shift coordinates and add latency)."""

    def fits(cw: int, ch: int) -> bool:
        return (
            math.ceil(cw / patch) * patch <= max_side
            and math.ceil(ch / patch) * patch <= max_side
            and math.ceil(cw / patch) * math.ceil(ch / patch) <= max_tokens
        )

    if fits(w, h):
        return w, h
    aspect = w / h
    lo, hi = 1, w
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


@dataclass(eq=False)
class ModelImage:
    frame: Frame
    array: np.ndarray  # resized RGB array (what the model "sees")
    w: int
    h: int
    sx: float  # screen px per model px
    sy: float
    jpeg: bytes
    encode_ms: float = 0.0

    @property
    def b64(self) -> str:
        return base64.b64encode(self.jpeg).decode("ascii")

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        x = min(max(x, 0), self.w - 1)
        y = min(max(y, 0), self.h - 1)
        return (
            int(round(x * self.sx)) + self.frame.offset[0],
            int(round(y * self.sy)) + self.frame.offset[1],
        )

    def to_frame(self, x: float, y: float) -> tuple[int, int]:
        """Model coords -> pixel coords inside the captured frame."""
        x = min(max(x, 0), self.w - 1)
        y = min(max(y, 0), self.h - 1)
        return int(round(x * self.sx)), int(round(y * self.sy))


def prepare_model_image(frame: Frame, max_side: int = 1280, quality: int = 70, max_tokens: int = 1568) -> ModelImage:
    from .core import now_ms

    t0 = now_ms()
    w, h = fit_size(frame.w, frame.h, max_side, max_tokens)
    img = Image.fromarray(frame.pixels)
    if (w, h) != (frame.w, frame.h):
        img = img.resize((w, h), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    arr = np.asarray(img)
    return ModelImage(frame, arr, w, h, frame.w / w, frame.h / h, buf.getvalue(), now_ms() - t0)
