"""Loop 1 - observe: capture the screen at full rate, publish only what matters.

Capture runs on a dedicated thread (mss handles are thread-bound and capture
is blocking), change detection runs on the same thread, and only *significant*
frames are handed to the encoder. The encoder pre-computes the model payload
(resize + JPEG) off the critical path, so when the inference loop wakes up the
request body is already built.
"""
from __future__ import annotations

import asyncio
import itertools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, Protocol

import numpy as np

from .core import Frame, LatestSlot, Tracer, now_ms
from .vision import Change, ChangeDetector, ModelImage, make_thumb, prepare_model_image


class ScreenSource(Protocol):
    offset: tuple[int, int]

    def grab(self) -> tuple[np.ndarray, Any]:
        """Return (RGB pixels, metadata). Called from a worker thread."""
        ...


class MSSSource:
    """Real screen capture (Windows / macOS / Linux) via mss."""

    def __init__(self, monitor: int = 1) -> None:
        import mss

        self._mss_mod = mss
        self._local: Optional[Any] = None
        with mss.mss() as s:
            mon = s.monitors[monitor]
        self.monitor = dict(mon)
        self.offset = (mon["left"], mon["top"])
        self.size = (mon["width"], mon["height"])

    def grab(self) -> tuple[np.ndarray, Any]:
        if self._local is None:  # created lazily on the capture thread
            self._local = self._mss_mod.mss()
        shot = self._local.grab(self.monitor)
        bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        return np.ascontiguousarray(bgra[:, :, 2::-1]), None


class Observer:
    def __init__(
        self,
        source: ScreenSource,
        tracer: Tracer,
        fps: float = 30.0,
        detector: Optional[ChangeDetector] = None,
        gate: bool = True,
    ) -> None:
        self.source = source
        self.tracer = tracer
        self.fps = fps
        self.detector = detector or ChangeDetector()
        self.gate = gate  # False = publish every frame (ablation: no change gating)
        self.live: LatestSlot[Frame] = LatestSlot()  # every frame: for staleness checks
        self.significant: LatestSlot[Frame] = LatestSlot()  # change-gated: for inference
        self._ids = itertools.count(1)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
        self.captured = 0
        self.published = 0
        self.capture_ms_total = 0.0

    def _capture(self) -> tuple[Frame, Change, float]:
        t0 = now_ms()
        pixels, meta = self.source.grab()
        ts = now_ms()
        thumb = make_thumb(pixels)
        change = self.detector.update(thumb)
        frame = Frame(next(self._ids), ts, pixels, thumb, meta, tuple(self.source.offset), change.frac)
        return frame, change, ts - t0

    async def run(self, stop: asyncio.Event, on_change: Callable[[str], None]) -> None:
        loop = asyncio.get_running_loop()
        period = 1000.0 / self.fps
        next_t = now_ms()
        while not stop.is_set():
            frame, change, cap_ms = await loop.run_in_executor(self._pool, self._capture)
            self.captured += 1
            self.capture_ms_total += cap_ms
            self.live.put(frame)
            if change.significant or not self.gate:
                self.published += 1
                self.significant.put(frame)
                self.tracer.event("observe", "frame", id=frame.id, score=change.score, frac=round(change.frac, 3))
                on_change("frame")
            next_t += period
            delay = next_t - now_ms()
            if delay < -period:  # fell behind: re-anchor instead of bursting
                next_t = now_ms()
                delay = 0
            await asyncio.sleep(max(0.0, delay) / 1000.0)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class Encoder:
    """Turns the latest significant frame into a model-ready payload.

    Always encodes the *newest* frame; if three frames arrive while one is
    being encoded, two are skipped (counted as dropped by the slot)."""

    def __init__(self, observer: Observer, tracer: Tracer, max_side: int = 1280, quality: int = 70) -> None:
        self.observer = observer
        self.tracer = tracer
        self.max_side = max_side
        self.quality = quality
        self.encoded: LatestSlot[ModelImage] = LatestSlot()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encode")

    async def run(self, stop: asyncio.Event, on_change: Callable[[str], None]) -> None:
        loop = asyncio.get_running_loop()
        seen = 0
        while not stop.is_set():
            frame, seen = await self.observer.significant.wait_newer(seen)
            img = await loop.run_in_executor(self._pool, prepare_model_image, frame, self.max_side, self.quality)
            self.encoded.put(img)
            self.tracer.event("observe", "encoded", id=frame.id, ms=round(img.encode_ms, 2))
            on_change("encoded")

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
