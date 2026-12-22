"""Core primitives shared by every loop.

The single most important idea in this file is `LatestSlot`: a one-element
mailbox. Producers overwrite, consumers always read the newest value, and
nothing ever queues up. That is how a 30 FPS screen stream feeds a ~2 FPS
model without back-pressure ever building latency.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Generic, Optional, TypeVar

import numpy as np

T = TypeVar("T")


def now_ms() -> float:
    """Monotonic wall clock in milliseconds (high resolution)."""
    return time.perf_counter() * 1000.0


def enable_high_res_timers() -> None:
    """On Windows the default timer tick is 15.6 ms, which silently adds up to
    15.6 ms to *every* asyncio sleep / timeout. Ask for 1 ms resolution."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass


def enable_dpi_awareness() -> None:
    """Make screenshot pixels and mouse coordinates use the same (physical) space."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class LatestSlot(Generic[T]):
    """Single-slot, overwrite-on-write mailbox.

    * `put` never blocks; it replaces the current value.
    * `wait_newer(v)` waits until a value with version > v exists, and returns
      the *latest* one, skipping everything in between.
    * `dropped` counts values that were overwritten before anyone read them,
      which is exactly the back-pressure we chose to shed.
    """

    def __init__(self) -> None:
        self._value: Optional[T] = None
        self._version = 0
        self._read_version = 0
        self._waiters: list[asyncio.Future] = []
        self.dropped = 0

    def put(self, value: T) -> int:
        if self._version > self._read_version:
            self.dropped += 1
        self._value = value
        self._version += 1
        waiters, self._waiters = self._waiters, []
        for fut in waiters:
            if not fut.done():
                fut.set_result(None)
        return self._version

    def peek(self) -> tuple[Optional[T], int]:
        return self._value, self._version

    def take(self) -> tuple[Optional[T], int]:
        self._read_version = self._version
        return self._value, self._version

    @property
    def version(self) -> int:
        return self._version

    async def wait_newer(self, version: int) -> tuple[T, int]:
        while self._version <= version:
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            await fut
        return self.take()  # type: ignore[return-value]


@dataclass(eq=False)
class Frame:
    id: int
    ts: float  # capture time, ms (now_ms clock)
    pixels: np.ndarray  # H x W x 3 uint8, RGB
    thumb: np.ndarray  # small grayscale copy for change detection
    meta: Any = None
    offset: tuple[int, int] = (0, 0)  # screen origin of the captured monitor
    change_frac: float = 0.0  # fraction of the screen changed vs. previous published frame

    @property
    def w(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def h(self) -> int:
        return int(self.pixels.shape[0])


@dataclass(frozen=True)
class Intent:
    text: str
    key: str  # normalised text: what "the same instruction" means
    version: int
    final: bool
    ts: float  # time of this transcript revision
    utterance: int  # increments for every new spoken request


@dataclass(eq=False)
class Command:
    action: str
    args: dict
    infer_id: int
    seq: int  # position within its inference stream
    frame: Frame  # the frame the model was looking at
    intent_key: str
    utterance: int
    emitted_ts: float
    raw: str
    screen_xy: Optional[tuple[int, int]] = None  # mapped to real screen coords
    frame_xy: Optional[tuple[int, int]] = None  # same point in frame pixels

    def describe(self) -> str:
        a = dict(self.args)
        a["a"] = self.action
        return json.dumps(a, separators=(",", ":"))


@dataclass
class Tracer:
    """Collects timestamped events for every loop; rendered into a timeline."""

    t0: float = field(default_factory=now_ms)
    events: list[dict] = field(default_factory=list)
    enabled: bool = True

    def event(self, lane: str, name: str, **kw: Any) -> None:
        if self.enabled:
            self.events.append({"t": round(now_ms() - self.t0, 2), "lane": lane, "name": name, **kw})

    def span(self, lane: str, name: str, start: float, end: float, **kw: Any) -> None:
        if self.enabled:
            self.events.append(
                {
                    "t": round(start - self.t0, 2),
                    "end": round(end - self.t0, 2),
                    "lane": lane,
                    "name": name,
                    **kw,
                }
            )

    def dump(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e, default=str) + "\n")


class TokenBucket:
    """Caps inference starts per second; the hard ceiling on credit burn."""

    def __init__(self, rate: float, burst: float) -> None:
        self.rate = rate
        self.burst = burst
        self.tokens = burst
        self.last = now_ms()

    def _refill(self) -> None:
        t = now_ms()
        self.tokens = min(self.burst, self.tokens + (t - self.last) / 1000.0 * self.rate)
        self.last = t

    async def acquire(self) -> float:
        """Returns ms spent waiting."""
        start = now_ms()
        while True:
            self._refill()
            if self.tokens >= 1:
                self.tokens -= 1
                return now_ms() - start
            await asyncio.sleep((1 - self.tokens) / self.rate)
