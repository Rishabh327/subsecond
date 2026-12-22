"""A deterministic, in-process "desktop" for benchmarking.

The arena renders real pixels (1280x720) at whatever rate it is captured,
accepts clicks / typing like an OS would (hit-testing against what is
*currently* on screen), and timestamps everything, so latency and accuracy
are measured from ground truth rather than from the agent's own logs.
"""
from __future__ import annotations

import asyncio
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import Command, now_ms
from .listen import ScriptedSpeech, end_of_speech_ms, speech_script
from .models import COLORS

W, H = 1280, 720
BG = (244, 245, 248)


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


FONT = _font(20)
FONT_SMALL = _font(15)


@dataclass
class El:
    name: str
    color: str
    x: int
    y: int
    w: int
    h: int
    kind: str = "button"  # button | box
    label: str = ""
    visible: bool = True
    text: str = ""

    def contains(self, px: float, py: float) -> bool:
        return self.visible and self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


class Arena:
    def __init__(self, seed: int = 0, spinner: bool = False, capture_cost_ms: float = 0.0, title: str = "") -> None:
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.elements: dict[str, El] = {}
        self.focus: Optional[str] = None
        self.spinner = spinner
        self.capture_cost_ms = capture_cost_ms
        self.title = title
        self.events: list[dict] = []
        self.t0 = now_ms()
        self.success = asyncio.Event()
        self.success_ts: Optional[float] = None
        self.stimulus_ts: Optional[float] = None
        self.on_click: Optional[Callable[[Optional[El], float, float], None]] = None
        self.on_stimulus: Optional[Callable[[], None]] = None
        self.banner = ""
        self._version = 0
        self._cache: Optional[np.ndarray] = None
        self._cache_v = -1

    # ------------------------------------------------------------------ state
    def _bump(self) -> None:
        self._version += 1

    def add(self, el: El) -> El:
        with self.lock:
            self.elements[el.name] = el
            self._bump()
        return el

    def move(self, name: str, x: int, y: int) -> None:
        with self.lock:
            e = self.elements[name]
            e.x, e.y = x, y
            self._bump()

    def set_visible(self, name: str, visible: bool) -> None:
        with self.lock:
            self.elements[name].visible = visible
            self._bump()

    def random_pos(self, w: int, h: int, avoid: tuple = ()) -> tuple[int, int]:
        for _ in range(200):
            x = self.rng.randint(40, W - w - 40)
            y = self.rng.randint(90, H - h - 40)
            if all(abs(x - e.x) > max(w, e.w) + 30 or abs(y - e.y) > max(h, e.h) + 30 for e in avoid):
                return x, y
        return x, y

    def mark_stimulus(self) -> None:
        if self.stimulus_ts is None:
            self.stimulus_ts = now_ms()
            self.log("stimulus")
            if self.on_stimulus:
                self.on_stimulus()

    def mark_success(self) -> None:
        if self.success_ts is None:
            self.success_ts = now_ms()
            self.log("success")
            self.success.set()

    def log(self, kind: str, **kw: Any) -> None:
        self.events.append({"t": round(now_ms() - self.t0, 1), "kind": kind, **kw})

    # ------------------------------------------------------------------ pixels
    def render(self) -> np.ndarray:
        with self.lock:
            if not self.spinner and self._cache_v == self._version and self._cache is not None:
                return self._cache
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, W, 52], fill=(32, 36, 48))
            d.text((20, 15), self.title or "subsecond arena", fill=(235, 235, 240), font=FONT)
            if self.banner:
                d.text((W // 2 - 120, 15), self.banner, fill=(120, 230, 150), font=FONT)
            if self.spinner:  # constantly animating "loading" indicator: pure noise
                cx, cy, r = W - 40, 26, 13
                a = (time.perf_counter() * 360 * 1.5) % 360
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(90, 95, 110), width=3)
                d.arc([cx - r, cy - r, cx + r, cy + r], a, a + 90, fill=(200, 205, 215), width=4)
            for e in self.elements.values():
                if not e.visible:
                    continue
                base = COLORS[e.color]
                if e.kind == "box" and e.text:
                    fill = tuple(int(c * 0.35 + 255 * 0.65) for c in base)
                else:
                    fill = base
                d.rounded_rectangle([e.x, e.y, e.x + e.w, e.y + e.h], radius=10, fill=fill)
                if self.focus == e.name:
                    d.rounded_rectangle([e.x - 4, e.y - 4, e.x + e.w + 4, e.y + e.h + 4], radius=12, outline=(30, 30, 30), width=2)
                label = e.text if (e.kind == "box" and e.text) else e.label
                if label:
                    color = (25, 25, 35) if (e.kind == "box" and e.text) else (255, 255, 255)
                    tw = d.textlength(label, font=FONT)
                    d.text((e.x + (e.w - tw) / 2, e.y + e.h / 2 - 12), label, fill=color, font=FONT)
            arr = np.asarray(img)
            self._cache, self._cache_v = arr, self._version
            return arr

    def grab(self) -> tuple[np.ndarray, Any]:
        """ScreenSource interface. `capture_cost_ms` reproduces the measured
        cost of a real full-screen capture on the host machine."""
        if self.capture_cost_ms:
            time.sleep(self.capture_cost_ms / 1000.0)
        return self.render(), None

    offset = (0, 0)

    # ------------------------------------------------------------------ input
    def click(self, x: float, y: float) -> Optional[El]:
        with self.lock:
            hit = None
            for e in reversed(list(self.elements.values())):
                if e.contains(x, y):
                    hit = e
                    break
            self.focus = hit.name if hit is not None and hit.kind == "box" else None
            self._bump()
        self.log("click", x=round(x), y=round(y), hit=hit.name if hit else None)
        if self.on_click:
            self.on_click(hit, x, y)
        return hit

    def type(self, text: str) -> None:
        with self.lock:
            if self.focus:
                self.elements[self.focus].text += text
                self._bump()
        self.log("type", text=text, focus=self.focus)

    def key(self, keys: str) -> None:
        self.log("key", keys=keys)


class ArenaInput:
    """InputBackend that drives the arena instead of the OS."""

    def __init__(self, arena: Arena) -> None:
        self.arena = arena

    async def perform(self, cmd: Command) -> None:
        a = cmd.action
        if a in ("click", "double_click", "right_click"):
            self.arena.click(*cmd.frame_xy)
        elif a == "type":
            self.arena.type(cmd.args["text"])
        elif a == "key":
            self.arena.key(cmd.args["keys"])


# ---------------------------------------------------------------------- scenarios


@dataclass
class Scenario:
    name: str
    title: str
    description: str
    timeout_s: float = 10.0
    spinner: bool = False
    stats: dict = field(default_factory=dict)

    def setup(self, arena: Arena) -> None:  # static content before the trial starts
        ...

    def start(self, arena: Arena, intents, t0: float) -> list[asyncio.Task]:
        raise NotImplementedError


def _buttons(arena: Arena, colors: list[str], kind: str = "button", size=(150, 58)) -> dict[str, El]:
    out = {}
    for c in colors:
        x, y = arena.random_pos(*size, avoid=tuple(arena.elements.values()))
        out[c] = arena.add(El(c, c, x, y, size[0], size[1], kind, c.upper()))
    return out


class StaticClick(Scenario):
    """Instruction already given; the target appears. Pure see->act latency."""

    def __init__(self) -> None:
        super().__init__("static_click", "Static click", "Target appears; instruction already known.")

    def start(self, arena, intents, t0):
        arena.on_click = lambda hit, x, y: hit and hit.name == "red" and (arena.set_visible("red", False), arena.mark_success())
        intents.update("click the red button", True)
        _buttons(arena, ["red", "blue", "green"])
        arena.mark_stimulus()
        return []


class VoiceClick(Scenario):
    """User speaks the instruction while the screen is static. Measured from
    the end of speech: this is where speculative inference pays off."""

    def __init__(self) -> None:
        super().__init__("voice_click", "Voice command", "Spoken 'click the green button'; latency from end of speech.")

    def setup(self, arena):
        _buttons(arena, ["red", "blue", "green"])

    def start(self, arena, intents, t0):
        events = speech_script("click the green button", start_ms=100)
        eos = end_of_speech_ms(events)
        arena.on_click = lambda hit, x, y: hit and hit.name == "green" and (arena.set_visible("green", False), arena.mark_success())

        async def mark():
            await asyncio.sleep(max(0.0, t0 + eos - now_ms()) / 1000.0)
            arena.mark_stimulus()

        return [asyncio.create_task(ScriptedSpeech(events).run(intents, t0)), asyncio.create_task(mark())]


class Correction(Scenario):
    """'click the red button no wait the blue one': must click blue, never red."""

    def __init__(self) -> None:
        super().__init__("correction", "Mid-sentence correction", "'click the red button, no wait, the blue one'.")

    def setup(self, arena):
        _buttons(arena, ["red", "blue"])

    def start(self, arena, intents, t0):
        events = speech_script("click the red button no wait the blue one", start_ms=100)
        eos = end_of_speech_ms(events)
        self.stats = {"wrong_clicks": 0}

        def on_click(hit, x, y):
            if hit and hit.name == "red":
                self.stats["wrong_clicks"] += 1
            if hit and hit.name == "blue":
                arena.set_visible("blue", False)
                arena.mark_success()

        arena.on_click = on_click

        async def mark():
            await asyncio.sleep(max(0.0, t0 + eos - now_ms()) / 1000.0)
            arena.mark_stimulus()

        return [asyncio.create_task(ScriptedSpeech(events).run(intents, t0)), asyncio.create_task(mark())]


class MovingTarget(Scenario):
    """The target teleports every 0.5-1.0 s: the UI changes while the model is
    still generating coordinates. Clicks on empty space are misclicks."""

    def __init__(self) -> None:
        super().__init__("moving_target", "Moving target", "Orange button relocates every 0.5-1.0 s.", timeout_s=12.0)

    def start(self, arena, intents, t0):
        self.stats = {"misclicks": 0, "moves": 0}
        el = _buttons(arena, ["orange"])["orange"]

        def on_click(hit, x, y):
            if hit and hit.name == "orange":
                arena.set_visible("orange", False)
                arena.mark_success()
            else:
                self.stats["misclicks"] += 1

        arena.on_click = on_click
        intents.update("click the orange button", True)
        arena.mark_stimulus()

        async def mover():
            while not arena.success.is_set():
                await asyncio.sleep(arena.rng.uniform(0.5, 1.0))
                if arena.success.is_set():
                    break
                x, y = arena.random_pos(el.w, el.h)
                arena.move("orange", x, y)
                self.stats["moves"] += 1
                arena.log("move", x=x, y=y)

        return [asyncio.create_task(mover())]


class FormFill(Scenario):
    """Multi-step: click the field, type, click submit."""

    def __init__(self) -> None:
        super().__init__("form", "Multi-step form", "'type alice in the blue box then click the green button'.")

    def start(self, arena, intents, t0):
        self.stats = {"premature_submit": 0}
        box = arena.add(El("blue", "blue", 420, 260, 440, 64, "box", "name"))
        arena.add(El("green", "green", 565, 400, 150, 58, "button", "SUBMIT"))

        def on_click(hit, x, y):
            if hit and hit.name == "green":
                if box.text == "alice":
                    arena.set_visible("green", False)
                    arena.mark_success()
                else:
                    self.stats["premature_submit"] += 1

        arena.on_click = on_click
        intents.update("type alice in the blue box then click the green button", True)
        arena.mark_stimulus()
        return []


class Wizard(Scenario):
    """A three-screen flow: each button appears only after the previous click
    (with a 150 ms UI transition), so every step is a fresh see->think->act
    turn. This is where per-step overheads (capture, fixed sleeps) add up."""

    def __init__(self) -> None:
        super().__init__("wizard", "Multi-screen wizard", "red -> blue -> green, each revealed by the previous click.", timeout_s=12.0)

    def start(self, arena, intents, t0):
        order = ["red", "blue", "green"]
        els = {}
        for c in order:
            x, y = arena.random_pos(150, 58, avoid=tuple(els.values()))
            els[c] = arena.add(El(c, c, x, y, 150, 58, "button", c.upper(), visible=(c == "red")))
        self.stats = {"steps": 0}

        def on_click(hit, x, y):
            if hit is None or hit.name not in order:
                return
            i = order.index(hit.name)
            arena.set_visible(hit.name, False)
            self.stats["steps"] = i + 1
            if i == len(order) - 1:
                arena.mark_success()
            else:
                nxt = order[i + 1]
                asyncio.get_running_loop().call_later(0.15, arena.set_visible, nxt, True)

        arena.on_click = on_click
        intents.update("click the red button then the blue button then the green button", True)
        arena.mark_stimulus()
        return []


class IdleWatch(Scenario):
    """'click the purple button when it appears' while a spinner animates.
    Measures credit burn while waiting and reaction time on appearance."""

    def __init__(self) -> None:
        super().__init__("idle_watch", "Idle awareness", "Spinner animates; purple button appears after 3-5 s.", timeout_s=12.0, spinner=True)

    def start(self, arena, intents, t0):
        appear = arena.rng.uniform(3.0, 5.0)
        x, y = arena.random_pos(150, 58)
        arena.on_click = lambda hit, x, y: hit and hit.name == "purple" and (arena.set_visible("purple", False), arena.mark_success())
        intents.update("click the purple button when it appears", True)

        async def appear_later():
            await asyncio.sleep(appear)
            arena.add(El("purple", "purple", x, y, 150, 58, "button", "PURPLE"))
            arena.mark_stimulus()

        return [asyncio.create_task(appear_later())]


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "static_click": StaticClick,
    "voice_click": VoiceClick,
    "correction": Correction,
    "moving_target": MovingTarget,
    "form": FormFill,
    "wizard": Wizard,
    "idle_watch": IdleWatch,
}
