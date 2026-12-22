"""The traditional computer-use loop, used as the benchmark baseline.

    capture -> encode -> send -> wait for the *whole* response -> execute all
    -> sleep a fixed settle time -> repeat

Same model, same image size, same warm connection as the pipelined agent:
the only difference is the architecture.
"""
from __future__ import annotations

import asyncio
import itertools
import math
from collections import Counter
from typing import Optional

import numpy as np

from .actuators import InputBackend
from .agent import COORD_ACTIONS, AgentConfig
from .core import Command, Frame, Tracer, now_ms
from .listen import IntentState
from .models import ModelRequest, Provider, parse_action_line
from .perception import ScreenSource
from .vision import prepare_model_image


class SequentialAgent:
    def __init__(
        self,
        source: ScreenSource,
        provider: Provider,
        backend: InputBackend,
        intents: IntentState,
        cfg: Optional[AgentConfig] = None,
        tracer: Optional[Tracer] = None,
    ) -> None:
        self.source = source
        self.provider = provider
        self.backend = backend
        self.intents = intents
        self.cfg = cfg or AgentConfig()
        self.tracer = tracer or Tracer()
        self.stats: Counter = Counter()
        self.history: dict[int, list[dict]] = {}
        self.done_keys: set[str] = set()
        self.ttfts: list[float] = []
        self._ids = itertools.count(1)
        self._changed = asyncio.Event()
        intents.subscribe(lambda _w: self._changed.set())

    async def run(self, stop: asyncio.Event) -> None:
        await self.provider.warmup()
        loop_n = 0
        while not stop.is_set():
            intent = self.intents.current
            # the classic pipeline waits for the final transcript before acting
            if intent is None or not intent.final or intent.key in self.done_keys:
                self._changed.clear()
                try:
                    await asyncio.wait_for(self._changed.wait(), 0.25)
                except asyncio.TimeoutError:
                    pass
                continue
            if loop_n >= self.cfg.max_infers_per_utterance * 4:
                await asyncio.sleep(0.05)
                continue
            loop_n += 1
            t0 = now_ms()
            pixels, meta = await asyncio.to_thread(self.source.grab)
            frame = Frame(next(self._ids), now_ms(), pixels, np.empty(0), meta, tuple(self.source.offset))
            img = await asyncio.to_thread(prepare_model_image, frame, self.cfg.max_side, self.cfg.jpeg_quality)
            t_req = now_ms()
            hist = self.history.setdefault(intent.utterance, [])
            req = ModelRequest(img, intent.text, list(hist))
            self.stats["infer_started"] += 1
            try:
                text = await self.provider.complete(req)  # blocks for the full response
            except Exception as e:
                self.stats["infer_error"] += 1
                self.tracer.event("infer", "error", error=repr(e)[:200])
                await asyncio.sleep(0.25)
                continue
            t_resp = now_ms()
            self.stats["infer_completed"] += 1
            self.tracer.span("observe", "capture+encode", t0, t_req, frame=frame.id)
            self.tracer.span("infer", "ok", t_req, t_resp, frame=frame.id, intent=intent.text)
            for line in text.split("\n"):
                obj = parse_action_line(line)
                if obj is None:
                    continue
                act = obj.pop("a")
                if act == "wait":
                    self.stats["model_wait"] += 1
                    continue
                if act == "done":
                    self.done_keys.add(intent.key)
                    self.stats["done"] += 1
                    self.tracer.event("execute", "done", intent=intent.key)
                    break
                cmd = Command(act, obj, frame.id, 0, frame, intent.key, intent.utterance, t_resp, line)
                if act in COORD_ACTIONS:
                    cmd.frame_xy = img.to_frame(obj["x"], obj["y"])
                    cmd.screen_xy = img.to_screen(obj["x"], obj["y"])
                t = now_ms()
                await self.backend.perform(cmd)
                hist.append({"a": act, **obj})
                self.stats["executed"] += 1
                self.tracer.event("execute", "act", cmd=cmd.describe(), frame_age=round(t - frame.ts, 1))
            await asyncio.sleep(self.cfg.baseline_settle_ms / 1000.0)
