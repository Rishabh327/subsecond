"""Records a side-by-side animated GIF: the sequential baseline (left) and the
pipelined agent (right) solving the same scenario with the same seed."""
from __future__ import annotations

import asyncio
import os

import numpy as np
from PIL import Image, ImageDraw

from .agent import AgentConfig, PipelinedAgent
from .arena import FONT, FONT_SMALL, SCENARIOS, Arena, ArenaInput, _font

BIG = _font(44)
MID = _font(30)
from .baseline import SequentialAgent
from .core import Tracer, enable_high_res_timers, now_ms
from .listen import IntentState
from .models import SimulatedVLM


async def record_race(scenario: str = "moving_target", seed: int = 0, out: str = "docs/race.gif", fps: float = 12.0, rounds: int = 4) -> str:
    """Seeds are consecutive (no cherry-picking); playback is real time."""
    enable_high_res_timers()
    frames: list[Image.Image] = []
    durations: list[int] = []
    for r in range(rounds):
        f, d = await _one_round(scenario, seed + r, fps, r + 1, rounds)
        frames += f
        durations += d
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out


async def _one_round(scenario: str, seed: int, fps: float, rnd: int, rounds: int) -> tuple[list[Image.Image], list[int]]:
    sides = []
    for kind in ("seq", "pipe"):
        scen = SCENARIOS[scenario]()
        arena = Arena(seed=seed, spinner=scen.spinner, title=("Traditional sequential loop" if kind == "seq" else "subsecond (pipelined)"))
        tracer = Tracer()
        cfg = AgentConfig()
        intents = IntentState(tracer, cfg.stable_ms)
        prov = SimulatedVLM(seed=seed)
        Agent = SequentialAgent if kind == "seq" else PipelinedAgent
        agent = Agent(arena, prov, ArenaInput(arena), intents, cfg, tracer)
        scen.setup(arena)
        sides.append((scen, arena, intents, agent))
    stop = asyncio.Event()
    tasks = [asyncio.create_task(s[3].run(stop)) for s in sides]
    await asyncio.sleep(0.5)
    t0 = now_ms()
    helpers = []
    for scen, arena, intents, _ in sides:
        arena.t0 = t0
        helpers += scen.start(arena, intents, t0)
    shots: list[Image.Image] = []
    stamps: list[float] = []
    tail_until = None
    while True:
        t = now_ms() - t0
        stamps.append(t)
        tiles = [_annotate(arena, intents, t) for _, arena, intents, _ in sides]
        canvas = Image.new("RGB", (1280, 400), (18, 20, 26))
        canvas.paste(tiles[0], (0, 40))
        canvas.paste(tiles[1], (640, 40))
        d = ImageDraw.Draw(canvas)
        d.text((14, 10), f"{sides[0][0].title}: {sides[0][0].description}   seed {seed} ({rnd}/{rounds})   t = {t/1000:.2f}s", fill=(230, 230, 235), font=FONT_SMALL)
        shots.append(canvas)
        done = all(a.success.is_set() for _, a, _, _ in sides)
        if (done or t > 9000) and tail_until is None:
            tail_until = t + 1200
        if tail_until is not None and t >= tail_until:
            break
        await asyncio.sleep(1 / fps)
    stop.set()
    for h in helpers:
        h.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    durations = [max(20, int(b - a)) for a, b in zip(stamps, stamps[1:])] + [1500]
    return shots, durations


def _annotate(arena: Arena, intents: IntentState, t: float) -> Image.Image:
    img = Image.fromarray(arena.render()).convert("RGB")
    d = ImageDraw.Draw(img)
    for e in arena.events:
        if e["kind"] == "click" and 0 <= t - e["t"] < 700:
            r = 22
            col = (20, 170, 70) if e["hit"] else (230, 40, 40)
            d.ellipse([e["x"] - r, e["y"] - r, e["x"] + r, e["y"] + r], outline=col, width=5)
            if not e["hit"]:
                d.text((e["x"] + 28, e["y"] - 18), "MISS", fill=col, font=MID)
    misses = sum(1 for e in arena.events if e["kind"] == "click" and not e["hit"] and e["t"] <= t)
    d.text((24, 66), f"misclicks: {misses}", fill=(200, 40, 40) if misses else (90, 90, 100), font=MID)
    cur = intents.current
    if cur:
        d.text((24, 666), f"heard: \"{cur.text}\"{'' if cur.final else ' ...'}", fill=(60, 60, 70), font=MID)
    if arena.success_ts is not None and arena.stimulus_ts is not None:
        lat = arena.success_ts - arena.stimulus_ts
        d.rounded_rectangle([370, 290, 910, 410], radius=16, fill=(20, 150, 70))
        d.text((410, 322), f"DONE in {lat:.0f} ms", fill=(255, 255, 255), font=BIG)
    return img.resize((640, 360), Image.BILINEAR)
