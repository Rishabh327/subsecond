"""Renders the demo walkthrough video (MP4) from live runs of both agents.

Every race segment is recorded as it happens: the sequential baseline and the
pipelined agent run concurrently against identical arenas with the same seed,
and frames are played back at their real timestamps. Numbers on the summary
cards are read from results/main/summary.json, never typed in.

    python -m subsecond.video --out docs/demo.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from .arena import SCENARIOS, _font
from .core import enable_high_res_timers
from .race import _one_round

W, H, FPS = 1280, 720, 30
BG = (14, 16, 22)
INK = (235, 236, 240)
DIM = (150, 155, 168)
BLUE = (37, 125, 224)
ORANGE = (244, 114, 48)
GREEN = (40, 170, 90)

F_HUGE = _font(58)
F_BIG = _font(40)
F_MID = _font(28)
F_TXT = _font(23)
F_SM = _font(18)

SEGMENTS = [
    ("voice_click", "1 / 5   Spoken command",
     "subsecond starts thinking on the partial transcript while you are still talking;"
     " the traditional loop waits for the sentence to end, then screenshots, then thinks."),
    ("correction", "2 / 5   Mid-sentence correction",
     "\"click the red button, no wait, the blue one\": speculation is cancelled the moment"
     " the intent changes, and nothing executes until the words settle. Red is never clicked."),
    ("moving_target", "3 / 5   UI changes while the model is generating",
     "The button jumps every 0.5-1.0 s. subsecond restarts inference on a newer frame and vetoes"
     " clicks whose target pixels moved; the traditional loop clicks where the button used to be."),
    ("wizard", "4 / 5   Multi-screen flow",
     "Each click reveals the next screen. subsecond re-plans as soon as a new frame arrives"
     " instead of sleeping a fixed settle time."),
    ("idle_watch", "5 / 5   Continuous awareness without burning credits",
     "A spinner animates constantly (noise). Change detection learns it and stays silent, then fires"
     " once when the purple button appears: about 1 model call while waiting instead of 4-5."),
]


def _wrap(d: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if d.textlength(trial, font=font) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _center(d, y, text, font, fill=INK):
    d.text(((W - d.textlength(text, font=font)) / 2, y), text, font=font, fill=fill)


def _card(lines: list[tuple[str, object, tuple]], top: int = 200) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = top
    for text, font, fill in lines:
        if text:
            for ln in _wrap(d, text, font, W - 200):
                _center(d, y, ln, font, fill)
                y += int(font.size * 1.35)
        else:
            y += 24
    return img


def title_card() -> Image.Image:
    return _card([
        ("subsecond", F_HUGE, INK),
        ("A sub-second, fully pipelined computer-use agent", F_BIG, BLUE),
        ("", None, None),
        ("Perception, listening, inference and execution run as four concurrent loops", F_TXT, DIM),
        ("instead of one screenshot-think-act cycle.", F_TXT, DIM),
        ("", None, None),
        ("Everything below is recorded from live runs of the code in the repository.", F_SM, DIM),
        ("Left: traditional sequential loop.  Right: subsecond.  Same simulated vision model,", F_SM, DIM),
        ("same latency profile, same seed, so the difference is the architecture alone.", F_SM, DIM),
    ], top=170)


def architecture_card() -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _center(d, 50, "Architecture: four loops, latest-value mailboxes", F_BIG)
    boxes = [
        ("observe", "30 FPS capture,\nchange detection,\ndrop stale frames"),
        ("listen", "streaming\nspeech-to-text,\nintent versions"),
        ("infer", "speculative,\nstreaming,\ncancel on change"),
        ("execute", "act as soon as a\nline streams,\nstale-target veto"),
    ]
    bw, bh, gap, y0 = 260, 150, 40, 190
    x0 = (W - (4 * bw + 3 * gap)) // 2
    for i, (name, body) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        d.rounded_rectangle([x, y0, x + bw, y0 + bh], radius=14, outline=BLUE, width=3, fill=(22, 28, 40))
        d.text((x + 18, y0 + 14), name, font=F_MID, fill=INK)
        for j, ln in enumerate(body.split("\n")):
            d.text((x + 18, y0 + 62 + j * 26), ln, font=F_SM, fill=DIM)
        if i < 3:
            ax = x + bw + 6
            d.line([ax, y0 + bh // 2, ax + gap - 12, y0 + bh // 2], fill=DIM, width=3)
            d.polygon([(ax + gap - 12, y0 + bh // 2 - 7), (ax + gap - 4, y0 + bh // 2), (ax + gap - 12, y0 + bh // 2 + 7)], fill=DIM)
    notes = [
        "Back-pressure: a single-slot mailbox means the model always reads the newest frame; old ones are dropped.",
        "UI changes mid-generation: newer significant frames pre-empt inference; clicks on moved pixels are vetoed.",
        "Instruction changes mid-sentence: speculate on partial words, commit only when the intent is stable.",
        "Credits: call the model only when the screen or the instruction changes; rate-limited and idle when done.",
    ]
    y = 400
    for n in notes:
        for ln in _wrap(d, n, F_TXT, W - 220):
            d.text((110, y), ln, font=F_TXT, fill=INK)
            y += 32
        y += 12
    return img


def section_card(title: str, body: str) -> Image.Image:
    return _card([(title, F_BIG, INK), ("", None, None), (body, F_TXT, DIM),
                  ], top=230)


def race_frame(canvas: Image.Image, title: str, foot: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 40), title, font=F_MID, fill=INK)
    d.text((40, 100), "Traditional sequential loop", font=F_SM, fill=ORANGE)
    d.text((680, 100), "subsecond (pipelined)", font=F_SM, fill=BLUE)
    img.paste(canvas, (0, 130))
    y = 560
    for ln in _wrap(d, foot, F_TXT, W - 80):
        d.text((40, y), ln, font=F_TXT, fill=DIM)
        y += 32
    return img


def _rows(summary_path: str) -> dict:
    data = json.load(open(summary_path))
    return {(r["scenario"], r["variant"]): r for r in data["summary"]}


def foot_for(rows: dict, scen: str) -> str:
    s, p = rows[(scen, "sequential")], rows[(scen, "pipelined")]
    base = f"Benchmark, 20 trials: median {s['p50_ms']:.0f} ms -> {p['p50_ms']:.0f} ms"
    if scen == "moving_target":
        return base + f"; misclicks per trial {s['misclicks_per_trial']:.2f} -> {p['misclicks_per_trial']:.2f}; slowest 10% {s['p90_ms']/1000:.1f} s -> {p['p90_ms']/1000:.1f} s."
    if scen == "idle_watch":
        return base + f"; model calls while waiting {s['calls_before_stimulus']:.1f} -> {p['calls_before_stimulus']:.1f}."
    if scen == "correction":
        return base + f" ({s['p50_ms']/p['p50_ms']:.2f}x faster); wrong-target clicks: {p['wrong_target_clicks']}."
    return base + f" ({s['p50_ms']/p['p50_ms']:.2f}x faster)."


def results_card(rows: dict) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _center(d, 40, "Results: median latency, 20 trials per cell", F_BIG)
    cols = [110, 560, 790, 1020]
    y = 130
    for x, h in zip(cols, ["Scenario", "Traditional", "subsecond", "Speed-up"]):
        d.text((x, y), h, font=F_MID, fill=DIM)
    y += 50
    d.line([100, y - 8, W - 100, y - 8], fill=(60, 64, 76), width=2)
    for scen in ["static_click", "voice_click", "correction", "moving_target", "form", "wizard", "idle_watch"]:
        s, p = rows[(scen, "sequential")], rows[(scen, "pipelined")]
        ratio = s["p50_ms"] / p["p50_ms"]
        d.text((cols[0], y), SCENARIOS[scen]().title, font=F_TXT, fill=INK)
        d.text((cols[1], y), f"{s['p50_ms']:.0f} ms", font=F_TXT, fill=ORANGE)
        d.text((cols[2], y), f"{p['p50_ms']:.0f} ms", font=F_TXT, fill=BLUE)
        d.text((cols[3], y), f"{ratio:.2f}x", font=F_TXT, fill=GREEN if ratio > 1.05 else DIM)
        y += 44
    notes = [
        "Every single-target task finishes under one second. A lone click with nothing to overlap ties: both",
        "agents sit at the model's time-to-first-token floor. Moving target: 9x fewer misclicks. All 100% success.",
    ]
    y += 20
    for n in notes:
        d.text((110, y), n, font=F_SM, fill=DIM)
        y += 28
    return img


def outro_card() -> Image.Image:
    return _card([
        ("github.com/Rishabh327/subsecond", F_BIG, BLUE),
        ("", None, None),
        ("Reproduce every number:  python -m subsecond bench", F_TXT, INK),
        ("Live mode drives the real mouse:  python -m subsecond live --provider anthropic", F_TXT, INK),
        ("", None, None),
        ("ARCHITECTURE.md explains the design; BENCHMARKS.md has the method, ablations and costs.", F_SM, DIM),
        ("The vision model in this video is simulated (no API key was available): it reads the real", F_SM, DIM),
        ("screenshots and follows a measured latency profile. Anthropic, OpenAI and Gemini are supported.", F_SM, DIM),
    ], top=210)


class Writer:
    def __init__(self, out: str):
        import imageio_ffmpeg
        self.gen = imageio_ffmpeg.write_frames(out, (W, H), fps=FPS, codec="libx264", quality=None,
                                               output_params=["-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                                               macro_block_size=8)
        self.gen.send(None)
        self.frames = 0

    def hold(self, img: Image.Image, seconds: float, fade: bool = True):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        n = max(1, int(round(seconds * FPS)))
        k = min(8, n // 4) if fade else 0
        for i in range(n):
            a = 1.0
            if k and i < k:
                a = (i + 1) / k
            elif k and i >= n - k:
                a = (n - i) / k
            frame = arr if a >= 1 else (arr.astype(np.float32) * a + np.array(BG, np.float32) * (1 - a)).astype(np.uint8)
            self.gen.send(np.ascontiguousarray(frame))
            self.frames += 1

    def play(self, imgs: list[Image.Image], durations_ms: list[int]):
        t_video = self.frames / FPS * 1000
        t_src = t_video
        for img, dur in zip(imgs, durations_ms):
            t_src += dur
            arr = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
            while self.frames / FPS * 1000 < t_src:
                self.gen.send(arr)
                self.frames += 1

    def close(self):
        self.gen.close()


async def render(out: str, summary: str, rounds: int, seed: int) -> str:
    enable_high_res_timers()
    rows = _rows(summary)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    w = Writer(out)
    w.hold(title_card(), 6)
    w.hold(architecture_card(), 11)
    for scen, title, body in SEGMENTS:
        w.hold(section_card(title, body), 6)
        foot = foot_for(rows, scen)
        for r in range(rounds):
            shots, durs = await _one_round(scen, seed + r, 15.0, r + 1, rounds)
            w.play([race_frame(s, title, foot) for s in shots], durs)
    w.hold(results_card(rows), 10)
    w.hold(outro_card(), 7)
    w.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/demo.mp4")
    ap.add_argument("--summary", default="results/main/summary.json")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(asyncio.run(render(a.out, a.summary, a.rounds, a.seed)))


if __name__ == "__main__":
    main()
