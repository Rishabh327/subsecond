"""Model providers. Every provider streams plain text deltas; the agent turns
them into commands the moment each JSON line completes.

Output protocol (JSON Lines, one action per line) is chosen for latency:
a line is self-delimiting, so action #1 can run while #2 is still decoding,
and it is ~5x fewer output tokens than tool-call JSON with reasoning.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import numpy as np

from .vision import ModelImage

VALID_ACTIONS = {"click", "double_click", "right_click", "type", "key", "scroll", "move", "wait", "done"}

SYSTEM_PROMPT = """You are the motor cortex of a real-time computer-use agent. You see the user's screen and hear their live voice transcript, and you act immediately.

Reply with JSON Lines only: one action object per line, no prose, no code fences, no reasoning.
Actions:
{"a":"click","x":X,"y":Y,"t":"label"}        (also "double_click", "right_click")
{"a":"type","text":"..."}                     types into the focused element
{"a":"key","keys":"enter"}                    combos like "ctrl+l"
{"a":"scroll","x":X,"y":Y,"dy":-5}
{"a":"wait"}                                  the screen is loading or the instruction is incomplete
{"a":"done"}                                  the instruction is already satisfied on screen
Rules:
- X,Y are integer pixel coordinates in the screenshot you are given (origin top-left). Aim at the centre of the target.
- "t" is a 1-3 word label of the element you click.
- Put the most urgent action FIRST: it is executed the instant its line is complete.
- At most 3 actions per reply. You will receive a fresh screenshot after they run.
- The instruction is a live speech transcript and may still be in progress or self-correct ("click save, no wait, cancel"). Obey the LAST stated intent. If it is cut off mid-phrase and ambiguous, reply {"a":"wait"}.
- Use the list of already executed actions to avoid repeating work. If the goal is visibly achieved, reply {"a":"done"}."""


@dataclass
class ModelRequest:
    image: ModelImage
    intent: str
    history: list[dict] = field(default_factory=list)

    def user_text(self) -> str:
        hist = "\n".join(json.dumps(h, separators=(",", ":")) for h in self.history[-8:]) or "none"
        return (
            f"Screenshot is {self.image.w}x{self.image.h} px.\n"
            f'Live instruction transcript: "{self.intent}"\n'
            f"Actions already executed for this instruction:\n{hist}"
        )


def parse_action_line(line: str) -> Optional[dict]:
    """Tolerant parser for one JSON Lines action. Returns None for junk."""
    line = line.strip().strip("`").strip()
    if not line or "{" not in line:
        return None
    start, end = line.find("{"), line.rfind("}")
    if end <= start:
        return None
    try:
        obj = json.loads(line[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    act = obj.get("a") or obj.get("action")
    if act not in VALID_ACTIONS:
        return None
    obj["a"] = act
    if act in ("click", "double_click", "right_click", "move", "scroll"):
        try:
            obj["x"] = float(obj["x"])
            obj["y"] = float(obj["y"])
        except (KeyError, TypeError, ValueError):
            return None
    if act == "type" and not isinstance(obj.get("text"), str):
        return None
    if act == "key" and not isinstance(obj.get("keys"), str):
        return None
    return obj


class LineSplitter:
    """Accumulates streamed text and yields complete lines as soon as they close."""

    def __init__(self) -> None:
        self.buf = ""

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        if "\n" not in self.buf:
            # a closed JSON object is also a complete command, even without "\n"
            if self.buf.count("{") and self.buf.count("{") == self.buf.count("}") and self.buf.rstrip().endswith("}"):
                line, self.buf = self.buf, ""
                return [line]
            return []
        *lines, self.buf = self.buf.split("\n")
        return [l for l in lines if l.strip()]

    def flush(self) -> list[str]:
        line, self.buf = self.buf, ""
        return [line] if line.strip() else []


@dataclass
class Usage:
    calls: int = 0
    cancelled: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class Provider(ABC):
    name = "base"

    def __init__(self) -> None:
        self.usage = Usage()

    async def warmup(self) -> None:
        """Open the TLS connection before the first real request."""

    @abstractmethod
    def stream(self, req: ModelRequest) -> AsyncIterator[str]:
        ...

    async def complete(self, req: ModelRequest) -> str:
        return "".join([d async for d in self.stream(req)])


# --------------------------------------------------------------------------- Anthropic


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model: Optional[str] = None, max_tokens: int = 200) -> None:
        super().__init__()
        import anthropic

        self.model = model or os.environ.get("SUBSECOND_ANTHROPIC_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens
        # one client = one pooled keep-alive HTTP connection for the whole session
        self.client = anthropic.AsyncAnthropic()

    async def warmup(self) -> None:
        try:
            await self.client.models.list(limit=1)  # free call; establishes TLS
        except Exception:
            pass

    async def stream(self, req: ModelRequest) -> AsyncIterator[str]:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            # stable prefix first so it can be served from the prompt cache
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": req.image.b64}},
                        {"type": "text", "text": req.user_text()},
                    ],
                }
            ],
            output_config={"effort": "low"},  # minimal reasoning
        )
        if "haiku" in self.model:
            kwargs["thinking"] = {"type": "disabled"}
        self.usage.calls += 1
        try:
            async with self.client.messages.stream(**kwargs) as s:
                async for text in s.text_stream:
                    yield text
                msg = await s.get_final_message()
                u = msg.usage
                self.usage.input_tokens += u.input_tokens or 0
                self.usage.output_tokens += u.output_tokens or 0
                self.usage.cached_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        except asyncio.CancelledError:
            self.usage.cancelled += 1
            raise


# --------------------------------------------------------------------------- OpenAI


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, model: Optional[str] = None, max_tokens: int = 200) -> None:
        super().__init__()
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("SUBSECOND_OPENAI_MODEL", "gpt-4.1-mini")
        self.max_tokens = max_tokens
        self.client = AsyncOpenAI()

    async def warmup(self) -> None:
        try:
            await self.client.models.list()
        except Exception:
            pass

    async def stream(self, req: ModelRequest) -> AsyncIterator[str]:
        self.usage.calls += 1
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                stream=True,
                stream_options={"include_usage": True},
                max_completion_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{req.image.b64}"}},
                            {"type": "text", "text": req.user_text()},
                        ],
                    },
                ],
            )
            async for chunk in resp:
                if chunk.usage:
                    self.usage.input_tokens += chunk.usage.prompt_tokens or 0
                    self.usage.output_tokens += chunk.usage.completion_tokens or 0
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except asyncio.CancelledError:
            self.usage.cancelled += 1
            raise


# --------------------------------------------------------------------------- Gemini


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: Optional[str] = None, max_tokens: int = 200) -> None:
        super().__init__()
        from google import genai

        self.model = model or os.environ.get("SUBSECOND_GEMINI_MODEL", "gemini-2.5-flash")
        self.max_tokens = max_tokens
        self.client = genai.Client()

    async def stream(self, req: ModelRequest) -> AsyncIterator[str]:
        from google.genai import types

        self.usage.calls += 1
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=self.max_tokens,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        try:
            stream = await self.client.aio.models.generate_content_stream(
                model=self.model,
                contents=[types.Part.from_bytes(data=req.image.jpeg, mime_type="image/jpeg"), req.user_text()],
                config=cfg,
            )
            async for chunk in stream:
                if chunk.usage_metadata:
                    self.usage.input_tokens = max(self.usage.input_tokens, chunk.usage_metadata.prompt_token_count or 0)
                if chunk.text:
                    yield chunk.text
        except asyncio.CancelledError:
            self.usage.cancelled += 1
            raise


# --------------------------------------------------------------------------- Simulated VLM

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (225, 45, 45),
    "blue": (40, 95, 230),
    "green": (30, 165, 75),
    "orange": (245, 135, 20),
    "purple": (135, 60, 205),
    "yellow": (240, 200, 30),
}
_COLOR_RE = "|".join(COLORS)
_CORRECTION = re.compile(r"\b(?:no wait|no no|actually|i mean|scratch that|sorry|instead|no)\b")
_CLICK_VERB = re.compile(r"\b(?:click|tap|hit|press|select|choose|open)\b")
_KEY = re.compile(r"\bpress\s+(enter|tab|escape)\b")
_TYPE = re.compile(rf"\btype\s+(.+?)\s+(?:in|into)\s+(?:the\s+)?({_COLOR_RE})\b")
_CLICK = re.compile(rf"\b(?:click|tap|hit|press|select|choose|open)\b(?:\s+on)?(?:\s+the)?\s+({_COLOR_RE})\b")


@dataclass
class Step:
    kind: str  # click | type | key
    color: str = ""
    text: str = ""


def parse_instruction(text: str) -> Optional[list[Step]]:
    """Tiny grammar used by the simulated VLM. Handles self-corrections
    ("click the red no wait the blue one") and multi-step plans ("type x in the
    blue box then click the green button"). Returns None if incomplete."""
    text = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    parts = [p.strip() for p in _CORRECTION.split(text)]
    clause = next((p for p in reversed(parts) if p), "")
    if len(parts) > 1 and not (_CLICK_VERB.search(clause) or "type" in clause):
        # "click the red button no the blue one": inherit the verb from before
        prev = next((p for p in reversed(parts[:-1]) if p), "")
        m = _CLICK_VERB.search(prev)
        if m:
            clause = f"{m.group(0)} {clause}"
    steps: list[Step] = []
    verb = ""
    for chunk in re.split(r"\b(?:and then|then|and)\b", clause):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = _CLICK_VERB.search(chunk)
        if m:
            verb = m.group(0)
        elif verb and "type" not in chunk and not _KEY.search(chunk):
            chunk = f"{verb} {chunk}"  # "... then the blue button"
        if m := _KEY.search(chunk):
            steps.append(Step("key", text=m.group(1)))
        elif m := _TYPE.search(chunk):
            steps.append(Step("click", color=m.group(2)))
            steps.append(Step("type", text=m.group(1)))
        elif m := _CLICK.search(chunk):
            steps.append(Step("click", color=m.group(1)))
        else:
            return None  # an incomplete phrase: wait for more words
    return steps or None


def detect_color(arr: np.ndarray, color: str, tol: int = 40, min_px: int = 12) -> Optional[tuple[int, int]]:
    """Centre of the largest region of `color` in an RGB image (model coords)."""
    step = 3
    small = arr[::step, ::step].astype(np.int16)
    c = np.array(COLORS[color], np.int16)
    mask = (np.abs(small - c) < tol).all(axis=2)
    if mask.sum() < min_px:
        return None
    ys, xs = np.nonzero(mask)
    # robust centre: median handles a few stray anti-aliased pixels
    return int(np.median(xs) * step + step // 2), int(np.median(ys) * step + step // 2)


class SimulatedVLM(Provider):
    """A deterministic stand-in for a fast vision-language model.

    It *really looks at the pixels it is sent* (colour segmentation on the exact
    downscaled image a VLM would receive), so stale frames produce stale
    coordinates exactly like a real model. Latency follows a configurable
    profile: network RTT + image prefill (time-to-first-token) and a fixed
    decode rate, with log-normal jitter.

    Defaults approximate a fast hosted multimodal model with thinking off
    (TTFT ~450 ms for a ~1.2k-token screenshot, ~140 output tok/s)."""

    name = "sim"

    def __init__(
        self,
        rtt_ms: float = 40.0,
        prefill_base_ms: float = 180.0,
        prefill_ms_per_image_token: float = 0.18,
        decode_tok_per_s: float = 140.0,
        jitter_sigma: float = 0.20,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.rtt_ms = rtt_ms
        self.prefill_base_ms = prefill_base_ms
        self.prefill_ms_per_image_token = prefill_ms_per_image_token
        self.decode_tok_per_s = decode_tok_per_s
        self.jitter_sigma = jitter_sigma
        self.rng = random.Random(seed)

    # ---- "vision + policy"
    def decide(self, req: ModelRequest) -> list[dict]:
        steps = parse_instruction(req.intent)
        if steps is None:
            return [{"a": "wait"}]
        idx = 0
        for h in req.history:
            if idx < len(steps) and self._matches(steps[idx], h):
                idx += 1
        remaining = steps[idx:]
        arr = req.image.array
        if not remaining:
            last = steps[-1]
            if last.kind == "click" and detect_color(arr, last.color) is not None:
                remaining = [last]  # the target is still there: our click missed
            else:
                return [{"a": "done"}]
        out: list[dict] = []
        for s in remaining[:3]:
            if s.kind == "click":
                p = detect_color(arr, s.color)
                if p is None:
                    break
                out.append({"a": "click", "x": p[0], "y": p[1], "t": s.color})
            elif s.kind == "type":
                out.append({"a": "type", "text": s.text})
            else:
                out.append({"a": "key", "keys": s.text})
        return out or [{"a": "wait"}]

    @staticmethod
    def _matches(step: Step, h: dict) -> bool:
        if step.kind == "click":
            return h.get("a") == "click" and h.get("t") == step.color
        if step.kind == "type":
            return h.get("a") == "type" and h.get("text") == step.text
        return h.get("a") == "key" and h.get("keys") == step.text

    # ---- latency model
    def image_tokens(self, img: ModelImage) -> int:
        return math.ceil(img.w / 28) * math.ceil(img.h / 28)

    def ttft_ms(self, img: ModelImage) -> float:
        base = self.rtt_ms + self.prefill_base_ms + self.prefill_ms_per_image_token * self.image_tokens(img)
        return base * math.exp(self.rng.gauss(0, self.jitter_sigma) - self.jitter_sigma**2 / 2)

    async def stream(self, req: ModelRequest) -> AsyncIterator[str]:
        from .core import now_ms

        self.usage.calls += 1
        self.usage.input_tokens += self.image_tokens(req.image) + 420 + len(req.user_text()) // 4
        ttft = self.ttft_ms(req.image)
        actions = self.decide(req)  # decided on the frame we were *given*
        text = "\n".join(json.dumps(a, separators=(",", ":")) for a in actions) + "\n"
        tokens = [text[i : i + 3] for i in range(0, len(text), 3)]  # ~3 chars / token for JSON
        try:
            t0 = now_ms()
            await asyncio.sleep(ttft / 1000.0)
            per_tok = 1000.0 / self.decode_tok_per_s
            pending = ""
            for i, tok in enumerate(tokens):
                pending += tok
                due = t0 + ttft + (i + 1) * per_tok
                delay = due - now_ms()
                if delay > 1.0:  # batch tokens that are already due (timer granularity)
                    await asyncio.sleep(delay / 1000.0)
                if now_ms() >= due - 1.0:
                    self.usage.output_tokens += 1 if len(pending) <= 3 else len(pending) // 3
                    yield pending
                    pending = ""
            if pending:
                yield pending
        except asyncio.CancelledError:
            self.usage.cancelled += 1
            raise


def make_provider(name: str, model: Optional[str] = None, seed: int = 0, **sim_kw) -> Provider:
    name = name.lower()
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "openai":
        return OpenAIProvider(model)
    if name == "gemini":
        return GeminiProvider(model)
    if name == "sim":
        return SimulatedVLM(seed=seed, **sim_kw)
    raise ValueError(f"unknown provider {name!r}")
