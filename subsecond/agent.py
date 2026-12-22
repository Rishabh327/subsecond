"""The pipelined agent: observe, listen, infer and execute run concurrently.

          +-----------+   significant    +---------+  latest   +---------+  JSON line  +---------+
 screen ->| observe   |----frames------->| encode  |---------->|  infer  |------------>| execute |-> OS
 30 FPS   | (thread)  |  (LatestSlot)    | (thread)|  payload  | stream  |  (queue)    | guard   |
          +-----------+                  +---------+           +---------+             +---------+
 mic ---->| listen    |--partial/final intent (versioned)---^ pre-empts    ^ validates vs. intent + live frame

Answers to the four hard questions, in code:
1. Back-pressure (30 FPS in, ~2 FPS out): `LatestSlot` everywhere; frames are
   overwritten, never queued; only *significant* changes are encoded.
2. UI moves while coordinates are being generated: every command carries the
   frame it was computed on; before clicking, the executor diffs that patch
   against the live frame and vetoes stale clicks (then re-plans).
3. Instruction changes mid-sentence: inference starts on partial transcripts,
   is pre-empted when the words change, and actions only fire once the
   transcript is final/stable *and* still matches the words they came from.
4. Continuous awareness without burning credits: inference is event-driven
   (change-gated, noise-masked, de-duplicated on (frame, intent, history)),
   idle when there is no open instruction, and capped by a token bucket.
"""
from __future__ import annotations

import asyncio
import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .actuators import InputBackend
from .core import Command, TokenBucket, Tracer, now_ms
from .listen import IntentState
from .models import LineSplitter, ModelRequest, Provider, parse_action_line
from .perception import Encoder, Observer, ScreenSource
from .vision import ModelImage, region_diff

COORD_ACTIONS = {"click", "double_click", "right_click", "move", "scroll"}


@dataclass
class AgentConfig:
    fps: float = 30.0
    max_side: int = 1280
    jpeg_quality: int = 70
    # --- the latency features (each can be switched off for ablations)
    speculative: bool = True  # start inference on partial transcripts
    stream_exec: bool = True  # run each command the moment its line completes
    stale_guard: bool = True  # veto clicks whose target changed since inference
    preempt: bool = True  # cancel in-flight inference when the words change
    change_gating: bool = True  # only wake the model on significant screen change
    # --- tuning
    stable_ms: float = 350.0  # transcript stability that counts as "settled"
    spec_debounce_ms: float = 120.0  # partial must be quiet this long before speculating
    spec_min_words: int = 3  # don't speculate on "click" / "click the"
    settle_ms: float = 300.0  # max wait for the UI to react to our action
    stale_radius: int = 28
    stale_thresh: float = 12.0
    max_cmd_age_ms: float = 6000.0
    max_rps: float = 5.0  # hard cap on inference starts per second
    burst: float = 3.0
    big_change_frac: float = 0.25  # this much screen change pre-empts inference
    max_frame_preempts: int = 2  # consecutive restarts allowed for a newer frame
    max_infers_per_utterance: int = 60
    baseline_settle_ms: float = 300.0  # fixed post-action sleep of the sequential loop

    @classmethod
    def ablate(cls, **off: bool) -> "AgentConfig":
        return cls(**off)


class PipelinedAgent:
    def __init__(
        self,
        source: ScreenSource,
        provider: Provider,
        backend: InputBackend,
        intents: IntentState,
        cfg: Optional[AgentConfig] = None,
        tracer: Optional[Tracer] = None,
    ) -> None:
        self.cfg = cfg or AgentConfig()
        self.tracer = tracer or Tracer()
        self.provider = provider
        self.backend = backend
        self.intents = intents
        self.observer = Observer(source, self.tracer, self.cfg.fps, gate=self.cfg.change_gating)
        self.encoder = Encoder(self.observer, self.tracer, self.cfg.max_side, self.cfg.jpeg_quality)
        self.queue: asyncio.Queue[Command] = asyncio.Queue()
        self.wake = asyncio.Event()
        self.bucket = TokenBucket(self.cfg.max_rps, self.cfg.burst)
        self.history: dict[int, list[dict]] = {}
        self.done_keys: set[str] = set()
        self.infers_per_utt: Counter = Counter()
        self.inflight: Optional[asyncio.Task] = None
        self.inflight_key: Optional[str] = None
        self.inflight_t0 = 0.0
        self.inflight_fv = 0
        self.inflight_emitted = 0
        self.frame_preempt_streak = 0
        self.last_started: Optional[tuple] = None
        self.last_action_ts = -math.inf
        self.dead_batches: set[int] = set()
        self.pending = 0
        self.stats: Counter = Counter()
        self.ttfts: list[float] = []
        self.first_cmd_ms: list[float] = []
        self._iids = itertools.count(1)
        intents.subscribe(self._poke)

    # ------------------------------------------------------------------ plumbing
    def _poke(self, _why: str = "") -> None:
        self.wake.set()

    def _later(self, ms: float) -> None:
        asyncio.get_running_loop().call_later(max(ms, 1.0) / 1000.0, self._poke)

    async def run(self, stop: asyncio.Event) -> None:
        await self.provider.warmup()
        tasks = [
            asyncio.create_task(self.observer.run(stop, self._poke), name="observe"),
            asyncio.create_task(self.encoder.run(stop, self._poke), name="encode"),
            asyncio.create_task(self._infer_loop(stop), name="infer"),
            asyncio.create_task(self._exec_loop(stop), name="execute"),
        ]
        stopper = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait([stopper, *tasks], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t is not stopper and t.exception():
                    raise t.exception()  # a loop crashed: surface it
        finally:
            stop.set()
            for t in [*tasks, stopper]:
                t.cancel()
            if self.inflight:
                self.inflight.cancel()
            await asyncio.gather(*tasks, stopper, return_exceptions=True)
            self.observer.shutdown()
            self.encoder.shutdown()

    # ------------------------------------------------------------------ infer
    def _cancel_inflight(self, reason: str) -> None:
        if self.inflight and not self.inflight.done():
            self.inflight.cancel()
            self.stats[f"preempt_{reason}"] += 1
            self.tracer.event("infer", "preempt", reason=reason)
            self.last_started = None

    async def _infer_loop(self, stop: asyncio.Event) -> None:
        cfg = self.cfg
        while not stop.is_set():
            await self.wake.wait()
            self.wake.clear()
            intent = self.intents.current
            img, fv = self.encoder.encoded.peek()

            if self.inflight and not self.inflight.done():
                if cfg.preempt and intent is not None and intent.key != self.inflight_key:
                    self._cancel_inflight("intent_changed")
                elif (
                    cfg.preempt
                    and img is not None
                    and fv != self.inflight_fv
                    and img.frame.ts > self.inflight_t0
                    and (
                        img.frame.change_frac >= cfg.big_change_frac
                        # the request is still "thinking" about a screen that no
                        # longer exists and has produced nothing yet: restart it
                        # on the fresh frame (bounded, so animations can't livelock)
                        or (self.inflight_emitted == 0 and self.frame_preempt_streak < cfg.max_frame_preempts)
                    )
                ):
                    self.frame_preempt_streak += 1
                    self._cancel_inflight("screen_changed")
                else:
                    continue  # let it finish; it will poke us when done

            if intent is None or img is None or intent.key in self.done_keys:
                continue  # idle: no open instruction -> zero inference spend
            if self.infers_per_utt[intent.utterance] >= cfg.max_infers_per_utterance:
                continue
            if not intent.final:
                if not cfg.speculative or len(intent.key.split()) < cfg.spec_min_words:
                    continue
                quiet = self.intents.stable_for_ms()
                if quiet < cfg.spec_debounce_ms:
                    self._later(cfg.spec_debounce_ms - quiet)
                    continue
            if self.pending:
                continue  # queued actions will change the screen; plan after them
            if img.frame.ts <= self.last_action_ts:
                # our last action's effect isn't on screen yet: wait (bounded)
                remaining = self.last_action_ts + cfg.settle_ms - now_ms()
                if remaining > 0:
                    self._later(remaining)
                    continue
            hist = self.history.get(intent.utterance, [])
            sig = (fv, intent.key, len(hist))
            if sig == self.last_started:
                continue  # nothing new since the last call: don't pay for it twice
            waited = await self.bucket.acquire()
            if waited > 1:
                self.stats["budget_wait_ms"] += int(waited)
                intent = self.intents.current
                img, fv = self.encoder.encoded.peek()
                if intent is None or intent.key in self.done_keys:
                    continue
                hist = self.history.get(intent.utterance, [])
                sig = (fv, intent.key, len(hist))
            self.last_started = sig
            self.infers_per_utt[intent.utterance] += 1
            self.inflight_key = intent.key
            self.inflight_t0 = now_ms()
            self.inflight_fv = fv
            self.inflight_emitted = 0
            self.inflight = asyncio.create_task(self._infer_once(img, intent, list(hist)))

    async def _infer_once(self, img: ModelImage, intent, hist: list[dict]) -> None:
        iid = next(self._iids)
        t0 = now_ms()
        req = ModelRequest(img, intent.text, hist)
        splitter = LineSplitter()
        text = ""
        seq = 0
        ttft: Optional[float] = None
        first_cmd: Optional[float] = None
        status = "ok"
        self.stats["infer_started"] += 1
        me = asyncio.current_task()
        try:
            async for delta in self.provider.stream(req):
                if ttft is None:
                    ttft = now_ms() - t0
                    self.ttfts.append(ttft)
                if self.cfg.stream_exec:
                    for line in splitter.feed(delta):
                        seq = self._emit(line, iid, seq, img, intent)
                        if first_cmd is None and seq:
                            first_cmd = now_ms() - t0
                else:
                    text += delta
            lines = splitter.flush() if self.cfg.stream_exec else text.split("\n")
            for line in lines:
                seq = self._emit(line, iid, seq, img, intent)
                if first_cmd is None and seq:
                    first_cmd = now_ms() - t0
            if first_cmd is not None:
                self.first_cmd_ms.append(first_cmd)
            self.stats["infer_completed"] += 1
            self.frame_preempt_streak = 0
        except asyncio.CancelledError:
            status = "preempted"
            self.dead_batches.add(iid)
            raise
        except Exception as e:  # network errors etc. must not kill the loop
            status = "error"
            self.stats["infer_error"] += 1
            self.tracer.event("infer", "error", error=repr(e)[:200])
            self.last_started = None
            await asyncio.sleep(0.25)
        finally:
            self.tracer.span(
                "infer", status, t0, now_ms(), id=iid, ttft=ttft and round(ttft, 1),
                first_cmd=first_cmd and round(first_cmd, 1), frame=img.frame.id, intent=intent.text,
            )
            if self.inflight is me:
                self.inflight = None
            self._poke()

    def _emit(self, line: str, iid: int, seq: int, img: ModelImage, intent) -> int:
        obj = parse_action_line(line)
        if obj is None:
            self.stats["bad_line"] += 1
            return seq
        act = obj.pop("a")
        cmd = Command(act, obj, iid, seq, img.frame, intent.key, intent.utterance, now_ms(), line.strip())
        if act in COORD_ACTIONS:
            cmd.frame_xy = img.to_frame(obj["x"], obj["y"])
            cmd.screen_xy = img.to_screen(obj["x"], obj["y"])
        self.tracer.event("infer", "cmd", id=iid, seq=seq, cmd=cmd.describe())
        self.inflight_emitted += 1  # only one request is ever in flight
        if act == "wait":
            self.stats["model_wait"] += 1
            return seq + 1
        self.pending += 1
        self.queue.put_nowait(cmd)
        return seq + 1

    # ------------------------------------------------------------------ execute
    async def _exec_loop(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            cmd = await self.queue.get()
            try:
                await self._execute(cmd)
            finally:
                self.pending -= 1
                self._poke()

    def _drop(self, cmd: Command, reason: str) -> None:
        self.stats[f"drop_{reason}"] += 1
        self.dead_batches.add(cmd.infer_id)
        self.last_started = None  # allow an immediate re-plan
        self.tracer.event("execute", "drop", reason=reason, id=cmd.infer_id, cmd=cmd.describe())

    async def _execute(self, cmd: Command) -> None:
        cfg = self.cfg
        if cmd.infer_id in self.dead_batches:
            return self._drop(cmd, "batch_aborted")
        cur = self.intents.current
        if cur is None or cur.key != cmd.intent_key:
            return self._drop(cmd, "intent_changed")
        if not self.intents.settled(cur):
            t = now_ms()
            ok = await self.intents.wait_settled(cmd.intent_key)
            self.tracer.span("execute", "hold", t, now_ms(), cmd=cmd.describe(), ok=ok)
            if not ok:
                return self._drop(cmd, "intent_changed")
        if now_ms() - cmd.emitted_ts > cfg.max_cmd_age_ms:
            return self._drop(cmd, "too_old")  # sat in the queue/hold too long
        if cmd.action == "done":
            self.done_keys.add(cmd.intent_key)
            self.stats["done"] += 1
            self.tracer.event("execute", "done", intent=cmd.intent_key)
            return
        if cfg.stale_guard and cmd.frame_xy is not None:
            live, _ = self.observer.live.peek()
            if live is not None:
                d = region_diff(cmd.frame, live, cmd.frame_xy[0], cmd.frame_xy[1], cfg.stale_radius)
                if d > cfg.stale_thresh:
                    self.last_started = None  # force an immediate re-plan on the new frame
                    return self._drop(cmd, "stale_target")
        t = now_ms()
        await self.backend.perform(cmd)
        self.last_action_ts = now_ms()
        self.history.setdefault(cmd.utterance, []).append({"a": cmd.action, **cmd.args})
        self.stats["executed"] += 1
        self.tracer.event(
            "execute", "act", cmd=cmd.describe(), id=cmd.infer_id,
            frame_age=round(t - cmd.frame.ts, 1), queue_ms=round(t - cmd.emitted_ts, 1),
        )
