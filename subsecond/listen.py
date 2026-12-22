"""Loop 2 - listen: turn a live speech stream into a versioned intent.

Streaming STT produces *partial* transcripts word by word and a *final* one
after end-of-speech. The agent starts thinking on partials (speculation), but
only acts once the transcript is final or has been stable for `stable_ms`.
If the user changes their mind mid-sentence the intent key changes, in-flight
inference is pre-empted and queued actions built on the old words are dropped.
"""
from __future__ import annotations

import asyncio
import queue
import re
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from .core import Intent, LatestSlot, Tracer, now_ms

_PUNCT = re.compile(r"[^\w\s']+")


def normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


class IntentState:
    def __init__(self, tracer: Tracer, stable_ms: float = 350.0) -> None:
        self.tracer = tracer
        self.stable_ms = stable_ms
        self.slot: LatestSlot[Intent] = LatestSlot()
        self.current: Optional[Intent] = None
        self._version = 0
        self._utterance = 0
        self._changed_ts = 0.0  # when the *words* last changed
        self._listeners: list[Callable[[str], None]] = []
        self._waiters: list[asyncio.Future] = []

    def subscribe(self, fn: Callable[[str], None]) -> None:
        self._listeners.append(fn)

    def update(self, text: str, final: bool) -> None:
        key = normalize(text)
        cur = self.current
        if not key:
            return
        if cur is not None and key == cur.key and final == cur.final:
            return
        new_utterance = cur is None or cur.final
        if new_utterance:
            self._utterance += 1
        words_changed = cur is None or key != cur.key or new_utterance
        if words_changed:
            self._changed_ts = now_ms()
        self._version += 1
        self.current = Intent(text, key, self._version, final, now_ms(), self._utterance)
        self.slot.put(self.current)
        self.tracer.event("listen", "final" if final else "partial", text=text, v=self._version)
        self._notify()
        for fn in self._listeners:
            fn("intent")
        if not final:
            # wake waiters again when the stability window elapses
            asyncio.get_running_loop().call_later(self.stable_ms / 1000.0 + 0.001, self._notify)

    def _notify(self) -> None:
        waiters, self._waiters = self._waiters, []
        for f in waiters:
            if not f.done():
                f.set_result(None)

    def settled(self, intent: Optional[Intent] = None) -> bool:
        intent = intent or self.current
        if intent is None:
            return False
        return intent.final or (now_ms() - self._changed_ts) >= self.stable_ms

    def stable_for_ms(self) -> float:
        return now_ms() - self._changed_ts

    async def wait_settled(self, key: str, timeout_ms: float = 8000.0) -> bool:
        """Wait until the current intent has `key` and is settled.
        Returns False the moment the words change (speculation was wrong)."""
        deadline = now_ms() + timeout_ms
        while True:
            cur = self.current
            if cur is None or cur.key != key:
                return False
            if self.settled(cur):
                return True
            remaining = deadline - now_ms()
            if remaining <= 0:
                return False
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await asyncio.wait_for(fut, remaining / 1000.0)
            except asyncio.TimeoutError:
                pass


# --------------------------------------------------------------------------- sources


@dataclass
class SpeechEvent:
    t_ms: float
    text: str
    final: bool


def speech_script(utterance: str, start_ms: float = 0.0, wpm: float = 165.0, endpoint_ms: float = 450.0) -> list[SpeechEvent]:
    """Simulates a streaming STT engine: one partial per spoken word, then a
    final transcript `endpoint_ms` after the last word (typical VAD endpointing)."""
    words = utterance.split()
    per_word = 60000.0 / wpm
    events = []
    t = start_ms
    for i in range(len(words)):
        t += per_word
        events.append(SpeechEvent(t, " ".join(words[: i + 1]), False))
    events.append(SpeechEvent(t + endpoint_ms, utterance, True))
    return events


def end_of_speech_ms(events: list[SpeechEvent]) -> float:
    """Time the user stopped talking (last word), the honest latency origin."""
    partials = [e.t_ms for e in events if not e.final]
    return max(partials) if partials else events[-1].t_ms


class ScriptedSpeech:
    def __init__(self, events: list[SpeechEvent]) -> None:
        self.events = sorted(events, key=lambda e: e.t_ms)

    async def run(self, intents: IntentState, t0: float) -> None:
        for e in self.events:
            delay = t0 + e.t_ms - now_ms()
            if delay > 0:
                await asyncio.sleep(delay / 1000.0)
            intents.update(e.text, e.final)


class TextInput:
    """Type instructions in the terminal; each line is a final transcript."""

    async def run(self, intents: IntentState, stop: asyncio.Event) -> None:
        loop = asyncio.get_running_loop()
        while not stop.is_set():
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                await asyncio.sleep(0.1)
                continue
            line = line.strip()
            if line:
                intents.update(line, True)


class VoskSpeech:
    """Offline streaming speech-to-text (Vosk / Kaldi) from the microphone.

    Download a model from https://alphacephei.com/vosk/models (e.g.
    vosk-model-small-en-us-0.15, ~40 MB) and pass its folder path.
    Partial results arrive every ~100-200 ms while you speak."""

    def __init__(self, model_path: str, device: Optional[int] = None, samplerate: int = 16000) -> None:
        self.model_path = model_path
        self.device = device
        self.samplerate = samplerate

    async def run(self, intents: IntentState, stop: asyncio.Event) -> None:
        import json

        import sounddevice as sd
        import vosk

        vosk.SetLogLevel(-1)
        model = vosk.Model(self.model_path)
        rec = vosk.KaldiRecognizer(model, self.samplerate)
        audio: "queue.Queue[bytes]" = queue.Queue()
        loop = asyncio.get_running_loop()

        def callback(indata, frames, time_info, status):  # audio thread
            audio.put(bytes(indata))

        def worker():
            last_partial = ""
            while not stop.is_set():
                try:
                    chunk = audio.get(timeout=0.1)
                except queue.Empty:
                    continue
                if rec.AcceptWaveform(chunk):
                    text = json.loads(rec.Result()).get("text", "")
                    if text:
                        loop.call_soon_threadsafe(intents.update, text, True)
                    last_partial = ""
                else:
                    text = json.loads(rec.PartialResult()).get("partial", "")
                    if text and text != last_partial:
                        last_partial = text
                        loop.call_soon_threadsafe(intents.update, text, False)

        th = threading.Thread(target=worker, daemon=True, name="stt")
        th.start()
        with sd.RawInputStream(
            samplerate=self.samplerate, blocksize=1600, dtype="int16", channels=1, device=self.device, callback=callback
        ):
            await stop.wait()
