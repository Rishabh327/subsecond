# Architecture

`subsecond` is a computer-use agent built around one idea: **perception,
listening, inference and execution are independent loops that never wait for
each other.** The model's latency is fixed, so the job is to strip away every
millisecond around it and hide as much of it as possible behind work that has
to happen anyway.

```mermaid
flowchart LR
    S[Screen 30 FPS] -->|mss, capture thread| O[observe<br/>change detector + noise mask]
    O -->|every frame| LIVE[(live LatestSlot)]
    O -->|significant frames only| SIG[(significant LatestSlot)]
    SIG --> E[encode thread<br/>resize + JPEG]
    E --> ENC[(encoded LatestSlot)]
    M[Microphone] -->|streaming STT| L[listen<br/>versioned intent]
    ENC --> I[infer<br/>event-driven, pre-emptible, streaming]
    L -->|wake / pre-empt| I
    I -->|one JSON line = one command| Q[[command queue]]
    Q --> X[execute<br/>intent gate + stale-target veto]
    LIVE --> X
    L --> X
    X -->|pynput| OS[OS input]
    X -->|wake| I
```

## The four loops

| Loop | Runs on | Consumes | Produces | Rate |
|---|---|---|---|---|
| **observe** | dedicated capture thread | the screen | `live` (every frame), `significant` (change-gated) | 30 FPS |
| **encode** | dedicated thread | latest `significant` frame | `encoded` model payload | as fast as frames change, newest only |
| **listen** | audio thread + STT worker | microphone | versioned `Intent` (partial / final) | ~5-10 partials per second while speaking |
| **infer** | asyncio task | `encoded` + `Intent` + action history | `Command`s, one per completed JSON line | event-driven, 0 calls when idle |
| **execute** | asyncio task (+ input thread) | `Command` queue, `live`, `Intent` | real mouse / keyboard events | as soon as each command validates |

`agent.py:PipelinedAgent.run` starts all of them with `asyncio` and surfaces
the first crash; `baseline.py:SequentialAgent` is the classic loop for
comparison (capture, encode, call, wait for the whole response, execute
everything, sleep, repeat).

## The four hard problems

### 1. Back-pressure: 30 FPS in, ~2 FPS out

Nothing in the system is a growing queue. Frames flow through
`core.LatestSlot`, a single-slot mailbox: producers overwrite and never block,
consumers always get the newest value, and every overwritten value is counted
in `dropped`. The model therefore always sees the freshest pixels, and a slow
call can never cause a backlog that adds latency to the next one.

Three filters sit in front of the model so that it only sees frames that
matter:

1. **Change gating** (`vision.ChangeDetector`): every frame becomes a 128x72
   grayscale thumbnail (area-averaged in C by Pillow, about 1-3 ms for 1080p)
   and is compared with the last *published* frame on a 16x9 grid of cells.
   Comparing against the last published frame (not the previous one) means
   slow drifts still add up and trigger eventually.
2. **Learned noise mask**: each cell keeps an exponential moving average of
   how often it changes from frame to frame. Cells that change in more than
   45% of recent frames (spinners, video, blinking carets) are masked, so they
   cannot wake the model. Any change covering 25% or more of the screen (a
   navigation, a dialog) always triggers, masked or not.
3. **Pre-encoding**: the encoder thread resizes and JPEG-encodes the newest
   significant frame *before* anyone asks for it, so building the request is
   off the critical path.

### 2. The UI changes while the model is generating coordinates

Every `Command` carries a reference to the exact `Frame` the model looked at.
Just before a click, the executor compares the 57x57 px patch around the
target in that frame with the same patch in the **live** frame
(`vision.region_diff`, mean absolute difference). If the patch changed (the
button moved, a dialog covered it, the list scrolled), the click is **vetoed**,
the rest of that response is discarded (later actions assume the first one
landed), and a re-plan is forced on the new frame. This is optimistic
concurrency, applied to pixels.

A related rule works on the inference side. If a request has produced no
command yet and a newer significant frame arrives, the request is reasoning
about a screen that no longer exists, so it is cancelled and restarted on the
new frame. At most two restarts happen in a row, so a continuously animating
screen cannot cause a livelock. A change of 25% or more of the screen
pre-empts unconditionally.

The executor also never re-plans before the effect of its own last action is
visible: inference waits until a frame newer than the last action has arrived,
or `settle_ms` (300 ms) has passed. Event-driven settling replaces the fixed
"sleep 1 s after every action" of classic agents, and it prevents the double
click you get when the model looks at a frame captured just before its own
click landed.

### 3. The user changes the instruction mid-sentence

`listen.IntentState` turns the speech-to-text stream into versioned
`Intent`s. The *key* is the normalised text, so a final transcript identical
to the last partial does not count as a change.

* **Speculation.** Inference starts on partial transcripts once they have been
  quiet for 120 ms and contain at least three words ("click" or "click the"
  alone is never worth a request). By the time the user stops talking, the plan for what they
  said is usually already decoded: the model's time-to-first-token overlaps
  the speech endpointing delay.
* **Pre-emption.** When the words change, the in-flight request is cancelled
  at once (output tokens stop; nothing waits for a useless answer).
* **Commit gate.** A command executes only if (a) the intent key it was built
  from still equals the current key and (b) the transcript is final, or has
  been stable for 350 ms. Commands that arrive early are *held* (the amber
  spans in the timeline) instead of dropped, and they fire the instant the
  transcript settles. If the words change while a command is held, it is
  dropped.

So "click the red button, no wait, the blue one" can trigger an early
speculative plan for *red*, but that plan can never execute: the words change
before it is committed. In the benchmark this produced zero wrong clicks.

### 4. Continuous awareness without burning credits

The model is called only when the result could differ from the last call:

* no open instruction, or the current one is marked `done`: **zero calls**;
* a call is skipped if `(frame version, intent key, history length)` is
  unchanged since the last one;
* noisy regions are masked (see 1);
* while queued actions are pending, nothing is planned (they are about to
  change the screen anyway);
* a token bucket caps calls at 5 per second (burst of 3) whatever happens;
* a hard cap applies per utterance (60 calls).

In the *idle awareness* benchmark (a spinner animating while the agent waits
for a button to appear), the pipelined agent makes 1 call while it waits.
The sequential loop keeps polling and makes about one call per second.

## Protocol between model and executor: JSON Lines

```
{"a":"click","x":512,"y":300,"t":"Save button"}
{"a":"type","text":"hello"}
{"a":"key","keys":"enter"}
```

* **Self-delimiting.** `models.LineSplitter` hands a command to the executor
  the moment its line (or closed JSON object) completes, so action 1 runs
  while action 2 is still being decoded.
* **Short.** A click is about 15 output tokens. A tool-call envelope with
  reasoning is 5-20x more, and every output token costs about 7 ms of decode.
* **Tolerant, strict parser** (`models.parse_action_line`): it strips code
  fences and prose around the object, and rejects unknown actions or missing
  coordinates.
* **"Most urgent action first"** is in the system prompt, because only the
  first line is on the critical path.

## Model provider layer

`models.Provider` is a small interface (`stream(req) -> AsyncIterator[str]`)
with four implementations:

| Provider | Default model | Latency settings |
|---|---|---|
| `AnthropicProvider` | `claude-haiku-5-5` | streaming, thinking disabled, `effort: low`, `cache_control` on the stable system prompt |
| `OpenAIProvider` | `gpt-4.1-mini` (override with `--model`) | streaming, automatic prefix caching |
| `GeminiProvider` | `gemini-2.5-flash` | streaming, `thinking_budget=0` |
| `SimulatedVLM` | n/a | offline stand-in used by the benchmark and the key-less demo |

Shared latency measures:
* **Persistent connections.** One async client per session (HTTP keep-alive
  pool), plus a free `warmup()` call at start-up so the TLS handshake happens
  before the first instruction.
* **Prompt caching.** The system prompt is byte-stable and comes first. Note
  that it is shorter than the minimum cacheable prefix of some models; teams
  with a longer static prompt (app-specific instructions, few-shot examples)
  get the cache benefit automatically.
* **No server-side resize.** `vision.fit_size` picks the largest size inside
  both the long-edge limit and the visual-token budget (a 1280x720 frame is
  1,196 image tokens). The provider then never re-scales the image, which
  would add work and shift coordinates.

### The simulated model (and why it is honest)

There are no model API keys on the development machine, so benchmarks run
against `SimulatedVLM`. It is not an oracle:

* It **reads the pixels it is sent** (colour segmentation on the exact
  downscaled image a real model would receive). A stale frame therefore
  produces stale coordinates, exactly as with a real model.
* It follows a latency profile: RTT + prefill (40 + 180 ms + 0.18 ms per image
  token, about 455 ms time-to-first-token for a 1280x720 screenshot) with
  log-normal jitter, then about 140 output tokens per second.
* Every variant in a trial gets the same seed, so they draw from the same
  latency distribution.

Because the model latency is identical for every variant, the measured
differences come from the architecture alone, which is exactly what the
challenge asks for ("without changing the underlying model"). Running the
same benchmark with a real provider means swapping the provider; the harness
does not change.

## Why local capture instead of WebRTC

The brief suggests WebRTC for streaming the screen and audio. For an agent
running **on the same machine** as the screen, WebRTC would add an encode,
packetise, jitter-buffer and decode cycle (typically 30-100 ms) to reach
pixels that are already in local memory. `mss` returns the framebuffer in
about 10-20 ms (measured on the host and replayed in the benchmark). WebRTC
becomes the right transport when the agent is **remote** (a cloud inference
box watching a user's desktop). The `ScreenSource` protocol is the seam: a
`WebRTCSource` that keeps the latest decoded frame in the same `LatestSlot`
can be dropped in without touching the other loops.

## Safety

* `--dry-run` prints every action instead of performing it.
* **Failsafe**: moving the mouse to the top-left corner blocks all actions.
* The executor validates actions against an allow-list and clamps
  coordinates to the screenshot.
* The stale-target veto and the intent commit gate mean the agent never
  clicks on pixels it has not seen, or for words the user retracted.

## File map

| File | Responsibility |
|---|---|
| `subsecond/core.py` | `LatestSlot`, `Frame`, `Intent`, `Command`, `Tracer`, `TokenBucket`, timer and DPI fixes |
| `subsecond/vision.py` | thumbnails, `ChangeDetector` with noise mask, `region_diff`, token-aware resize and JPEG |
| `subsecond/perception.py` | `MSSSource`, observe loop, encode loop |
| `subsecond/listen.py` | `IntentState`, Vosk streaming STT, text input, scripted speech for benchmarks |
| `subsecond/models.py` | prompt, JSON Lines parser, Anthropic / OpenAI / Gemini / simulated providers |
| `subsecond/agent.py` | the pipelined agent (infer + execute loops and every policy above) |
| `subsecond/baseline.py` | the traditional sequential loop |
| `subsecond/actuators.py` | pynput OS input, dry-run backend |
| `subsecond/arena.py` | deterministic pixel arena and the six benchmark scenarios |
| `subsecond/bench.py` | benchmark harness, statistics |
| `subsecond/report.py` | self-contained HTML report and timelines |
| `subsecond/race.py` | side-by-side GIF recorder |
| `demo/arena.html` | live target page for real-screen demos |

## Platform details that cost real milliseconds

* **Windows timer resolution.** The default tick is 15.6 ms, which silently
  adds up to 15.6 ms to *every* `asyncio.sleep` and timeout.
  `core.enable_high_res_timers()` calls `timeBeginPeriod(1)`.
* **DPI scaling.** Without `SetProcessDpiAwareness(2)`, screenshot pixels and
  mouse coordinates disagree on 125% or 150% displays, and every click lands
  in the wrong place. `core.enable_dpi_awareness()` fixes it.
* **mss handles are thread-bound.** Capture gets a dedicated single-thread
  executor that creates its handle lazily on that thread.
