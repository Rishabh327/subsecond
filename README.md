# subsecond

**A computer-use agent that sees your screen, listens to your voice and acts in under a second, because perception, listening, inference and execution run concurrently instead of taking turns.**

![sequential vs pipelined](docs/race_correction.gif)

*Left: the traditional loop. Right: subsecond. Same simulated model, same scene, same seed. The user says "click the red button, no wait, the blue one". More races: [multi-screen wizard](docs/race_wizard.gif) and [moving target](docs/race_moving_target.gif). Both agents share one process while recording, so absolute times run slightly above the benchmark.*

**[Watch the 2-minute demo video](docs/demo.mp4)**: architecture, five live races (voice, correction, moving target, wizard, idle awareness) and the results. Rendered from live runs with `python -m subsecond.video`.

### Results: same model, only the architecture changed

| Scenario (20 trials each) | Traditional loop p50 | **subsecond p50** | |
|---|---|---|---|
| Spoken command ("click the green button") | 1122 ms | **683 ms** | **1.64x faster** |
| Mid-sentence correction ("red, no wait, blue") | 1138 ms | **663 ms** | **1.72x faster**, 0 wrong clicks |
| Target moving while the model thinks | 796 ms (p90 8.7 s), 2.3 misclicks/trial | **707 ms (p90 2.3 s)**, 0.25 misclicks/trial | **9x fewer misclicks** |
| Wait for a button to appear (spinner animating) | 1033 ms, 4.4 calls while waiting | **672 ms, 1 call while waiting** | **1.54x faster, 4.4x cheaper** |
| Three-screen wizard | 2740 ms | **2353 ms** | 1.16x faster |
| Single isolated click | 679 ms | 692 ms | tie: both at the model's floor |

With a model twice as fast (225 ms time-to-first-token), a spoken command completes in **460 ms against 944 ms (2.05x)**: the faster models get, the more the loop around them matters. Full methodology, ablations and costs are in [BENCHMARKS.md](BENCHMARKS.md).

## Why it is fast

Most computer-use agents take turns: *screenshot, send, wait for the full answer, act, sleep, repeat.* Every stage waits for the one before it. subsecond splits that loop into four independent loops joined by latest-value mailboxes:

| Classic loop pays for... | subsecond instead... |
|---|---|
| capture + encode on every step | captures at 30 FPS on its own thread and pre-encodes only frames that changed |
| waiting for the final transcript | starts inferring on *partial* speech, then commits only once the words settle |
| waiting for the whole response | executes each action the moment its JSON line finishes streaming |
| a fixed "sleep after acting" | re-plans as soon as the effect of its action appears on screen |
| polling the model while it waits | calls the model only when the screen or the words change (spinners are masked) |
| clicking where the button *was* | vetoes any click whose target pixels changed since the model looked, then re-plans |

The full design, including how each of the four hard problems from the brief is solved, is in **[ARCHITECTURE.md](ARCHITECTURE.md)**. Measurements and findings are in **[BENCHMARKS.md](BENCHMARKS.md)**.

## Quick start

```bash
git clone https://github.com/Rishabh327/subsecond.git && cd subsecond
python -m venv .venv && . .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                  # unit + end-to-end tests
```

### 1. Reproduce the benchmark (no API key needed)

```bash
python -m subsecond bench --trials 20                       # sequential vs pipelined, 6 scenarios
python -m subsecond bench --trials 10 --variants all        # + ablations (each feature switched off)
python -m subsecond race --scenario correction --out docs/race_correction.gif   # side-by-side GIF
python -m subsecond.video --out docs/demo.mp4     # demo video (pip install imageio-ffmpeg)
```

Each run writes `results/<name>/summary.json`, `raw.jsonl`, `traces.json` and a self-contained `report.html` with charts and a per-trial timeline of all four loops.

### 2. Live on your real screen, offline

The simulated model detects coloured buttons, so the whole real pipeline (screen capture, change detection, streaming, stale guard, real mouse) can be demonstrated without a key:

```bash
start demo/arena.html                                # open it full screen (F11)
python -m subsecond live --provider sim
> click the orange button                            # type it; the agent chases the moving target
```

The page shows the measured reaction time of every click, from the button appearing to the click landing on it.

### 3. Live with a real model and your voice

```bash
# credentials: ant auth login  (or set ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY)
python -m subsecond live --provider anthropic                                  # type instructions
python -m subsecond live --provider anthropic --voice vosk:models/vosk-model-small-en-us-0.15
python -m subsecond live --provider gemini --dry-run                           # print actions only
python -m subsecond live --provider openai --mode sequential                   # the baseline, live
```

Voice uses offline streaming speech-to-text (Vosk). Download a small English model (about 40 MB) from https://alphacephei.com/vosk/models into `models/`.

Every live session writes `live_timeline.html`, a timeline of what each loop was doing.
**Safety:** use `--dry-run` first. Slamming the mouse into the top-left corner blocks all actions.

Feature flags for live ablations: `--no-speculative --no-stream-exec --no-stale-guard --no-preempt --no-change-gating`.

## Project layout

```
subsecond/
  core.py         LatestSlot (back-pressure), Frame/Intent/Command, Tracer, TokenBucket
  vision.py       change detector + learned noise mask, stale-region diff, token-aware resize
  perception.py   observe loop (capture thread) + encode loop
  listen.py       versioned intent, Vosk streaming STT, scripted speech
  models.py       JSON Lines protocol; Anthropic / OpenAI / Gemini / simulated providers
  agent.py        the pipelined agent (infer + execute policies)
  baseline.py     the traditional sequential loop
  arena.py        deterministic pixel arena + 6 benchmark scenarios
  bench.py        benchmark harness;  report.py: HTML report;  race.py: GIF
demo/arena.html   live target page for real-screen demos
results/          benchmark outputs
docs/             demo.mp4, race GIFs, DEMO.md (walkthrough script), Challenges & Solutions .docx
```

## Honest limitations

* The benchmark model is **simulated** (pixel-reading, with a calibrated latency profile), because no API key was available while building this. The harness takes any provider, and the architectural gains do not depend on the model, but absolute numbers will shift with a real model's time-to-first-token.
* Speculation trades credits for latency: when the user speaks word by word, the agent may start and cancel about one call per word. See BENCHMARKS.md for the measured cost and the knobs.
* The stale-target veto is a pixel test. It cannot tell a cosmetic change (a hover tint) from a real one, so it may occasionally re-plan unnecessarily. It is safe, but costs one call.
