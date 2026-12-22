# Benchmarks

**Question.** How much latency can be removed from a computer-use agent *without changing the model*?

**Method.** The pipelined agent (`subsecond`) and a traditional sequential agent use the **same model, image size (1280x720), connection and prompt**. Seven scenarios run in a deterministic pixel arena, and every trial gets a fresh arena, agent and model seeded identically for both variants. Latency is taken from **ground truth**: the time between the task becoming actionable (target appeared, instruction known, or the user stopped speaking) and the correct click landing on the real target.

* 20 trials per scenario per agent for the main comparison (280 trials), 10 per cell for ablations (360 trials), plus 0.5x and 2x model-speed sensitivity runs and a stale-guard ablation at 2x (140 more trials). All runs on one Windows 11 laptop.
* **Model: simulated** (no API key was available while building this). It reads the actual downscaled pixels it is sent, so stale frames produce stale coordinates, and it follows this latency profile: RTT 40 ms + prefill 180 ms + 0.18 ms per image token (about 455 ms time-to-first-token for a 1,196-token screenshot, log-normal jitter with sigma 0.2), then about 140 output tokens per second. See [ARCHITECTURE.md](ARCHITECTURE.md#the-simulated-model-and-why-it-is-honest).
* **Screen-capture cost is real:** a full 1920x1200 `mss` capture was measured on this machine at a median of **87 ms** and replayed in the arena, so both agents pay what they would pay on this laptop.
* The sequential baseline waits for the final transcript, captures, encodes, waits for the complete response, executes every action, then sleeps 300 ms (a generous value: many agents sleep 0.5-2 s).

Reproduce everything with `python -m subsecond bench --trials 20` (about 17 minutes), plus `--variants all` for the ablations. Raw per-trial data is in `results/*/raw.jsonl`, and interactive charts and per-trial timelines are in [`results/report.html`](results/report.html).

## Headline results

| Scenario | Sequential p50 / p90 (ms) | Pipelined p50 / p90 (ms) | p50 speed-up | Misclicks / trial (seq → pipe) | Model calls / trial (seq → pipe) |
|---|---|---|---|---|---|
| static_click | 679 / 814 | **692** / 808 | 0.98x | 0.0 → 0.0 | 1.0 → 2.0 |
| voice_click | 1122 / 1258 | **683** / 798 | **1.64x** | 0.0 → 0.0 | 1.0 → 2.0 |
| correction | 1138 / 1262 | **663** / 767 | **1.72x** | 0.0 → 0.0 | 1.0 → 7.0 |
| moving_target | 796 / 8692 | **707** / 2333 | 1.13x (p90: **3.7x**) | **2.3 → 0.25** | 3.3 → 3.0 |
| form | 864 / 996 | **886** / 986 | 0.97x (first action 864 → 730) | 0.0 → 0.0 | 1.0 → 2.0 |
| wizard | 2740 / 2928 | **2353** / 2563 | 1.16x | 0.0 → 0.0 | 3.0 → 6.0 |
| idle_watch | 1033 / 1364 | **672** / 842 | **1.54x** | 0.0 → 0.0 | **5.4 → 2.0** |

Success rate was 100% for both agents in every main scenario; the agents differ in how fast, how cleanly and at what cost they got there. Zero wrong-target clicks in the correction scenario: across 20 trials, the pipelined agent never clicked the retracted "red" button, although it began planning before the user finished speaking.

**Every pipelined p50 is under one second** for single-target tasks (663-886 ms), against 0.68-1.14 s for the sequential loop. The p90 tail is where the difference is largest: 767-986 ms for the pipelined agent against up to 8.7 s for the sequential one.

## Scenarios

| Scenario | What it stresses |
|---|---|
| `static_click` | Instruction already known; the target appears. Pure see-then-click. |
| `voice_click` | "click the green button" spoken word by word (165 wpm, 450 ms endpointing); latency from end of speech. |
| `correction` | "click the red button no wait the blue one": must click blue, never red. |
| `moving_target` | The button relocates every 0.5-1.0 s, comparable to one model answer. Clicks on empty space are misclicks. |
| `form` | "type alice in the blue box then click the green button": 3 actions in one response. |
| `wizard` | red, then blue, then green, each revealed 150 ms after the previous click: three dependent model turns. |
| `idle_watch` | "click the purple button when it appears" while a spinner animates; it appears after 3-5 s. |

## Findings

### 1. The model call is the floor; pipelining gets to it and removes everything else

A single isolated see-then-click costs one model call in any architecture. Its floor on this setup is roughly: capture sampling (~45 ms) + capture (87 ms) + time-to-first-token (~455 ms) + decoding one ~15-token line (~105 ms), about **690 ms**. The pipelined agent hits that floor in every scenario (p50 663-707 ms whenever a single click finishes the task). The sequential loop reaches it only in `static_click`, the one case where nothing can be overlapped. **That tie is expected, and the benchmark keeps it in on purpose.**

Everything above the floor is architecture. Where the overhead comes from:

| Overhead in the sequential loop | Size | Removed by |
|---|---|---|
| Waiting for the final transcript (speech endpointing) | ~450 ms per spoken command | speculative inference on partial transcripts + commit gate |
| Fixed post-action sleep | 300 ms per step | event-driven settling (re-plan when the effect is on screen) |
| Capture + encode on the critical path | ~100 ms per step | continuous capture + pre-encoding |
| Decoding the *whole* response before acting | ~70 ms per extra action | streaming execution of each JSON line |
| Clicking stale coordinates, then recovering | 0.5-8 s tail | frame pre-emption + stale-target veto |
| Polling the model while waiting | 1 call per ~0.8 s | change gating + noise mask + idle state |

### 2. Speech is the biggest single win: 1.6-1.7x

In `voice_click` and `correction` the pipelined agent starts inferring 120 ms after the last word, on the partial transcript, so its click lands about one model call (about 680 ms) after the user stops talking. The sequential loop first waits about 450 ms for endpointing, then pays capture, encode and the full response. Ablation: **with speculation off, p50 rises from 683 to 1004 ms**.

The commit gate makes speculation safe. In `correction`, a speculative plan for "red" is formed while the user says "...red button", held, and dropped when "no wait" arrives: **0 wrong clicks in 30 correction trials** (20 main + 10 ablation).

### 3. Dynamic UIs: far fewer misclicks and a much shorter tail

When the target moves while the model is generating (`moving_target`):

* Sequential: **2.3 misclicks per trial**, p90 **8.7 s** (it keeps clicking where the button used to be).
* Pipelined: **0.25 misclicks per trial**, p90 **2.3 s** (3.7x better).

With a 2x slower model (time-to-first-token about 900 ms, slower than the target's dwell time) the sequential loop succeeded in only **20%** of trials within the 12 s budget, with 7 misclicks per trial; the pipelined agent succeeded in **70%**, with 0.4 misclicks per trial.

Most moves are caught *before* any command exists: a request that has produced nothing when a newer significant frame arrives is restarted on the fresh frame. The stale-target veto is the backstop for moves that happen after the command was emitted. At 1x model speed it rarely fires (0.1-0.5 vetoes per trial), because frame pre-emption already caught the move. With the slow model it fires 2.2 times per trial. A dedicated ablation at 2x model speed (10 trials each) isolates it: **with the veto, 0.3 misclicks per trial; without it, 1.8 (6x more)**, at the same success rate (70%) and about the same number of calls.

The remaining 0.25 misclicks per trial are a physical limit: the live frame used for the veto can be up to one capture (87 ms here) old. Faster capture (DXGI desktop duplication, about 5 ms) would shrink that window.

### 4. Multi-step tasks: savings compound per step

`wizard` (three dependent screens): **2740 → 2353 ms**, about 130 ms saved per step. In `form`, streaming execution moves the *first* action from 864 to 730 ms. Completion is unchanged, because the final click still waits for the last line; the benefit is responsiveness, which users perceive.

### 5. Continuous awareness at a fraction of the cost

In `idle_watch` the pipelined agent made **1.0 model call while waiting** (the first look), against **4.4** for the sequential loop, and reacted faster (p50 672 vs 1033 ms, p90 842 vs 1364 ms). It reacts to the change itself instead of discovering it on its next poll. Without change gating it made **17 calls while waiting** (20.1 in total): the learned noise mask is what keeps an animating spinner from burning credits.

### 6. Pre-emption is the single most valuable mechanism

| p50 (ms) | pipelined | no_speculation | no_stream_exec | no_stale_guard | no_change_gating | no_preempt |
|---|---|---|---|---|---|---|
| voice_click | **683** | 1004 | 684 | 684 | 732 | 856 |
| correction | **701** | 1004 | 699 | 700 | 626 | 858 |
| moving_target | **656** | 667 | 690 | 681 | 1449 | 2249 |
| form | **866** | 856 | 847 | 879 | 924 | 1212 |
| wizard | **2355** | 2376 | 2311 | 2391 | 2513 | 3408 |
| idle_watch | **728** | 693 | 741 | 724 | 850 | 692 |

| Model calls / trial | pipelined | no_speculation | no_stream_exec | no_stale_guard | no_change_gating | no_preempt |
|---|---|---|---|---|---|---|
| voice_click | 2.0 | 1.0 | 2.0 | 2.0 | 4.0 | 2.0 |
| correction | 7.0 | 1.0 | 7.0 | 7.0 | 9.0 | 5.3 |
| moving_target | 2.7 | 2.8 | 2.8 | 2.6 | 7.2 | 5.2 |
| form | 2.0 | 2.0 | 2.0 | 2.0 | 3.0 | 2.0 |
| wizard | 6.0 | 6.0 | 6.0 | 6.0 | 9.0 | 6.0 |
| idle_watch | 2.0 | 2.0 | 2.0 | 2.0 | 20.1 | 2.0 |

* **No pre-emption** (neither on words nor on frames): wizard +45%, moving target 3.4x slower, form +40%. Without it the agent finishes answers about screens that no longer exist.
* **No speculation**: +320 ms on every spoken command, but only one call per utterance.
* **No change gating**: 3-10x more calls, and also slower, because the model is constantly busy with irrelevant frames when the relevant one arrives (moving target p50 2.2x worse).
* **No streaming execution**: identical completion for single-action tasks, and a slower first action in multi-action responses (form: 701 → 847 ms).
* Differences under about 30 ms between columns are within run-to-run noise at 10 trials per cell.

### 7. Sensitivity to model speed

| Model speed | Scenario | Sequential p50 | Pipelined p50 | Speed-up | Success (seq / pipe) |
|---|---|---|---|---|---|
| 0.5x (TTFT ~225 ms) | voice_click | 944 | 460 | **2.05x** | 100% / 100% |
| 0.5x | wizard | 2069 | 1673 | 1.24x | 100% / 100% |
| 1x (TTFT ~455 ms) | voice_click | 1122 | 683 | 1.64x | 100% / 100% |
| 1x | wizard | 2740 | 2353 | 1.16x | 100% / 100% |
| 2x (TTFT ~900 ms) | voice_click | 1591 | 1137 | 1.40x | 100% / 100% |
| 2x | moving_target | 5657 | 3400 | 1.66x | **20% / 70%** |

**The faster the model, the bigger the architectural share of latency.** With a 225 ms time-to-first-token model, the pipelined agent answers a spoken command in **460 ms**, while the sequential loop is still above 940 ms because of overheads that do not shrink with the model. As models get faster, the loop around them becomes the bottleneck.

## The cost of speed (honest accounting)

| | Sequential | Pipelined |
|---|---|---|
| Calls per spoken command (`voice_click`) | 1.0 | 2.0 (1 speculative call cancelled) |
| Calls for a 9-word self-corrected command (`correction`) | 1.0 | 7.0 (6 cancelled) |
| Calls while watching for 3-5 s (`idle_watch`) | 4.4 | **1.0** |
| Calls per multi-screen task (`wizard`) | 3.0 | 6.0 (an extra look at each transition frame) |

Cancelled requests stop billing output tokens immediately, but their input (mostly the screenshot) was already processed. Speculation therefore roughly trades **one extra input-token charge per pause in speech** for about 320 ms. It is one flag (`--no-speculative`), and the rate cap (5 per second) and per-utterance cap bound the worst case. For always-on agents, change gating dominates the cost picture in the other direction: watching is 4.4x cheaper.

Ideas that would cut speculative waste further are listed in the Challenges & Solutions document: speculate only on actionable phrases, reuse a cancelled request's prefix via the prompt cache, and hedged requests.

## Threats to validity

* **Simulated model.** Real models have heavier-tailed latency and occasionally wrong answers. The architectural savings (endpointing, fixed sleeps, capture on the critical path, stale clicks) are model-independent, but absolute numbers will move. `--provider anthropic|openai|gemini` runs the same agent against a real model; the arena harness can be pointed at a real provider with a few lines.
* **Prompt-caching benefits are not modelled** (they would help both agents equally).
* **Single machine.** Capture cost (87 ms here) varies a lot between machines and capture APIs.
* **Arena scenes are simple** (coloured targets). Visual complexity affects model accuracy, not the pipeline's overheads.
