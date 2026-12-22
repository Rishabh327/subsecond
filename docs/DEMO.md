# Demo walkthrough (recording script, about 3 minutes)

The repo ships three demo assets you can show without any API key:

| Asset | What it shows |
|---|---|
| `docs/race.gif` | The sequential loop (left) and subsecond (right) racing on the same scene, same model, same seed |
| `results/main/report.html` | Benchmark charts, the full table and an interactive timeline of all four loops per scenario |
| `demo/arena.html` + `live --provider sim` | The real pipeline driving your real mouse on your real screen, with measured reaction times |

To record: Windows `Win+Alt+R` (Xbox Game Bar), macOS `Cmd+Shift+5`, or OBS.

---

## Scene 1: the problem (20 s)

Show the README's top GIF.

> "Most computer-use agents take turns: screenshot, send, wait for the full answer, act, sleep, repeat. On the left is that loop. On the right is subsecond, with the same model and the same scene. When the button moves while the model is still answering, the classic loop clicks where the button *used to be*. subsecond notices the pixels changed, vetoes the click and re-plans on the fresh frame."

## Scene 2: the architecture (30 s)

Open `ARCHITECTURE.md` and scroll to the diagram.

> "Four loops run concurrently: observe at 30 FPS, listen to streaming speech, infer, execute. They hand off through single-slot 'latest value' mailboxes, so a 30 FPS screen never builds a backlog in front of a 2 FPS model. Only frames that changed meaningfully reach the model, and constantly animating regions like spinners are learned and masked."

## Scene 3: the live demo on the real screen (60 s)

1. Open `demo/arena.html` in a browser and press **F11** (full screen). Choose **moving target**.
2. In a terminal, run:
   ```
   python -m subsecond live --provider sim
   ```
3. Type `click the orange button` and press Enter.
4. The agent chases the orange button around the screen with the real mouse. Point at the page header: hits, misses and the **median reaction time**, measured by the page itself from the moment the button appears to the click landing.
5. Press Ctrl+C in the terminal. Open the generated `live_timeline.html` and hover over the marks: significant frames, inference spans with first-token markers, streamed commands, executed actions and any stale-click vetoes in red.

> "This is the actual pipeline (real capture, real change detection, real streaming parser and real mouse) with an offline stand-in model, because the latency we're attacking is everything *around* the model."

With an API key, replace `--provider sim` with `--provider anthropic` (or `openai` / `gemini`) and give it any instruction on any app. Add `--voice vosk:<model dir>` to speak instead of typing.

## Scene 4: voice and mid-sentence corrections (30 s)

Open `results/main/report.html`, expand the **correction** timeline, and compare *sequential* with *pipelined*.

> "The user says 'click the red button, no wait, the blue one'. subsecond starts thinking while the user is still speaking. The early plan for *red* is held, never executed, and dropped the moment the words change. The plan for *blue* is ready almost as soon as the user stops talking. The classic loop waits for the final transcript, then starts from zero."

## Scene 5: the numbers (30 s)

Scroll to the top of `report.html` (or show `BENCHMARKS.md`).

> "Same simulated model latency for both agents, so the difference is the architecture alone. The big wins come where there is something to overlap: speech, multi-screen flows, moving UIs and waiting for something to appear, where it also makes far fewer model calls. On a single isolated click both agents are near the floor set by the model's time-to-first-token, and the benchmark says so honestly."

## Scene 6: close (10 s)

> "Everything is reproducible with one command: `python -m subsecond bench`."
