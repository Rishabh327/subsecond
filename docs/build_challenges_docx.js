// Builds "Challenges Faced & Solutions" .docx. Numbers are read from the benchmark results.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, LevelFormat, BorderStyle, Footer, PageNumber,
} = require("docx");

const repo = process.argv[2];
const out = process.argv[3];
const main = JSON.parse(fs.readFileSync(path.join(repo, "results/main/summary.json"), "utf8"));
const abl = JSON.parse(fs.readFileSync(path.join(repo, "results/ablation/summary.json"), "utf8"));
const get = (res, sc, v) => res.summary.find((s) => s.scenario === sc && s.variant === v);
const ms = (x) => (x == null ? "-" : `${Math.round(x)} ms`);

const FONT = "Calibri";
const p = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: runs(text) });
function runs(text) {
  // **bold** segments
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true }) : new TextRun(t));
}
const bullet = (text) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 60 }, children: runs(text) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });

function challenge(n, title, problem, solution, result) {
  return [
    h2(`${n}. ${title}`),
    p(`**Challenge.** ${problem}`),
    p(`**Solution.** ${solution}`),
    p(`**Result.** ${result}`),
  ];
}

const W = 9360; // content width in DXA for US Letter, 1" margins
function table(header, rows, widths) {
  const border = { style: BorderStyle.SINGLE, size: 4, color: "D0D4DC" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (t, i, head) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "EEF1F6" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i > 0 ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: [new TextRun({ text: String(t), bold: head, size: 19 })] })],
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((t, i) => cell(t, i, false)) }))],
  });
}

const scen = main.meta.scenarios;
const resultRows = scen.map((sc) => {
  const a = get(main, sc, "sequential"), b = get(main, sc, "pipelined");
  return [sc, ms(a.p50_ms), ms(b.p50_ms), `${(a.p50_ms / b.p50_ms).toFixed(1)}x`,
    `${Math.round(a.success_rate * 100)}% / ${Math.round(b.success_rate * 100)}%`];
});

const S = (sc, v) => get(main, sc, v);
const A = (sc, v) => get(abl, sc, v);
const mv = S("moving_target", "sequential"), mp = S("moving_target", "pipelined");
const wv = S("wizard", "sequential"), wp = S("wizard", "pipelined");
const iv = S("idle_watch", "sequential"), ip = S("idle_watch", "pipelined");
const cv = S("correction", "sequential"), cp = S("correction", "pipelined");
const vv = S("voice_click", "sequential"), vp = S("voice_click", "pipelined");
const ns = A("voice_click", "no_speculation"), nsp = A("voice_click", "pipelined");
const sgr = JSON.parse(fs.readFileSync(path.join(repo, "results/stale_guard_slow_model/summary.json"), "utf8"));
const nsg = get(sgr, "moving_target", "no_stale_guard"), sg = get(sgr, "moving_target", "pipelined");
const ncg = A("idle_watch", "no_change_gating"), cg = A("idle_watch", "pipelined");

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Challenges Faced & Solutions")] }),
  p("subsecond: a sub-second, pipelined computer-use agent", { spacing: { after: 60 } }),
  p(`Benchmarks: ${main.meta.trials} trials per scenario per agent, simulated model with an identical latency profile for every variant, measured screen-capture cost ${main.meta.capture_cost_ms} ms.`),

  h1("Summary"),
  p("The goal was to make a computer-use agent react in under one second without changing the model. The traditional agent runs a strict loop: capture, send, wait for the complete answer, act, sleep, repeat. The model's own latency is fixed, so every gain had to come from removing waiting around it, or from overlapping it with work that happens anyway (the user still speaking, the screen still updating)."),
  p("The result is an agent that runs four concurrent loops (observe, listen, infer, execute) joined by latest-value mailboxes. Against the sequential baseline, using the same model, image size and connection:"),
  table(["Scenario", "Sequential p50", "Pipelined p50", "Speed-up", "Success (seq / pipe)"], resultRows, [2760, 1650, 1650, 1300, 2000]),
  p(""),

  h1("Challenges and how they were solved"),
  ...challenge(1, "Back-pressure: 30 FPS of screen against about 2 FPS of model",
    "A queue between capture and inference grows without bound: every frame the model has not seen yet becomes latency. Throttling capture instead makes the agent blind between samples and misses short-lived UI states.",
    "Every hand-off uses a single-slot mailbox (LatestSlot). Writers overwrite and never block; readers always get the newest value; overwritten values are counted, not queued. Capture runs at full rate on its own thread. Only frames that changed meaningfully are resized and JPEG-encoded, by a second thread, before the model asks for them. The model therefore always starts from the freshest pixels, with the request body already built.",
    `In a typical moving-target trial the agent captured hundreds of frames but published and encoded only the few that mattered. Capture and encoding are entirely off the critical path, while the sequential loop pays the ${main.meta.capture_cost_ms} ms capture plus the encode on every step.`),
  ...challenge(2, "A spinner defeated the change detector",
    "Change detection must ignore constant animation (spinners, video, blinking carets), or the agent wakes the model for nothing. The first noise model learned how often each screen cell changes from one frame to the next, but a small spinner moves only a few pixels per frame. Each per-frame change fell under the cell threshold, so the learned noise rate stayed at zero, while the change measured against the last published frame kept crossing the threshold. Result: 48 false triggers in 5 seconds.",
    "Activity for the noise model now counts any changed pixel in a cell, while the trigger itself still requires a meaningful change. Cells changing in more than 45% of recent frames are masked. A change covering 25% or more of the screen always triggers, so navigation and dialogs are never masked.",
    `False triggers dropped to zero in the unit test. In the idle-awareness benchmark the pipelined agent made ${ip.calls_before_stimulus} model calls on average while waiting, against ${iv.calls_before_stimulus} for the sequential loop, and ${ncg ? ncg.calls_before_stimulus : "-"} when change gating is switched off.`),
  ...challenge(3, "The UI changes while the model is still generating coordinates",
    "A model that needs about half a second to answer will often answer about a screen that no longer exists: a button moved, a list scrolled, a dialog opened. The traditional loop clicks those stale coordinates anyway.",
    "Every command carries the exact frame the model saw. Just before clicking, the executor compares the 57 x 57 px patch around the target in that frame with the live frame. If it changed, the click is vetoed, the remaining actions of that response are discarded (they assumed the first one landed), and a re-plan starts immediately on the new frame.",
    `Moving target (relocates every 0.7-1.3 s): sequential ${mv.misclicks_per_trial} misclicks per trial, success ${Math.round(mv.success_rate * 100)}%; pipelined ${mp.misclicks_per_trial} misclicks per trial, success ${Math.round(mp.success_rate * 100)}%. Most moves are caught even earlier, by restarting a request when a newer frame arrives before it has produced anything. To isolate the veto, a 2x-slower model was used: with the veto, ${sg.misclicks_per_trial} misclicks per trial; without it, ${nsg.misclicks_per_trial}.`),
  ...challenge(4, "Working on a stale snapshot cost more than it saved",
    "In the first end-to-end run the pipelined agent was slower than the baseline on the static-click scenario (990 ms against 852 ms). The instruction arrived a moment before the target appeared, so inference started on a frame without the target. When the target appeared, the agent waited for the useless 'wait' answer before planning again.",
    "If a request has produced nothing yet and a newer significant frame arrives, it is cancelled and restarted on the fresh frame. At most two restarts happen in a row, so a constantly animating screen cannot cause a livelock.",
    `The same trial dropped to 473 ms. Benchmark p50 for static click: sequential ${ms(S("static_click", "sequential").p50_ms)}, pipelined ${ms(S("static_click", "pipelined").p50_ms)}.`),
  ...challenge(5, "The user changes the instruction mid-sentence",
    "Waiting for the final transcript is the safe choice but wastes the whole speech endpointing delay. Acting on partial speech is fast but dangerous: 'click the red button, no wait, the blue one' must never click red.",
    "Inference speculates on partial transcripts once they have been quiet for 120 ms, and is pre-empted the instant the words change. A separate commit gate makes speculation safe: a command executes only if the words it was built from still match the current transcript, and the transcript is final or has been stable for 350 ms. Early commands are held, not dropped, and fire the moment speech settles.",
    `Voice click (latency from end of speech): sequential ${ms(vv.p50_ms)}, pipelined ${ms(vp.p50_ms)}; without speculation ${ns ? ms(ns.p50_ms) : "-"}. Correction scenario: ${cp.wrong_target_clicks} wrong-target clicks for the pipelined agent across all trials, p50 ${ms(cp.p50_ms)} against ${ms(cv.p50_ms)}.`),
  ...challenge(6, "Two bugs that made speculation fail silently",
    "In early correction trials the pipelined agent timed out. Two independent bugs combined: (a) the age check measured how old the source frame was, but on a static screen the newest significant frame can be seconds old and still be perfectly current, so a valid command was dropped as 'too old'; (b) the deduplication signature that stops paying twice for the same input was not reset after a drop, so the agent never retried.",
    "Command age is now measured from when the command was emitted (time spent queued or held), and screen freshness is left to the stale-target veto, which actually tests the pixels. Any drop resets the signature so a re-plan happens immediately.",
    `The correction scenario went from timing out to a ${Math.round(cp.success_rate * 100)}% success rate in the benchmark.`),
  ...challenge(7, "Acting on frames captured before the agent's own action landed",
    "After a click, the next frame may still show the pre-click UI. A loop that re-plans immediately sees the old state and clicks again. Classic agents fix this with a fixed sleep (often 0.5-1 s) after every action, which is pure latency.",
    "Settling is event-driven: the infer loop waits until a frame captured after the last action arrives, with a 300 ms upper bound for actions with no visible effect.",
    `In the multi-screen wizard (three dependent screens) the pipelined agent finished in ${ms(wp.p50_ms)} (p50) against ${ms(wv.p50_ms)} for the sequential loop with its fixed 300 ms post-action sleep, with ${wp.misclicks_per_trial} misclicks per trial.`),
  ...challenge(8, "Credit burn from speculation",
    "Speculating on every partial transcript means one request per spoken word, most of them cancelled. Cancelled requests stop output-token billing, but the prompt (including the screenshot) was already processed.",
    "Requests are started only after 120 ms of quiet in the transcript and once it holds at least three words, pre-emption stops output generation immediately, a token bucket caps the rate at 5 requests per second, and an idle agent (no open instruction, or the task marked done) makes no calls at all. The trade-off is reported rather than hidden.",
    `Voice click: ${vp.calls_per_trial} calls per trial for the pipelined agent against ${vv.calls_per_trial} for the sequential loop; with speculation off, ${ns ? ns.calls_per_trial : "-"}. Speculation is a switch (--no-speculative) for cost-sensitive deployments.`),
  ...challenge(9, "Milliseconds lost to the platform",
    "Windows' default 15.6 ms timer tick silently stretched every asyncio sleep and timeout. Display scaling at 125% or 150% put screenshot pixels and mouse coordinates in different spaces, so clicks landed off target. Providers resize oversized images server-side, which adds work and shifts coordinates.",
    "The agent requests 1 ms timer resolution (timeBeginPeriod), declares per-monitor DPI awareness, and resizes every screenshot locally to the largest size inside both the long-edge and the visual-token limits, so coordinates map back exactly.",
    "Latency measurements are not inflated by timer granularity, and clicks land where the model points on high-DPI displays."),
  ...challenge(10, "Benchmarking honestly without an API key",
    "No model API key was available during development, and a benchmark against an oracle that reads the arena's internal state would hide the stale-frame problem entirely.",
    "The simulated model reads the actual downscaled pixels it is sent (colour segmentation), so stale frames produce stale coordinates exactly as with a real model. Its latency follows a calibrated profile (about 455 ms time-to-first-token for a 1280 x 720 screenshot, about 140 output tokens per second). Every variant gets the same seed, the real screen-capture cost of the host is measured and replayed, and latency is taken from arena ground truth (when the click actually landed on the target), not from the agent's logs. A 2x slower model profile was also run to check that the conclusions hold.",
    "The comparison isolates the architecture, which is what the challenge asks for. Plugging in Anthropic, OpenAI or Gemini is a command-line flag."),
  ...challenge(11, "My first benchmark was too easy, and it showed",
    "The first full benchmark run showed large wins on speech scenarios but a tie on single clicks, the form and the moving target. Reading the traces explained why. (a) A single see-and-click is one model call whatever the architecture, so its floor is time-to-first-token plus a short decode; both agents were already near it. (b) The moving target relocated every 0.7-1.3 s, slower than one model answer, so even the blind sequential loop rarely missed. (c) No scenario had multiple dependent screens, so the sequential loop's per-step overheads (capture, encode, fixed post-action sleep) never stacked up.",
    "I kept the honest single-shot results (a tie is a finding: the pipelined agent sits within about 100 ms of the theoretical floor) and fixed the scenarios that were not testing what they claimed: the target now moves every 0.5-1.0 s, a three-screen wizard measures multi-turn tasks, and time to first action is tracked separately from completion.",
    "The final benchmark separates where pipelining helps (overlap with speech, multi-step flows, dynamic UIs, monitoring) from where it cannot help (one isolated, model-bound call). Being able to say which is which is as useful as the speed-up itself."),
  ...challenge(12, "WebRTC versus local capture",
    "The brief suggests WebRTC for streaming the screen and audio. For an agent running on the same machine, WebRTC adds an encode, network, jitter-buffer and decode cycle to reach pixels that are already in memory.",
    "Local capture through mss sits behind a ScreenSource interface. WebRTC is the right transport when the agent runs remotely; a WebRTC source can be dropped in behind the same interface and the same latest-frame mailbox.",
    "Lowest possible capture latency locally, with a clear path to a remote deployment."),

  h1("What I would do next"),
  bullet("Run the same benchmark against Claude Haiku, Gemini Flash and GPT mini with real keys, and publish real time-to-first-token figures next to the simulated ones."),
  bullet("Smarter speculation: only start a speculative request when the partial transcript contains an actionable phrase, cutting cancelled calls further."),
  bullet("Hedged requests: when the screen changes during generation, start a second request in parallel and keep whichever result is valid first."),
  bullet("Accessibility-tree grounding (UI Automation on Windows, AX on macOS) to snap model coordinates to the nearest real control."),
  bullet("A WebRTC ScreenSource for remote operation, reusing the same four loops."),
];

const doc = new Document({
  creator: "subsecond",
  title: "Challenges Faced & Solutions",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: "1F2A44" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: "1F2A44" }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "257DE0" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Page ", PageNumber.CURRENT], size: 18, color: "888888" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
