"""Benchmark harness: pipelined agent vs. the traditional sequential loop.

Every trial gets a fresh arena, a fresh agent and a fresh model instance seeded
identically for every variant, so variants face the same scenes and the same
latency distribution. Latency is measured from arena ground truth:

    stimulus  = the moment the task became actionable (target appeared,
                instruction known, or the user stopped speaking)
    success   = the moment the correct click landed on the real target
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Optional

from .agent import AgentConfig, PipelinedAgent
from .arena import SCENARIOS, Arena, ArenaInput
from .baseline import SequentialAgent
from .core import Tracer, enable_high_res_timers, now_ms
from .listen import IntentState
from .models import SimulatedVLM

VARIANTS: dict[str, tuple[str, dict]] = {
    "sequential": ("seq", {}),
    "pipelined": ("pipe", {}),
    "no_speculation": ("pipe", {"speculative": False}),
    "no_stream_exec": ("pipe", {"stream_exec": False}),
    "no_stale_guard": ("pipe", {"stale_guard": False}),
    "no_change_gating": ("pipe", {"change_gating": False}),
    "no_preempt": ("pipe", {"preempt": False}),
}
MAIN_VARIANTS = ["sequential", "pipelined"]


def measure_capture_cost(samples: int = 25) -> Optional[float]:
    """Median cost of a real full-screen capture + RGB conversion on this host."""
    try:
        from .perception import MSSSource

        src = MSSSource(1)
        src.grab()
        ts = []
        for _ in range(samples):
            t = now_ms()
            src.grab()
            ts.append(now_ms() - t)
        return statistics.median(ts)
    except Exception:
        return None


async def run_trial(variant: str, scenario: str, seed: int, sim_kw: dict, capture_cost_ms: float, keep_trace: bool = False) -> dict:
    kind, overrides = VARIANTS[variant]
    cfg = AgentConfig(**overrides)
    tracer = Tracer()
    scen = SCENARIOS[scenario]()
    arena = Arena(seed=seed * 7919 + zlib.crc32(scenario.encode()) % 1000, spinner=scen.spinner, capture_cost_ms=capture_cost_ms, title=scen.title)
    intents = IntentState(tracer, cfg.stable_ms)
    provider = SimulatedVLM(seed=seed, **sim_kw)
    backend = ArenaInput(arena)
    Agent = SequentialAgent if kind == "seq" else PipelinedAgent
    agent = Agent(arena, provider, backend, intents, cfg, tracer)
    calls_at_stimulus = {}
    arena.on_stimulus = lambda: calls_at_stimulus.setdefault("n", provider.usage.calls)
    scen.setup(arena)
    stop = asyncio.Event()
    task = asyncio.create_task(agent.run(stop))
    await asyncio.sleep(1.0)  # an always-on agent has been watching before you speak
    t0 = now_ms()
    arena.t0 = t0
    tracer.t0 = t0
    helpers = scen.start(arena, intents, t0)
    try:
        await asyncio.wait_for(arena.success.wait(), scen.timeout_s)
    except asyncio.TimeoutError:
        pass
    t_end = now_ms()
    stop.set()
    for h in helpers:
        h.cancel()
    try:
        await asyncio.wait_for(task, 3)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    ok = arena.success_ts is not None and arena.success_ts <= t_end  # late = failure
    stim = arena.stimulus_ts or t0
    clicks = [e for e in arena.events if e["kind"] == "click"]
    first_click_t = next((e["t"] for e in arena.events if e["kind"] == "click"), None)
    first_action = (t0 + first_click_t - stim) if first_click_t is not None else None
    res = {
        "variant": variant,
        "scenario": scenario,
        "seed": seed,
        "success": ok,
        "latency_ms": round(arena.success_ts - stim, 1) if ok else None,
        "wall_ms": round(t_end - t0, 1),
        "first_action_ms": round(first_action, 1) if first_action is not None else None,
        "clicks": len(clicks),
        "empty_clicks": sum(1 for c in clicks if c["hit"] is None),
        "calls": provider.usage.calls,
        "calls_before_stimulus": calls_at_stimulus.get("n", provider.usage.calls),
        "cancelled": provider.usage.cancelled,
        "input_tokens": provider.usage.input_tokens,
        "output_tokens": provider.usage.output_tokens,
        "ttft_ms": round(statistics.median(agent.ttfts), 1) if agent.ttfts else None,
        "scenario_stats": dict(scen.stats),
        "agent_stats": dict(agent.stats),
    }
    if isinstance(agent, PipelinedAgent):
        res["frames_captured"] = agent.observer.captured
        res["frames_published"] = agent.observer.published
        res["frames_encoded_dropped"] = agent.observer.significant.dropped
    if keep_trace:
        res["trace"] = tracer.events
        res["arena_events"] = arena.events
    return res


def pct(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return round(v[f] + (v[c] - v[f]) * (k - f), 1)


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["scenario"], r["variant"]) for r in rows}, key=lambda k: (list(SCENARIOS).index(k[0]), list(VARIANTS).index(k[1])))
    for scen, var in keys:
        rs = [r for r in rows if r["scenario"] == scen and r["variant"] == var]
        lat = [r["latency_ms"] for r in rs if r["latency_ms"] is not None]
        n = len(rs)
        wrong = sum(r["scenario_stats"].get("wrong_clicks", 0) + r["scenario_stats"].get("premature_submit", 0) for r in rs)
        out.append(
            {
                "scenario": scen,
                "variant": var,
                "trials": n,
                "success_rate": round(sum(r["success"] for r in rs) / n, 3),
                "p50_ms": pct(lat, 50),
                "p90_ms": pct(lat, 90),
                "mean_ms": round(statistics.mean(lat), 1) if lat else None,
                "first_action_p50_ms": pct([r["first_action_ms"] for r in rs if r.get("first_action_ms") is not None], 50),
                "misclicks_per_trial": round(sum(r["empty_clicks"] for r in rs) / n, 2),
                "wrong_target_clicks": wrong,
                "calls_per_trial": round(sum(r["calls"] for r in rs) / n, 2),
                "calls_before_stimulus": round(sum(r["calls_before_stimulus"] for r in rs) / n, 2),
                "cancelled_per_trial": round(sum(r["cancelled"] for r in rs) / n, 2),
                "input_tokens_per_trial": round(sum(r["input_tokens"] for r in rs) / n),
                "stale_drops_per_trial": round(sum(r["agent_stats"].get("drop_stale_target", 0) for r in rs) / n, 2),
                "ttft_p50_ms": pct([r["ttft_ms"] for r in rs if r["ttft_ms"]], 50),
            }
        )
    return out


async def run_bench(
    trials: int,
    scenarios: list[str],
    variants: list[str],
    out_dir: str,
    sim_kw: Optional[dict] = None,
    capture_cost_ms: Optional[float] = None,
    progress: bool = True,
) -> dict:
    enable_high_res_timers()
    sim_kw = sim_kw or {}
    if capture_cost_ms is None:
        capture_cost_ms = measure_capture_cost() or 0.0
    os.makedirs(out_dir, exist_ok=True)
    rows: list[dict] = []
    traces: dict[str, dict] = {}
    t_start = time.time()
    raw_path = os.path.join(out_dir, "raw.jsonl")
    with open(raw_path, "w", encoding="utf-8") as raw:
        for scen in scenarios:
            for seed in range(trials):
                for var in variants:
                    keep = seed == 0
                    r = await run_trial(var, scen, seed, sim_kw, capture_cost_ms, keep_trace=keep)
                    if keep:
                        traces[f"{scen}/{var}"] = {"trace": r.pop("trace"), "arena": r.pop("arena_events")}
                    rows.append(r)
                    raw.write(json.dumps(r) + "\n")
                    raw.flush()
                    if progress:
                        lat = f"{r['latency_ms']:.0f} ms" if r["latency_ms"] is not None else "TIMEOUT"
                        print(f"  {scen:<14} seed={seed:<3} {var:<17} {lat:>9}  calls={r['calls']}", flush=True)
    summary = summarize(rows)
    meta = {
        "trials": trials,
        "scenarios": scenarios,
        "variants": variants,
        "capture_cost_ms": round(capture_cost_ms, 2),
        "sim_model": {**SimulatedVLM().__dict__, **sim_kw},
        "elapsed_s": round(time.time() - t_start, 1),
        "host": os.environ.get("COMPUTERNAME", ""),
    }
    meta["sim_model"] = {k: v for k, v in meta["sim_model"].items() if k not in ("rng", "usage")}
    meta.pop("host")
    result = {"meta": meta, "summary": summary}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "traces.json"), "w", encoding="utf-8") as f:
        json.dump(traces, f)
    return result


def resummarize(out_dir: str) -> dict:
    """Recompute summary.json from raw.jsonl (e.g. after changing a metric)."""
    with open(os.path.join(out_dir, "raw.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for r in rows:  # a success that landed after the timeout is a failure
        if r["latency_ms"] is not None and r["latency_ms"] > r["wall_ms"]:
            r["success"], r["latency_ms"] = False, None
    with open(os.path.join(out_dir, "summary.json"), encoding="utf-8") as f:
        res = json.load(f)
    res["summary"] = summarize(rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def markdown_table(summary: list[dict], variants: Optional[list[str]] = None) -> str:
    rows = [s for s in summary if variants is None or s["variant"] in variants]
    head = "| Scenario | Variant | Success | p50 latency | p90 latency | Misclicks / trial | Wrong-target clicks | Model calls / trial |\n|---|---|---|---|---|---|---|---|"
    lines = [head]
    for s in rows:
        f = lambda v: "-" if v is None else f"{v:.0f} ms"
        lines.append(
            f"| {s['scenario']} | {s['variant']} | {s['success_rate']*100:.0f}% | {f(s['p50_ms'])} | {f(s['p90_ms'])} | "
            f"{s['misclicks_per_trial']} | {s['wrong_target_clicks']} | {s['calls_per_trial']} |"
        )
    return "\n".join(lines)
