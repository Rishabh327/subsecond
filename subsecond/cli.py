"""Command line entry points.

    python -m subsecond live    --provider anthropic --voice vosk:models/vosk-small
    python -m subsecond live    --provider sim --dry-run        # no keys needed
    python -m subsecond bench   --trials 20
    python -m subsecond report  results/
    python -m subsecond race    --scenario moving_target        # side-by-side GIF
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from .core import Tracer, enable_dpi_awareness, enable_high_res_timers


def _add_feature_flags(p: argparse.ArgumentParser) -> None:
    for flag in ("speculative", "stream_exec", "stale_guard", "preempt", "change_gating"):
        p.add_argument(f"--no-{flag.replace('_', '-')}", dest=flag, action="store_false", help=f"disable {flag}")


async def _live(args: argparse.Namespace) -> None:
    from .actuators import DryRunInput, OSInput
    from .agent import AgentConfig, PipelinedAgent
    from .baseline import SequentialAgent
    from .listen import IntentState, TextInput, VoskSpeech
    from .models import make_provider
    from .perception import MSSSource
    from .report import timeline_html

    enable_dpi_awareness()
    enable_high_res_timers()
    tracer = Tracer()
    cfg = AgentConfig(
        fps=args.fps,
        max_side=args.max_side,
        speculative=args.speculative,
        stream_exec=args.stream_exec,
        stale_guard=args.stale_guard,
        preempt=args.preempt,
        change_gating=args.change_gating,
    )
    source = MSSSource(args.monitor)
    provider = make_provider(args.provider, args.model)
    backend = DryRunInput() if args.dry_run else OSInput()
    intents = IntentState(tracer, cfg.stable_ms)
    Agent = SequentialAgent if args.mode == "sequential" else PipelinedAgent
    agent = Agent(source, provider, backend, intents, cfg, tracer)
    stop = asyncio.Event()

    if args.voice.startswith("vosk:"):
        ears = VoskSpeech(args.voice[5:]).run(intents, stop)
        print("Listening... speak an instruction. Ctrl+C to quit.")
    else:
        ears = TextInput().run(intents, stop)
        print("Type an instruction and press Enter. Ctrl+C to quit.")
    print(f"mode={args.mode} provider={provider.name} monitor={source.size} -> model {cfg.max_side}px")
    print("Failsafe: slam the mouse into the top-left corner to block all actions.")

    def show(_why: str) -> None:
        cur = intents.current
        if cur is not None:
            print(f"  [{'final' if cur.final else 'partial'}] {cur.text}")

    intents.subscribe(show)
    tasks = [asyncio.create_task(agent.run(stop)), asyncio.create_task(ears)]
    try:
        await asyncio.gather(*tasks)
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        stop.set()
        for t in tasks:
            t.cancel()
        if args.trace:
            with open(args.trace, "w", encoding="utf-8") as f:
                f.write(timeline_html(tracer.events, f"Live session ({args.mode}, {provider.name})"))
            print(f"timeline written to {args.trace}")
        u = provider.usage
        print(f"model calls={u.calls} cancelled={u.cancelled} in_tokens={u.input_tokens} out_tokens={u.output_tokens}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="subsecond", description="Sub-second pipelined computer-use agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    lv = sub.add_parser("live", help="control the real screen")
    lv.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "gemini", "sim"])
    lv.add_argument("--model", default=None)
    lv.add_argument("--mode", default="pipelined", choices=["pipelined", "sequential"])
    lv.add_argument("--voice", default="text", help="'text' (type instructions) or 'vosk:<model dir>'")
    lv.add_argument("--monitor", type=int, default=1)
    lv.add_argument("--fps", type=float, default=30.0)
    lv.add_argument("--max-side", type=int, default=1280)
    lv.add_argument("--dry-run", action="store_true", help="print actions instead of performing them")
    lv.add_argument("--trace", default="live_timeline.html")
    _add_feature_flags(lv)

    bn = sub.add_parser("bench", help="run the benchmark suite in the simulated arena")
    bn.add_argument("--trials", type=int, default=20)
    bn.add_argument("--scenarios", default="all")
    bn.add_argument("--variants", default="main", help="'main', 'all', or comma list")
    bn.add_argument("--out", default="results")
    bn.add_argument("--ttft-scale", type=float, default=1.0, help="multiply simulated model latency")
    bn.add_argument("--capture-cost-ms", type=float, default=None)

    rp = sub.add_parser("report", help="render HTML report(s) from a results folder")
    rp.add_argument("dirs", nargs="+")
    rp.add_argument("--out", default=None)

    rc = sub.add_parser("race", help="record a side-by-side GIF: sequential vs pipelined")
    rc.add_argument("--scenario", default="moving_target")
    rc.add_argument("--seed", type=int, default=0)
    rc.add_argument("--out", default="docs/race.gif")

    args = ap.parse_args(argv)
    if args.cmd == "live":
        try:
            asyncio.run(_live(args))
        except KeyboardInterrupt:
            pass
    elif args.cmd == "bench":
        from .arena import SCENARIOS
        from .bench import MAIN_VARIANTS, VARIANTS, markdown_table, run_bench

        scenarios = list(SCENARIOS) if args.scenarios == "all" else args.scenarios.split(",")
        variants = MAIN_VARIANTS if args.variants == "main" else list(VARIANTS) if args.variants == "all" else args.variants.split(",")
        s = args.ttft_scale
        sim_kw = {"rtt_ms": 40.0 * s, "prefill_base_ms": 180.0 * s, "prefill_ms_per_image_token": 0.18 * s}
        res = asyncio.run(run_bench(args.trials, scenarios, variants, args.out, sim_kw, args.capture_cost_ms))
        print()
        print(markdown_table(res["summary"]))
        try:
            from .report import write_bench_report

            path = write_bench_report([args.out], os.path.join(args.out, "report.html"))
            print(f"\nreport: {path}")
        except Exception as e:  # data is already saved; the report can be re-rendered
            print(f"report rendering failed: {e!r}")
    elif args.cmd == "report":
        from .report import write_bench_report

        out = args.out or os.path.join(args.dirs[0], "report.html")
        print(write_bench_report(args.dirs, out))
    elif args.cmd == "race":
        from .race import record_race

        print(asyncio.run(record_race(args.scenario, args.seed, args.out)))


if __name__ == "__main__":
    main()
