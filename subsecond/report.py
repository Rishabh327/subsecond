"""Self-contained HTML reports (no external JS/CSS): benchmark charts plus a
per-trial timeline that makes the four concurrent loops visible."""
from __future__ import annotations

import html
import json
import os
from typing import Optional

STYLE = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f7f9;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e6;--series-1:#257de0;--series-2:#f47230;--good:#008a17;--bad:#ec4647;--hold:#f2a600;--muted:#b9bec8;
font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--surface-2);color:var(--text-primary);margin:0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#111214;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2e33;--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--bad:#eb6263;--hold:#d28e05;--muted:#4a4f58}}
.wrap{max-width:1180px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 10px}h3{font-size:15px;margin:18px 0 6px}
.sub{color:var(--text-secondary);margin:0 0 18px}
.card{background:var(--surface-1);border-radius:12px;padding:18px 20px;margin:12px 0;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--surface-1);border-radius:12px;padding:14px 16px}
.tile .v{font-size:28px;font-weight:650;letter-spacing:-.5px}.tile .l{color:var(--text-secondary);font-size:12.5px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}th{color:var(--text-secondary);font-weight:600}
.legend{display:flex;gap:18px;color:var(--text-secondary);font-size:12.5px;margin:4px 0 8px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-2px}
svg text{fill:var(--text-secondary);font-size:11.5px}svg .t1{fill:var(--text-primary)}
details summary{cursor:pointer;color:var(--text-secondary)}code{font-size:12.5px}
"""

LANES = ["listen", "observe", "infer", "execute", "world"]


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def timeline_svg(events: list[dict], arena: Optional[list[dict]] = None, width: int = 1100, t_max: Optional[float] = None) -> str:
    arena = arena or []
    pts = [e.get("end", e["t"]) for e in events] + [e["t"] for e in arena]
    t_min = 0.0
    t_max = t_max or (max(pts) + 100 if pts else 1000)
    left, right, lane_h, top = 74, 16, 34, 22
    H = top + lane_h * len(LANES) + 26
    X = lambda t: left + (max(t, t_min) - t_min) / (t_max - t_min) * (width - left - right)
    out = [f'<svg viewBox="0 0 {width} {H}" width="100%" role="img" aria-label="timeline">']
    # grid
    step = next(st for st in (100, 250, 500, 1000, 2000, 5000) if t_max / st <= 14)
    t = 0.0
    while t <= t_max:
        x = X(t)
        out.append(f'<line x1="{x:.1f}" y1="{top-6}" x2="{x:.1f}" y2="{H-22}" stroke="var(--grid)"/>')
        out.append(f'<text x="{x:.1f}" y="{H-8}" text-anchor="middle">{t/1000:.2f}s</text>')
        t += step
    for i, lane in enumerate(LANES):
        y = top + i * lane_h
        out.append(f'<text class="t1" x="8" y="{y+lane_h/2+4}">{lane}</text>')
        out.append(f'<line x1="{left}" y1="{y+lane_h}" x2="{width-right}" y2="{y+lane_h}" stroke="var(--grid)"/>')
    LY = {l: top + i * lane_h for i, l in enumerate(LANES)}

    def tick(lane, t, color, title, h=0.6, w=2.0):
        y = LY[lane] + lane_h * (1 - h) / 2
        out.append(f'<rect x="{X(t)-w/2:.1f}" y="{y:.1f}" width="{w}" height="{lane_h*h:.1f}" rx="1" fill="{color}"><title>{_esc(title)}</title></rect>')

    def span(lane, t0, t1, color, title, h=0.5, opacity=1.0):
        y = LY[lane] + lane_h * (1 - h) / 2
        w = max(2.0, X(t1) - X(t0))
        out.append(f'<rect x="{X(t0):.1f}" y="{y:.1f}" width="{w:.1f}" height="{lane_h*h:.1f}" rx="4" fill="{color}" opacity="{opacity}"><title>{_esc(title)}</title></rect>')

    for e in events:
        lane, name, t = e["lane"], e["name"], e["t"]
        if t > t_max or (e.get("end", t) < 0):
            continue
        if lane == "listen":
            col = "var(--series-1)" if name == "final" else "var(--muted)"
            tick("listen", t, col, f"{name}: {e.get('text','')} @ {t:.0f} ms", h=0.7 if name == "final" else 0.45, w=3 if name == "final" else 2)
        elif lane == "observe" and name == "frame":
            tick("observe", t, "var(--series-1)", f"significant frame #{e.get('id')} ({e.get('frac')} of screen) @ {t:.0f} ms", h=0.45, w=1.5)
        elif lane == "observe" and name == "capture+encode":
            span("observe", t, e["end"], "var(--series-2)", f"capture+encode {e['end']-t:.0f} ms (blocking)")
        elif lane == "infer" and "end" in e:
            col = {"ok": "var(--series-1)", "preempted": "var(--muted)", "error": "var(--bad)"}.get(name, "var(--series-1)")
            title = f"inference {name}: {e['end']-t:.0f} ms, ttft={e.get('ttft')} first_cmd={e.get('first_cmd')} | {e.get('intent','')}"
            span("infer", t, e["end"], col, title, opacity=0.85)
            if e.get("ttft"):
                tick("infer", t + e["ttft"], "var(--text-primary)", f"first token @ +{e['ttft']} ms", h=0.7, w=1.5)
        elif lane == "infer" and name == "cmd":
            tick("infer", t, "var(--good)", f"command streamed: {e.get('cmd')} @ {t:.0f} ms", h=0.8, w=2)
        elif lane == "infer" and name == "preempt":
            tick("infer", t, "var(--bad)", f"pre-empted ({e.get('reason')}) @ {t:.0f} ms", h=0.9, w=2)
        elif lane == "execute" and name == "act":
            tick("execute", t, "var(--good)", f"executed {e.get('cmd')} (frame age {e.get('frame_age')} ms) @ {t:.0f} ms", h=0.8, w=4)
        elif lane == "execute" and name == "drop":
            tick("execute", t, "var(--bad)", f"dropped ({e.get('reason')}): {e.get('cmd')} @ {t:.0f} ms", h=0.8, w=4)
        elif lane == "execute" and name == "hold" and "end" in e:
            span("execute", t, e["end"], "var(--hold)", f"held until transcript settled: {e['end']-t:.0f} ms", h=0.35)
        elif lane == "execute" and name == "done":
            tick("execute", t, "var(--text-primary)", f"done @ {t:.0f} ms", h=0.5, w=2)
    for a in arena:
        t, k = a["t"], a["kind"]
        if k == "stimulus":
            tick("world", t, "var(--series-2)", f"stimulus (task actionable) @ {t:.0f} ms", h=0.9, w=3)
        elif k == "success":
            tick("world", t, "var(--good)", f"SUCCESS @ {t:.0f} ms", h=0.9, w=5)
        elif k == "click":
            tick("world", t, "var(--bad)" if not a.get("hit") else "var(--text-primary)", f"click ({a['x']},{a['y']}) hit={a.get('hit')} @ {t:.0f} ms", h=0.5, w=2)
        elif k == "move":
            tick("world", t, "var(--muted)", f"target moved @ {t:.0f} ms", h=0.4, w=2)
    out.append("</svg>")
    return "".join(out)


def timeline_html(events: list[dict], title: str, arena: Optional[list[dict]] = None) -> str:
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(title)}</title><style>{STYLE}</style></head>"
        f"<body class='viz-root'><div class='wrap'><h1>{_esc(title)}</h1><p class='sub'>Hover any mark for details.</p>"
        f"<div class='card'>{timeline_svg(events, arena)}</div>{_lane_legend()}</div></body></html>"
    )


def _lane_legend() -> str:
    items = [
        ("var(--series-1)", "inference / final transcript / significant frame"),
        ("var(--muted)", "pre-empted inference / partial transcript"),
        ("var(--good)", "command streamed / executed / success"),
        ("var(--bad)", "pre-empt / dropped (stale) / missed click"),
        ("var(--hold)", "held for transcript to settle"),
        ("var(--series-2)", "stimulus / blocking capture"),
    ]
    return "<div class='legend' style='flex-wrap:wrap'>" + "".join(f"<span><i class='sw' style='background:{c}'></i>{_esc(l)}</span>" for c, l in items) + "</div>"


def latency_chart(summary: list[dict], a: str = "sequential", b: str = "pipelined", width: int = 1100) -> str:
    """Grouped horizontal bars: p50 per scenario, p90 as a thin whisker."""
    scen = []
    for s in summary:
        if s["scenario"] not in scen:
            scen.append(s["scenario"])
    get = {(s["scenario"], s["variant"]): s for s in summary}
    vmax = max((s["p90_ms"] or 0) for s in summary if s["variant"] in (a, b)) * 1.12 or 1
    left, right, row_h, bar_h, top = 130, 70, 58, 18, 10
    H = top + row_h * len(scen) + 30
    X = lambda v: left + v / vmax * (width - left - right)
    out = [f'<svg viewBox="0 0 {width} {H}" width="100%" role="img" aria-label="p50 latency by scenario">']
    step = next(st for st in (100, 250, 500, 1000, 2000, 5000) if vmax / st <= 10)
    v = 0
    while v <= vmax:
        out.append(f'<line x1="{X(v):.1f}" y1="{top}" x2="{X(v):.1f}" y2="{H-24}" stroke="var(--grid)"/>')
        out.append(f'<text x="{X(v):.1f}" y="{H-8}" text-anchor="middle">{v:.0f} ms</text>')
        v += step
    for i, sc in enumerate(scen):
        y0 = top + i * row_h + 6
        out.append(f'<text class="t1" x="8" y="{y0 + bar_h + 6}">{_esc(sc)}</text>')
        for j, (var, col) in enumerate(((a, "var(--series-2)"), (b, "var(--series-1)"))):
            s = get.get((sc, var))
            if not s or s["p50_ms"] is None:
                continue
            y = y0 + j * (bar_h + 2)
            w = X(s["p50_ms"]) - left
            tip = f"{sc} / {var}: p50 {s['p50_ms']:.0f} ms, p90 {s['p90_ms']:.0f} ms, success {s['success_rate']*100:.0f}%, {s['calls_per_trial']} calls/trial"
            out.append(f'<g><rect x="{left}" y="{y}" width="{max(w,2):.1f}" height="{bar_h}" rx="4" fill="{col}"><title>{_esc(tip)}</title></rect>')
            out.append(f'<line x1="{X(s["p50_ms"]):.1f}" y1="{y+bar_h/2}" x2="{X(s["p90_ms"]):.1f}" y2="{y+bar_h/2}" stroke="{col}" stroke-width="2"/>')
            out.append(f'<line x1="{X(s["p90_ms"]):.1f}" y1="{y+3}" x2="{X(s["p90_ms"]):.1f}" y2="{y+bar_h-3}" stroke="{col}" stroke-width="2"/>')
            out.append(f'<text class="t1" x="{X(s["p90_ms"])+6:.1f}" y="{y+bar_h-5}">{s["p50_ms"]:.0f}</text></g>')
    out.append("</svg>")
    return "".join(out)


def _summary_table(summary: list[dict]) -> str:
    cols = [
        ("scenario", "Scenario"), ("variant", "Variant"), ("success_rate", "Success"), ("p50_ms", "p50 ms"), ("p90_ms", "p90 ms"),
        ("first_action_p50_ms", "First action p50"), ("misclicks_per_trial", "Misclicks/trial"), ("wrong_target_clicks", "Wrong-target"), ("calls_per_trial", "Calls/trial"),
        ("cancelled_per_trial", "Cancelled/trial"), ("calls_before_stimulus", "Calls before stimulus"), ("stale_drops_per_trial", "Stale vetoes/trial"),
        ("input_tokens_per_trial", "Input tok/trial"),
    ]
    head = "".join(f"<th>{c[1]}</th>" for c in cols)
    rows = []
    for s in summary:
        cells = []
        for k, _ in cols:
            v = s.get(k)
            if k == "success_rate":
                v = f"{v*100:.0f}%"
            elif v is None:
                v = "-"
            cells.append(f"<td>{_esc(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def write_bench_report(dirs: list[str], out: str) -> str:
    blocks = []
    tiles = []
    for d in dirs:
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            res = json.load(f)
        traces = {}
        tp = os.path.join(d, "traces.json")
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as f:
                traces = json.load(f)
        summ, meta = res["summary"], res["meta"]
        variants = meta["variants"]
        get = {(s["scenario"], s["variant"]): s for s in summ}
        name = os.path.basename(os.path.normpath(d))
        blocks.append(f"<h2>{_esc(name)}</h2><p class='sub'>{meta['trials']} trials per cell; simulated model profile "
                      f"<code>{_esc(json.dumps(meta['sim_model']))}</code>; measured capture cost {meta['capture_cost_ms']} ms.</p>")
        if "sequential" in variants and "pipelined" in variants:
            for sc in meta["scenarios"]:
                a, b = get.get((sc, "sequential")), get.get((sc, "pipelined"))
                if a and b and a["p50_ms"] and b["p50_ms"] and not tiles_done(tiles, sc) and name == os.path.basename(os.path.normpath(dirs[0])):
                    tiles.append(f"<div class='tile'><div class='l'>{_esc(sc)} p50</div><div class='v'>{a['p50_ms']/b['p50_ms']:.1f}x</div>"
                                 f"<div class='l'>p50 {a['p50_ms']:.0f} &rarr; {b['p50_ms']:.0f} ms</div>"
                                 f"<div class='l'>p90 {a['p90_ms']:.0f} &rarr; {b['p90_ms']:.0f} ms</div></div>")
            blocks.append("<div class='card'><div class='legend'><span><i class='sw' style='background:var(--series-2)'></i>sequential (traditional)</span>"
                          "<span><i class='sw' style='background:var(--series-1)'></i>pipelined (subsecond)</span><span>bar = p50, whisker = p90</span></div>"
                          f"{latency_chart(summ)}</div>")
        blocks.append(f"<div class='card'><details open><summary>Table view</summary>{_summary_table(summ)}</details></div>")
        if traces:
            blocks.append("<h3>Timelines (trial 0 of each scenario)</h3>")
            for sc in meta["scenarios"]:
                tr = {v: traces.get(f"{sc}/{v}") for v in variants if traces.get(f"{sc}/{v}")}
                if not tr:
                    continue
                tmax = max([max([e.get("end", e["t"]) for e in x["trace"]] + [a["t"] for a in x["arena"]] + [500]) for x in tr.values()]) + 150
                inner = "".join(f"<h3>{_esc(sc)} &middot; {_esc(v)}</h3>{timeline_svg(x['trace'], x['arena'], t_max=tmax)}" for v, x in tr.items())
                blocks.append(f"<div class='card'><details><summary><b>{_esc(sc)}</b></summary>{inner}{_lane_legend()}</details></div>")
    page = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>subsecond benchmark report</title><style>{STYLE}</style></head>"
        f"<body class='viz-root'><div class='wrap'><h1>subsecond: pipelined vs sequential computer-use agent</h1>"
        f"<p class='sub'>Same model, same image, same connection; only the architecture differs. Latency = correct click landed minus the moment the task became actionable (ground truth from the arena). Model latency is <b>simulated</b> (see profile below).</p>"
        f"<div class='tiles'>{''.join(tiles)}</div>{''.join(blocks)}</div></body></html>"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    return out


def tiles_done(tiles: list[str], sc: str) -> bool:
    return any(f">{sc} p50<" in t for t in tiles)
