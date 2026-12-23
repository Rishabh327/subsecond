import asyncio
import time

import numpy as np
import pytest

from subsecond.arena import Arena, ArenaInput
from subsecond.core import Frame, LatestSlot, Tracer, enable_high_res_timers
from subsecond.listen import IntentState, ScriptedSpeech, normalize, speech_script
from subsecond.models import LineSplitter, ModelRequest, SimulatedVLM, detect_color, parse_action_line, parse_instruction
from subsecond.vision import ChangeDetector, fit_size, make_thumb, prepare_model_image, region_diff


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- back-pressure
def test_latest_slot_drops_unread_values_and_returns_newest():
    async def go():
        slot = LatestSlot()
        for i in range(30):  # producer at 30 FPS, nobody reading
            slot.put(i)
        value, v = await slot.wait_newer(0)
        assert value == 29 and v == 30
        assert slot.dropped == 29  # 29 frames shed, zero queued
        waiter = asyncio.create_task(slot.wait_newer(v))
        await asyncio.sleep(0)
        assert not waiter.done()
        slot.put("next")
        assert (await waiter)[0] == "next"

    run(go())


# ---------------------------------------------------------------- change detection
def test_change_detector_masks_spinner_but_sees_real_change(monkeypatch):
    # deterministic clock: the spinner angle depends on time, so wall-clock
    # sleeps made this test flaky; check several capture rates instead
    import subsecond.arena as arena_mod
    from subsecond.arena import El

    for dt in (1 / 120, 1 / 60, 1 / 30, 1 / 10):
        clock = [0.37]
        monkeypatch.setattr(arena_mod.time, "perf_counter", lambda: clock[0])
        arena = Arena(spinner=True)
        det = ChangeDetector()
        for _ in range(60):  # let the noise model learn the spinner
            det.update(make_thumb(arena.render()))
            clock[0] += dt
        noise_triggers = 0
        for _ in range(30):
            noise_triggers += det.update(make_thumb(arena.render())).significant
            clock[0] += dt
        assert noise_triggers == 0, f"spinner leaked at dt={dt:.4f}s"
        arena.add(El("red", "red", 500, 300, 150, 58, "button", "RED"))
        assert det.update(make_thumb(arena.render())).significant


def test_region_diff_detects_moved_target():
    arena = Arena()
    from subsecond.arena import El

    arena.add(El("red", "red", 500, 300, 150, 58))
    px1 = arena.render().copy()
    f1 = Frame(1, 0, px1, make_thumb(px1))
    arena.move("red", 100, 600)
    px2 = arena.render().copy()
    f2 = Frame(2, 0, px2, make_thumb(px2))
    assert region_diff(f1, f2, 575, 329) > 50
    assert region_diff(f1, f2, 1000, 200) < 1


def test_fit_size_respects_token_budget():
    w, h = fit_size(1920, 1080, 1568, 1568)
    assert (w + 27) // 28 * ((h + 27) // 28) <= 1568
    assert abs(w / h - 16 / 9) < 0.01


# ---------------------------------------------------------------- streaming protocol
def test_line_splitter_emits_each_command_as_soon_as_it_closes():
    sp = LineSplitter()
    assert sp.feed('{"a":"cli') == []
    assert sp.feed('ck","x":1,"y":2}\n{"a":') == ['{"a":"click","x":1,"y":2}']
    assert sp.feed('"type","text":"hi"}') == ['{"a":"type","text":"hi"}']  # closed object, no newline yet


def test_parse_action_line_is_tolerant_and_strict():
    assert parse_action_line('```{"a":"click","x":"10","y":20}```')["x"] == 10.0
    assert parse_action_line('{"a":"rm -rf"}') is None
    assert parse_action_line('{"a":"click","x":1}') is None
    assert parse_action_line("sure! here you go") is None


def test_instruction_grammar_handles_corrections_and_partials():
    assert parse_instruction("click the") is None
    s = parse_instruction("click the red button no wait the blue one")
    assert [(x.kind, x.color) for x in s] == [("click", "blue")]
    s = parse_instruction("type alice in the blue box then click the green button")
    assert [(x.kind, x.color or x.text) for x in s] == [("click", "blue"), ("type", "alice"), ("click", "green")]


def test_simulated_vlm_sees_pixels():
    from subsecond.arena import El

    arena = Arena()
    arena.add(El("green", "green", 800, 400, 150, 58))
    px = arena.render()
    img = prepare_model_image(Frame(1, 0, px, make_thumb(px)), 1280)
    p = img.to_frame(*detect_color(img.array, "green"))  # model px -> screen px
    assert abs(p[0] - 875) < 6 and abs(p[1] - 429) < 6
    vlm = SimulatedVLM()
    acts = vlm.decide(ModelRequest(img, "click the green button"))
    assert acts[0]["a"] == "click"


# ---------------------------------------------------------------- intent
def test_intent_versions_and_settling():
    async def go():
        st = IntentState(Tracer(), stable_ms=100)
        st.update("Click the", False)
        assert not st.settled()
        k = st.current.key
        assert k == normalize("click the")
        assert not await st.wait_settled("something else", 50)
        assert await st.wait_settled(k, 500)  # stable for 100 ms -> settled
        st.update("click the red button", True)
        assert st.current.final and st.settled()
        st.update("now the blue one", False)
        assert st.current.utterance == 2

    run(go())


# ---------------------------------------------------------------- end to end
@pytest.mark.parametrize("scenario", ["static_click", "correction", "form"])
def test_pipelined_agent_solves_arena_scenarios(scenario):
    from subsecond.bench import run_trial

    enable_high_res_timers()
    r = run(run_trial("pipelined", scenario, 1, {}, 0.0))
    assert r["success"], r
    assert r["scenario_stats"].get("wrong_clicks", 0) == 0
    assert r["scenario_stats"].get("premature_submit", 0) == 0
