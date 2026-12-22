"""Input backends: where validated commands finally touch the world."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from .core import Command


class InputBackend(Protocol):
    async def perform(self, cmd: Command) -> None:
        ...


_KEY_ALIASES = {
    "enter": "enter", "return": "enter", "esc": "esc", "escape": "esc", "tab": "tab",
    "backspace": "backspace", "delete": "delete", "space": "space", "up": "up", "down": "down",
    "left": "left", "right": "right", "home": "home", "end": "end", "pageup": "page_up",
    "pagedown": "page_down", "ctrl": "ctrl", "control": "ctrl", "alt": "alt", "shift": "shift",
    "cmd": "cmd", "win": "cmd", "super": "cmd", "meta": "cmd",
}


class OSInput:
    """Real mouse / keyboard via pynput (runs on its own thread so a slow
    driver call can never stall the event loop)."""

    def __init__(self, failsafe: bool = True) -> None:
        from pynput import keyboard, mouse

        self._kb_mod = keyboard
        self._mouse_mod = mouse
        self.mouse = mouse.Controller()
        self.kb = keyboard.Controller()
        self.failsafe = failsafe
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="input")

    def _key(self, name: str):
        name = name.strip().lower()
        alias = _KEY_ALIASES.get(name)
        if alias:
            return getattr(self._kb_mod.Key, alias)
        if len(name) > 1 and name.startswith("f") and name[1:].isdigit():
            return getattr(self._kb_mod.Key, name)
        return name[:1]

    def _do(self, cmd: Command) -> None:
        if self.failsafe:
            x, y = self.mouse.position
            if x <= 1 and y <= 1:
                raise RuntimeError("failsafe: mouse in top-left corner, refusing to act")
        a = cmd.action
        B = self._mouse_mod.Button
        if a in ("click", "double_click", "right_click", "move", "scroll"):
            self.mouse.position = cmd.screen_xy
        if a == "click":
            self.mouse.click(B.left, 1)
        elif a == "double_click":
            self.mouse.click(B.left, 2)
        elif a == "right_click":
            self.mouse.click(B.right, 1)
        elif a == "scroll":
            self.mouse.scroll(0, int(cmd.args.get("dy", -3)))
        elif a == "type":
            self.kb.type(cmd.args["text"])
        elif a == "key":
            keys = [self._key(k) for k in cmd.args["keys"].split("+")]
            for k in keys:
                self.kb.press(k)
            for k in reversed(keys):
                self.kb.release(k)

    async def perform(self, cmd: Command) -> None:
        await asyncio.get_running_loop().run_in_executor(self._pool, self._do, cmd)


class DryRunInput:
    """Logs instead of acting (for safe live testing)."""

    def __init__(self) -> None:
        self.log: list[str] = []

    async def perform(self, cmd: Command) -> None:
        self.log.append(f"{cmd.action} {cmd.screen_xy or ''} {cmd.args}")
        print(f"[dry-run] {cmd.describe()} -> screen {cmd.screen_xy}")
