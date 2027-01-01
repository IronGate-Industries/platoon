"""On-screen parts: the control banner and the bottom-right permission popup.

Both use Tkinter, which ships with Python on Windows. Nothing here runs at
import time, so the rest of Platoon still works where Tkinter is missing.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import threading

from platoon.control import Control
from platoon.permissions import Decision, Request

POPUP_TIMEOUT_SECONDS = 60


def gui_available() -> bool:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    return True


def ask_gui(req: Request) -> Decision:
    """Bottom-right popup with three choices. No answer within a minute counts as deny."""
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    win = tk.Toplevel(root)
    win.title("Platoon needs permission")
    win.attributes("-topmost", True)
    width, height = 400, 160
    x = root.winfo_screenwidth() - width - 16
    y = root.winfo_screenheight() - height - 60
    win.geometry(f"{width}x{height}+{x}+{y}")
    win.configure(padx=12, pady=10)

    tier = f"tier {int(req.tier)}" if req.tier is not None else "GitHub"
    tk.Label(win, text=f"{req.action} ({tier})", font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
    tk.Label(win, text=req.detail[:220], wraplength=width - 30, justify="left", anchor="w").pack(fill="x", pady=(4, 12))

    result = {"decision": Decision.DENY}

    def choose(decision: Decision) -> None:
        result["decision"] = decision
        root.quit()

    row = tk.Frame(win)
    row.pack(side="bottom", fill="x")
    tk.Button(row, text="Allow for this session", command=lambda: choose(Decision.ALLOW_SESSION)).pack(side="left", expand=True, fill="x")
    tk.Button(row, text="Allow once", command=lambda: choose(Decision.ALLOW_ONCE)).pack(side="left", expand=True, fill="x", padx=4)
    tk.Button(row, text="Deny", command=lambda: choose(Decision.DENY)).pack(side="left", expand=True, fill="x")

    win.protocol("WM_DELETE_WINDOW", lambda: choose(Decision.DENY))
    root.after(POPUP_TIMEOUT_SECONDS * 1000, lambda: choose(Decision.DENY))
    root.mainloop()
    root.destroy()
    return result["decision"]


class Banner:
    """A thin bar along the bottom of the screen that says who has control."""

    HEIGHT = 30

    def __init__(self, control: Control) -> None:
        self._control = control
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not gui_available():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._closing.set()

    def _run(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        width = root.winfo_screenwidth()
        root.geometry(f"{width}x{self.HEIGHT}+0+{root.winfo_screenheight() - self.HEIGHT}")
        root.configure(bg="#1f2937")
        label = tk.Label(root, bg="#1f2937", fg="white", anchor="w", font=("Segoe UI", 10))
        label.pack(side="left", fill="x", expand=True, padx=12)
        tk.Button(root, text="Take control (Shift+Alt+R)", command=self._control.escape).pack(side="right", padx=8, pady=3)

        def refresh() -> None:
            if self._closing.is_set():
                root.destroy()
                return
            label.config(text=self._control.status)
            root.after(200, refresh)

        refresh()
        root.mainloop()
