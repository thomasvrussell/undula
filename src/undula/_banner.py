"""Optional, once-per-process presentation output for fit/workflow entry points."""

import os
import sys
from importlib.resources import files
from threading import Lock

_enabled = True
_shown = False
_lock = Lock()


def set_banner_enabled(enabled: bool) -> None:
    """Enable or disable automatic banner output in this Python process.

    Call before the first fit or workflow. Re-enabling does not repeat a banner
    already shown. The environment setting UNDULA_BANNER=0 always suppresses it.
    Importing undula is silent; automatic banners are written to stderr.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool")
    global _enabled
    _enabled = enabled


def _after_fork():
    # A child needs its own unlocked state, even if another parent thread printed.
    global _lock, _shown
    _lock = Lock()
    _shown = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _show_banner_once():
    global _shown
    if _shown or not _enabled:
        return
    if os.environ.get("UNDULA_BANNER", "1").strip().lower() in {"0", "false", "off", "no"}:
        return
    with _lock:
        if _shown or not _enabled or sys.stderr is None:
            return
        try:
            from . import __version__

            banner = files("undula").joinpath("banner.txt").read_text(encoding="utf-8")
            banner = banner.replace("{version}", __version__)
            encoding = getattr(sys.stderr, "encoding", None)
            if encoding:
                try:
                    banner.encode(encoding)
                except UnicodeEncodeError:
                    banner = banner.replace("█", "#")
            # one empty line after the banner, before the run's first message
            print(banner.rstrip("\n") + "\n", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            # Cosmetic output must not abort a scientific run if its stream is unavailable.
            return
        _shown = True
