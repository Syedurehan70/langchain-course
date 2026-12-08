"""Small coloured-logging helpers, matching the names the course's scripts import.

Colours are switched off automatically when output is redirected to a file,
so logs stay readable there. No emoji: some Windows consoles and redirected
output can't encode them.
"""

import os
import sys

if os.name == "nt":
    os.system("")  # turns on ANSI colour support in the classic Windows console

_USE_COLOUR = sys.stdout.isatty()


class Colors:
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    DARKCYAN = "\033[36m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    END = "\033[0m"


def _out(text: str, colour: str = "") -> None:
    if _USE_COLOUR and colour:
        print(f"{colour}{text}{Colors.END}", flush=True)
    else:
        print(text, flush=True)


def log_header(text: str) -> None:
    _out(f"\n{'=' * 70}\n{text}\n{'=' * 70}", Colors.BOLD)


def log_info(text: str, colour: str = "") -> None:
    _out(f"[info]  {text}", colour)


def log_success(text: str) -> None:
    _out(f"[ok]    {text}", Colors.GREEN)


def log_warning(text: str) -> None:
    _out(f"[warn]  {text}", Colors.YELLOW)


def log_error(text: str) -> None:
    _out(f"[error] {text}", Colors.RED)
