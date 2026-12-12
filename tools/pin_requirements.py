"""Pin every package in requirements.txt (and requirements-dev.txt) to the installed version.

Run this once in the environment that produced the results you report:

    python tools/pin_requirements.py

Lines that are already pinned (``name==version``), comments and ``-r`` includes are kept;
unpinned names get ``==<installed version>``. Prints what it changed.
"""

import os
import re
import sys
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["requirements.txt", "requirements-dev.txt"]


def pin_line(line: str) -> tuple[str, str | None]:
    """Returns the pinned line and a note of what changed (None when unchanged)."""
    text = line.strip()
    if not text or text.startswith(("#", "-")) or "==" in text:
        return line, None
    name = re.split(r"[<>=!~\[; ]", text, maxsplit=1)[0]
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        return line, f"{name}: not installed here, left unpinned"
    version = version.split("+")[0]          # e.g. torch 2.15.0+cpu -> 2.15.0
    return f"{name}=={version}\n", f"{name} -> {version}"


def main() -> int:
    for name in FILES:
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        out, notes = [], []
        for line in lines:
            new, note = pin_line(line)
            out.append(new)
            if note:
                notes.append(note)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(out)
        print(f"{name}: " + ("; ".join(notes) if notes else "already pinned"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
