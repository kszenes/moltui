"""Draw images in the terminal with the kitty graphics protocol.

The image is shown through Unicode placeholders: ordinary text cells that the terminal
replaces with parts of the image. Textual can therefore lay out, crop and cover the image
like any other text. See https://sw.kovidgoyal.net/kitty/graphics-protocol/
"""

from __future__ import annotations

import os
import re
import sys
import time
import zlib
from base64 import b64encode
from contextlib import suppress

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style

# The cells carry the image id as their text color, so it must fit in 24 bits.
_IMAGE_ID = 0x6D6F6C
_IMAGE_COLOR = Color.from_rgb(_IMAGE_ID >> 16, _IMAGE_ID >> 8 & 0xFF, _IMAGE_ID & 0xFF)
_PLACEHOLDER = "\U0010eeee"
_CHUNK_SIZE = 4096
_QUERY_TIMEOUT = 1.0

# Whether images can be passed in shared memory, which is several times faster than
# through the terminal's input. `is_supported` finds out: it fails over ssh, for example.
shared_memory = False

# Asks whether the terminal knows synchronized updates. It answers once it has read all that
# was sent before, and Textual reports that as `TerminalSupportsSynchronizedOutput`.
CONFIRM = "\x1b[?2026$p"

# Combining characters that stand for the numbers 0, 1, 2, ... in a placeholder cell,
# from kitty's rowcolumn-diacritics.txt.
_DIACRITIC_RANGES = """
305 30D-30E 310 312 33D-33F 346 34A-34C 350-352 357 35B 363-36F 483-487 592-595 597-599
59C-5A1 5A8-5A9 5AB-5AC 5AF 5C4 610-617 657-65B 65D-65E 6D6-6DC 6DF-6E2 6E4 6E7-6E8
6EB-6EC 730 732-733 735-736 73A 73D 73F-741 743 745 747 749-74A 7EB-7F1 7F3 816-819
81B-823 825-827 829-82D 951 953-954 F82-F83 F86-F87 135D-135F 17DD 193A 1A17 1A75-1A7C
1B6B 1B6D-1B73 1CD0-1CD2 1CDA-1CDB 1CE0 1DC0-1DC1 1DC3-1DC9 1DCB-1DCC 1DD1-1DE6 1DFE
20D0-20D1 20D4-20D7 20DB-20DC 20E1 20E7 20E9 20F0 2CEF-2CF1 2DE0-2DFF A66F A67C-A67D
A6F0-A6F1 A8E0-A8F1 AAB0 AAB2-AAB3 AAB7-AAB8 AABE-AABF AAC1 FE20-FE26 10A0F 10A38
1D185-1D189 1D1AA-1D1AD 1D242-1D244
"""
_DIACRITICS = [
    chr(code)
    for first, _, last in (part.partition("-") for part in _DIACRITIC_RANGES.split())
    for code in range(int(first, 16), int(last or first, 16) + 1)
]
MAX_ROWS = len(_DIACRITICS)


def _supports_placeholders(reply: str) -> bool:
    """Whether a terminal's version report names one that draws Unicode placeholders."""
    if match := re.search(r"kitty\((\d+)\.(\d+)", reply):
        return (int(match[1]), int(match[2])) >= (0, 28)
    return "ghostty" in reply.lower()


def _ask_terminal(query: str) -> str:
    """Send a query and return the reply."""
    import termios
    import tty
    from select import select

    assert sys.__stdin__ is not None and sys.__stderr__ is not None
    fd = sys.__stdin__.fileno()
    saved = termios.tcgetattr(fd)
    reply = b""
    try:
        tty.setcbreak(fd)
        # Every terminal answers the second query, so its reply marks the end.
        sys.__stderr__.write(f"{query}\x1b[c")
        sys.__stderr__.flush()
        deadline = time.monotonic() + _QUERY_TIMEOUT
        while not re.search(rb"\x1b\[\?[\d;]*c", reply):
            if not select([fd], [], [], max(0.0, deadline - time.monotonic()))[0]:
                break
            reply += os.read(fd, 1024)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    return reply.decode(errors="replace")


def is_supported() -> bool:
    """Ask the terminal whether it can show images. Call before Textual takes it over."""
    global shared_memory
    if sys.__stdin__ is None or sys.__stderr__ is None:
        return False
    if not (sys.__stdin__.isatty() and sys.__stderr__.isatty()) or cell_size() is None:
        return False
    if not _supports_placeholders(_ask_terminal("\x1b[>q")):
        return False

    name = _share(np.zeros(3, dtype=np.uint8))
    query = f"\x1b_Gi=31,s=1,v=1,a=q,t=s,f=24;{b64encode(name.encode()).decode()}\x1b\\"
    shared_memory = "i=31;OK" in _ask_terminal(query)
    with suppress(FileNotFoundError):  # the terminal removes it once it has read it
        _unshare(name)
    return True


def _share(data: np.ndarray) -> str:
    """Copy `data` to shared memory for the terminal, which removes it after reading."""
    from multiprocessing import resource_tracker
    from multiprocessing.shared_memory import SharedMemory

    memory = SharedMemory(create=True, size=data.nbytes)
    np.frombuffer(memory.buf, np.uint8, data.nbytes)[:] = data.reshape(-1)
    memory.close()
    # Otherwise Python would remove it too, and complain that it is gone.
    resource_tracker.unregister(memory._name, "shared_memory")  # type: ignore[attr-defined]
    return memory._name  # type: ignore[attr-defined]


def _unshare(name: str) -> None:
    from _posixshmem import shm_unlink

    shm_unlink(name)


def cell_size() -> tuple[int, int] | None:
    """(width, height) of a terminal cell in pixels, or None if the terminal hides it."""
    try:
        import fcntl
        import struct
        import termios

        assert sys.__stderr__ is not None
        reply = fcntl.ioctl(sys.__stderr__.fileno(), termios.TIOCGWINSZ, bytes(8))
    except (ImportError, OSError):
        return None
    rows, cols, width, height = struct.unpack("HHHH", reply)
    if not (rows and cols and width >= cols and height >= rows):
        return None
    return width // cols, height // rows


def show_image(pixels: np.ndarray, cols: int, rows: int) -> str:
    """Escape codes that make the placeholder cells show `pixels`: (height, width, 3 or 4)."""
    height, width, channels = pixels.shape
    keys = f"a=t,q=2,i={_IMAGE_ID},f={8 * channels},s={width},v={height},"
    if shared_memory:
        data = b64encode(_share(pixels).encode()).decode()
        keys += "t=s,"
    else:
        data = b64encode(zlib.compress(pixels.tobytes(), 1)).decode()
        keys += "o=z,"
    codes = []
    for start in range(0, len(data), _CHUNK_SIZE):
        more = int(start + _CHUNK_SIZE < len(data))
        codes.append(f"\x1b_G{keys}m={more};{data[start : start + _CHUNK_SIZE]}\x1b\\")
        keys = "q=2,"
    # Place it only once all data is there: that is when the terminal redraws the cells.
    codes.append(f"\x1b_Ga=p,U=1,q=2,i={_IMAGE_ID},c={cols},r={rows}\x1b\\")
    # A synchronized update keeps the old image on screen until then.
    return "\x1b[?2026h" + "".join(codes) + "\x1b[?2026l"


def delete_image() -> str:
    """Escape codes that remove the image and free its memory in the terminal."""
    return f"\x1b_Ga=d,d=I,q=2,i={_IMAGE_ID}\x1b\\"


def placeholder_cells(row: int, cols: int, background: Style) -> list[Segment]:
    """The cells that show one row of the image.

    One segment per cell, so that cropping never separates a cell from its position.
    """
    style = background + Style(color=_IMAGE_COLOR)
    prefix = _PLACEHOLDER + _DIACRITICS[row]
    # Past the last diacritic, the terminal counts on from the cell to the left.
    return [
        Segment(prefix + (_DIACRITICS[col] if col < len(_DIACRITICS) else ""), style)
        for col in range(cols)
    ]
