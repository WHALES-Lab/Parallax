"""Append figures to VS Code and iTerm2 using iTerm's inline image protocol.

https://iterm2.com/documentation-images.html
https://github.com/xtermjs/xterm.js/tree/master/addons/addon-image
"""

from __future__ import annotations

import base64
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, Mapping
import xml.etree.ElementTree as ET


MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def figure_terminal(stream: Any, environment: Mapping[str, str]) -> Any | None:
    """Return the actual terminal, bypassing text-only transcript wrappers."""
    if environment.get("TERM_PROGRAM", "").casefold() not in {"vscode", "iterm.app"}:
        return None
    if environment.get("TMUX") or environment.get("STY"):
        return None
    while getattr(stream, "terminal", None) is not None:
        stream = stream.terminal
    return stream if getattr(stream, "isatty", lambda: False)() else None


def figure_png(path: Path) -> tuple[Path, bytes]:
    """Rasterize a generated SVG, or validate an existing PNG for terminal use."""
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("Figure exceeds the inline image size limit.")
    if path.suffix.casefold() == ".svg":
        from resvg_py import svg_to_bytes

        svg = path.read_text(encoding="utf-8")
        root = ET.fromstring(svg)
        view_box = root.get("viewBox", "").replace(",", " ").split()
        if len(view_box) == 4:
            width, height = float(view_box[2]), float(view_box[3])
        else:
            width = float(root.get("width", "0").removesuffix("px"))
            height = float(root.get("height", "0").removesuffix("px"))
        if not all(math.isfinite(value) and value > 0 for value in (width, height)):
            raise ValueError("Figure needs valid dimensions.")
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError("Figure is too large for an inline preview.")
        data = svg_to_bytes(svg_string=svg, background="#ffffff")
        png_path = path.with_suffix(".png")
    elif path.suffix.casefold() == ".png":
        data = path.read_bytes()
        png_path = path
    else:
        raise ValueError("Inline figures must be SVG or PNG.")
    if not data.startswith(PNG_SIGNATURE) or len(data) < 24:
        raise ValueError("Figure could not be converted to PNG.")
    width, height = struct.unpack(">II", data[16:24])
    if not width or not height or width * height > MAX_IMAGE_PIXELS or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Figure exceeds the inline image size limit.")
    if png_path != path:
        png_path.write_bytes(data)
    return png_path, data


def append_terminal_figure(
    path: str | Path,
    *,
    stream: Any = None,
    environment: Mapping[str, str] | None = None,
    title: str = "Comparison figure",
) -> dict[str, str]:
    """Emit on a VS Code or iTerm2 TTY; other outputs keep the file fallback.

    'sent' means the terminal received the protocol, not a rendering
    acknowledgment. VS Code must enable terminal.integrated.enableImages.
    """
    stream = sys.stdout if stream is None else stream
    environment = os.environ if environment is None else environment
    terminal = figure_terminal(stream, environment)
    if terminal is None:
        return {"status": "skipped", "reason": "Inline images require a direct VS Code or iTerm2 terminal."}
    try:
        png_path, data = figure_png(Path(path))
        encoded_name = base64.b64encode(png_path.name.encode("utf-8")).decode("ascii")
        encoded_image = base64.b64encode(data).decode("ascii")
        sequence = (
            "\x1b]1337;File="
            f"name={encoded_name};size={len(data)};inline=1;"
            f"width=100%;height=auto;preserveAspectRatio=1:{encoded_image}\x07\n"
        )
        stream.write(f"\n{title}\n")
        stream.flush()
        # Binary graphics belong only in the terminal, never in chat transcripts.
        terminal.write(sequence)
        terminal.flush()
    except (ImportError, OSError, ValueError, ET.ParseError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "sent", "path": str(png_path)}
