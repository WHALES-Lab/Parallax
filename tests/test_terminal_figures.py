import base64
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cli import TurnOutputTee
from core.terminal_figures import PNG_SIGNATURE, append_terminal_figure, figure_png


class TerminalBuffer(io.StringIO):
    def isatty(self):
        return True


class TerminalFigureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.svg = Path(self.temp.name) / "comparison.svg"
        self.svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="160">'
            '<rect width="320" height="160" fill="white"/>'
            '<rect x="20" y="30" width="180" height="20" fill="#2f6b5f"/>'
            '<rect x="20" y="60" width="120" height="20" fill="#d97706"/>'
            '</svg>', encoding="utf-8",
        )

    def test_real_png_is_appended_and_excluded_from_transcript(self):
        for program in ("vscode", "iTerm.app"):
            with self.subTest(program=program):
                terminal, capture = TerminalBuffer(), io.StringIO()
                terminal.write("Analysis before figure\n")
                result = append_terminal_figure(
                    self.svg, stream=TurnOutputTee(terminal, capture),
                    environment={"TERM_PROGRAM": program},
                )
                terminal.write("Next prompt\n")
                self.assertEqual(result["status"], "sent")
                text = terminal.getvalue()
                self.assertTrue(text.startswith("Analysis before figure\n\nComparison figure\n"))
                self.assertTrue(text.endswith("\x07\nNext prompt\n"))
                self.assertNotIn("\x1b[2J", text)
                header, payload = text.split("\x1b]1337;File=", 1)[1].split(":", 1)
                png = base64.b64decode(payload.split("\x07", 1)[0], validate=True)
                self.assertTrue(png.startswith(PNG_SIGNATURE))
                self.assertEqual(png, Path(result["path"]).read_bytes())
                self.assertIn(f"size={len(png)};inline=1;width=100%;height=auto", header)
                self.assertEqual(capture.getvalue(), "\nComparison figure\n")

    def test_unsupported_outputs_skip_rendering(self):
        cases = [
            (TerminalBuffer(), {"TERM_PROGRAM": "Apple_Terminal"}),
            (io.StringIO(), {"TERM_PROGRAM": "iTerm.app"}),
            (TurnOutputTee(io.StringIO(), io.StringIO()), {"TERM_PROGRAM": "iTerm.app"}),
            (TerminalBuffer(), {"TERM_PROGRAM": "iTerm.app", "TMUX": "/tmp/tmux"}),
            (TerminalBuffer(), {"TERM_PROGRAM": "iTerm.app", "STY": "screen"}),
            (io.StringIO(), {"TERM_PROGRAM": "vscode"}),
            (TurnOutputTee(io.StringIO(), io.StringIO()), {"TERM_PROGRAM": "vscode"}),
            (TerminalBuffer(), {"TERM_PROGRAM": "vscode", "TMUX": "/tmp/tmux"}),
            (TerminalBuffer(), {"TERM_PROGRAM": "vscode", "STY": "screen"}),
        ]
        for stream, environment in cases:
            with self.subTest(environment=environment), patch("core.terminal_figures.figure_png") as render:
                result = append_terminal_figure(self.svg, stream=stream, environment=environment)
                self.assertEqual(result["status"], "skipped")
                render.assert_not_called()

    def test_renderer_failure_preserves_text_fallback(self):
        for error in (ImportError("resvg_py unavailable"), ValueError("Invalid SVG"), OSError("Read failed")):
            with self.subTest(error=error), patch("core.terminal_figures.figure_png", side_effect=error):
                terminal = TerminalBuffer()
                result = append_terminal_figure(self.svg, stream=terminal, environment={"TERM_PROGRAM": "vscode"})
                self.assertEqual(result, {"status": "failed", "reason": str(error)})
                self.assertEqual(terminal.getvalue(), "")

    def test_invalid_or_oversized_svg_does_not_emit_protocol(self):
        for svg in ('<svg', '<svg width="100000" height="100000"/>'):
            self.svg.write_text(svg, encoding="utf-8")
            terminal = TerminalBuffer()
            result = append_terminal_figure(self.svg, stream=terminal, environment={"TERM_PROGRAM": "vscode"})
            self.assertEqual(result["status"], "failed")
            self.assertEqual(terminal.getvalue(), "")
            self.assertFalse(self.svg.with_suffix(".png").exists())

    def test_existing_png_is_forwarded_without_rasterizing(self):
        path, data = figure_png(self.svg)
        with patch("resvg_py.svg_to_bytes") as render:
            self.assertEqual(figure_png(path), (path, data))
            render.assert_not_called()


if __name__ == "__main__":
    unittest.main()
