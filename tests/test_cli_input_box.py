import io
import threading
import time
import unittest
from unittest.mock import patch

from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.output import DummyOutput

import cli


class CliInputBoxTests(unittest.TestCase):
    def run_box(self, terminal_input: str) -> str:
        with create_pipe_input() as pipe_input:
            pipe_input.send_text(terminal_input)
            return cli._run_input_box(
                message="Request",
                input_stream=pipe_input,
                output_stream=DummyOutput(),
            )

    def test_enter_submits_input(self) -> None:
        self.assertEqual(self.run_box("analyze this\r"), "analyze this")

    def test_legacy_prompt_toolkit_does_not_receive_show_frame(self) -> None:
        class LegacyPromptSession:
            def __init__(
                self,
                message="",
                *,
                multiline=False,
                wrap_lines=True,
                history=None,
                key_bindings=None,
                style=None,
                bottom_toolbar=None,
                erase_when_done=False,
                input=None,
                output=None,
            ):
                self.received = {
                    "multiline": multiline,
                    "wrap_lines": wrap_lines,
                }

            def prompt(self, _message, *, default="", pre_run=None):
                return "legacy request"

        with patch.object(cli, "PromptSession", LegacyPromptSession):
            self.assertFalse(cli._prompt_session_supports("show_frame"))
            result = cli._run_input_box(
                message="Request",
                input_stream=object(),
                output_stream=DummyOutput(),
            )

        self.assertEqual(result, "legacy request")

    def test_top_level_input_falls_back_when_input_box_api_is_incompatible(self) -> None:
        with (
            patch.object(cli, "input_box_available", return_value=True),
            patch.object(
                cli,
                "_run_input_box",
                side_effect=TypeError("unsupported input-box option"),
            ),
            patch.object(cli, "interactive_available", return_value=False),
            patch("builtins.input", return_value="/status") as fallback,
        ):
            result = cli.read_cli_input_with_lifecycle({"events": []})

        self.assertEqual(result, "/status")
        fallback.assert_called_once()

    def test_shift_enter_inserts_newline_for_supported_terminal_protocols(self) -> None:
        for sequence in (
            "\n",
            "\x1b[13;2u",
            "\x1b[27;2;13~",
            "\x1b[13;2~",
            "\x1b[27;2;13u",
        ):
            with self.subTest(sequence=repr(sequence)):
                self.assertEqual(
                    self.run_box(f"first line{sequence}second line\r"),
                    "first line\nsecond line",
                )

    def test_shift_enter_sequences_pass_through_vt100_parser(self) -> None:
        cli._install_shift_enter_sequences()
        for sequence in (
            "\x1b[13;2u",
            "\x1b[27;2;13~",
            "\x1b[13;2~",
            "\x1b[27;2;13u",
        ):
            with self.subTest(sequence=repr(sequence)):
                keys = []
                parser = Vt100Parser(keys.append)
                parser.feed_and_flush(sequence)
                self.assertEqual(
                    [key.key for key in keys],
                    [cli.Keys.Escape, cli.Keys.ControlM],
                )

    def test_multiline_paste_does_not_submit_early(self) -> None:
        pasted = "\x1b[200~first line\nsecond line\x1b[201~\r"
        self.assertEqual(self.run_box(pasted), "first line\nsecond line")

    def test_nested_boxes_keep_modified_enter_reporting_enabled(self) -> None:
        terminal = io.StringIO()
        cli._MODIFIED_KEY_REPORTING_DEPTH = 0

        cli._begin_modified_key_reporting(terminal)
        cli._begin_modified_key_reporting(terminal)
        cli._end_modified_key_reporting(terminal)
        self.assertNotIn("\x1b[>4m", terminal.getvalue())
        cli._end_modified_key_reporting(terminal)

        self.assertEqual(terminal.getvalue().count("\x1b[>1u"), 1)
        self.assertEqual(terminal.getvalue().count("\x1b[>4;2m"), 1)
        self.assertEqual(terminal.getvalue().count("\x1b[>4m"), 1)
        self.assertEqual(terminal.getvalue().count("\x1b[<u"), 1)

    def test_box_rendering_is_not_captured_as_assistant_output(self) -> None:
        terminal = io.StringIO()
        capture = io.StringIO()
        tee = cli.TurnOutputTee(terminal, capture)
        with create_pipe_input() as pipe_input:
            pipe_input.send_text("request\r")
            with patch.object(cli.sys, "stdout", tee):
                result = cli._run_input_box(
                    message="Request",
                    input_stream=pipe_input,
                )

        self.assertEqual(result, "request")
        self.assertEqual(capture.getvalue(), "")
        self.assertIn("Request", terminal.getvalue())

    def test_prompt_text_uses_box_only_for_free_text_input(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "input_box_available", return_value=True),
            patch.object(cli, "_run_input_box", return_value="more formal") as box,
        ):
            result = cli.prompt_text("Revision note")

        self.assertEqual(result, "more formal")
        box.assert_called_once_with(message="Revision note", default="")

    def test_top_level_input_box_keeps_lifecycle_processing_enabled(self) -> None:
        state = {"events": []}
        with (
            patch.object(cli, "input_box_available", return_value=True),
            patch.object(cli, "_run_input_box", return_value="/status") as box,
        ):
            result = cli.read_cli_input_with_lifecycle(state)

        self.assertEqual(result, "/status")
        box.assert_called_once_with(state=state, message=None, lifecycle=True)

    def test_lifecycle_output_does_not_discard_partially_typed_input(self) -> None:
        state = {"events": []}
        with create_pipe_input() as pipe_input:
            def type_request() -> None:
                pipe_input.send_text("part one")
                time.sleep(0.45)
                pipe_input.send_text(" part two\r")

            producer = threading.Thread(target=type_request)
            producer.start()
            with (
                patch.object(
                    cli,
                    "prepare_cli_lifecycle_updates",
                    side_effect=[True, False, False],
                ),
                patch.object(
                    cli,
                    "process_cli_lifecycle_updates",
                    return_value=True,
                ) as process,
            ):
                result = cli._run_input_box(
                    state=state,
                    lifecycle=True,
                    input_stream=pipe_input,
                    output_stream=DummyOutput(),
                )
            producer.join(timeout=1)

        self.assertEqual(result, "part one part two")
        process.assert_called_once_with(state)


if __name__ == "__main__":
    unittest.main()
