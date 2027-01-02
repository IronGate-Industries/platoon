"""CLI startup and console diagnostics tests. SPDX-License-Identifier: GPL-3.0-or-later."""

import sys

from platoon.cli import _console_diagnostics, build_parser


def test_console_diagnostics_reports_each_standard_stream(capsys):
    _console_diagnostics("unit-test stage")
    output = capsys.readouterr().out
    assert "[console-diagnostic] unit-test stage" in output
    assert "stdin:" in output
    assert "stdout:" in output
    assert "stderr:" in output


def test_console_diagnostics_does_not_mutate_standard_streams():
    streams = (sys.stdin, sys.stdout, sys.stderr)
    _console_diagnostics("non-mutating test")
    assert (sys.stdin, sys.stdout, sys.stderr) == streams


def test_diagnose_console_flag_is_opt_in():
    assert build_parser().parse_args([]).diagnose_console is False
    assert build_parser().parse_args(["--diagnose-console"]).diagnose_console is True
