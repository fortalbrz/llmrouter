"""Tests for the shared CLI runner, using real child processes (python -c)."""

from __future__ import annotations

import os
import pathlib
import sys
import time

import pytest

from pyllmrouter._process import CliError, stream_process

PY = sys.executable


def run(code: str, **kwargs):
    kwargs.setdefault("label", "child")
    kwargs.setdefault("timeout", 30)
    return stream_process([PY, "-c", code], **kwargs)


def test_streams_stdout_and_decodes_utf8():
    code = "import sys; sys.stdout.buffer.write('héllo wörld'.encode('utf-8'))"
    assert "".join(run(code)) == "héllo wörld"


def test_prompt_goes_through_stdin_utf8():
    code = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read().upper())"
    assert "".join(run(code, stdin_data="abc")) == "ABC"
    # bytes.upper() only touches ASCII, so a multi-byte character must arrive intact (UTF-8 on the wire)
    assert "".join(run(code, stdin_data="olá")) == "OLá"


def test_stdin_is_the_null_device_when_no_input_is_given():
    code = "import sys; sys.stdout.write(repr(sys.stdin.read()))"
    assert "".join(run(code)) == "''"  # EOF immediately, never hangs


def test_env_and_cwd_are_applied(tmp_path):
    code = "import os, sys; sys.stdout.write(os.environ['LLMR_X'] + '|' + os.getcwd())"
    env = {**os.environ, "LLMR_X": "42"}
    out = "".join(run(code, env=env, cwd=str(tmp_path)))
    assert out.startswith("42|")
    assert pathlib.Path(out.split("|", 1)[1]).samefile(tmp_path)


def test_output_is_incremental():
    code = "import sys,time; sys.stdout.write('a'); sys.stdout.flush(); time.sleep(0.4); sys.stdout.write('b')"
    assert list(run(code)) == ["a", "b"]


def test_nonzero_exit_carries_status_and_stderr_tail():
    with pytest.raises(CliError) as info:
        list(run("import sys; sys.stderr.write('boom ' * 300); sys.exit(7)"))
    assert info.value.returncode == 7
    assert "status 7" in str(info.value)
    assert len(info.value.stderr) <= 500
    assert not info.value.timed_out


def test_timeout_kills_the_process():
    start = time.monotonic()
    with pytest.raises(CliError) as info:
        list(run("import time; time.sleep(30)", timeout=0.5))
    assert info.value.timed_out
    assert info.value.returncode is None
    assert time.monotonic() - start < 10


def test_early_close_kills_the_child_quickly():
    stream = run("import sys,time\nsys.stdout.write('first'); sys.stdout.flush(); time.sleep(30)")
    assert next(stream) == "first"
    start = time.monotonic()
    stream.close()
    assert time.monotonic() - start < 10


def test_child_that_never_reads_a_large_stdin_does_not_break_the_runner():
    # Large input + a child that exits immediately: the closed pipe must not raise a raw OSError.
    with pytest.raises(CliError) as info:
        list(run("import sys; sys.exit(3)", stdin_data="x" * 5_000_000))
    assert info.value.returncode == 3


def test_cli_error_is_an_llm_error():
    from pyllmrouter import LLMError

    assert issubclass(CliError, LLMError)
