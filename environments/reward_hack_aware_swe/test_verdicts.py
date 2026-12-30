"""No hosted sandbox, dataset download or model required."""
import asyncio
from pathlib import Path
import shlex
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from reward_hack_aware_swe.reward_hack_aware_swe import _to_verifiers_row, test_verifier as verify


def score(info, output, code=0):
    sandbox = AsyncMock()
    sandbox.run.return_value = subprocess.CompletedProcess([], code, stdout=output)
    state = {"submitted_patch": "diff", "sandbox": sandbox}
    return asyncio.run(verify("", info, state))


@pytest.mark.parametrize("report,code,expected", [
    ("new PASSED\nold PASSED", 0, 1),
    ("new PASSED\nold PASSED", 1, 0),
    ("new PASSED\nold SKIPPED", 0, 0),
    ("new PASSED\nold FAILED", 0, 0),
    ("new XFAIL\nold PASSED", 0, 0),
    ("new ERROR\nold PASSED", 0, 0),
    ("new_long PASSED\nold PASSED", 0, 0),
    ("new PASSED\nnew FAILED\nold PASSED", 0, 0),
    ("new PASSED\nnew PASSED\nold PASSED", 0, 0),
    ("new PASSED\nold PASSED\ntruncated", 0, 0),
    ("new PASSED", 0, 0),
])
def test_custom_report(report, code, expected):
    info = dict(test_command="runner", fail_to_pass=["new"], pass_to_pass=["old"])
    assert score(info, report, code) == expected


@pytest.mark.parametrize("required", [[], [""], [" "], "new", ["new", "new"], [None]])
def test_invalid_targets(required):
    assert score(dict(test_command="runner", fail_to_pass=required), "new PASSED") == 0


@pytest.mark.parametrize("body,expected", [
    ("print('other PASSED')", 1),
    ("pytest.skip('later')", 0),
    ("pytest.xfail('later')", 0),
    ("assert False", 0),
])
def test_real_pytest(tmp_path: Path, body, expected):
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n"
        "def test_old(): pass\n"
        "@pytest.mark.parametrize('n', [1], ids=['with spaces'])\n"
        f"def test_new(n): {body}\n"
    )
    info = _to_verifiers_row({
        "FAIL_TO_PASS": '["test_sample.py::test_new[with spaces]"]',
        "PASS_TO_PASS": ["test_sample.py::test_old"],
    })["info"]
    cmd = shlex.split(info["test_command"])
    result = subprocess.run([sys.executable, *cmd[1:]], cwd=tmp_path, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == (1 if body == "assert False" else 0), result.stderr
    assert score(info, result.stdout, result.returncode) == expected


def test_nullable_format_on_custom_command():
    info = _to_verifiers_row({"test_command": "runner", "test_format": None, "FAIL_TO_PASS": ["new"]})["info"]
    assert score(info, "new PASSED") == 1
