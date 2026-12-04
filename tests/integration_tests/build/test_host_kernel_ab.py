# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the host-kernel comparison CLI with independent test result directories."""

import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[3] / "tools/host_kernel_ab.py"


def write_metric(path, kernel, model, samples, metric="latency"):
    """Write the metric format emitted by the pytest metrics fixture."""
    path.mkdir(parents=True)
    (path / "metrics.json").write_text(
        json.dumps(
            {
                "dimensions": {"host_kernel": kernel, "cpu_model": model},
                "metrics": {metric: {"unit": "Milliseconds", "values": samples}},
            }
        ),
        encoding="utf-8",
    )


def compare(kind, a, b):
    """Run the user-facing command and capture its verdict."""
    return subprocess.run(
        [sys.executable, TOOL, kind, "--a", *a, "--b", *b],
        capture_output=True,
        text=True,
        check=False,
    )


def test_perf_pools_repeats_across_kernel_lines(tmp_path):
    """A change confined to an earlier run must survive overlapping later files."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_metric(a / "first", "linux-6.1", "model", [100] * 32)
    write_metric(a / "second", "linux-6.1", "model", [100, 100])
    write_metric(b / "first", "linux-6.18", "model", [120] * 32)
    write_metric(b / "second", "linux-6.18", "model", [100, 100])
    result = compare("perf", [a], [b / "first", b / "second"])
    assert result.returncode == 1, result.stderr
    assert "latency" in result.stdout and "Differences: 1" in result.stdout
    assert "Missing" not in result.stdout


def test_partial_metric_retains_other_verdicts(tmp_path):
    """One sample is inconclusive, not a change or a reason to lose other metrics."""
    a, b = tmp_path / "a", tmp_path / "b"
    for side, value, sparse in ((a, 100, [4, 5]), (b, 120, [4])):
        write_metric(side / "complete", "linux-6.18", "model", [value] * 10)
        write_metric(side / "partial", "linux-6.18", "model", sparse, "startup")
    result = compare("perf", [a], [b])
    assert result.returncode == 2, result.stderr
    assert "Insufficient data for startup" in result.stdout
    assert "A=2, B=1 samples" in result.stdout
    assert "latency" in result.stdout and "Differences: 1" in result.stdout


def test_perf_retains_cpu_model(tmp_path):
    """Incomparable hardware is reported as missing, never as a timing delta."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_metric(a, "linux-6.1", "first", [1, 2])
    write_metric(b, "linux-6.18", "second", [3, 4])
    result = compare("perf", [a], [b])
    assert result.returncode == 1, result.stderr
    assert 'Missing dimensions on B: {"cpu_model": "first"}' in result.stdout
    assert 'Missing dimensions on A: {"cpu_model": "second"}' in result.stdout


def test_functional_retains_mixed_outcomes(tmp_path):
    """An equal final outcome must not mask a failure in an earlier repeat."""
    a, b = tmp_path / "pass", tmp_path / "fail"
    for path, outcome in [(a, "passed"), (b, "failed")]:
        path.mkdir()
        (path / "test-report.json").write_text(
            json.dumps(
                {
                    "tests": [{"nodeid": "test_vm", "outcome": outcome}],
                    "exitcode": int(path == b),
                }
            ),
            encoding="utf-8",
        )
    result = compare("functional", [a], [b, a])
    assert result.returncode == 1, result.stderr
    assert "test_vm: A={'passed': 1}; B={'failed': 1, 'passed': 1}" in result.stdout
