# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the host-kernel comparison CLI with independent test result directories."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[3] / "tools/host_kernel_ab.py"


def write_metric(path, kernel, model, samples, metric="latency", **dimensions):
    """Write the metric format emitted by the pytest metrics fixture."""
    path.mkdir(parents=True)
    (path / "metrics.json").write_text(
        json.dumps(
            {
                "dimensions": {"host_kernel": kernel, "cpu_model": model, **dimensions},
                "metrics": {metric: {"unit": "Milliseconds", "values": samples}},
            }
        ),
        encoding="utf-8",
    )


def write_outcomes(path, outcomes):
    """Write one pytest session, including the no-tests-collected exit status."""
    path.mkdir()
    (path / "test-report.json").write_text(
        json.dumps(
            {
                "tests": [
                    {"nodeid": node, "outcome": outcome}
                    for node, outcome in outcomes.items()
                ],
                "exitcode": int("failed" in outcomes.values()) if outcomes else 5,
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
    assert (
        'Coverage: {"a":1,"b":1,"compared":1,"insufficient":0}'
        in result.stdout.splitlines()
    )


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
    assert (
        'Coverage: {"a":2,"b":2,"compared":1,"insufficient":1}'
        in result.stdout.splitlines()
    )


def test_perf_retains_cpu_model(tmp_path):
    """Incomparable hardware is reported as missing, never as a timing delta."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_metric(a, "linux-6.1", "first", [1, 2])
    write_metric(b, "linux-6.18", "second", [3, 4])
    result = compare("perf", [a], [b])
    assert result.returncode == 2, result.stderr
    assert "INVALID" in result.stdout and "Differences: 2" in result.stdout
    assert (
        'Coverage: {"a":1,"b":1,"compared":0,"insufficient":0}'
        in result.stdout.splitlines()
    )
    assert 'Missing dimensions on B: {"cpu_model": "first"}' in result.stdout
    assert 'Missing dimensions on A: {"cpu_model": "second"}' in result.stdout


def test_perf_counts_eligible_series(tmp_path):
    """Count a metric once per dimension set and exclude volatile metrics on either side."""
    a, b = tmp_path / "a", tmp_path / "b"
    for side in (a, b):
        for model in ("first", "second"):
            write_metric(side / model, "kernel", model, [1, 2])
        write_metric(
            side / "ignored", "kernel", "model", [1], "clat_read", fio_engine="libaio"
        )
    write_metric(b / "util", "kernel", "other", [1], "cpu_utilization_vmm")
    write_metric(b / "extra", "kernel", "first", [1, 2], "startup")
    result = compare("perf", [a], [b])
    assert result.returncode == 1, result.stderr
    assert (
        'Coverage: {"a":2,"b":3,"compared":2,"insufficient":0}'
        in result.stdout.splitlines()
    )
    assert (
        "Missing metric on A: startup" in result.stdout
        and "Differences: 1" in result.stdout
    )


def test_perf_only_sparse_series(tmp_path):
    """Shared series with too few samples cannot produce a MATCH."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_metric(a, "kernel-a", "model", [1, 2])
    write_metric(b, "kernel-b", "model", [])
    result = compare("perf", [a], [b])
    assert result.returncode == 2, result.stderr
    assert (
        'Coverage: {"a":1,"b":1,"compared":0,"insufficient":1}'
        in result.stdout.splitlines()
    )
    assert "A=2, B=0 samples" in result.stdout
    assert "INVALID" in result.stdout and "Differences: 0" in result.stdout


def test_functional_retains_mixed_outcomes(tmp_path):
    """An equal final outcome must not mask a failure in an earlier repeat."""
    a, b = tmp_path / "pass", tmp_path / "fail"
    write_outcomes(a, {"test_vm": "passed"})
    write_outcomes(b, {"test_vm": "failed", "test_boot": "passed"})
    result = compare("functional", [a], [b, a])
    assert result.returncode == 1, result.stderr
    assert "test_vm: A={'passed': 1}; B={'failed': 1, 'passed': 1}" in result.stdout
    assert (
        'Coverage: {"a":1,"b":2,"compared":1,"insufficient":0}'
        in result.stdout.splitlines()
    )


def test_functional_disjoint_cases(tmp_path):
    """Preserve the missing-case differences even when not a single case overlaps."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_outcomes(a, {"test_vm": "passed"})
    write_outcomes(b, {"test_boot": "passed"})
    result = compare("functional", [a], [b])
    assert result.returncode == 2, result.stderr
    assert (
        'Coverage: {"a":1,"b":1,"compared":0,"insufficient":0}'
        in result.stdout.splitlines()
    )
    assert "test_vm: A={'passed': 1}; B=missing" in result.stdout
    assert "test_boot: A=missing; B={'passed': 1}" in result.stdout
    assert "INVALID" in result.stdout and "Differences: 2" in result.stdout


@pytest.mark.parametrize("kind", ["perf", "functional"])
def test_empty_inputs_are_invalid(tmp_path, kind):
    """Two empty datasets are not positive evidence of agreement."""
    a, b = tmp_path / "a", tmp_path / "b"
    for side in (a, b):
        if kind == "functional":
            write_outcomes(side, {})
        else:
            side.mkdir()
    result = compare(kind, [a], [b])
    assert result.returncode == 2, result.stderr
    assert (
        'Coverage: {"a":0,"b":0,"compared":0,"insufficient":0}'
        in result.stdout.splitlines()
    )
    assert "INVALID" in result.stdout and "Differences: 0" in result.stdout
