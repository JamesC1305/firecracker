# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The report must not compare measurements when kernel identity is unproven."""

import importlib
import subprocess
import tarfile
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "expected_b,observed_b,raw,reason",
    [
        (
            "baseline",
            "baseline.x86_64",
            False,
            "both sides recorded the same host kernel",
        ),
        (
            "candidate",
            "unexpected.x86_64",
            True,
            "expected candidate.x86_64, observed unexpected.x86_64",
        ),
        ("candidate", None, False, "expected candidate.x86_64, observed (missing)"),
    ],
)
def test_unverified_kernel_invalidates_report(
    tmp_path, monkeypatch, expected_b, observed_b, raw, reason
):
    """Check the public verdict with both devtool archives and raw failed-preflight artifacts."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / ".buildkite"))
    report = importlib.import_module("host_kernel_report")
    monkeypatch.chdir(tmp_path)
    plan = {
        "instances": ["m6i.metal"],
        "kernels": [("tag-a", "baseline"), ("tag-b", expected_b)],
        "groups": {"perf": {"jailer": ["perf-jailer-r1"]}},
    }
    annotations = []

    def agent(cmd, **kwargs):
        if cmd[:2] == ["buildkite-agent", "annotate"]:
            annotations.append(kwargs["input"])
        else:
            # Any attempted devtool comparison must fail this test. Only the
            # network transport is replaced; real archive parsing and release
            # checks decide whether the report is usable.
            assert cmd[:3] == ["buildkite-agent", "artifact", "download"]
            a = cmd[-1].endswith("-tag-a")
            source = tmp_path / ("a" if a else "b")
            source.mkdir()
            dest = Path(cmd[4]) / "test_results"
            dest.mkdir()
            observed = "baseline.x86_64" if a else observed_b
            if raw and not a:
                (dest / "host_kernel_release").write_text(
                    observed + "\n", encoding="ascii"
                )
            else:
                (source / "test-report.json").write_text("{}", encoding="ascii")
                if observed:
                    (source / "host_kernel_release").write_text(
                        observed + "\n", encoding="ascii"
                    )
                with tarfile.open(dest / "data.tar.gz", "w:gz") as archive:
                    archive.add(source, arcname=".")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(report.subprocess, "run", agent)
    assert report.summarize(plan) == 1
    summary = annotations[0]
    assert "| m6i.metal | INVALID" in summary
    assert "baseline.x86_64" in summary and (observed_b or "(missing)") in summary
    assert reason in (tmp_path / "host-kernel-reports/m6i.metal-jailer.txt").read_text(
        encoding="utf-8"
    )
