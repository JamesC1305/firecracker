# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The report must not compare measurements when kernel identity is unproven."""

import importlib
import json
import shlex
import subprocess
import sys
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


@pytest.mark.parametrize(
    "b_node,verdict,shared", [("first", "MATCH", 1), ("other", "INVALID", 0)]
)
def test_replay_counts_no_block_outcomes(
    tmp_path, monkeypatch, b_node, verdict, shared
):
    """A local replay counts final attempts, rejects zero overlap and never annotates CI."""
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / ".buildkite"))
    report = importlib.import_module("host_kernel_report")
    monkeypatch.chdir(tmp_path)
    plan = {
        "instances": ["m6i.metal"],
        "kernels": [("a", "A"), ("b", "B")],
        "groups": {"no-block": {"no-block": ["optional-r1"]}},
    }
    jobs = []
    objects = {}
    prefix = "s3://bucket/pipeline/42"
    for tag, node in (("a", "first"), ("b", b_node)):
        key = f"optional-r1-m6i_metal-{tag}"
        jobs.extend(
            [
                {
                    "step_key": key,
                    "name": "optional",
                    "id": f"old-{tag}",
                    "retried": True,
                },
                {"step_key": key, "name": "optional", "id": tag, "retried": False},
            ]
        )
        src = tmp_path / tag
        src.mkdir()
        (src / "host_kernel_release").write_text(
            tag.upper() + ".x86_64\n", encoding="ascii"
        )
        (src / "test-report.json").write_text(
            json.dumps(
                {"tests": [{"nodeid": node, "outcome": "passed"}], "exitcode": 0}
            ),
            encoding="utf-8",
        )
        objects[f"{prefix}/optional-{tag}/test_results/"] = src
    real_run = subprocess.run

    def local_run(cmd, **kwargs):
        if cmd[:3] == ["aws", "s3", "cp"]:
            dest = Path(cmd[4])
            dest.mkdir()
            with tarfile.open(dest / "data.tar.gz", "w:gz") as archive:
                archive.add(objects[cmd[3]], arcname=".")
            return subprocess.CompletedProcess(cmd, 0)
        assert cmd[:3] == ["./tools/devtool", "-y", "sh"]
        # Already inside the test environment: run the actual comparator rather
        # than starting a second container, preserving its output and status.
        _, tool, *args = shlex.split(cmd[3])
        return real_run(
            [sys.executable, repo / tool, *args], check=kwargs.pop("check"), **kwargs
        )

    monkeypatch.setattr(report.subprocess, "run", local_run)
    fetch = report.s3_fetcher(prefix, {"number": 42, "state": "passed", "jobs": jobs})
    out = tmp_path / "report"
    assert report.summarize(plan, out, fetch=fetch, annotate=False) == (
        verdict != "MATCH"
    )
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert f"| m6i.metal | {verdict}" in summary
    assert f"tests: A 1, B 1, intersection {shared}" in summary
