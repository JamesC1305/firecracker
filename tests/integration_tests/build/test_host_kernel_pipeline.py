# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify suite coverage and report scheduling in the host-kernel pipeline."""

import json
import os
import subprocess
import sys
from pathlib import Path

GENERATOR = (
    Path(__file__).resolve().parents[3] / ".buildkite/pipeline_host_kernel_ab.py"
)


def generate(*args):
    """Run the generator with no binary A/B revision overrides."""
    return subprocess.run(
        [sys.executable, GENERATOR, *args],
        env={
            k: v for k, v in os.environ.items() if k not in ("REVISION_A", "REVISION_B")
        },
        text=True,
        capture_output=True,
        check=False,
    )


def uploads_for(*args):
    """Parse all upload documents, including the one containing the report."""
    result = generate(*args)
    assert result.returncode == 0, result.stderr
    return [json.loads(doc)["steps"] for doc in result.stdout.split("---\n") if doc]


def test_report_waits_for_all_test_jobs_across_uploads():
    """The report must resolve all its dependencies in previous upload documents."""
    uploads = uploads_for(
        "--instances",
        "m6i.metal",
        "m6g.metal",
        "--perf-groups",
        "jailer",
        "--upload-max-steps",
        "5",
    )
    assert all(
        sum(1 + len(s.get("steps", [])) for s in upload) <= 5 for upload in uploads
    )
    assert [s.get("key") for s in uploads[-1]] == ["compare-host-kernels"]
    groups = [step for upload in uploads[:-1] for step in upload]
    build_keys = {
        job["key"]
        for group in groups
        if group["group"] == "build"
        for job in group["steps"]
    }
    test_keys = set()
    for group in groups:
        for job in group["steps"]:
            if job["key"] in build_keys:
                assert job["depends_on"] == []
            else:
                # Explicitly empty for PR build tests; ordinary test jobs can
                # start as soon as their architecture's compiler finishes.
                deps = job["depends_on"]
                if group["group"] == "functional-build-r1":
                    assert deps == []
                else:
                    assert len(deps) == 1 and deps[0] in build_keys
                test_keys.add(job["key"])
    report = uploads[-1][0]
    assert {
        edge["step"] for edge in report["depends_on"] if edge["allow_failure"]
    } == test_keys


def test_no_block_runs_independently():
    """Optional PR outcomes must run on both kernels with their own report entry."""
    (steps,) = uploads_for("--instances", "m6i.metal", "--suites", "no-block")
    build, optional, report = steps
    plan = json.loads(report["env"]["HOST_KERNEL_MATRIX"])
    assert plan["groups"] == {"no-block": {"no-block": [optional["key"]]}}
    assert {job["agents"]["kv"] for job in optional["steps"]} == {
        kernel for kernel, _ in plan["kernels"]
    }
    build_keys = {job["key"] for job in build["steps"]}
    for job in optional["steps"]:
        assert len(job["depends_on"]) == 1 and job["depends_on"][0] in build_keys
        assert job["timeout_in_minutes"] == 45 and job["priority"] == 2
        assert job["agents"]["ag"] == 1 and job["agents"]["queue"] == "jxcurtis"
        assert job["command"][-1] == (
            "./tools/devtool -y test --no-build --performance -c 1-10 -m 0 -- "
            "integration_tests/ -m no_block_pr --log-cli-level=INFO"
        )


def test_suite_selection_preserves_older_scopes():
    """Omitted suites must not require jobs or artifacts for the report."""
    for flags, expected in (
        ([], {"functional", "no-block", "perf"}),
        (["--suites", "functional", "perf"], {"functional", "perf"}),
        (["--no-functional"], {"perf"}),
        (["--no-perf"], {"functional", "no-block"}),
    ):
        (steps,) = uploads_for(
            "--instances", "m6i.metal", "--perf-groups", "jailer", *flags
        )
        plan = json.loads(steps[-1]["env"]["HOST_KERNEL_MATRIX"])
        assert set(plan["groups"]) == expected
        assert {
            key
            for by_name in plan["groups"].values()
            for keys in by_name.values()
            for key in keys
        } == {group["key"] for group in steps[1:-1]}


def test_conflicting_suite_flags_are_rejected():
    """An ambiguous matrix request must not silently discard a suite."""
    for flag, other in (
        ("--suites", "--no-functional"),
        ("--suites", "--no-perf"),
        ("--no-functional", "--no-perf"),
    ):
        args = [flag, "no-block", other] if flag == "--suites" else [flag, other]
        result = generate(*args)
        assert result.returncode == 2
        assert (
            flag in result.stderr
            and other in result.stderr
            and "not allowed" in result.stderr
        )
