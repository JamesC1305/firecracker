# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify report scheduling when the host-kernel matrix spans uploads."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_report_waits_for_all_test_jobs_across_uploads():
    """The report must resolve all its dependencies in previous upload documents."""
    generator = (
        Path(__file__).resolve().parents[3] / ".buildkite/pipeline_host_kernel_ab.py"
    )
    output = subprocess.check_output(
        [
            sys.executable,
            generator,
            "--instances",
            "m6i.metal",
            "m6g.metal",
            "--perf-groups",
            "jailer",
            "--upload-max-steps",
            "5",
        ],
        env={
            k: v for k, v in os.environ.items() if k not in ("REVISION_A", "REVISION_B")
        },
        text=True,
    )
    uploads = [json.loads(doc)["steps"] for doc in output.split("---\n") if doc]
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
