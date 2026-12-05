#!/usr/bin/env python3
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the same Firecracker build and test suites on two personal CI host kernels."""

import argparse
import json
import os
import re
import shlex

from common import DEFAULT_INSTANCES, BKPipeline, overlay_dict
from host_kernel_cmdline import CMDLINE_FILE, add_cmdline_args, cmdline_policy
from host_kernel_report import RELEASE_FILE, full_release, step_key
from perf_suites import add_perf_suites, perf_test
from pr_suites import (
    DEFAULT_PRIORITY,
    NO_BLOCK_DEFAULTS,
    add_no_block_suite,
    add_pr_suites,
)

QUEUE = {"queue": "jxcurtis"}
SUITES = ("functional", "no-block", "perf")


UPLOAD_STEP_LIMIT = 500


class KernelPipeline(BKPipeline):
    """Use shared builds and test commands without exposing binary A/B options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(
        platforms=[],
        enclave_instances=[],
        binary_dir=None,
        artifacts=None,
        step_param={},
        parallelism=1,
        max_jobs=None,
    )
    parser.add_argument("--kernel-a", default="linux_6.18")
    parser.add_argument("--kernel-b", default="rpm_6.18.65")
    parser.add_argument(
        "--expect-release-a",
        default="6.18.62-127.179.amzn2023",
        help="expected uname -r without the architecture suffix on A",
    )
    parser.add_argument(
        "--expect-release-b",
        default="6.18.65-132.193.amzn2023",
        help="expected uname -r without the architecture suffix on B",
    )
    add_cmdline_args(parser)
    parser.add_argument("--os", default="al2023")
    parser.add_argument(
        "--instances", nargs="+", choices=DEFAULT_INSTANCES, default=DEFAULT_INSTANCES
    )
    parser.add_argument(
        "--perf-groups", nargs="+", choices=perf_test, default=list(perf_test)
    )
    parser.add_argument("--perf-repeats", type=int, default=1)
    parser.add_argument(
        "--upload-max-steps",
        metavar="N",
        type=int,
        default=UPLOAD_STEP_LIMIT,
        help="maximum steps per upload, including group headers (up to 500; must fit each whole group)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--suites",
        nargs="+",
        choices=SUITES,
        default=SUITES,
        help="suites to run (default: all)",
    )
    selection.add_argument(
        "--no-functional",
        action="store_true",
        help="exclude both functional and no-block PR tests",
    )
    selection.add_argument(
        "--no-perf", action="store_true", help="exclude nightly performance tests"
    )


def add_matrix(pipeline, kind, repeats, releases, policies):
    """Key the groups and jobs identically for both execution and reporting."""
    groups = {}
    for repeat in range(1, repeats + 1):
        start = len(pipeline.steps)
        if kind == "functional":
            # Never select based on the branch diff. This includes the PR build,
            # VFIO and PR-blocking performance-file tests, not just functional/.
            add_pr_suites(pipeline)
        elif kind == "no-block":
            add_no_block_suite(pipeline)
        else:
            add_perf_suites(pipeline, pipeline.args.perf_groups)
        new = pipeline.steps[start:]
        del pipeline.steps[start:]
        for group in new:
            if not group["steps"]:  # no enclave hosts in the KVM kernel fleets
                continue
            key = f"{kind}-{group['group']}-r{repeat}"
            comparison = group["group"] if kind == "perf" else kind
            groups.setdefault(comparison, []).append(key)
            group.update(group=key, key=key)
            for job in group["steps"]:
                agent = job["agents"]
                job["key"] = step_key(key, agent["instance"], agent["kv"])
                release = full_release(releases[agent["kv"]], agent["instance"])
                marker = f"test_results/{RELEASE_FILE}"
                preflight = [
                    f"mkdir -p test_results && uname -r | tee {marker}",
                    f"cat /proc/cmdline > test_results/{CMDLINE_FILE}",
                    f"grep -Fxq -- '{release}' {marker} || {{ echo 'Expected host kernel {release}' >&2; exit 1; }}",
                ]
                policy = policies.get(agent["kv"])
                if policy:
                    # Buildkite interpolates $ even inside shell quotes at upload.
                    quoted = shlex.quote(json.dumps(policy)).replace("$", "$$")
                    preflight.append(
                        f"python3 .buildkite/host_kernel_cmdline.py {quoted}"
                    )
                job["command"][:0] = preflight
            pipeline.steps.append(group)
    return groups


def emit(steps, max_steps):
    """Stream whole groups as JSON/YAML documents below Buildkite's upload limit."""
    chunks = [[]]
    size = 0
    for step in steps:
        cost = 1 + len(step.get("steps", []))
        if cost > max_steps:
            KernelPipeline.parser.error(
                f"--upload-max-steps {max_steps} cannot fit group {step['group']} ({cost} steps)"
            )
        if size + cost > max_steps:
            chunks.append([])
            size = 0
        chunks[-1].append(step)
        size += cost
    for chunk in chunks:
        if len(chunks) > 1:
            # Agent >= 3.104 reads multi-document YAML from stdin (JSON is a
            # subset). A JSON array is NOT a pipeline for plain `pipeline upload`.
            print("---")
        print(json.dumps({"steps": chunk}, indent=2))


def main():
    """Generate only KVM metal jobs; the treatment does not vary enclave AMIs."""
    if os.environ.get("REVISION_A") or os.environ.get("REVISION_B"):
        KernelPipeline.parser.error(
            "host-kernel comparisons use a single Firecracker revision"
        )
    pipeline = KernelPipeline(
        priority=DEFAULT_PRIORITY, agents=QUEUE, timeout_in_minutes=45
    )
    args = pipeline.args
    if not 1 <= args.upload_max_steps <= UPLOAD_STEP_LIMIT:
        pipeline.parser.error(
            f"--upload-max-steps must be between 1 and {UPLOAD_STEP_LIMIT}"
        )
    kernels = [args.kernel_a, args.kernel_b]
    releases = dict(zip(kernels, [args.expect_release_a, args.expect_release_b]))
    if any(
        not re.fullmatch(r"[a-zA-Z0-9_.+-]+", release) for release in releases.values()
    ):
        pipeline.parser.error(
            "expected releases must be kernel release strings without an architecture suffix"
        )
    if any(not re.fullmatch(r"[\w.-]+", tag, re.ASCII) for tag in [*kernels, args.os]):
        pipeline.parser.error(
            "OS and kernel tags must contain only letters, numbers, dots, underscores or hyphens"
        )
    if kernels[0].replace(".", "_") == kernels[1].replace(".", "_"):
        pipeline.parser.error("kernels must have distinct Buildkite keys")
    if len(set(args.instances)) != len(args.instances) or len(
        set(args.perf_groups)
    ) != len(args.perf_groups):
        pipeline.parser.error("duplicate instances or perf groups")
    suites = set(args.suites)
    if len(suites) != len(args.suites):
        pipeline.parser.error("duplicate names in --suites")
    if args.no_functional:
        suites -= {"functional", "no-block"}
    if args.no_perf:
        suites.remove("perf")
    if args.perf_repeats < 1:
        pipeline.parser.error("--perf-repeats must be at least 1")
    pipeline.per_instance["platforms"] = [(args.os, k) for k in kernels]
    policies = {
        tag: cmdline_policy(args, side) for tag, side in zip(kernels, ("a", "b"))
    }
    policies = {tag: policy for tag, policy in policies.items() if policy}
    groups = {}
    if "functional" in suites:
        groups["functional"] = add_matrix(pipeline, "functional", 1, releases, policies)
    if "no-block" in suites:
        pipeline.per_instance = overlay_dict(pipeline.per_instance, NO_BLOCK_DEFAULTS)
        groups["no-block"] = add_matrix(pipeline, "no-block", 1, releases, policies)
    if "perf" in suites:
        # Nightly priorities, host exclusivity, failure dumps, and timeouts.
        del pipeline.per_instance["timeout_in_minutes"]
        pipeline.per_instance.update(
            priority=2, agents={**QUEUE, "ag": 1}, env={"FC_TEST_DUMP_ON_FAILURE": "1"}
        )
        groups["perf"] = add_matrix(
            pipeline, "perf", args.perf_repeats, releases, policies
        )
    # Later uploads may appear before earlier ones. Do not infer dependencies
    # from presentation order, even for roots (compilers and PR build tests).
    report_dependencies = []
    for group in pipeline.steps:
        for job in group["steps"]:
            job.setdefault("depends_on", [])
            if group["group"] != "build":
                report_dependencies.append({"step": job["key"], "allow_failure": True})
    pipeline.steps.append(
        {
            "label": "Compare host kernels",
            "key": "compare-host-kernels",
            "depends_on": report_dependencies,
            "command": "python3 .buildkite/host_kernel_report.py",
            "agents": {
                **QUEUE,
                "instance": args.instances[0],
                "os": args.os,
                "kv": args.kernel_a,
            },
            "timeout_in_minutes": 240,
            "env": {
                "HOST_KERNEL_MATRIX": json.dumps(
                    {
                        "instances": args.instances,
                        "kernels": list(releases.items()),
                        "groups": groups,
                        **({"cmdline": policies} if policies else {}),
                    }
                ).replace("$", "$$")
            },
            "artifact_paths": ["host-kernel-reports/*"],
        }
    )
    emit(pipeline.steps, args.upload_max_steps)


if __name__ == "__main__":
    main()
