#!/usr/bin/env python3
# Copyright 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate Buildkite performance pipelines dynamically"""

# pylint: disable=invalid-name

import os

from common import BKPipeline
from perf_suites import add_perf_suites, perf_test

REVISION_A = os.environ.get("REVISION_A")
REVISION_B = os.environ.get("REVISION_B")
REVISION_A_ARTIFACTS = os.environ.get("REVISION_A_ARTIFACTS")
REVISION_B_ARTIFACTS = os.environ.get("REVISION_B_ARTIFACTS")

# Either both are specified or neither. Only doing either is a bug. If you want to
# run performance tests _on_ a specific commit, specify neither and put your commit
# into buildkite's "commit" field.
assert (REVISION_A and REVISION_B) or (not REVISION_A and not REVISION_B)
assert (REVISION_A_ARTIFACTS and REVISION_B_ARTIFACTS) or (
    not REVISION_A_ARTIFACTS and not REVISION_B_ARTIFACTS
)

BKPipeline.parser.add_argument(
    "--test",
    choices=list(perf_test.keys()),
    required=False,
    help="performance test",
    action="append",
)

pipeline = BKPipeline(
    # Boost priority from 1 to 2 so these jobs are preferred by ag=1 agents
    priority=2,
    # use ag=1 instances to make sure no two performance tests are scheduled on the same instance
    agents={"ag": 1},
    # Heavy post-failure dumps (full snapshot + chroot copy) are useful
    # for triaging performance flakes that are hard to reproduce locally.
    # Cheap dumps are always on; this flag turns the heavy block on.
    env={"FC_TEST_DUMP_ON_FAILURE": "1"},
)

add_perf_suites(
    pipeline,
    pipeline.args.test or perf_test,
    REVISION_A,
    REVISION_B,
    REVISION_A_ARTIFACTS,
    REVISION_B_ARTIFACTS,
)

# Stores the info about pinning tests to agents with particular kernel versions.
# For example, the following:
# pins = {
#   "linux_6.1-pinned": {"instance": "m6i.metal", "kv": "linux_6.1"},
# }
# will pin steps running on instances "m6i.metal" with kernel version tagged "linux_6.1"
# to a new kernel version tagged "linux_6.1-pinned"
pins = {}


def apply_pins(steps):
    """Apply pins"""
    new_steps = []
    for step in steps:
        if isinstance(step, str):
            pass
        elif "group" in step:
            step["steps"] = apply_pins(step["steps"])
        else:
            agents = step["agents"]
            for new_kv, match in pins.items():
                # if all keys match, apply pin
                if all(agents[k] == v for k, v in match.items()):
                    step["agents"]["kv"] = new_kv
                    break
        new_steps.append(step)
    return new_steps


pipeline.steps = apply_pins(pipeline.steps)
print(pipeline.to_json())
