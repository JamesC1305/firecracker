# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the same recorded boot arguments before tests and during comparison."""

import json
import sys
from pathlib import Path

CMDLINE_FILE = "host_kernel_cmdline"


def add_cmdline_args(parser):
    """Register per-side expectations for a pipeline or replay."""
    for side in ("a", "b"):
        for mode in ("require", "forbid"):
            parser.add_argument(
                f"--{mode}-cmdline-{side}",
                nargs="+",
                metavar="TOKEN",
                help=f"{mode} these whole kernel command-line tokens on {side.upper()}",
            )


def cmdline_policy(args, side):
    """Return only the constraints requested for this side."""
    policy = {}
    for mode in ("require", "forbid"):
        values = getattr(args, f"{mode}_cmdline_{side}")
        if values:
            policy[mode] = [token for value in values for token in value.split()]
    return policy


def read_cmdline(directory, policy):
    """Return the observed tokens and any errors; old jobs recorded no cmdline."""
    path = directory / CMDLINE_FILE
    try:
        line = path.read_text(encoding="utf-8").rstrip("\n")
    except FileNotFoundError:
        return None, [f"missing {CMDLINE_FILE}"] if policy else []
    except (OSError, UnicodeError) as err:
        return None, [f"cannot read {CMDLINE_FILE}: {err}"]
    tokens = set(line.split())
    errors = [
        f"missing required token {token!r}: {line}"
        for token in policy.get("require", [])
        if token not in tokens
    ]
    errors.extend(
        f"found forbidden token {token!r}: {line}"
        for token in policy.get("forbid", [])
        if token in tokens
    )
    return tokens, errors


if __name__ == "__main__":
    _, violations = read_cmdline(Path("test_results"), json.loads(sys.argv[1]))
    if violations:
        sys.exit("\n".join(violations))
