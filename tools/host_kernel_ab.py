#!/usr/bin/env python3
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare devtool test results from two host kernels on the same instance type."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ab_test import Threshold, analyze_data, is_ignored, load_data_series, merge_data


def load_perf(directories, known_metrics):
    """Pool eligible series; retain all observed metric names for threshold validation."""
    pooled = {}
    for directory in directories:
        for path in sorted(directory.rglob("metrics.json")):
            # The binary A/B loader uses last-file-wins for identical dimensions
            # in a directory. Load each file separately so no samples disappear.
            data, _ = load_data_series(path)
            for dims, metrics in data.items():
                key = frozenset((k, v) for k, v in dims if k != "host_kernel")
                known_metrics.update(metrics)
                labels = dict(key)
                metrics = {
                    name: series
                    for name, series in metrics.items()
                    if not is_ignored(labels | {"metric": name})
                }
                if not metrics:
                    continue
                for name, (values, unit) in metrics.items():
                    if not all(math.isfinite(x) for x in values):
                        raise ValueError(f"{path}: invalid samples for {name}")
                    if name in pooled.get(key, {}) and pooled[key][name][1] != unit:
                        raise ValueError(f"{path}: inconsistent units for {name}")
                merge_data(pooled, {key: metrics})
    return pooled


def perf(args):
    """Compare matched metrics; missing dimensions or metrics are differences too."""
    known = set()
    a, b = load_perf(args.a, known), load_perf(args.b, known)
    changes = []
    incomplete = []
    matched_a, matched_b = {}, {}
    for dims in sorted(a.keys() | b.keys(), key=sorted):
        label = json.dumps(dict(dims), sort_keys=True)
        if dims not in a or dims not in b:
            changes.append(
                f"Missing dimensions on {'A' if dims not in a else 'B'}: {label}"
            )
            continue
        left, right = a[dims], b[dims]
        for name in sorted(left.keys() ^ right.keys()):
            changes.append(
                f"Missing metric on {'A' if name not in left else 'B'}: {name} {label}"
            )
        shared = []
        for name in sorted(left.keys() & right.keys()):
            if left[name][1] != right[name][1]:
                raise ValueError(f"incomparable units for {name} {label}")
            na, nb = len(left[name][0]), len(right[name][0])
            if min(na, nb) < 2:
                incomplete.append(
                    f"Insufficient data for {name} {label}: A={na}, B={nb} samples; need at least 2 per side"
                )
                continue
            shared.append(name)
        if shared:
            matched_a[dims] = {n: left[n] for n in shared}
            matched_b[dims] = {n: right[n] for n in shared}
    if matched_a:
        thresholds = [
            Threshold.from_args(args.significance, 0.01),
            Threshold.from_args(args.absolute_strength, 0.0),
            Threshold.from_args(args.noise_threshold, 0.05),
        ]
        comparable = {name for metrics in matched_a.values() for name in metrics}
        for threshold in thresholds:
            unknown = threshold.overrides.keys() - known
            if unknown:
                raise ValueError(f"threshold for unknown metrics: {sorted(unknown)}")
            threshold.overrides = {
                k: v for k, v in threshold.overrides.items() if k in comparable
            }
        messages, _ = analyze_data(matched_a, matched_b, *thresholds)
        changes.extend(messages)
    return (
        changes,
        incomplete,
        {
            "a": sum(map(len, a.values())),
            "b": sum(map(len, b.values())),
            "compared": sum(map(len, matched_a.values())),
            "insufficient": len(incomplete),
        },
    )


def load_outcomes(directories):
    """Record all observed outcomes, including collection and fixture errors."""
    results = defaultdict(Counter)
    for directory in directories:
        path = directory / "test-report.json"
        with path.open(encoding="utf-8") as f:
            report = json.load(f)
        for test in report["tests"]:
            results[test["nodeid"]][test["outcome"]] += 1
        for item in report.get("collectors", []):
            if item["outcome"] == "failed":
                results[f"{item['nodeid']} (collection)"]["error"] += 1
        if report["exitcode"] not in (0, 1, 5) and not any(
            item["outcome"] == "failed" for item in report.get("collectors", [])
        ):
            raise ValueError(
                f"{path}: incomplete session (pytest exit {report['exitcode']})"
            )
    return results


def functional(args):
    """Compare outcome frequencies so identical repeats do not count as changes."""
    a, b = load_outcomes(args.a), load_outcomes(args.b)
    coverage = {
        "a": len(a),
        "b": len(b),
        "compared": len(a.keys() & b.keys()),
        "insufficient": 0,
    }
    changes = []
    for node in sorted(a.keys() | b.keys()):
        left, right = a.get(node, {}), b.get(node, {})
        nl, nr = sum(left.values()), sum(right.values())
        if (
            not nl
            or not nr
            or any(left[k] * nr != right[k] * nl for k in left.keys() | right.keys())
        ):
            before = dict(sorted(left.items())) if nl else "missing"
            after = dict(sorted(right.items())) if nr else "missing"
            changes.append(f"{node}: A={before}; B={after}")
    return changes, [], coverage


def main():
    """Exit 0 for agreement, 1 for differences, and 2 for unusable inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in (perf, functional):
        cmd = sub.add_parser(kind.__name__, help=kind.__doc__)
        cmd.set_defaults(compare=kind)
        for side in ("a", "b"):
            cmd.add_argument(
                f"--{side}", nargs="+", type=Path, metavar="DIR", required=True
            )
        if kind is perf:
            for opt in ("significance", "absolute-strength", "noise-threshold"):
                cmd.add_argument(
                    f"--{opt}", action="append", default=[], metavar="[METRIC=]FLOAT"
                )
    args = parser.parse_args()
    try:
        for path in args.a + args.b:
            if not path.is_dir():
                raise ValueError(f"not a test results directory: {path}")
        changes, incomplete, coverage = args.compare(args)
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.error(str(err))
    for message in changes:
        print(message)
    for message in incomplete:
        print(message)
    print(f"Differences: {len(changes)}")
    print("Coverage: " + json.dumps(coverage, separators=(",", ":")))
    if not coverage["compared"]:
        print("INVALID: no comparable test cases or metric series")
        return 2
    return 2 if incomplete else int(bool(changes))


if __name__ == "__main__":
    raise SystemExit(main())
