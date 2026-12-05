# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect per-job devtool results and annotate a host-kernel comparison build."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from common import get_arch_for_instance
from host_kernel_cmdline import (
    CMDLINE_FILE,
    add_cmdline_args,
    cmdline_policy,
    read_cmdline,
)
from perf_suites import perf_test

# The pipeline generator imports this module and the report step runs it, both
# with the agent's own python3. Amazon Linux 2 ships Python 3.7, so keep to
# syntax and library calls that version has.

RELEASE_FILE = "host_kernel_release"


def full_release(release, instance):
    """Match uname -r exactly, including the architecture for this host fleet."""
    return f"{release}.{get_arch_for_instance(instance)}"


@dataclass
class Side:
    """Input paths and provenance across every expected job on one kernel."""

    paths: list = field(default_factory=list)
    releases: set = field(default_factory=set)
    cmdline_tokens: set = field(default_factory=set)
    cmdline_jobs: int = 0
    errors: list = field(default_factory=list)
    invalid: list = field(default_factory=list)


def step_key(group, instance, kernel):
    """Use the same Buildkite-safe key for scheduling and artifact lookup."""
    return f"{group}-{instance}-{kernel}".replace(".", "_")


def fetch_agent(key, dest):
    """Download artifacts for the final attempt of this Buildkite step."""
    proc = subprocess.run(
        [
            "buildkite-agent",
            "artifact",
            "download",
            "test_results/*",
            str(dest),
            "--step",
            key,
        ],
        check=False,
    )
    return (
        f"artifact download failed (exit {proc.returncode})"
        if proc.returncode
        else None
    )


def s3_fetcher(prefix, build):
    """Select the final job UUID by step key; labels alone cannot identify repeats or retries."""
    prefix = prefix.rstrip("/")
    if not prefix.startswith("s3://") or prefix.rsplit("/", 1)[-1] != str(
        build["number"]
    ):
        raise ValueError("S3 build prefix and Buildkite build number must match")
    if build["state"] not in ("passed", "failed", "canceled"):
        raise ValueError(f"replay requires a finished build, got {build['state']}")
    jobs = {}
    for job in build["jobs"]:
        key = job.get("step_key")
        if key and not job.get("retried"):
            if key in jobs:
                raise ValueError(f"ambiguous final attempt for step {key}")
            jobs[key] = f"{prefix}/{job['name']}-{job['id']}/test_results/"

    def fetch(key, dest):
        if key not in jobs:
            return "missing final job in build metadata"
        # Restrict both the S3 prefix and files: shared compiler artifacts and
        # unrelated jobs are not inputs to this comparison.
        result = subprocess.run(
            [
                "aws",
                "s3",
                "cp",
                jobs[key],
                str(dest / "test_results"),
                "--recursive",
                "--exclude",
                "*",
                "--include",
                "data.tar.gz",
                "--include",
                RELEASE_FILE,
                "--include",
                CMDLINE_FILE,
                "--only-show-errors",
            ],
            check=False,
        )
        return (
            f"S3 download failed (exit {result.returncode})"
            if result.returncode
            else None
        )

    return fetch


def download(job):
    """Retain host markers even if preflight failed before devtool ran."""
    key, dest, fetch = job
    dest.mkdir()
    files = {Path(RELEASE_FILE), Path(CMDLINE_FILE), Path("test-report.json")}
    archive = dest / "test_results/data.tar.gz"
    error = fetch(key, dest)
    if error:
        return f"{key}: {error}"
    if (archive.parent / RELEASE_FILE).exists() or not archive.is_file():
        return f"{key}: devtool did not archive the results"
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for item in tar:
                name = Path(item.name)
                if not item.isfile() or (
                    name not in files and name.name != "metrics.json"
                ):
                    continue
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"invalid member path: {name}")
                path = archive.parent / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(item) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if not (archive.parent / "test-report.json").is_file():
            raise ValueError("missing test-report.json")
    except (OSError, EOFError, ValueError, tarfile.TarError) as err:
        return f"{key}: {err}"
    finally:
        if archive.exists():
            archive.unlink()
    return None


def collect_side(groups, instance, kernel, root, fetch):
    """Inspect the host markers even for jobs that produced no pytest data."""
    tag, release, policy = kernel
    expected = full_release(release, instance)
    side = Side()
    keys = (step_key(group, instance, tag) for group in groups)
    jobs = [(key, root / key, fetch) for key in keys]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(download, jobs))
    for (key, dest, _), error in zip(jobs, results):
        directory = dest / "test_results"
        try:
            observed = (directory / RELEASE_FILE).read_text(encoding="ascii").strip()
            if not re.fullmatch(r"[a-zA-Z0-9_.+-]{1,64}", observed):
                observed = "(malformed)"
        except (OSError, UnicodeError):
            observed = "(missing)"
        side.releases.add(observed)
        if observed != expected:
            side.invalid.append(f"{key}: expected {expected}, observed {observed}")
        tokens, errors = read_cmdline(directory, policy)
        side.invalid.extend(f"{key}: {message}" for message in errors)
        if tokens is not None:
            side.cmdline_jobs += 1
            side.cmdline_tokens.update(
                token
                for token in tokens
                if not token.startswith(("BOOT_IMAGE=", "root="))
            )
        if error:
            side.errors.append(error)
        else:
            side.paths.append(str(directory))
    return side


def compare_group(kind, groups, kernels, instance, root, report, options, fetch):
    """Pool a group's repeats, applying the binary A/B runner's group thresholds."""
    a, b = (collect_side(groups, instance, kernel, root, fetch) for kernel in kernels)
    invalid = a.invalid + b.invalid
    overlap = (a.releases & b.releases) - {"(missing)", "(malformed)"}
    if overlap:
        invalid.append(
            f"both sides recorded the same host kernel: {', '.join(sorted(overlap))}"
        )
    errors = a.errors + b.errors
    counts = f"A {len(a.paths)}/{len(groups)}, B {len(b.paths)}/{len(groups)} jobs"
    print(f"{report}: {counts}", flush=True)
    text = (
        f"Observed uname -r: A={sorted(a.releases)}, B={sorted(b.releases)}\n"
        + "\n".join(invalid + errors)
        + "\n"
    )
    differences = None
    coverage = Counter()
    if not invalid and a.paths and b.paths:
        # SciPy is installed in the Firecracker dev container, not on the AMI.
        cmd = " ".join(
            shlex.quote(arg)
            for arg in [
                "python3",
                "tools/host_kernel_ab.py",
                "perf" if kind == "perf" else "functional",
                *options,
                "--a",
                *a.paths,
                "--b",
                *b.paths,
            ]
        )
        proc = subprocess.run(
            ["./tools/devtool", "-y", "sh", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        text += f"{cmd}\n{proc.stdout}"
        match = re.search(r"^Differences: (\d+)$", proc.stdout, re.MULTILINE)
        if match:
            differences = int(match[1])
        measurements = re.search(r"^Coverage: (\{.*\})$", proc.stdout, re.MULTILINE)
        if measurements:
            coverage.update(json.loads(measurements[1]))
        if differences is None or proc.returncode != int(bool(differences)):
            errors.append(f"comparison incomplete (exit {proc.returncode})")
            text += f"\n{errors[-1]}\n"
    if not coverage["compared"]:
        invalid.append("no verified comparisons")
        text += "\nINVALID: no verified comparisons\n"
    report.write_text(counts + "\n" + text, encoding="utf-8")
    state = (
        "INVALID"
        if invalid
        else "INCOMPLETE" if errors or differences is None else "COMPLETE"
    )
    return differences, state, a, b, coverage


def cmdline_delta(a, b, expected):
    """Show only arguments observed on one side, not disk-specific boot paths."""
    if not (a.cmdline_jobs or b.cmdline_jobs):
        return ""  # Neither side of a legacy build recorded its command line.
    if a.cmdline_jobs != expected or b.cmdline_jobs != expected:
        return "missing command-line records"
    delta = "; ".join(
        f"{side} only: {' '.join(sorted(only))}"
        for side, only in (
            ("A", a.cmdline_tokens - b.cmdline_tokens),
            ("B", b.cmdline_tokens - a.cmdline_tokens),
        )
        if only
    )
    return delta or "no side-only arguments"


def compare_cell(kind, comparisons, kernels, instance, out, fetch):
    """Roll up the per-group reports without averaging unrelated perf metrics."""
    changed, incomplete, invalid = [], [], []
    releases_a, releases_b = set(), set()
    deltas = {}
    differences = count_a = count_b = expected = 0
    coverage = Counter()
    for name, groups in comparisons.items():
        options = (
            shlex.split(perf_test[name].get("ab_opts", "")) if kind == "perf" else []
        )
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            # Paths must also resolve under /firecracker in the container.
            root = Path(tmp).resolve().relative_to(Path.cwd())
            result, state, a, b, measured = compare_group(
                kind,
                groups,
                kernels,
                instance,
                root,
                out / f"{instance}-{name}.txt",
                options,
                fetch,
            )
        count_a += len(a.paths)
        count_b += len(b.paths)
        releases_a.update(a.releases)
        releases_b.update(b.releases)
        delta = cmdline_delta(a, b, len(groups))
        if delta:
            deltas.setdefault(delta, []).append(name)
        expected += len(groups)
        coverage.update(measured)
        if result:
            differences += result
            changed.append(name)
        if state == "INVALID":
            invalid.append(name)
        elif state == "INCOMPLETE":
            incomplete.append(name)
    status = (
        "INVALID"
        if invalid
        else "INCOMPLETE" if incomplete else "DIFFERENT" if changed else "MATCH"
    )
    details = [
        f"{differences} differences",
        f"A {count_a}/{expected}, B {count_b}/{expected} jobs",
        f"uname -r A: {', '.join(sorted(releases_a))}; B: {', '.join(sorted(releases_b))}",
    ]
    for delta, names in deltas.items():
        label = "" if len(names) == len(comparisons) else f"{', '.join(names)} "
        details.append(f"{label}cmdline: {delta}")
    if not coverage:
        details.append("coverage not measured")
    elif kind == "perf":
        details.append(
            f"series: A {coverage['a']}, B {coverage['b']}, compared {coverage['compared']}, insufficient {coverage['insufficient']}"
        )
    else:
        details.append(
            f"tests: A {coverage['a']}, B {coverage['b']}, intersection {coverage['compared']}"
        )
    if changed:
        details.append("changed: " + ", ".join(changed))
    if incomplete:
        details.append("incomplete: " + ", ".join(incomplete))
    if invalid:
        details.append("invalid: " + ", ".join(invalid))
    return f"{status} ({'; '.join(details)})", status != "MATCH"


def summarize(plan, out=Path("host-kernel-reports"), fetch=fetch_agent, annotate=True):
    """Compare every instance even if earlier jobs or comparisons failed."""
    out.mkdir(parents=True, exist_ok=True)
    kinds = plan["groups"]
    kernels = [
        (tag, release, plan.get("cmdline", {}).get(tag, {}))
        for tag, release in plan["kernels"]
    ]
    rows = [
        "; ".join(
            f"{side}: `{tag}` expects `{release}`"
            for side, (tag, release) in zip("AB", plan["kernels"])
        )
        + ".",
        "",
        "| Instance | " + " | ".join(kinds) + " |",
        "| --- |" + " --- |" * len(kinds),
    ]
    failed = False
    for instance in plan["instances"]:
        cells = []
        for kind, groups in kinds.items():
            cell, bad = compare_cell(kind, groups, kernels, instance, out, fetch)
            cells.append(cell)
            failed |= bad
        rows.append(f"| {instance} | " + " | ".join(cells) + " |")
    summary = "\n".join(rows) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if not annotate:
        return int(failed)
    subprocess.run(
        [
            "buildkite-agent",
            "annotate",
            "--context",
            "host-kernel-ab",
            "--style",
            "error" if failed else "success",
        ],
        input=summary,
        text=True,
        check=True,
    )
    return int(failed)


def main():
    """Run inside a report job or replay its exact plan locally without annotating the build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-s3",
        metavar="S3_BUILD_PREFIX",
        help="read final job artifacts directly from this build's S3 prefix instead of Buildkite",
    )
    parser.add_argument(
        "--build-json",
        type=Path,
        help="Buildkite build metadata with jobs and their final attempt IDs",
    )
    parser.add_argument(
        "--matrix-json",
        type=Path,
        help="original report step's HOST_KERNEL_MATRIX JSON",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("host-kernel-reports"))
    add_cmdline_args(parser)
    args = parser.parse_args()
    if args.replay_s3 or args.build_json or args.matrix_json:
        if not all((args.replay_s3, args.build_json, args.matrix_json)):
            parser.error(
                "replay needs --replay-s3, --build-json and --matrix-json together"
            )
        try:
            build = json.loads(args.build_json.read_text(encoding="utf-8"))
            matrix = json.loads(args.matrix_json.read_text(encoding="utf-8"))
            fetch = s3_fetcher(args.replay_s3, build)
        except (KeyError, OSError, ValueError) as err:
            parser.error(str(err))
    else:
        matrix = json.loads(os.environ["HOST_KERNEL_MATRIX"])
        fetch = fetch_agent
    for (tag, _), side in zip(matrix["kernels"], ("a", "b")):
        for mode, tokens in cmdline_policy(args, side).items():
            policy = matrix.setdefault("cmdline", {}).setdefault(tag, {})
            policy.setdefault(mode, []).extend(tokens)
    return summarize(matrix, args.output_dir, fetch=fetch, annotate=not args.replay_s3)


if __name__ == "__main__":
    raise SystemExit(main())
