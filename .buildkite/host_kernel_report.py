# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect per-job devtool results and annotate a host-kernel comparison build."""

import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from common import get_arch_for_instance
from perf_suites import perf_test

RELEASE_FILE = "host_kernel_release"


def full_release(release, instance):
    """Match uname -r exactly, including the architecture for this host fleet."""
    return f"{release}.{get_arch_for_instance(instance)}"


@dataclass
class Side:
    """Input paths and provenance across every expected job on one kernel."""

    paths: list = field(default_factory=list)
    releases: set = field(default_factory=set)
    errors: list = field(default_factory=list)
    invalid: list = field(default_factory=list)


def step_key(group, instance, kernel):
    """Use the same Buildkite-safe key for scheduling and artifact lookup."""
    return f"{group}-{instance}-{kernel}".replace(".", "_")


def download(job):
    """Retain the release marker, even if preflight failed before devtool ran."""
    key, dest = job
    dest.mkdir()
    archive = dest / "test_results/data.tar.gz"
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
    if proc.returncode:
        return f"{key}: artifact download failed (exit {proc.returncode})"
    if (archive.parent / RELEASE_FILE).exists() or not archive.is_file():
        return f"{key}: devtool did not archive the results"
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for item in tar:
                name = Path(item.name)
                if not item.isfile() or (
                    name not in (Path(RELEASE_FILE), Path("test-report.json"))
                    and name.name != "metrics.json"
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
        archive.unlink(missing_ok=True)
    return None


def collect_side(groups, instance, kernel, root):
    """Inspect the recorded release even for jobs that produced no pytest data."""
    tag, release = kernel
    expected = full_release(release, instance)
    side = Side()
    keys = (step_key(group, instance, tag) for group in groups)
    jobs = [(key, root / key) for key in keys]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(download, jobs))
    for (key, dest), error in zip(jobs, results):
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
        if error:
            side.errors.append(error)
        else:
            side.paths.append(str(directory))
    return side


def compare_group(kind, groups, kernels, instance, root, report, options):
    """Pool a group's repeats, applying the binary A/B runner's group thresholds."""
    a, b = (collect_side(groups, instance, kernel, root) for kernel in kernels)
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
    if not invalid and a.paths and b.paths:
        # SciPy is installed in the Firecracker dev container, not on the AMI.
        cmd = shlex.join(
            [
                "python3",
                "tools/host_kernel_ab.py",
                kind,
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
        if differences is None or proc.returncode != int(bool(differences)):
            errors.append(f"comparison incomplete (exit {proc.returncode})")
            text += f"\n{errors[-1]}\n"
    report.write_text(counts + "\n" + text, encoding="utf-8")
    state = (
        "INVALID"
        if invalid
        else "INCOMPLETE" if errors or differences is None else "COMPLETE"
    )
    return differences, state, a, b


def compare_cell(kind, comparisons, kernels, instance, out):
    """Roll up the per-group reports without averaging unrelated perf metrics."""
    changed, incomplete, invalid = [], [], []
    releases_a, releases_b = set(), set()
    differences = count_a = count_b = expected = 0
    for name, groups in comparisons.items():
        options = (
            shlex.split(perf_test[name].get("ab_opts", "")) if kind == "perf" else []
        )
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            # Paths must also resolve under /firecracker in the container.
            root = Path(tmp).resolve().relative_to(Path.cwd())
            result, state, a, b = compare_group(
                kind,
                groups,
                kernels,
                instance,
                root,
                out / f"{instance}-{name}.txt",
                options,
            )
        count_a += len(a.paths)
        count_b += len(b.paths)
        releases_a.update(a.releases)
        releases_b.update(b.releases)
        expected += len(groups)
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
    if changed:
        details.append("changed: " + ", ".join(changed))
    if incomplete:
        details.append("incomplete: " + ", ".join(incomplete))
    if invalid:
        details.append("invalid: " + ", ".join(invalid))
    return f"{status} ({'; '.join(details)})", status != "MATCH"


def summarize(plan):
    """Compare every instance even if earlier jobs or comparisons failed."""
    out = Path("host-kernel-reports")
    out.mkdir(exist_ok=True)
    kinds = plan["groups"]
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
            cell, bad = compare_cell(kind, groups, plan["kernels"], instance, out)
            cells.append(cell)
            failed |= bad
        rows.append(f"| {instance} | " + " | ".join(cells) + " |")
    summary = "\n".join(rows) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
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


if __name__ == "__main__":
    raise SystemExit(summarize(json.loads(os.environ["HOST_KERNEL_MATRIX"])))
