# Copyright 2022 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Buildkite groups that run the PR integration test suites."""

# Buildkite default job priority is 0. Setting this to 1 prioritizes PRs over
# scheduled jobs and other batch jobs.
DEFAULT_PRIORITY = 1
DEFAULTS_PERF = {
    "priority": DEFAULT_PRIORITY + 1,
    "agents": {"ag": 1},
}
# Some non-blocking tests measure performance and require ag=1 instances.
NO_BLOCK_DEFAULTS = {"timeout_in_minutes": 45, **DEFAULTS_PERF}


def add_no_block_suite(pipeline):
    """Add the optional PR tests without selecting based on changed files."""
    pipeline.build_group(
        "optional",
        pipeline.devtool_test(
            devtool_opts="--performance -c 1-10 -m 0",
            pytest_opts="integration_tests/ -m no_block_pr --log-cli-level=INFO",
        ),
    )


def add_pr_suites(pipeline):
    """Add all pytest groups, independently of change-based PR selection."""

    def build_suite(label, tests, devtool_opts=None, enclave=False, **kwargs):
        """Build a test suite group on metal and, if `enclave`, on enclave hosts.

        The `<label>-enclave` group runs the same tests, without the metal devtool
        options. KVM-pinned tests are deselected at collection on enclave hosts.
        """
        pipeline.build_group(
            label,
            pipeline.devtool_test(devtool_opts=devtool_opts, pytest_opts=tests),
            **kwargs,
        )
        if enclave:
            pipeline.build_group_enclave(label, tests, **kwargs)

    pipeline.build_group(
        "build",
        pipeline.devtool_test(pytest_opts="integration_tests/build/"),
        depends_on_build=False,
    )

    # `--huge-pages` sizes the hugetlbfs pool the huge page variants of
    # test_memory_backend.py need.
    build_suite(
        "functional-and-security",
        "-n 32 --dist worksteal integration_tests/{{functional,security}}",
        devtool_opts="--huge-pages",
        enclave=True,
    )

    # `-m` on the command line replaces the one in pytest.ini, so repeat its
    # exclusions.
    pr_markers = "not nonci and not no_block_pr"
    build_suite(
        "vfio",
        f"-m 'vfio and {pr_markers}' integration_tests/functional/",
        devtool_opts="--vfio-nvme /dev/sdf",
        **DEFAULTS_PERF,
    )

    # Tests marked `serial` need the host to themselves (timing assertions,
    # CPU pinning); the rest run in parallel on the regular agents, in a group
    # of their own so the two overlap. They need a hugetlbfs pool, which
    # `--huge-pages` sets up once per host.
    build_suite(
        "performance",
        f"-m 'serial and {pr_markers}' ../tests/integration_tests/performance/",
        devtool_opts="--performance -c 1-10 -m 0",
        enclave=True,
        **DEFAULTS_PERF,
    )

    # No enclave hosts: none of the parallel PR performance tests supports the
    # enclave backend, so they would collect no tests.
    build_suite(
        "performance-parallel",
        f"-m 'not serial and {pr_markers}' -n 12 --dist worksteal ../tests/integration_tests/performance/",
        devtool_opts="--huge-pages",
    )
