# Copyright 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance test groups shared by the nightly and comparison pipelines."""

# pylint: disable=invalid-name

# In `devtool_opts`, we restrict both the set of CPUs on which the docker container's threads can run,
# and its memory node. For the cpuset, we pick a continuous set of CPUs from a single NUMA node
# that is large enough so that every firecracker thread can get its own core. We exclude core #0, as
# the operating system sometimes uses it for book-keeping tasks. The memory node (-m parameter)
# has to be the node associated with the NUMA node from which we picked CPUs.
perf_test = {
    "virtio-block-sync": {
        "label": "virtio-block-sync",
        "tests": "integration_tests/performance/test_block.py::test_block_performance -k 'not Async'",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "virtio-block-async": {
        "label": "virtio-block-async",
        "tests": "integration_tests/performance/test_block.py::test_block_performance -k Async",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "vhost-user-block": {
        "label": "vhost-user-block",
        "tests": "integration_tests/performance/test_block.py::test_block_vhost_user_performance",
        "devtool_opts": "-c 1-10 -m 0",
        "ab_opts": "--noise-threshold bw_read=0.1",
    },
    "pmem": {
        "label": "pmem",
        "tests": "integration_tests/performance/test_pmem.py",
        "devtool_opts": "-c 1-10 -m 0",
    },
    "network": {
        "label": "network",
        "tests": "integration_tests/performance/test_network.py",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "vsock-throughput": {
        "label": "vsock-throughput",
        "tests": "integration_tests/performance/test_vsock.py",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "memory-hotplug": {
        "label": "memory-hotplug",
        "tests": "integration_tests/performance/test_hotplug_memory.py",
        "devtool_opts": "-c 1-10 -m 0",
        # The test require polling (5 ms), so any change smaller than that is not significant.
        # Additionally, unplugging memory is dependent on how exactly it's being used, so some volatility is expected.
        "ab_opts": "--absolute-strength 0.005 --noise-threshold hotunplug_total_time=0.1",
    },
    "device-hotplug": {
        "label": "device-hotplug",
        "tests": "integration_tests/performance/test_hotplug_device.py",
        "devtool_opts": "-c 1-10 -m 0",
    },
    "snapshot-latency": {
        "label": "snapshot-latency",
        "tests": "integration_tests/performance/test_snapshot.py::test_restore_latency integration_tests/performance/test_snapshot.py::test_post_restore_latency integration_tests/performance/test_snapshot.py::test_snapshot_create_latency",
        "devtool_opts": "-c 1-12 -m 0",
    },
    "population-latency": {
        "label": "population-latency",
        "tests": "integration_tests/performance/test_snapshot.py::test_population_latency",
        "devtool_opts": "-c 1-12 -m 0",
    },
    "memory-overhead": {
        "label": "memory-overhead",
        "tests": "integration_tests/performance/test_memory_overhead.py",
        "devtool_opts": "-c 1-10 -m 0",
    },
    "boottime": {
        "label": "boottime",
        "tests": "integration_tests/performance/test_boottime.py::test_boottime",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "process-startup": {
        "label": "process-startup",
        "tests": "integration_tests/performance/test_process_startup_time.py",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
    },
    "jailer": {
        "label": "jailer",
        "tests": "integration_tests/performance/test_jailer.py",
        "devtool_opts": "-c 1-10 -m 0",
        "ab_opts": "--noise-threshold startup=0.1",
        "enclave": True,
    },
    "mmds": {
        "label": "mmds",
        "tests": "integration_tests/performance/test_mmds.py",
        "devtool_opts": "-c 1-10 -m 0",
        "enclave": True,
        # The latency of consecutive MMDS calls is very correlated.
        # To make datapoints more independent, we run more iterations to spread the datapoint collection over a longer
        # period of time.
        # Each iteration takes about 2 minutes (12 10-seconds tests), so the maximum total time is about ~1h:30
        # accounting for all the additional test overheads.
        "max_iterations": 30,
    },
}

# In case of no real regressions, each iteration will shrink the number of tests performed,
# so each iteration will be faster and faster. In case of a real regression, datapoints
# between iterations aren't forgotten, so the test suit won't shrink much, and it's possible
# the regression will manifest as a BuildKite timeout.
A_B_TEST_DEFAULT_MAX_ITERATIONS = 16


def add_perf_suites(
    pipeline,
    names,
    revision_a=None,
    revision_b=None,
    artifacts_a=None,
    artifacts_b=None,
):
    """Add nightly or binary A/B groups for the named tests."""

    def download_command(artifacts):
        """The artifact download, when there is one, to run before devtool."""
        return [pipeline.devtool_download_artifacts(artifacts)] if artifacts else []

    def build_command(artifacts, devtool_opts, test_script_opts):
        """Prefix the artifact download, when there is one, to a devtool run."""
        return download_command(artifacts) + pipeline.devtool_test(
            devtool_opts, test_script_opts
        )

    for name in names:
        test = perf_test[name].copy()
        devtool_opts = test.pop("devtool_opts")
        # Perf tests are marked nonci, so this leaves out the functional tests that
        # share their files. A group can override it with its own -m in "tests".
        test_selector = f"-m nonci {test.pop('tests')}"
        ab_opts = test.pop("ab_opts", "")
        max_iterations = test.pop("max_iterations", A_B_TEST_DEFAULT_MAX_ITERATIONS)
        # Unflagged groups exercise what an enclave cannot express -- snapshot
        # restore, huge pages, virtio-mem, pmem -- and collect nothing there.
        enclave = test.pop("enclave", False)
        devtool_opts += " --performance"
        test_script_opts = ""
        artifacts = []
        if revision_a:
            devtool_opts += " --ab"
            test_script_opts = f'{ab_opts} run --binaries-a build/{revision_a}/ --binaries-b build/{revision_b} --max-iterations={max_iterations} --pytest-opts "{test_selector}"'
            if artifacts_a:
                artifacts.append(artifacts_a)
                artifacts.append(artifacts_b)
                test_script_opts += (
                    f" --artifacts-a {artifacts_a} --artifacts-b {artifacts_b}"
                )
        else:
            test_script_opts += f" {test_selector}"

        pipeline.build_group(
            command=build_command(artifacts, devtool_opts, test_script_opts),
            # and the rest can be command arguments
            **test,
        )

        if enclave:
            # `devtool_opts` has the metal tuning options, so only keep --ab.
            pipeline.build_group_enclave(
                test["label"],
                test_script_opts,
                devtool_opts="--ab" if revision_a else None,
                pre_commands=download_command(artifacts),
            )
