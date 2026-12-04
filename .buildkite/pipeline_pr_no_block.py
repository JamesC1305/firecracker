#!/usr/bin/env python3
# Copyright 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate Buildkite pipelines dynamically"""

from common import BKPipeline, get_changed_files, run_all_tests
from pr_suites import NO_BLOCK_DEFAULTS, add_no_block_suite

pipeline = BKPipeline(with_build_step=False, **NO_BLOCK_DEFAULTS)
add_no_block_suite(pipeline)
if not run_all_tests(get_changed_files()):
    pipeline.steps = []
print(pipeline.to_json())
