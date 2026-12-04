#!/usr/bin/env python3
# Copyright 2022 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the host-kernel matrix through the personal PR pipeline."""

import os
import shlex
import sys
from pathlib import Path

generator = Path(__file__).with_name("pipeline_host_kernel_ab.py")
args = shlex.split(os.environ.get("HOST_KERNEL_AB_ARGS", ""))
os.execv(sys.executable, [sys.executable, str(generator), *sys.argv[1:], *args])
