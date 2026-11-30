"""Widths from the community PR and nightly test recipes."""

import os

from sgl_hcu_mono.deepseek_v41.spec import MAX_TEST_ROWS, QUICK_WIDTHS


WIDTHS = QUICK_WIDTHS if os.environ.get("MONO_CI_QUICK_KERNELS") else range(1, MAX_TEST_ROWS + 1)
