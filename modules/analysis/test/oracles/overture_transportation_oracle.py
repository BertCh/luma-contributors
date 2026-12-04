# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Run the Overture transportation fixture generator in the oracle runner's test tree."""

from pathlib import Path
from runpy import run_path

run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "gpu-network"
        / "transportation-extract"
        / "overture_transportation_oracle.py"
    ),
    run_name="__main__",
)
