# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Validate the hand-derived synthetic fixture results using NumPy complex arithmetic."""

import json
from itertools import chain
from math import fsum
from pathlib import Path

import numpy as np


def load_plane(band, shape, fused):
    raw = np.asarray(band["values"], dtype=np.float32).reshape(shape)
    valid = np.isfinite(raw)
    if "noDataValue" in band:
        valid &= raw != np.float32(band["noDataValue"])
    if "validity" in band:
        valid &= np.asarray(band["validity"]).reshape(shape) != 0
    scale, offset = np.float32(band.get("scale", 1)), np.float32(band.get("offset", 0))
    values = (raw.astype(np.float64) * scale + offset).astype(np.float32) if fused else raw * scale + offset
    return values, valid & np.isfinite(values)


def load_image(image, shape, fused):
    real, real_valid = load_plane(image["real"], shape, fused)
    imaginary, imaginary_valid = load_plane(image["imaginary"], shape, fused)
    return real.astype(np.float64) + 1j * imaginary.astype(np.float64), real_valid & imaginary_valid


def check_case(case, expected_field="expected"):
    width, height, radius = (case[field] for field in ("width", "height", "radius"))
    fused = expected_field == "fusedCalibrationExpected"
    reference, reference_valid = load_image(case["reference"], (height, width), fused)
    secondary, secondary_valid = load_image(case["secondary"], (height, width), fused)
    paired = reference_valid & secondary_valid
    actual = {"magnitude": [], "validCount": [], "phase": []}
    for row, column in np.ndindex(height, width):
        window = np.s_[max(0, row - radius) : row + radius + 1,
                       max(0, column - radius) : column + radius + 1]
        kept = paired[window]
        first, second = reference[window][kept], secondary[window][kept]
        denominator = np.linalg.norm(first) * np.linalg.norm(second)
        # Same conjugation as vdot(second, first), with separately summed real product terms.
        # An ordinary complex dot product can lose the unit term in the cancellation fixtures.
        cross = complex(
            fsum(chain(second.real * first.real, second.imag * first.imag)),
            fsum(chain(second.real * first.imag, -second.imag * first.real)),
        )
        actual["magnitude"].append(abs(cross) / denominator if denominator else np.nan)
        actual["validCount"].append(np.count_nonzero(kept))
        actual["phase"].append(np.angle(cross) if denominator and cross else np.nan)
    np.testing.assert_array_equal(actual["validCount"], case[expected_field]["validCount"])
    for field in ("magnitude", "phase"):
        np.testing.assert_allclose(
            actual[field], np.asarray(case[expected_field][field], dtype=np.float64),
            rtol=2e-8, atol=0, equal_nan=True, err_msg=f'{case["name"]}: {field}'
        )


if __name__ == "__main__":
    fixture_path = Path(__file__).with_name("interferometric-coherence-fixtures.json")
    for fixture in json.loads(fixture_path.read_text(encoding="utf-8"))["cases"]:
        check_case(fixture)
        if "fusedCalibrationExpected" in fixture:
            check_case(fixture, "fusedCalibrationExpected")
