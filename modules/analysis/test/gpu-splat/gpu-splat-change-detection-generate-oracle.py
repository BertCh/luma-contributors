# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate a float64 raster-differencing oracle from direct NumPy formulas."""

import json
from pathlib import Path

import numpy as np

BEFORE = np.full(16, 10.0)
AFTER = BEFORE + [2.01, 1.99, -3, 12, 0, 0, 0, 0, 1, -2, 0.5, 0, 0, -1.99, -2.01, 2]
BEFORE_VALIDITY = np.array([1, 7, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.uint32)
AFTER_VALIDITY = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.uint32)
BEFORE[[3, 5]] = np.nan
AFTER[[4, 5, 6]] = np.nan
BEFORE_VARIANCE = np.full(16, 0.25)
AFTER_VARIANCE = np.full(16, 0.75)
BEFORE_VARIANCE[7:13] = AFTER_VARIANCE[7:13] = 0
BEFORE_VARIANCE[15], AFTER_VARIANCE[15] = 1, 0
BEFORE_OPACITY = np.full(16, 0.8)
AFTER_OPACITY = np.full(16, 0.7)
BEFORE_OPACITY[12] = np.nan
BEFORE_COLORS = np.tile([0.0, 0.0, 0.0, 0.8], (16, 1))
AFTER_COLORS = np.tile([0.0, 0.0, 0.0, 0.7], (16, 1))
AFTER_COLORS[[0, 7], :2] = [0.3, 0.4]


def epoch(surface, validity, variance, opacity, colors):
    return dict(surface=surface, validity=validity, variance=variance, opacity=opacity, colors=colors)


BEFORE_EPOCH = epoch(BEFORE, BEFORE_VALIDITY, BEFORE_VARIANCE, BEFORE_OPACITY, BEFORE_COLORS)
AFTER_EPOCH = epoch(AFTER, AFTER_VALIDITY, AFTER_VARIANCE, AFTER_OPACITY, AFTER_COLORS)


def result(before, after, settings):
    def good(capture):
        present = capture["validity"] != 0
        finite = (
            np.isfinite(capture["surface"])
            & np.isfinite(capture["variance"])
            & np.isfinite(capture["opacity"])
            & np.isfinite(capture["colors"]).all(axis=1)
        )
        in_domain = (
            (capture["variance"] >= 0)
            & (capture["opacity"] >= 0)
            & (capture["opacity"] <= 1)
        )
        return present & finite & in_domain, present & ~finite, present & ~in_domain

    earlier, nonfinite_earlier, out_of_domain_earlier = good(before)
    later, nonfinite_later, out_of_domain_later = good(after)
    nonfinite = nonfinite_earlier | nonfinite_later
    invalid = nonfinite | out_of_domain_earlier | out_of_domain_later
    comparable = earlier & later
    confidence = settings["confidenceMultiplier"]
    floor = settings["minimumLevelOfDetection"]
    registration_error = settings["registrationError"]
    area = settings["cellArea"]
    delta = np.where(comparable, after["surface"] - before["surface"], 0)
    level = np.where(
        comparable,
        np.maximum(floor, confidence * np.sqrt(before["variance"] + after["variance"] + registration_error**2)),
        0,
    )
    gain = comparable & (delta > level)
    loss = comparable & (delta < -level)
    classification = np.select(
        [invalid, gain, loss, comparable, later, earlier], [5, 1, 2, 0, 3, 4], default=5
    )
    distance = np.where(
        comparable, np.linalg.norm(after["colors"][:, :3] - before["colors"][:, :3], axis=1), 0
    )
    significance = np.divide(
        delta, level / confidence, out=np.sign(delta) * 1_000_000, where=level > 0
    ).clip(-1_000_000, 1_000_000)
    return dict(
        difference=delta.tolist(), levelOfDetection=level.tolist(), significance=significance.tolist(),
        validity=comparable.astype(int).tolist(), changeClass=classification.tolist(),
        colorDifference=distance.tolist(),
        colorChanged=((classification == 0) & (distance > settings["colorChangeThreshold"])).astype(int).tolist(),
        status=dict(
            changedCount=int(np.isin(classification, [1, 2, 3, 4]).sum()),
            gainCount=int(gain.sum()), lossCount=int(loss.sum()), nonfinitePixelCount=int(nonfinite.sum()),
            gainVolume=float(np.sum(delta[gain] * area)), lossVolume=float(np.sum(delta[loss] * area)),
        ),
    )


def serialize(capture):
    return {
        name: [None if not np.isfinite(value) else value.item() for value in values.reshape(-1)]
        for name, values in capture.items()
    }


initial = dict(
    confidenceMultiplier=2, registrationError=0, minimumLevelOfDetection=0.5,
    colorChangeThreshold=0.1, cellArea=3,
)
replay = dict(initial, confidenceMultiplier=3.25)
fixture = dict(
    before=serialize(BEFORE_EPOCH), after=serialize(AFTER_EPOCH),
    initial=dict(settings=initial, expected=result(BEFORE_EPOCH, AFTER_EPOCH, initial)),
    swapped=result(AFTER_EPOCH, BEFORE_EPOCH, initial),
    replay=dict(settings=replay, expected=result(BEFORE_EPOCH, AFTER_EPOCH, replay)),
)
Path(__file__).with_name("gpu-splat-change-detection-oracle.json").write_text(
    json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8"
)
