# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Regenerate the independent stage reference from the two original COGs.

Run with an environment containing xarray, NumPy and rasterio. Pass the scene directory.
The checked-in reference uses the same rasterio work and the equivalent NumPy finite mean.
"""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from rasterio import band, features, open as open_raster
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
import xarray as xr


SHAPE = (4, 6)
TRANSFORM = from_origin(500000, 4200000, 10, 10)
CRS = "EPSG:32610"
CELL_COUNT = 24
SLICE_COUNT = 7
HISTORY_COUNT = 4
NO_BREAK = 0xffffffff


def align(directory):
    aligned = np.full((SLICE_COUNT, 2, *SHAPE), np.nan)
    for acquisition, name in enumerate(("west", "east")):
        with open_raster(directory / f"change-journey-{name}.tif") as dataset:
            for period in range(SLICE_COUNT):
                reproject(
                    band(dataset, period + 1), aligned[period, acquisition],
                    dst_crs=CRS, dst_transform=TRANSFORM, dst_nodata=np.nan, resampling=Resampling.nearest
                )
    return xr.DataArray(aligned.reshape(SLICE_COUNT, 2, CELL_COUNT), dims=("date", "look", "cell"))


def monitor(composites, bandwidth=0.25, critical_value=2):
    summary = np.zeros((CELL_COUNT, 3), dtype=np.uint32)
    summary[:, 0] = NO_BREAK
    process = np.full((CELL_COUNT, SLICE_COUNT - HISTORY_COUNT), np.nan)
    for cell, series in enumerate(composites):
        history = series[:HISTORY_COUNT]
        samples = history[np.isfinite(history)]
        summary[cell, 2] = samples.size
        if samples.size < 2:
            summary[cell, 1] = 1
            continue
        center = samples.mean()
        sigma = samples.std(ddof=1)
        if sigma == 0:
            summary[cell, 1] = 2
            continue
        window_length = max(1, int(np.floor(bandwidth * samples.size)))
        residuals = list(samples - center)
        for period, observation in enumerate(series[HISTORY_COUNT:]):
            if not np.isfinite(observation):
                continue
            residuals.append(observation - center)
            statistic = np.sum(residuals[-window_length:]) / (sigma * np.sqrt(samples.size))
            # Treat a process value outside the output precision as unassessable and keep
            # any earlier finite crossing. A missing observation never advances this window.
            if not np.isfinite(statistic) or abs(statistic) > np.finfo(np.float32).max:
                continue
            process[cell, period] = statistic
            boundary = critical_value * np.sqrt(2 * max(1, np.log(len(residuals) / samples.size)))
            if summary[cell, 0] == NO_BREAK and abs(statistic) > boundary:
                summary[cell, 0] = HISTORY_COUNT + period
    return summary, process


def object_labels(changed, summary):
    binary = changed.reshape(SHAPE).astype(np.uint8)
    labels = np.zeros(SHAPE, dtype=np.int32)
    objects = []
    for geometry, _ in features.shapes(binary, mask=binary.astype(bool), connectivity=4, transform=TRANSFORM):
        cells = features.rasterize([geometry], out_shape=SHAPE, transform=TRANSFORM).astype(bool)
        rows = np.flatnonzero(cells)
        source_row = int(rows.min())
        label = source_row + 1
        labels[cells] = label
        objects.append({
            "id": label, "sourceFeatureRow": source_row, "cellCount": rows.size, "area": 100 * rows.size,
            "firstSlice": int(summary[rows, 0].min()), "lastSlice": int(summary[rows, 0].max())
        })
    return labels.ravel(), sorted(objects, key=lambda feature: feature["id"])


def zone_totals(monitored, changed):
    zone_rows = np.tile([0, 0, 1, 1, 2, 2], 4)
    zone_rows[0] = -1
    result = []
    for row, identifier in enumerate(("West", "Central", "East", "Outside window")):
        inside = zone_rows == row
        changed_count = int(np.count_nonzero(inside & changed))
        result.append({
            "id": identifier, "cellCount": int(inside.sum()),
            "monitoredCellCount": int(np.count_nonzero(inside & monitored)),
            "changedCellCount": changed_count, "changedArea": changed_count * 100
        })
    return result


def nullable(values):
    return np.where(np.isfinite(values), values, None).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_directory", type=Path)
    arguments = parser.parse_args()
    aligned = align(arguments.scene_directory)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        composites = aligned.mean("look", skipna=True).transpose("cell", "date").values
    counts = aligned.count("look").values
    summary, process = monitor(composites)
    changed = summary[:, 0] != NO_BREAK
    monitored = np.isfinite(process).any(axis=1)
    labels, objects = object_labels(changed, summary)
    label_grid = labels.reshape(SHAPE)
    rings = [
        {"id": int(value), "rings": geometry["coordinates"]}
        for geometry, value in features.shapes(
            label_grid, mask=label_grid != 0, connectivity=4, transform=TRANSFORM
        )
    ]
    print(json.dumps({
        "aligned": nullable(aligned.values),
        "validCount": counts.tolist(),
        "composites": nullable(composites),
        "cellSummary": summary.tolist(),
        "process": nullable(process),
        "monitoredValidity": monitored.astype(int).tolist(),
        "changeMask": changed.astype(int).tolist(),
        "labels": labels.tolist(),
        "zones": zone_totals(monitored, changed),
        "objects": objects,
        "objectRings": sorted(rings, key=lambda feature: feature["id"]),
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
