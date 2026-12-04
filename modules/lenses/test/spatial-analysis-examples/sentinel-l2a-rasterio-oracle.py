# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Evaluate the synthetic Sentinel tile with rasterio/GDAL and NumPy.

Run this file with rasterio and NumPy installed. It writes the reference stage arrays
as JSON on stdout, with null for missing floats, and checks the hand-derived landmarks.
Pass --actual to compare a JSON capture of {cohorts: result.stages, mosaic: result.mosaic}.
Convert typed arrays to ordinary arrays in the capture. The browser spec also has a no-Python oracle.

Pass --qualify with a JSON file listing each pinned reflectance asset and an independently
retrieved original SAFE JP2, its product metadata XML, and native COG sample coordinates.
This mode emits the versioned, URL-keyed fixture imported by the gallery.
"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.windows import Window
from rasterio.warp import reproject

CRS = "EPSG:32610"
MISSING = 2**32 - 1
BANDS = (("red", 10), ("nir", 10), ("swir22", 20), ("coastal", 60), ("scl", 20))
SAFE_BAND_IDS = {"red": 3, "nir": 7, "swir22": 12, "coastal": 0}
PINNED_ITEMS = {"S2B_10TFK_20210713_0_L2A", "S2B_10TFK_20210921_0_L2A",
                "S2A_10TFK_20220623_0_L2A", "S2B_10TFK_20230713_0_L2A"}


def read_native_band(description, bounds, grid, name, spacing, cohort_index, slice_index):
    left, top, right, bottom = bounds
    east = np.arange(left * 10 - 60, right * 10 + 60, spacing)[None, :]
    south = np.arange(top * 10 - 60, bottom * 10 + 60, spacing)[:, None]
    shape = (south.size, east.size)
    shift = 1000 if description["baseline"] >= "04.00" and description["encoding"] != "shifted-asset" else 0
    masked_coastal = name == "coastal" and description["encoding"] == "shifted-asset"
    if name == "red":
        raw = np.full(shape, description["red"] + shift)
        if cohort_index == 0 and slice_index == 0:
            raw[(east == 0) & (south == 0)] = 0
    elif name == "nir":
        raw = np.full(shape, description["nearInfrared"] + shift)
    elif name == "swir22":
        raw = np.broadcast_to(1000 + 10 * east + description["shortwaveShift"] + shift, shape)
    elif name == "coastal":
        raw = 2500 + 15 * east + 5 * south + shift
        if cohort_index == 0 and slice_index == 1:
            raw[(east == 0) & (south == 0)] = 500
            raw[(east == -60) & (south == 0)] = 1000
    else:
        raw = np.broadcast_to(np.where(
            east < description["cloudEast"], description["clearClass"], description["cloudClass"]
        ), shape).copy()
        if cohort_index == 1:
            raw[(east >= 100) & (south >= 40)] = 0
    transform = Affine(spacing, 0, grid["west"] + int(east[0, 0]),
                       0, -spacing, grid["north"] - int(south[0, 0]))
    # Rasterio owns the TIFF round trip and native nodata mask.
    with MemoryFile() as storage:
        with storage.open(driver="GTiff", height=shape[0], width=shape[1], count=1,
                          dtype="uint16", transform=transform, crs=CRS, nodata=0) as dataset:
            dataset.write(raw.astype(np.uint16), 1)
            if masked_coastal:
                dataset.write_mask(np.where((east == 60) & (south == 0), 0, 255).astype(np.uint8))
            scale = 0.0002 if masked_coastal else 0.0001
            return dataset.read(1), dataset.read_masks(1) != 0, dataset.transform, scale, -shift / 10000


def warp(source, source_transform, grid, method):
    destination = np.zeros((grid["height"], grid["width"]), dtype=source.dtype)
    reproject(source, destination, src_transform=source_transform, src_crs=CRS,
              dst_transform=Affine(10, 0, grid["west"], 0, -10, grid["north"]),
              dst_crs=CRS, resampling=method)
    return destination


def normalized_difference(first, second):
    denominator = first + second
    usable = np.isfinite(denominator) & (np.abs(denominator) > 1e-6)
    return np.divide(first - second, denominator, where=usable,
                     out=np.full(first.shape, np.nan)), usable


def evaluate_slice(description, bounds, grid, cohort_index, slice_index):
    native = [read_native_band(description, bounds, grid, name, spacing, cohort_index, slice_index)
              for name, spacing in BANDS]
    classification, classification_validity, classification_transform, _, _ = native[-1]
    clear = classification_validity & np.isin(classification, (4, 5, 6))
    left, top, right, bottom = bounds
    footprint = np.zeros((grid["height"], grid["width"]), dtype=bool)
    footprint[top:bottom, left:right] = True
    aligned, calibrated = [], []
    for (name, spacing), (raw, present, transform, scale, offset) in zip(BANDS, native):
        if name == "scl":
            labels = warp(classification.astype(np.uint32), classification_transform, grid, Resampling.nearest)
            valid = (labels != 0) & footprint
            values = np.where(valid, labels, MISSING)
        else:
            reflectance = np.where(present, raw.astype(np.float64) * scale + offset, np.nan)
            if spacing == 10:
                clear_on_band = clear.repeat(2, axis=0).repeat(2, axis=1)
            elif spacing == 60:
                clear_on_band = clear.reshape(raw.shape[0], 3, raw.shape[1], 3).all(axis=(1, 3))
            else:
                clear_on_band = clear
            usable = clear_on_band & present
            calibrated.append({"values": reflectance, "validity": present, "clearValidity": usable,
                               "invalidCount": int((~present).sum())})
            # Warp the validity as a numeric plane. Reject a destination if any nonzero
            # bilinear tap was absent. GDAL's nodata-aware interpolator alone may renormalize.
            coverage = warp(usable.astype(np.float64), transform, grid, Resampling.bilinear)
            values = warp(np.where(usable, reflectance, 0), transform, grid, Resampling.bilinear)
            valid = footprint & (coverage >= 1 - 1e-12)
            values = np.where(valid, values, np.nan)
        aligned.append({"values": values, "validity": valid, "invalidCount": int((~valid).sum())})
    vegetation, vegetation_validity = normalized_difference(aligned[1]["values"], aligned[0]["values"])
    burn_ratio, burn_ratio_validity = normalized_difference(aligned[1]["values"], aligned[2]["values"])
    return {
        "raw": [{"values": raw, "validity": present, "complete": 1} for raw, present, _, _, _ in native],
        "calibrated": calibrated, "aligned": aligned,
        "vegetation": vegetation, "vegetationValidity": vegetation_validity,
        "burnRatio": burn_ratio, "burnRatioValidity": burn_ratio_validity
    }


def temporal_composite(acquisitions):
    spectral_pairs = np.stack([np.stack((acquisition["vegetation"], acquisition["burnRatio"]), axis=-1)
                               for acquisition in acquisitions], axis=2)
    usable = np.isfinite(spectral_pairs).all(axis=-1)
    distance = np.linalg.norm(spectral_pairs[:, :, :, None, :] - spectral_pairs[:, :, None, :, :],
                              axis=-1)
    scores = np.where(usable, np.nansum(distance, axis=-1), np.inf)
    winners = scores.argmin(axis=-1)
    composite = np.take_along_axis(spectral_pairs, winners[..., None, None], axis=2)[:, :, 0, :]
    valid = usable.any(axis=-1)
    return {"acquisitions": acquisitions,
            "vegetation": np.where(valid, composite[..., 0], np.nan),
            "burnRatio": np.where(valid, composite[..., 1], np.nan),
            "validity": valid, "sliceIndex": np.where(valid, winners, MISSING), "status": ~valid}


def evaluate_tile(tile):
    cohorts = [temporal_composite([
        evaluate_slice(description, cohort["pixelBounds"], tile["grid"], cohort_index, slice_index)
        for slice_index, description in enumerate(cohort["acquisitions"])
    ]) for cohort_index, cohort in enumerate(tile["cohorts"])]
    primary, fallback = cohorts
    valid = primary["validity"] | fallback["validity"]
    mosaic = {"validity": valid,
              "sourceIndex": np.where(primary["validity"], 0, np.where(valid, 1, MISSING))}
    for product in ("vegetation", "burnRatio"):
        mosaic[product] = np.where(primary["validity"], primary[product], fallback[product])
    return {"cohorts": cohorts, "mosaic": mosaic}


def serializable(value):
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating):
            flat = value.ravel()
            return np.where(np.isfinite(flat), flat.astype(object), None).tolist()
        return value.ravel().astype(np.int64).tolist()
    if isinstance(value, list):
        return [serializable(item) for item in value]
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    return value


def compare_capture(actual, expected, path="result"):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare_capture(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        np.testing.assert_equal(len(actual), len(expected), err_msg=path)
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            compare_capture(actual_item, expected_item, f"{path}[{index}]")
    elif isinstance(expected, np.ndarray):
        flat = expected.ravel()
        if np.issubdtype(flat.dtype, np.floating):
            np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), flat, rtol=0, atol=2e-6,
                                       equal_nan=True, err_msg=path)
        else:
            np.testing.assert_array_equal(actual, flat.astype(np.int64), err_msg=path)
    else:
        np.testing.assert_equal(actual, expected, err_msg=path)


def qualify_asset(entry):
    """Read exactly the same native cell from the COG and an independent SAFE product."""
    root = ElementTree.parse(entry["safeMetadata"]).getroot()
    quantification = float(root.findtext(".//{*}BOA_QUANTIFICATION_VALUE"))
    band_id = SAFE_BAND_IDS[entry["band"]]
    offsets = {int(element.get("band_id")): float(element.text)
               for element in root.findall(".//{*}BOA_ADD_OFFSET")}
    if offsets and band_id not in offsets:
        raise ValueError(f"missing SAFE offset for {entry['band']}")
    safe_offset = offsets.get(band_id, 0)
    scale = 1 / quantification
    samples = []
    with rasterio.open(entry["href"]) as cog, rasterio.open(entry["safeImage"]) as safe:
        if cog.crs != safe.crs or cog.res != safe.res:
            raise ValueError(f"different native grids for {entry['href']}")
        for column, row in entry["pixels"]:
            # Compare the original grids at coincident cell centers with no resampling.
            center = cog.xy(row, column)
            safe_row, safe_column = safe.index(*center)
            np.testing.assert_allclose(safe.xy(safe_row, safe_column), center, rtol=0, atol=1e-6)
            cog_value = cog.read(1, window=Window(column, row, 1, 1), masked=True)[0, 0]
            safe_value = safe.read(1, window=Window(safe_column, safe_row, 1, 1), masked=True)[0, 0]
            if np.ma.is_masked(cog_value) or np.ma.is_masked(safe_value) or not cog_value or not safe_value:
                continue
            samples.append({"column": column, "row": row, "storedValue": int(cog_value),
                            "reflectance": (int(safe_value) + safe_offset) * scale})
    if not 2 <= len(samples) <= 16 or len({sample["storedValue"] for sample in samples}) < 2:
        raise ValueError(f"expected 2–16 valid samples with distinct DN for {entry['href']}")
    offsets = [sample["reflectance"] - sample["storedValue"] * scale for sample in samples]
    offset = round(float(np.median(offsets)), 12)
    np.testing.assert_allclose(offsets, offset, rtol=0, atol=1e-7, err_msg=entry["href"])
    return {"referenceHref": entry["referenceHref"], "scale": scale, "offset": offset, "samples": samples}


def qualify_pinned_assets(path):
    entries = json.loads(path.read_text())
    required = {(item, band) for item in PINNED_ITEMS for band in SAFE_BAND_IDS}
    supplied = {(entry["itemId"], entry["band"]) for entry in entries}
    if supplied != required or len(entries) != len(required):
        raise ValueError("expected one independently retrieved SAFE pair per pinned item and reflectance band")
    if any(f"/{entry['itemId']}/" not in entry["href"] for entry in entries):
        raise ValueError("COG URLs must identify the pinned item")
    return {entry["href"]: qualify_asset(entry) for entry in entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual", type=Path)
    parser.add_argument("--qualify", type=Path)
    parser.add_argument("--reference-version", default="dixie-calibration-v1")
    arguments = parser.parse_args()
    if arguments.qualify:
        print(json.dumps({
            "version": arguments.reference_version,
            "references": qualify_pinned_assets(arguments.qualify)
        }, allow_nan=False, indent=2))
        raise SystemExit
    fixture_path = (
        Path(__file__).resolve().parents[4] / "examples/deck/spatial-analysis-showcase/src"
        / "scenes/sentinel-l2a/sentinel-l2a-tile.json"
    )
    fixture = json.loads(fixture_path.read_text())
    result = evaluate_tile(fixture)
    first, middle, last = result["cohorts"][0]["acquisitions"]
    np.testing.assert_array_equal(first["aligned"][4]["values"][0, 6:10], [4, 4, 9, 9])
    np.testing.assert_allclose(first["aligned"][3]["values"][1, 1], 0.22)
    np.testing.assert_allclose(middle["calibrated"][3]["values"][1, :2], [0, -0.05])
    np.testing.assert_array_equal(last["burnRatioValidity"][0, 8:10], [True, False])
    np.testing.assert_allclose(result["mosaic"]["vegetation"][0, 1], 0.6)
    np.testing.assert_allclose(result["mosaic"]["burnRatio"][0, 1], 13 / 27)
    np.testing.assert_allclose(result["mosaic"]["vegetation"][0, 9], 0.5)
    np.testing.assert_array_equal(result["mosaic"]["sourceIndex"][0, 6:12], [0, 0, 0, 1, 1, 1])
    np.testing.assert_equal(result["mosaic"]["sourceIndex"][5, 10], MISSING)
    if arguments.actual:
        compare_capture(json.loads(arguments.actual.read_text()), result)
    print(json.dumps(serializable(result), allow_nan=False))
