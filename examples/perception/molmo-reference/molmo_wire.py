# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Validate decoded Molmo elements against the SP-QUERY-01 wire reader before publication."""

import math

MAXIMUM_SAFE_INDEX = (1 << 53) - 1
MAXIMUM_MASK_PIXELS = (1 << 32) - 1
MAXIMUM_RUN_DIGITS = 7
POINT_TYPES = {"points", "points_3d", "points_normal", "video_points", "video_tracks"}
GROUNDING_TYPES = {*POINT_TYPES, "segmentation", "bounding_boxes_3d", "camera_intrinsics"}


def require(condition, path, description):
    if not condition:
        raise ValueError(f"decoder {path} {description}")


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_clip_time(value):
    return is_finite_number(value) and value >= 0


def is_index(value):
    return is_finite_number(value) and 0 <= value <= MAXIMUM_SAFE_INDEX and value == int(value)


def is_vector(value, length):
    return isinstance(value, list) and len(value) == length and all(map(is_finite_number, value))


def is_matrix(value):
    return isinstance(value, list) and len(value) == 3 and all(is_vector(row, 3) for row in value)


def validate_mask(mask, path):
    require(isinstance(mask, dict), path, "must be a COCO RLE object")
    dimensions, counts = mask.get("size"), mask.get("counts")
    require(isinstance(dimensions, list) and len(dimensions) == 2 and all(map(is_index, dimensions)),
            f"{path}.size", "must be a [height, width] integer pair")
    height, width = map(int, dimensions)
    pixels = height * width
    require(height > 0 and width > 0 and pixels <= MAXIMUM_MASK_PIXELS, f"{path}.size",
            f"must have positive dimensions and at most {MAXIMUM_MASK_PIXELS} pixels")
    counts_path = f"{path}.counts"
    require(isinstance(counts, str) or (isinstance(counts, list) and all(map(is_index, counts))),
            counts_path, "must be a compressed string or nonnegative integer runs")
    if isinstance(counts, list):
        require(sum(map(int, counts)) == pixels, counts_path, "must cover exactly height * width pixels")
        return

    # COCO uses signed base-32 digits. From the fourth run, an encoded value
    # is relative to the run two positions back. Only those two runs are needed.
    cursor = run_index = covered = previous = second_previous = 0
    while cursor < len(counts):
        difference, place = 0, 1
        for _ in range(MAXIMUM_RUN_DIGITS):
            require(cursor < len(counts), counts_path, "must use complete COCO base-32 runs")
            digit = ord(counts[cursor]) - 48
            cursor += 1
            require(0 <= digit <= 63, counts_path, "must use COCO base-32 characters")
            difference += (digit & 31) * place
            place *= 32
            if not digit & 32:
                if digit & 16:
                    difference -= place
                break
        else:
            raise ValueError(f"decoder {counts_path} must use COCO runs of at most seven digits")
        run = difference + (second_previous if run_index >= 3 else 0)
        require(0 <= run <= pixels - covered, counts_path, "must contain nonnegative runs within the mask size")
        covered += run
        second_previous, previous = previous, run
        run_index += 1
    require(covered == pixels, counts_path, "must cover exactly height * width pixels")


def validate_coordinate(coordinate, kind, path):
    require(isinstance(coordinate, dict), path, "must be a coordinate object")
    require(is_index(coordinate.get("mm_ix")), f"{path}.mm_ix", "must be a nonnegative safe integer")
    if kind in POINT_TYPES:
        for name in ("x", "y"):
            require(is_finite_number(coordinate.get(name)), f"{path}.{name}", "must be finite")
            normalized = coordinate.get(f"{name}_norm")
            require(normalized is None or is_finite_number(normalized), f"{path}.{name}_norm", "must be finite or null")
    if kind in ("points_3d", "points_normal") and "time" in coordinate:
        require(is_clip_time(coordinate["time"]), f"{path}.time", "must be finite and nonnegative")
    if kind == "points_3d":
        require(is_finite_number(coordinate.get("depth")), f"{path}.depth", "must be finite")
    elif kind == "points_normal":
        fields = ("nx", "ny", "nz")
        require(all(is_finite_number(coordinate.get(name)) for name in fields) or
                all(name in coordinate and coordinate[name] is None for name in fields),
                path, "must supply three finite normal components or three nulls")
    elif kind in ("video_points", "video_tracks"):
        require(is_clip_time(coordinate.get("time")), f"{path}.time", "must be finite and nonnegative")
        if kind == "video_tracks" or "object_id" in coordinate:
            require(is_index(coordinate.get("object_id")), f"{path}.object_id", "must be a nonnegative safe integer")
    elif kind == "camera_intrinsics":
        for name in ("hfov", "vfov"):
            field = coordinate.get(name)
            require(is_finite_number(field) and 0 < field < 180, f"{path}.{name}", "must be in (0, 180)")
    elif kind == "bounding_boxes_3d":
        validate_box(coordinate, path)


def validate_box(box, path):
    require(is_vector(box.get("center_2d"), 2), f"{path}.center_2d", "must be a finite pair")
    require(is_finite_number(box.get("depth")), f"{path}.depth", "must be finite")
    require(is_vector(box.get("size"), 3), f"{path}.size", "must be a finite triple")
    require(is_matrix(box.get("rotation")), f"{path}.rotation", "must be a finite 3x3 matrix")
    for name, length in (
        ("center", 3), ("camera_center", 3), ("center_2d_norm", 2), ("reference_point_2d", 2),
        ("reference_point_2d_norm", 2), ("bbox_2d", 4), ("bbox_2d_norm", 4),
    ):
        field = box.get(name)
        require(field is None or is_vector(field, length), f"{path}.{name}",
                f"must be an array of {length} finite numbers or null")
    require("center" not in box or "camera_center" not in box or box["center"] == box["camera_center"], path,
            "center and camera_center must agree when both are supplied")
    time, object_id = box.get("time"), box.get("object_id")
    require(time is None or (is_finite_number(time) and time >= 0), f"{path}.time", "must be nonnegative or null")
    require(object_id is None or is_index(object_id), f"{path}.object_id", "must be a nonnegative safe integer or null")
    if box.get("mask_2d") is not None:
        validate_mask(box["mask_2d"], f"{path}.mask_2d")


def validate_wire_element(element, index):
    path = f"multi_modal[{index}]"
    require(isinstance(element, dict), path, "must be a grounding object")
    kind = element.get("type")
    require(isinstance(kind, str) and kind in GROUNDING_TYPES, f"{path}.type", "must be a supported Molmo grounding type")
    label, confidence = element.get("label"), element.get("confidence")
    require(label is None or isinstance(label, str), f"{path}.label", "must be text or null")
    require("grounding_id" not in element or is_index(element["grounding_id"]), f"{path}.grounding_id",
            "must be a nonnegative safe integer")
    require(confidence is None or (is_finite_number(confidence) and 0 <= confidence <= 1), f"{path}.confidence",
            "must be in [0, 1] or null")
    require("text" not in element or isinstance(element["text"], str), f"{path}.text", "must be a string")
    if kind == "segmentation":
        masks, media_indices = element.get("masks"), element.get("mm_ids")
        require(isinstance(masks, list), f"{path}.masks", "must be an array")
        require(media_indices is None or (isinstance(media_indices, list) and len(media_indices) == len(masks)
                and all(map(is_index, media_indices))), f"{path}.mm_ids", "must have one nonnegative index per mask or be null")
        if "times" in element:
            times = element["times"]
            require(isinstance(times, list) and len(times) == len(masks) and all(map(is_clip_time, times)),
                    f"{path}.times", "must contain one nonnegative clip time per mask")
        for mask_index, mask in enumerate(masks):
            validate_mask(mask, f"{path}.masks[{mask_index}]")
        return

    coordinates = element.get("coordinates")
    require(isinstance(coordinates, list), f"{path}.coordinates", "must be an array")
    for coordinate_index, coordinate in enumerate(coordinates):
        validate_coordinate(coordinate, kind, f"{path}.coordinates[{coordinate_index}]")
    if kind == "points":
        require("ordered" not in element or type(element["ordered"]) is bool, f"{path}.ordered", "must be boolean")
    elif kind == "points_normal":
        flags = element.get("flags")
        require(flags is None or (isinstance(flags, list) and len(flags) == len(coordinates) and all(map(is_index, flags))),
                f"{path}.flags", "must have one nonnegative integer per normal or be null")
    elif kind == "bounding_boxes_3d":
        intrinsics = element.get("K")
        require(intrinsics is None or is_matrix(intrinsics), f"{path}.K", "must be a finite 3x3 matrix or null")
