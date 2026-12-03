// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Upper bound for camera range and axial depth, leaving headroom for float32 arithmetic. @internal */
export const MAXIMUM_CAMERA_DEPTH = 10_000_000;
/** Positive lower bound for camera range and axial depth. Zero is reserved for a miss. @internal */
export const MINIMUM_CAMERA_DEPTH = Math.fround(0.0001);
/** Smallest positive quantization step. Zero disables quantization. @internal */
export const MINIMUM_CAMERA_DEPTH_RESOLUTION = Math.fround(0.000001);
