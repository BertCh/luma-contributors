// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Named limits and compositing constants shared by the splat contributors. Each constant states
 * why it exists, so a refusal at construction can name the limit that failed.
 */

/** Float32 words per splat row in a frame's `records` view: mean, depth, conic, amplitude, radius. */
export const GPU_SPLAT_FRAME_RECORD_STRIDE = 8;

/**
 * Largest alpha one splat contributes at one position. The published 3D Gaussian splatting
 * compositing rule caps alpha so the transmittance never reaches exactly zero in one step.
 */
export const GPU_SPLAT_MAXIMUM_ALPHA = 0.99;

/** Default smallest alpha that contributes at a position: one 8-bit colour step. */
export const GPU_SPLAT_DEFAULT_MINIMUM_ALPHA = 1 / 255;

/** Default accumulated opacity at which to select the first positive-weight surface. */
export const GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY = 0.5;

/** Transmittance below which front-to-back compositing stops; later splats change nothing visible. */
export const GPU_SPLAT_TRANSMITTANCE_FLOOR = 1e-4;

/** Default screen-space low-pass variance in square pixels added to a projected covariance. */
export const GPU_SPLAT_DEFAULT_LOW_PASS_VARIANCE = 0.3;

/** Default support radius of a projected splat, in standard deviations of its major axis. */
export const GPU_SPLAT_DEFAULT_SUPPORT_SIGMA = 3;

/** Default tile edge in pixels. Matches `SPLAT_TILE_SIZE_PIXELS` of the published renderer. */
export const GPU_SPLAT_DEFAULT_TILE_SIZE = 16;

/** Largest tile edge in pixels. A tile is one unit of the per-pixel list walk. */
export const GPU_SPLAT_MAXIMUM_TILE_SIZE = 64;

/**
 * Largest image or section axis in pixels, bounding the float32 coordinate and addressing range.
 * An allocated raster must also fit the device's storage-binding size. A square at this axis
 * limit needs 256 MiB per scalar raster, so a 128 MiB binding accepts smaller shapes.
 */
export const GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS = 8192;

/** Default number of listed splats one pixel walks before reporting `candidateOverflow`. */
export const GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS = 4096;

/**
 * Largest accepted per-tile walk. The walk is a loop inside one invocation, bounded by this
 * capacity (contributor contract section 2).
 */
export const GPU_SPLAT_MAXIMUM_TILE_SPLATS = 65536;

/** Float32 words of a packed camera: view matrix, scales, principal point, near and far. */
export const GPU_SPLAT_CAMERA_PARAMETER_LENGTH = 24;
