// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH,
  SURF_ZONE_METRICS_SLOTS,
  getGPUSurfZoneMetricsParameterValues,
  type GPUSurfZoneMetricsSettings
} from './surf-zone-metrics-parameters';

/** Input of {@link computeSurfZoneMetricsOnCPU}. */
export type CPUSurfZoneMetricsInput = {
  /** The grid `GPUSurfZoneMetrics` would be built with. */
  grid: GPURasterMetadata;
  /** Bed elevation per cell, row-major, positive up. NaN marks no data. */
  elevation: Float32Array;
  /** Optional validity per cell; zero marks no data. */
  elevationValidity?: Uint32Array;
  /** Significant height before breaking per cell, as `GPUWaveBreaking` publishes it. */
  unbrokenHeight: Float32Array;
  /** `[column, row]` unit vectors of wave travel, two values per cell. */
  direction: Float32Array;
  /** The settings `getGPUSurfZoneMetricsParameterValues` would pack. */
  settings: GPUSurfZoneMetricsSettings;
};

/** Result of {@link computeSurfZoneMetricsOnCPU}: the outputs of `GPUSurfZoneMetrics`. */
export type CPUSurfZoneMetricsResult = {
  saturation: Float32Array;
  iribarren: Float32Array;
  peelAngle: Float32Array;
  validity: Uint32Array;
};

/**
 * CPU reference for `GPUSurfZoneMetrics`: the same saturation ratio, and the same Iribarren
 * number and peel angle from the same central differences of the bed, taking the same settings.
 *
 * What differs from the GPU contributor: values are evaluated in float64 from the packed float32
 * parameters and rounded to float32 at output.
 */
export function computeSurfZoneMetricsOnCPU(
  input: CPUSurfZoneMetricsInput
): CPUSurfZoneMetricsResult {
  const {grid, elevation, elevationValidity, unbrokenHeight, direction} = input;
  const {width, height} = grid;
  const cellCount = width * height;
  if (elevation.length !== cellCount || unbrokenHeight.length !== cellCount) {
    throw new Error('surf-zone-metrics inputs must contain one value per cell');
  }
  if (direction.length !== cellCount * 2) {
    throw new Error('surf-zone-metrics direction must contain two values per cell');
  }
  if (elevationValidity && elevationValidity.length !== cellCount) {
    throw new Error('surf-zone-metrics elevationValidity must contain one value per cell');
  }
  const parameters = getGPUSurfZoneMetricsParameterValues(
    input.settings,
    grid,
    new Float32Array(GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH)
  );
  const cellSize = parameters[SURF_ZONE_METRICS_SLOTS.cellSize];
  const waterLevel = parameters[SURF_ZONE_METRICS_SLOTS.waterLevel];
  const minimumDepth = parameters[SURF_ZONE_METRICS_SLOTS.minimumDepth];
  const breakerIndex = parameters[SURF_ZONE_METRICS_SLOTS.breakerIndex];
  const wavelength = parameters[SURF_ZONE_METRICS_SLOTS.deepWaterWavelength];

  const result: CPUSurfZoneMetricsResult = {
    saturation: new Float32Array(cellCount),
    iribarren: new Float32Array(cellCount),
    peelAngle: new Float32Array(cellCount).fill(NaN),
    validity: new Uint32Array(cellCount)
  };
  // The kernel's tests: an elevation or a height outside float32's ordinary range is no data, and
  // depth is rounded to float32 before it is compared.
  const hasElevation = (cell: number) =>
    elevation[cell] > -1e30 &&
    elevation[cell] < 1e30 &&
    (!elevationValidity || elevationValidity[cell] !== 0);
  const getUnbroken = (cell: number) =>
    unbrokenHeight[cell] > 0 && unbrokenHeight[cell] < 1e30 ? unbrokenHeight[cell] : 0;
  for (let cell = 0; cell < cellCount; cell++) {
    const depth = Math.fround(waterLevel - elevation[cell]);
    if (!hasElevation(cell) || !(depth > minimumDepth)) continue;
    result.validity[cell] = 1;
    const unbroken = getUnbroken(cell);
    result.saturation[cell] = (unbroken * Math.SQRT1_2) / (breakerIndex * depth);
  }
  // A central difference that falls back to the cell itself where a neighbour is unusable.
  const getDifference = (
    cell: number,
    column: number,
    row: number,
    columnStep: number,
    rowStep: number,
    read: (neighbour: number) => number | undefined
  ) => {
    const sample = (sign: number) => {
      const neighbourColumn = column + sign * columnStep;
      const neighbourRow = row + sign * rowStep;
      if (
        neighbourColumn < 0 ||
        neighbourRow < 0 ||
        neighbourColumn >= width ||
        neighbourRow >= height
      ) {
        return undefined;
      }
      return read(neighbourRow * width + neighbourColumn);
    };
    const center = read(cell) as number;
    const forward = sample(1);
    const backward = sample(-1);
    const span = (forward === undefined ? 0 : 1) + (backward === undefined ? 0 : 1);
    return span === 0 ? 0 : ((forward ?? center) - (backward ?? center)) / (span * cellSize);
  };
  const readElevation = (cell: number) =>
    result.validity[cell] === 1 ? elevation[cell] : undefined;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      if (result.validity[cell] === 0) continue;
      const depth = Math.fround(waterLevel - elevation[cell]);
      const unbroken = getUnbroken(cell);
      const local = Math.min(unbroken, breakerIndex * depth * Math.SQRT2);
      const gradientColumn = getDifference(cell, column, row, 1, 0, readElevation);
      const gradientRow = getDifference(cell, column, row, 0, 1, readElevation);
      const gradientLength = Math.hypot(gradientColumn, gradientRow);
      if (local > 0) result.iribarren[cell] = gradientLength / Math.sqrt(local / wavelength);
      const directionColumn = direction[cell * 2];
      const directionRow = direction[cell * 2 + 1];
      const directionLength = Math.hypot(directionColumn, directionRow);
      if (gradientLength > 0 && directionLength > 0) {
        const cosine =
          Math.abs(directionColumn * gradientColumn + directionRow * gradientRow) /
          (gradientLength * directionLength);
        result.peelAngle[cell] = Math.acos(Math.min(cosine, 1));
      }
    }
  }
  return result;
}
