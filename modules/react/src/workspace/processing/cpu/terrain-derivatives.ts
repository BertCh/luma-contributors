// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_WGS84_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from '@luma-contributors/analysis/analysis-core';
import {yieldPointWork} from '../points-grid';
import {getGrid, rasterResult} from '../raster-grid';
import type {ToolImplementation} from '../types';
import {getNoDataValue, packRasterBand, RASTER_BATCH_SIZE} from './cp-1-raster';

const DEGREES_TO_RADIANS = Math.PI / 180;
const WGS84_ECCENTRICITY_SQUARED = GPU_WGS84_FLATTENING * (2 - GPU_WGS84_FLATTENING);

function extrapolate(edge: number, firstInward: number, secondInward: number) {
  if (!Number.isFinite(edge) || !Number.isFinite(firstInward)) return NaN;
  // Evaluate the quadratic one pixel beyond the edge, or the line if the third sample is missing.
  return Math.fround(
    Number.isFinite(secondInward)
      ? edge + 2 * (edge - firstInward) - (firstInward - secondInward)
      : edge + (edge - firstInward)
  );
}

function padElevation(elevation: Float32Array, width: number, height: number) {
  const stride = width + 2;
  const padded = new Float32Array(stride * (height + 2));
  for (let row = 0; row < height; row++)
    padded.set(elevation.subarray(row * width, (row + 1) * width), (row + 1) * stride + 1);
  const bottom = height * stride;
  for (let column = 1; column <= width; column++) {
    padded[column] = extrapolate(
      padded[stride + column],
      padded[2 * stride + column],
      padded[3 * stride + column]
    );
    const edge = bottom + column;
    padded[edge + stride] = extrapolate(
      padded[edge],
      padded[edge - stride],
      padded[edge - 2 * stride]
    );
  }
  // Extend columns after rows, including the four corners of the padded grid.
  for (let row = 0; row < padded.length; row += stride) {
    padded[row] = extrapolate(padded[row + 1], padded[row + 2], padded[row + 3]);
    const edge = row + width;
    padded[edge + 1] = extrapolate(padded[edge], padded[edge - 1], padded[edge - 2]);
  }
  return padded;
}

const terrainDerivatives: ToolImplementation = {
  difference:
    'CPU uses float64 Horn gradients, WGS84 scaling, and illumination before storing float32 raster bands. Rounding may differ from WebGPU.',
  async run(input) {
    input.signal.throwIfAborted();
    const grid = getGrid(input);
    const {width, height, spacing, origin} = grid;
    if (width < 3 || height < 3)
      throw new Error('Include at least three rows and columns of elevation cells.');
    const {values} = input;
    const elevation = packRasterBand(input, grid, 'field', getNoDataValue(input));
    const {getGPUTerrainDerivativesParameterValues} = await import(
      '@luma-contributors/analysis/gpu-terrain'
    );
    const [widthDegrees, heightDegrees, zFactor, azimuth, altitude, northEdge, southEdge] =
      getGPUTerrainDerivativesParameterValues(
        {
          zFactor: Number(values['zFactor']),
          azimuthDegrees: Number(values['azimuth']),
          altitudeDegrees: Number(values['altitude'])
        },
        {
          width,
          height,
          pixelInterpretation: 'area',
          affine: [spacing[0], 0, origin[0], 0, -spacing[1], origin[1]]
        }
      );
    const azimuthRadians = azimuth * DEGREES_TO_RADIANS;
    const altitudeRadians = altitude * DEGREES_TO_RADIANS;
    const lightEast = Math.sin(azimuthRadians) * Math.cos(altitudeRadians);
    const lightNorth = Math.cos(azimuthRadians) * Math.cos(altitudeRadians);
    const lightUp = Math.sin(altitudeRadians);
    const size = elevation.length;
    const slope = new Float32Array(size).fill(NaN);
    const aspect = new Float32Array(size).fill(NaN);
    const hillshade = new Float32Array(size).fill(NaN);
    const padded = padElevation(elevation, width, height);
    const stride = width + 2;
    for (let row = 0; row < height; row++) {
      const latitude =
        (northEdge + (southEdge - northEdge) * ((row + 0.5) / height)) * DEGREES_TO_RADIANS;
      const curvature = 1 - WGS84_ECCENTRICITY_SQUARED * Math.sin(latitude) ** 2;
      const primeVertical =
        (GPU_WGS84_SEMI_MAJOR_AXIS_METERS * DEGREES_TO_RADIANS) / Math.sqrt(curvature);
      const eastMeters = widthDegrees * primeVertical * Math.cos(latitude);
      const northMeters =
        (heightDegrees * primeVertical * (1 - WGS84_ECCENTRICITY_SQUARED)) / curvature;
      for (let column = 0; column < width; column++) {
        const index = row * width + column;
        if (index % RASTER_BATCH_SIZE === 0)
          await yieldPointWork(input, index / size, 'Computing terrain derivatives');
        const center = (row + 1) * stride + column + 1;
        const west = padded[center - 1];
        const east = padded[center + 1];
        const north = padded[center - stride];
        const south = padded[center + stride];
        const northWest = padded[center - stride - 1];
        const northEast = padded[center - stride + 1];
        const southWest = padded[center + stride - 1];
        const southEast = padded[center + stride + 1];
        const eastGradient =
          (zFactor * (northEast - northWest + 2 * (east - west) + (southEast - southWest))) /
          (8 * eastMeters);
        const northGradient =
          (zFactor * (northWest - southWest + 2 * (north - south) + (northEast - southEast))) /
          (8 * northMeters);
        const magnitude = Math.hypot(eastGradient, northGradient);
        if (
          !Number.isFinite(elevation[index]) ||
          !Number.isFinite(magnitude) ||
          !Number.isFinite(lightUp) ||
          !Number.isFinite(lightEast) ||
          !(eastMeters > 0 && northMeters > 0)
        )
          continue;
        slope[index] = Math.atan(magnitude) / DEGREES_TO_RADIANS;
        const downslope = Math.atan2(-eastGradient, -northGradient) / DEGREES_TO_RADIANS;
        const bearing = Math.fround(downslope < 0 ? downslope + 360 : downslope);
        aspect[index] = magnitude === 0 ? -1 : bearing === 360 ? 0 : bearing;
        hillshade[index] = Math.max(
          0,
          (lightUp - eastGradient * lightEast - northGradient * lightNorth) /
            Math.hypot(magnitude, 1)
        );
      }
    }
    const dataset = rasterResult(
      input,
      grid,
      'Relief',
      String(values['display']),
      {Slope: slope, Aspect: aspect, Hillshade: hillshade},
      String(values['field']) +
        ' · ' +
        values['zFactor'] +
        ' m/unit · sun ' +
        values['azimuth'] +
        '° / ' +
        values['altitude'] +
        '°',
      'Ocean'
    );
    input.progress?.(1, 'Computed terrain derivatives');
    return dataset;
  }
};

export default terrainDerivatives;
