// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {
  getGPUSplatCameraParameterValues,
  type GPUSplatOrthographicCamera,
  type GPUSplatPerspectiveCamera
} from '../../../src/splat-analysis/operations/splat-camera';
import {SPLAT_CAMERA_LAYOUT} from '../../../src/splat-analysis/operations/splat-camera-layout';

export type SemanticVoxelTestCamera = GPUSplatPerspectiveCamera | GPUSplatOrthographicCamera;
type Coordinates = readonly [number, number, number];

export type SemanticVoxelTestGrid = {
  origin: Coordinates;
  dimensions: Coordinates;
  voxelSize: number;
  featureCount: number;
};

export type SemanticVoxelTestFrame = {
  width: number;
  height: number;
  camera: SemanticVoxelTestCamera;
  depth: Float32Array;
  values: Float32Array;
  depthValidity?: Uint32Array;
  mask?: Uint32Array;
  pixelWeights?: Float32Array;
  occupancy?: Uint32Array;
  occupancyComplete?: number;
  inputComplete?: number;
  reset?: boolean;
};

type SemanticVoxelState = {
  mean: Float32Array;
  weightSum: Float32Array;
  validity: Uint32Array;
};

/**
 * Reference for finite, local test-camera poses. It solves R * scene = camera - t by
 * scalar dot products, groups hits by direct float64 floor, and accumulates float64
 * sufficient statistics across all submissions. The host packers supply the same encoded inputs
 * as the GPU. Geometry and accumulation use independent float64 arithmetic.
 */
export function createSemanticVoxelOracle(grid: SemanticVoxelTestGrid) {
  const [columns, rows, layers] = grid.dimensions;
  const cellCount = columns * rows * layers;
  const {featureCount} = grid;
  const [originColumn, originRow, originLayer, voxelSize] =
    getGPUVolumeVoxelizationParameterValues(grid);
  const origin = [originColumn, originRow, originLayer];
  const sums = new Float64Array(cellCount * featureCount);
  const weights = new Float64Array(cellCount);

  function read(): SemanticVoxelState {
    const mean = Float32Array.from(
      sums,
      (sum, index) => sum / weights[Math.floor(index / featureCount)]
    );
    const weightSum = Float32Array.from(weights);
    const validity = Uint32Array.from(weights, weight => Number(weight > 0));
    return {mean, weightSum, validity};
  }

  function submit(frame: SemanticVoxelTestFrame) {
    const inputIncomplete = Number(
      (frame.inputComplete !== undefined && frame.inputComplete !== 1) ||
        (frame.occupancyComplete !== undefined && frame.occupancyComplete !== 1)
    );
    let invalidCount = 0;
    if (inputIncomplete) return {invalidCount, inputIncomplete, complete: 0};
    if (frame.reset) {
      sums.fill(0);
      weights.fill(0);
    }
    const {camera} = frame;
    const packed = getGPUSplatCameraParameterValues(camera);
    const principalColumn = packed[SPLAT_CAMERA_LAYOUT.principalPointX];
    const principalRow = packed[SPLAT_CAMERA_LAYOUT.principalPointY];
    const scaleColumn = packed[SPLAT_CAMERA_LAYOUT.scaleX];
    const scaleRow = packed[SPLAT_CAMERA_LAYOUT.scaleY];
    const near = packed[SPLAT_CAMERA_LAYOUT.near];
    const far = packed[SPLAT_CAMERA_LAYOUT.far];
    for (let pixel = 0; pixel < frame.depth.length; pixel++) {
      if (frame.depthValidity?.[pixel] === 0 || frame.mask?.[pixel] === 0) continue;
      const weight = frame.pixelWeights?.[pixel] ?? 1;
      if (weight === 0) continue;
      const depth = frame.depth[pixel];
      if (!Number.isFinite(depth) || (camera.kind === 'perspective' && depth <= 0)) {
        invalidCount++;
        continue;
      }
      if (depth < near || depth > far) continue;
      const horizontal = (pixel % frame.width) + 0.5 - principalColumn;
      const vertical = Math.floor(pixel / frame.width) + 0.5 - principalRow;
      const depthScale = camera.kind === 'perspective' ? depth : 1;
      const shifted = [
        (horizontal * depthScale) / scaleColumn - packed[12],
        (vertical * depthScale) / scaleRow - packed[13],
        depth - packed[14]
      ];
      const position = origin.map((_, axis) =>
        shifted.reduce(
          (sum, coordinate, cameraAxis) => sum + coordinate * packed[4 * axis + cameraAxis],
          0
        )
      );
      if (
        packed[SPLAT_CAMERA_LAYOUT.hasNadirBottomElevation] === 1 &&
        position[2] < packed[SPLAT_CAMERA_LAYOUT.nadirBottomElevation]
      )
        continue;
      const [column, row, layer] = position.map((coordinate, axis) =>
        Math.floor((coordinate - origin[axis]) / voxelSize)
      );
      if (column < 0 || column >= columns || row < 0 || row >= rows || layer < 0 || layer >= layers)
        continue;
      const voxel = column + columns * (row + rows * layer);
      if (frame.occupancy && (frame.occupancy[voxel >>> 5] & (1 << (voxel & 31))) === 0) continue;
      const valueRow = frame.values.subarray(pixel * featureCount, (pixel + 1) * featureCount);
      if (
        !Number.isFinite(weight) ||
        weight < 1 / 65536 ||
        weight > 65536 ||
        valueRow.some(value => !Number.isFinite(value) || Math.abs(value) > 65536)
      ) {
        invalidCount++;
        continue;
      }
      const previousWeight = weights[voxel];
      weights[voxel] += weight;
      for (const [feature, value] of valueRow.entries()) {
        const address = voxel * featureCount + feature;
        const term = value * weight;
        sums[address] = previousWeight === 0 ? term : sums[address] + term;
      }
    }
    return {invalidCount, inputIncomplete, complete: Number(invalidCount === 0)};
  }

  return {submit, read};
}
