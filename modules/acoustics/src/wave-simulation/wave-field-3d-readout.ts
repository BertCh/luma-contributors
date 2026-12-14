// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {validateWaveSpatialGrid3D} from './wave-equation-3d-grid';
import {WAVE_CELL_SOLID, type WaveSpatialGrid3D} from './wave-equation-3d-types';
import {validatePositiveWaveNumber, validateWaveCoefficient} from './wave-equation-grid';

const TEXTURE_ROW_ALIGNMENT = 256;
const BYTES_PER_PRESSURE = Float32Array.BYTES_PER_ELEMENT;
type SliceAxis = 'x' | 'y' | 'z';

/** Layout in cells and bytes for copying a Pa field into an r32float 3D texture. */
export function getWaveField3DTextureLayout(grid: WaveSpatialGrid3D): {
  format: 'r32float';
  width: number;
  height: number;
  depthOrArrayLayers: number;
  bytesPerRow: number;
  rowsPerImage: number;
  byteLength: number;
} {
  validateWaveSpatialGrid3D('getWaveField3DTextureLayout', grid);
  const {cellCountX: width, cellCountY: height, cellCountZ: depthOrArrayLayers} = grid;
  const bytesPerRow =
    Math.ceil((width * BYTES_PER_PRESSURE) / TEXTURE_ROW_ALIGNMENT) * TEXTURE_ROW_ALIGNMENT;
  return {
    format: 'r32float',
    width,
    height,
    depthOrArrayLayers,
    bytesPerRow,
    rowsPerImage: height,
    byteLength: bytesPerRow * height * depthOrArrayLayers
  };
}

function validateFloatField(id: string, name: string, values: Float32Array, minimum: number): void {
  validateRequirement(
    id,
    values instanceof Float32Array && values.length >= minimum,
    `${name} must have at least ${minimum} float32 entries`
  );
}

function getNonOverlappingField(
  field: Float32Array,
  target: Float32Array,
  count: number
): Float32Array {
  const overlap =
    field.buffer === target.buffer &&
    field.byteOffset < target.byteOffset + target.byteLength &&
    target.byteOffset < field.byteOffset + count * BYTES_PER_PRESSURE;
  return overlap ? field.slice(0, count) : field;
}

/** Packs the pressure field in Pa into x-fastest rows with zero-filled, 256-byte row padding. */
export function packWaveField3DForTexture(
  field: Float32Array,
  grid: WaveSpatialGrid3D,
  target?: Float32Array
): Float32Array {
  const id = 'packWaveField3DForTexture';
  const {width, height, depthOrArrayLayers, bytesPerRow, byteLength} =
    getWaveField3DTextureLayout(grid);
  const rowCount = height * depthOrArrayLayers;
  const fieldCount = width * rowCount;
  const targetCount = byteLength / BYTES_PER_PRESSURE;
  validateFloatField(id, 'field', field, fieldCount);
  target ??= new Float32Array(targetCount);
  validateFloatField(id, 'target', target, targetCount);
  const source = getNonOverlappingField(field, target, fieldCount);
  const rowStride = bytesPerRow / BYTES_PER_PRESSURE;
  for (let rowIndex = 0; rowIndex < rowCount; rowIndex++) {
    const sourceStart = rowIndex * width;
    const targetStart = rowIndex * rowStride;
    for (let x = 0; x < width; x++) target[targetStart + x] = source[sourceStart + x];
    target.fill(0, targetStart + width, targetStart + rowStride);
  }
  return target;
}

function getSliceAxisIndex(id: string, axis: SliceAxis): 0 | 1 | 2 {
  switch (axis) {
    case 'x':
      return 0;
    case 'y':
      return 1;
    case 'z':
      return 2;
    default:
      throw new Error(`${id} axis must be x, y or z`);
  }
}

/** Extracts a row-major slice in Pa, with the remaining axes in x, y, z order. */
export function extractWaveFieldSlice(
  field: Float32Array,
  grid: WaveSpatialGrid3D,
  slice: {axis: SliceAxis; index: number},
  target?: Float32Array
): Float32Array {
  const id = 'extractWaveFieldSlice';
  const cellCount = validateWaveSpatialGrid3D(id, grid);
  const axis = getSliceAxisIndex(id, slice.axis);
  const {cellCountX, cellCountY, cellCountZ} = grid;
  const dimensions = [cellCountX, cellCountY, cellCountZ];
  const strides = [1, cellCountX, cellCountX * cellCountY];
  validateCapacity(id, 'index', slice.index, 0, dimensions[axis] - 1);
  validateFloatField(id, 'field', field, cellCount);
  const horizontalAxis = axis === 0 ? 1 : 0;
  const verticalAxis = axis === 2 ? 1 : 2;
  const width = dimensions[horizontalAxis];
  const height = dimensions[verticalAxis];
  const horizontalStride = strides[horizontalAxis];
  const verticalStride = strides[verticalAxis];
  const planeStart = slice.index * strides[axis];
  target ??= new Float32Array(width * height);
  validateFloatField(id, 'target', target, width * height);
  const source = getNonOverlappingField(field, target, cellCount);
  for (let row = 0; row < height; row++) {
    const sourceStart = planeStart + row * verticalStride;
    const targetStart = row * width;
    for (let column = 0; column < width; column++) {
      target[targetStart + column] = source[sourceStart + column * horizontalStride];
    }
  }
  return target;
}

/** Converts a world coordinate in metres to the nearest slice index, clamped to the grid. */
export function getWaveFieldSliceIndex(
  grid: WaveSpatialGrid3D,
  axis: SliceAxis,
  worldCoordinate: number
): number {
  const id = 'getWaveFieldSliceIndex';
  validateWaveSpatialGrid3D(id, grid);
  const axisIndex = getSliceAxisIndex(id, axis);
  validateRequirement(id, Number.isFinite(worldCoordinate), 'worldCoordinate must be finite');
  const count =
    axisIndex === 0 ? grid.cellCountX : axisIndex === 1 ? grid.cellCountY : grid.cellCountZ;
  const index = Math.round((worldCoordinate - grid.origin[axisIndex]) / grid.cellSize);
  return Math.min(count - 1, Math.max(0, index));
}

/** Returns the absolute peak pressure in Pa, excluding cells tagged as solid when materials are supplied. */
export function computeMaximumAbsoluteValue(
  field: Float32Array | Float64Array,
  cellMaterials?: Uint32Array
): number {
  validateRequirement(
    'computeMaximumAbsoluteValue',
    cellMaterials === undefined ||
      (cellMaterials instanceof Uint32Array && cellMaterials.length >= field.length),
    'cellMaterials must have a uint32 entry per pressure cell'
  );
  let maximum = 0;
  for (let cellIndex = 0; cellIndex < field.length; cellIndex++) {
    if (cellMaterials?.[cellIndex] !== WAVE_CELL_SOLID) {
      maximum = Math.max(maximum, Math.abs(field[cellIndex]));
    }
  }
  return maximum;
}

/** Smooths peak pressure in Pa for a signed colour range, with instant attack and exponential release. */
export class WaveFieldColourScale {
  private readonly releaseTime: number;
  private readonly floor: number;
  private scale: number;

  /** Sets the exponential time constant in seconds and the minimum pressure range in Pa. */
  constructor({releaseTime = 0.5, floor = 1e-6}: {releaseTime?: number; floor?: number} = {}) {
    const id = 'WaveFieldColourScale';
    validatePositiveWaveNumber(id, 'releaseTime', releaseTime);
    validateWaveCoefficient(id, 'floor', floor);
    this.releaseTime = releaseTime;
    this.floor = floor;
    this.scale = floor;
  }

  /** Updates from an absolute pressure peak in Pa and elapsed wall time in seconds. */
  update(maximumAbsolute: number, elapsedSeconds: number): number {
    const id = 'WaveFieldColourScale';
    validateWaveCoefficient(id, 'maximumAbsolute', maximumAbsolute);
    validateWaveCoefficient(id, 'elapsedSeconds', elapsedSeconds);
    if (maximumAbsolute >= this.scale) {
      this.scale = maximumAbsolute;
    } else {
      const released =
        maximumAbsolute +
        (this.scale - maximumAbsolute) * Math.exp(-elapsedSeconds / this.releaseTime);
      this.scale = Math.max(this.floor, released);
    }
    return this.scale;
  }
}
