// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  computeMaximumAbsoluteValue,
  extractWaveFieldSlice,
  getWaveField3DTextureLayout,
  getWaveFieldSliceIndex,
  packWaveField3DForTexture,
  WaveFieldColourScale
} from '../../src/wave-simulation/wave-field-3d-readout';

const GRID = {
  cellCountX: 3,
  cellCountY: 2,
  cellCountZ: 4,
  cellSize: 0.5,
  origin: [1, 2, 3]
} as const;
const FIELD = Float32Array.from({length: 24}, (_, cellIndex) => cellIndex + 1);

test('packs each slice with the fastest remaining axis in each row', () => {
  expect([...extractWaveFieldSlice(FIELD, GRID, {axis: 'z', index: 2})]).toEqual([
    13, 14, 15, 16, 17, 18
  ]);
  expect([...extractWaveFieldSlice(FIELD, GRID, {axis: 'y', index: 1})]).toEqual([
    4, 5, 6, 10, 11, 12, 16, 17, 18, 22, 23, 24
  ]);
  const target = new Float32Array(8);
  expect(extractWaveFieldSlice(FIELD, GRID, {axis: 'x', index: 1}, target)).toBe(target);
  expect([...target]).toEqual([2, 5, 8, 11, 14, 17, 20, 23]);
  expect(getWaveFieldSliceIndex(GRID, 'x', 0)).toBe(0);
  expect(getWaveFieldSliceIndex(GRID, 'y', 2.26)).toBe(1);
  expect(getWaveFieldSliceIndex(GRID, 'z', 3.73)).toBe(1);
  expect(getWaveFieldSliceIndex(GRID, 'z', 7)).toBe(3);
  expect(() => extractWaveFieldSlice(FIELD, GRID, {axis: 'y', index: 2})).toThrow(/index/);
});

test('pads each x row independently for a 3D texture copy', () => {
  const layout = getWaveField3DTextureLayout(GRID);
  expect(layout).toEqual({
    format: 'r32float',
    width: 3,
    height: 2,
    depthOrArrayLayers: 4,
    bytesPerRow: 256,
    rowsPerImage: 2,
    byteLength: 2048
  });
  expect(getWaveField3DTextureLayout({...GRID, cellCountX: 65}).bytesPerRow).toBe(512);
  const target = new Float32Array(layout.byteLength / 4).fill(99);
  expect(packWaveField3DForTexture(FIELD, GRID, target)).toBe(target);
  for (let rowIndex = 0; rowIndex < 8; rowIndex++) {
    expect(target.slice(rowIndex * 64, rowIndex * 64 + 3)).toEqual(
      FIELD.slice(rowIndex * 3, rowIndex * 3 + 3)
    );
    expect(target.slice(rowIndex * 64 + 3, (rowIndex + 1) * 64)).toEqual(new Float32Array(61));
  }
});

test('ignores solids at peak detection and releases exponentially after instantaneous attack', () => {
  const field = new Float64Array([1, -3, 40]);
  expect(computeMaximumAbsoluteValue(field)).toBe(40);
  expect(computeMaximumAbsoluteValue(field, new Uint32Array([1, 2, 0]))).toBe(3);
  const scale = new WaveFieldColourScale({releaseTime: 0.5, floor: 0.1});
  expect(scale.update(0, 1)).toBe(0.1);
  expect(scale.update(3, 0)).toBe(3);
  expect(scale.update(1, 0.5)).toBeCloseTo(1 + 2 / Math.E, 14);
  expect(scale.update(4, 0.01)).toBe(4);
  expect(scale.update(0, 100)).toBe(0.1);
});
