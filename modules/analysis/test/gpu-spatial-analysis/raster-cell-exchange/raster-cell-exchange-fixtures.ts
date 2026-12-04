// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import fixture from './projected-h3-fixture.json';
import {toWorld, type Position} from './raster-cell-exchange-reference';

export const spatialContext: GPUSpatialContext = {
  coordinateSpace: 'planar',
  metric: 'native',
  frame: {id: fixture.crs, kind: 'crs', crs: fixture.crs, unit: {name: 'meter', metersPerUnit: 1}}
};

const [columnX, rowX, originX, columnY, rowY, originY] = fixture.affine;

export const projectedGrid: GPURasterMetadata = {
  width: fixture.width,
  height: fixture.height,
  affine: [columnX, rowX, originX, columnY, rowY, originY],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: fixture.crs}
};

export const projectedCell: Position[] = fixture.vertices.map(([x, y]) => [x, y]);
export const projectedOrigin: Position = [fixture.localOrigin[0], fixture.localOrigin[1]];

export const shearedPointGrid: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [2, 1, 10, 0, -2, 20],
  pixelInterpretation: 'point',
  coordinateReferenceSystem: {authority: fixture.crs}
};

export function rectangle(
  grid: GPURasterMetadata,
  left: number,
  bottom: number,
  right: number,
  top: number
): Position[] {
  return [
    toWorld(grid, [left, bottom]),
    toWorld(grid, [right, bottom]),
    toWorld(grid, [right, top]),
    toWorld(grid, [left, top])
  ];
}

export function cellWords(
  keys: readonly string[],
  wordOrder: 'little-endian' | 'high-low' = 'little-endian'
): Uint32Array {
  return Uint32Array.from(
    keys.flatMap(key => {
      const bits = BigInt(`0x${key}`);
      const words = [Number(bits & 0xffffffffn), Number(bits >> 32n)];
      return wordOrder === 'high-low' ? words.reverse() : words;
    })
  );
}
