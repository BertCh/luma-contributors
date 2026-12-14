// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTerrainEdgeCostsOutput} from '../../../src/gpu-network/terrain-edge-costs/index';

export type TerrainPoint = readonly [number, number];

export const GRID: GPURasterMetadata = {
  width: 5,
  height: 3,
  affine: [1, 0, 0, 0, -1, 3],
  pixelInterpretation: 'area'
};

export const RAMP_LINES = [
  [
    [0.5, 0.5],
    [4.5, 0.5]
  ],
  [
    [4.5, 0.5],
    [0.5, 0.5]
  ],
  [
    [0.5, 2.5],
    [2.5, 2.5],
    [0.5, 2.5]
  ]
] as const satisfies readonly (readonly TerrainPoint[])[];

export const RAMP_RINGS = [
  [
    [0.5, 0.5],
    [2.5, 0.5],
    [2.5, 2.5],
    [0.5, 2.5],
    [0.5, 0.5]
  ],
  [
    [1, 1],
    [1, 2],
    [2, 2],
    [2, 1]
  ]
] as const satisfies readonly (readonly TerrainPoint[])[];

/** Original ramp in the north-up raster's row order. */
export const RAMP_VALUES = [
  0.25, 0.5, 0.75, 1, 1.25, 0.125, 0.375, 0.625, 0.875, 1.125, 0, 0.25, 0.5, 0.75, 1
];

export function sampleRamp([east, north]: TerrainPoint): number {
  return (east - 0.5) / 4 + (north - 0.5) / 8;
}

type OutputFactory = <Format extends 'float32' | 'uint32' | 'float32x2'>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function declareTerrainEdgeCostsOutputs(
  allocate: OutputFactory,
  partCount: number,
  vertexCapacity: number
): GPUTerrainEdgeCostsOutput {
  return {
    positions: allocate('positions', 'float32x2', vertexCapacity),
    lineOffsets: allocate('line-offsets', 'uint32', partCount + 1),
    elevations: allocate('elevations', 'float32', vertexCapacity),
    validity: allocate('sample-validity', 'uint32', vertexCapacity),
    sourceEdgeRows: allocate('source-edge-rows', 'uint32', vertexCapacity),
    segmentGrades: allocate('segment-grades', 'float32', vertexCapacity),
    sourcePartRows: allocate('source-part-rows', 'uint32', partCount),
    sourceFeatureRows: allocate('source-feature-rows', 'uint32', partCount),
    horizontalLength: allocate('horizontal-length', 'float32', partCount),
    length3D: allocate('length-3d', 'float32', partCount),
    ascent: allocate('ascent', 'float32', partCount),
    descent: allocate('descent', 'float32', partCount),
    grade: allocate('grade', 'float32', partCount),
    lineValidity: allocate('line-validity', 'uint32', partCount),
    forwardCosts: allocate('forward-costs', 'float32', partCount),
    reverseCosts: allocate('reverse-costs', 'float32', partCount),
    status: {
      count: allocate('count', 'uint32', 1),
      requiredCount: allocate('required-count', 'uint32', 1),
      vertexCount: allocate('vertex-count', 'uint32', 1),
      requiredVertexCount: allocate('required-vertex-count', 'uint32', 1),
      overflow: allocate('overflow', 'uint32', 1),
      approximation: allocate('approximation', 'uint32', 1),
      unresolvedCount: allocate('unresolved-count', 'uint32', 1),
      complete: allocate('complete', 'uint32', 1)
    }
  };
}
