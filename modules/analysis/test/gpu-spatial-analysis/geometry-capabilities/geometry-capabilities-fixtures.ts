// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUAntimeridianLineCutOutput} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-antimeridian-line-cut';
import type {
  GPUPolygonOverlayMembership,
  GPUPolygonOverlayWithMembershipOutput
} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-polygon-overlay-with-membership';
import {type Rectangle} from './geometry-capabilities-oracle';

export type FixtureFormat = 'uint32' | 'float32x2' | 'float32x4';
export type AllocateView = <Format extends FixtureFormat>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function makeCutOutput(
  allocate: AllocateView,
  pieceCapacity: number,
  vertexCapacity: number
): GPUAntimeridianLineCutOutput {
  const scalar = (name: string) => allocate(name, 'uint32', 1);
  return {
    geometry: {
      kind: 'lines',
      positions: allocate('output-positions', 'float32x2', vertexCapacity),
      lineOffsets: allocate('output-offsets', 'uint32', pieceCapacity + 1)
    },
    sourceFeatureRows: allocate('source-rows', 'uint32', pieceCapacity),
    status: {
      count: scalar('count'),
      requiredCount: scalar('required-count'),
      vertexCount: scalar('vertex-count'),
      requiredVertexCount: scalar('required-vertex-count'),
      overflow: scalar('overflow'),
      invalidCount: scalar('invalid-count'),
      complete: scalar('complete')
    }
  };
}

export function makeOverlayOutput(
  allocate: AllocateView,
  pairCapacity: number,
  binary = true,
  boundaryCapacity = 128
): GPUPolygonOverlayWithMembershipOutput {
  const scalar = (name: string) => allocate(name, 'uint32', 1);
  const membership = (prefix: string): GPUPolygonOverlayMembership => ({
    leftRows: allocate(`${prefix}-output-rows`, 'uint32', pairCapacity),
    rightRows: allocate(`${prefix}-source-rows`, 'uint32', pairCapacity),
    status: {
      count: scalar(`${prefix}-count`),
      requiredCount: scalar(`${prefix}-required`),
      overflow: scalar(`${prefix}-overflow`),
      candidateOverflow: scalar(`${prefix}-candidate-overflow`),
      uncertainCount: scalar(`${prefix}-uncertain`),
      complete: scalar(`${prefix}-complete`)
    }
  });
  const ringCapacity = 8;
  return {
    geometry: {
      kind: 'polygons',
      positions: allocate('overlay-positions', 'float32x2', 128),
      featureOffsets: allocate('overlay-features', 'uint32', ringCapacity + 1),
      polygonOffsets: allocate('overlay-polygons', 'uint32', ringCapacity + 1),
      ringOffsets: allocate('overlay-rings', 'uint32', ringCapacity + 1)
    },
    status: {
      count: scalar('overlay-count'),
      overflow: scalar('overlay-overflow'),
      candidateOverflow: scalar('overlay-candidate-overflow')
    },
    boundary: {
      endpoints: allocate('boundary-endpoints', 'float32x4', boundaryCapacity),
      operandIds: allocate('boundary-operands', 'uint32', boundaryCapacity),
      sourceFeatureIds: allocate('boundary-sources', 'uint32', boundaryCapacity),
      status: {
        count: scalar('boundary-count'),
        requiredCount: scalar('boundary-required'),
        overflow: scalar('boundary-overflow'),
        candidateOverflow: scalar('boundary-candidate-overflow')
      }
    },
    membership: {
      left: membership('membership-left'),
      right: binary ? membership('membership-right') : undefined
    }
  };
}

export function packRectangles(rectangles: readonly Rectangle[]) {
  const positions = rectangles.flatMap(([west, south, east, north]) => [
    west,
    south,
    east,
    south,
    east,
    north,
    west,
    north
  ]);
  const offsets = Array.from({length: rectangles.length + 1}, (_, row) => row);
  return {
    positions: Float32Array.from(positions),
    featureOffsets: Uint32Array.from(offsets),
    polygonOffsets: Uint32Array.from(offsets),
    ringOffsets: Uint32Array.from(offsets, row => 4 * row)
  };
}
