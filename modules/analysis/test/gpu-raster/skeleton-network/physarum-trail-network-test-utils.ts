// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterSkeletonNetworkOutput} from '../../../src/raster-analysis/skeleton-network/gpu-raster-skeleton-network';

export type TrailTestFormat = 'uint32' | 'uint32x2' | 'float32' | 'float32x2';

export function makeTrailNetworkOutput(
  view: <Format extends TrailTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  edgeCapacity = 16
): GPURasterSkeletonNetworkOutput {
  const word = (name: string) => view(name, 'uint32', 1);
  const compact = (prefix: string) => ({
    count: word(`${prefix}-count`),
    requiredCount: word(`${prefix}-required`),
    overflow: word(`${prefix}-overflow`)
  });
  return {
    nodes: {
      positions: view('node-positions', 'float32x2', 16),
      status: compact('node')
    },
    edges: {
      endpoints: view('endpoints', 'uint32x2', edgeCapacity),
      polylineOffsets: view('offsets', 'uint32', edgeCapacity + 1),
      vertices: view('vertices', 'float32x2', 48),
      lengths: view('lengths', 'float32', edgeCapacity),
      sourceFeatureRows: view('start-cells', 'uint32', edgeCapacity),
      endAttachmentCells: view('end-cells', 'uint32', edgeCapacity),
      status: {
        ...compact('edge'),
        vertexCount: word('vertex-count'),
        requiredVertexCount: word('vertex-required')
      }
    },
    status: {
      complete: word('complete'),
      approximation: word('approximation'),
      converged: word('converged'),
      iterationCount: word('iteration-count'),
      iterationLimitReached: word('iteration-limit')
    }
  };
}
