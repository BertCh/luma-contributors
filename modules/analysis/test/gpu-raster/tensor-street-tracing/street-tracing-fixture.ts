// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUTensorFieldStreetTracingOutput} from '../../../src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing';

export type StreetFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32';

export function withStreetFixtureSetup<Result>(
  buffers: ReadonlyMap<string, {destroy(): void}>,
  setup: () => Result
): Result {
  try {
    return setup();
  } catch (error) {
    for (const buffer of buffers.values()) buffer.destroy();
    throw error;
  }
}

export function getStreetOutputs(
  view: <Format extends StreetFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  cellCount: number,
  lineCapacity: number,
  positionCapacity: number,
  pieceCapacity = 48
): GPUTensorFieldStreetTracingOutput {
  const word = (name: string) => view(name, 'uint32', 1);
  const nodeCapacity = 64;
  return {
    lines: {
      ids: view('line-ids', 'uint32', lineCapacity),
      status: {
        count: word('line-count'),
        requiredCount: word('line-required'),
        overflow: word('line-overflow'),
        candidateOverflow: word('line-candidate-overflow')
      }
    },
    lineOffsets: view('line-offsets', 'uint32', lineCapacity + 1),
    positions: view('line-positions', 'float32x2', positionCapacity),
    positionCount: word('position-count'),
    eigenvectors: view('eigenvectors', 'float32x4', cellCount),
    status: {
      validity: word('validity'),
      iterationCount: word('iterations'),
      converged: word('converged'),
      iterationLimitReached: word('limit'),
      approximation: word('approximation'),
      complete: word('complete')
    },
    network: {
      nodes: {
        positions: view('node-positions', 'float32x2', nodeCapacity),
        status: {count: word('node-count'), requiredCount: word('node-required')}
      },
      edges: {
        fromNodes: view('edge-from', 'uint32', pieceCapacity),
        toNodes: view('edge-to', 'uint32', pieceCapacity),
        lengths: view('edge-lengths', 'float32', pieceCapacity)
      },
      topology: {
        offsets: view('csr-offsets', 'uint32', nodeCapacity + 1),
        neighbors: view('csr-neighbors', 'uint32', 2 * pieceCapacity),
        weights: view('csr-weights', 'float32', 2 * pieceCapacity)
      },
      pieces: {
        geometry: {
          kind: 'lines',
          positions: view('piece-positions', 'float32x2', 256),
          lineOffsets: view('piece-offsets', 'uint32', pieceCapacity + 1)
        },
        sourceFeatureRows: view('piece-source-rows', 'uint32', pieceCapacity),
        sourceFeatureIds: view('piece-source-ids', 'uint32', pieceCapacity),
        status: {
          count: word('piece-count'),
          requiredCount: word('piece-required'),
          overflow: word('piece-overflow'),
          candidateOverflow: word('piece-candidate-overflow'),
          vertexCount: word('piece-vertex-count')
        }
      },
      status: {overflow: word('network-overflow'), uncertainCount: word('network-uncertain')}
    }
  };
}
