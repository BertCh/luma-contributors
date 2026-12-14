// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatTransportBlockDiagnostics} from '../../../src/splat-analysis/transport-morph/blocked/gpu-splat-blocked-transport-morph';
import type {GPUSplatTransportMorphOutput} from '../../../src/splat-analysis/transport-morph/gpu-splat-transport-morph';

export type TransportTestFormat = 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4';
type TransportTestView = <Format extends TransportTestFormat>(
  format: Format,
  length: number
) => GraphDataView<Format>;

export function makeTransportPairOutput(
  view: TransportTestView,
  pairCount: number,
  sourceCount: number
) {
  return {
    positions: view('float32x3', pairCount),
    scales: view('float32x3', pairCount),
    rotations: view('float32x4', pairCount),
    opacities: view('float32', pairCount),
    colors: view('float32x4', pairCount),
    transportMass: view('float32', pairCount),
    validity: view('uint32', pairCount),
    sourceRows: view('uint32', pairCount),
    destinationRows: view('uint32', pairCount),
    barycentricPositions: view('float32x3', sourceCount)
  };
}

export function makeTransportDiagnostics(
  view: TransportTestView,
  blockCount: number
): GPUSplatTransportBlockDiagnostics {
  return {
    sourceMass: view('float32', blockCount),
    destinationMass: view('float32', blockCount),
    matchedMass: view('float32', blockCount),
    sourceUnmatchedMass: view('float32', blockCount),
    destinationUnmatchedMass: view('float32', blockCount),
    maximumMarginalError: view('float32', blockCount),
    iterationCount: view('uint32', blockCount),
    converged: view('uint32', blockCount),
    iterationLimitReached: view('uint32', blockCount),
    invalidCount: view('uint32', blockCount),
    unresolvedCount: view('uint32', blockCount),
    complete: view('uint32', blockCount),
    approximation: view('uint32', blockCount)
  };
}

export function makeDenseTransportOutput(
  view: TransportTestView,
  sourceCount: number,
  destinationCount: number
): GPUSplatTransportMorphOutput {
  return {
    ...makeTransportPairOutput(view, sourceCount * destinationCount, sourceCount),
    maximumMarginalError: view('float32', 1),
    status: {
      iterationCount: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      invalidCount: view('uint32', 1),
      unresolvedCount: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
}
