// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCapacitatedPMedianOutput} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';

export function createPMedianOutput(
  view: (format: 'uint32', length: number) => GraphDataView<'uint32'>,
  demandCount: number,
  facilityCount: number,
  withUnsplit = false
): GPUCapacitatedPMedianOutput {
  return {
    selectedFacilities: view('uint32', facilityCount),
    allocation: view('uint32', demandCount * facilityCount),
    objective: view('uint32', 1),
    lowerBound: view('uint32', 1),
    optimalityGap: view('uint32', 1),
    ...(withUnsplit && {unsplit: {objective: view('uint32', 1), optimalityGap: view('uint32', 1)}}),
    status: {
      complete: view('uint32', 1),
      invalidCount: view('uint32', 1),
      iterationCount: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      approximation: view('uint32', 1),
      inputIncomplete: view('uint32', 1)
    }
  };
}
