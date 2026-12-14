// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCapacitatedPMedianOutput} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';
import {createPMedianOutput} from './capacitated-p-median.test-utils';

export function createUnsplitPMedianOutput(
  view: (format: 'uint32', length: number) => GraphDataView<'uint32'>,
  demandCount: number,
  facilityCount: number
) {
  return {
    ...createPMedianOutput(view, demandCount, facilityCount),
    unsplit: {
      objective: view('uint32', 1),
      optimalityGap: view('uint32', 1),
      search: {
        assignments: view('uint32', demandCount),
        selectedFacilities: view('uint32', facilityCount),
        status: {
          complete: view('uint32', 1),
          converged: view('uint32', 1),
          iterationCount: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          approximation: view('uint32', 1)
        }
      }
    }
  } satisfies GPUCapacitatedPMedianOutput;
}
