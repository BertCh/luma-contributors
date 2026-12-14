// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSparseFacilityLocationOutput} from '../../../src/gpu-spatial-analysis/sparse-facility-location/gpu-sparse-facility-location';

export function makeFacilityOutput(
  view: <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  candidateCount: number,
  demandCount: number,
  capacity: number
): GPUSparseFacilityLocationOutput {
  return {
    coverage: {
      offsets: view('coverage-offsets', 'uint32', candidateCount + 1),
      demandRows: view('coverage-demand-rows', 'uint32', capacity),
      distances: view('coverage-distances', 'float32', capacity),
      weights: view('coverage-weights', 'float32', capacity),
      status: {
        count: view('coverage-count', 'uint32', 1),
        requiredCount: view('coverage-required-count', 'uint32', 1),
        overflow: view('coverage-overflow', 'uint32', 1)
      }
    },
    selectedFacilities: view('selected-facilities', 'uint32', candidateCount),
    assignments: view('assignments', 'uint32', demandCount),
    assignedCosts: view('assigned-costs', 'float32', demandCount),
    objective: view('objective', 'float32', 1),
    coveredWeight: view('covered-weight', 'float32', 1),
    status: {
      complete: view('complete', 'uint32', 1),
      invalidCount: view('invalid-count', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      iterationCount: view('iteration-count', 'uint32', 1),
      converged: view('converged', 'uint32', 1),
      iterationLimitReached: view('iteration-limit-reached', 'uint32', 1)
    }
  };
}
