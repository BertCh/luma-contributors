// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURadiositySolveOutput} from '../../../src/raster-analysis/view-factor-radiosity/gpu-radiosity-solve';
import type {GPUViewFactorHitsOutput} from '../../../src/raster-analysis/view-factor-radiosity/gpu-view-factor-hits';

export type CreateView = <Format extends 'uint32' | 'float32'>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function createHitOutput(
  view: CreateView,
  elementCount: number,
  capacity: number
): GPUViewFactorHitsOutput {
  return {
    offsets: view('offsets', 'uint32', elementCount + 1),
    targets: view('targets', 'uint32', capacity),
    weights: view('weights', 'float32', capacity),
    area: view('area', 'float32', elementCount),
    skyFraction: view('skyFraction', 'float32', elementCount),
    belowHorizonEscapeFraction: view('belowHorizonEscapeFraction', 'float32', elementCount),
    rowSum: view('rowSum', 'float32', elementCount),
    reciprocityError: view('reciprocityError', 'float32', elementCount),
    validity: view('validity', 'uint32', elementCount),
    status: {
      count: view('count', 'uint32', 1),
      requiredCount: view('requiredCount', 'uint32', 1),
      overflow: view('overflow', 'uint32', 1),
      invalidCount: view('invalidCount', 'uint32', 1),
      unresolvedCount: view('unresolvedCount', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1)
    }
  };
}

export function createSolveOutput(view: CreateView, elementCount: number): GPURadiositySolveOutput {
  return {
    radiosity: view('radiosity', 'float32', elementCount),
    validity: view('validity', 'uint32', elementCount),
    residual: view('residual', 'float32', 1),
    status: {
      invalidCount: view('invalidCount', 'uint32', 1),
      iterationCount: view('iterationCount', 'uint32', 1),
      converged: view('converged', 'uint32', 1),
      iterationLimitReached: view('iterationLimitReached', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      inputIncomplete: view('inputIncomplete', 'uint32', 1)
    }
  };
}
