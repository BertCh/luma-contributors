// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUPoissonDiskSampleOutput} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample';

export function makePoissonTestOutput(
  capacity: number,
  view: <Format extends 'uint32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
): GPUPoissonDiskSampleOutput {
  const scalar = (name: string) => view(name, 'uint32', 1);
  return {
    ids: view('ids', 'uint32', capacity),
    positions: view('positions', 'float32x2', capacity),
    status: {
      count: scalar('count'),
      requiredCount: scalar('requiredCount'),
      overflow: scalar('overflow'),
      complete: scalar('complete'),
      unresolvedCount: scalar('unresolvedCount'),
      iterationCount: scalar('iterationCount'),
      converged: scalar('converged'),
      iterationLimitReached: scalar('iterationLimitReached'),
      approximation: scalar('approximation')
    }
  };
}
