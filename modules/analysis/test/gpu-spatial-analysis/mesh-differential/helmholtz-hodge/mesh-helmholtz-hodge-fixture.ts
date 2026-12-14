// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUMeshHelmholtzHodgeOutput} from '../../../../src/gpu-spatial-analysis/mesh-differential/helmholtz-hodge/index';

export function createHodgeOutput(
  allocate: <Format extends 'float32' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  vertexCount: number,
  triangleCount: number
): GPUMeshHelmholtzHodgeOutput {
  return {
    potential: allocate('hodge-potential', 'float32', vertexCount),
    gradient: allocate('hodge-gradient', 'float32x3', triangleCount),
    residual: allocate('hodge-residual', 'float32x3', triangleCount),
    residualSquared: allocate('hodge-residual-squared', 'float32', 1),
    status: {
      code: allocate('hodge-code', 'uint32', 1),
      complete: allocate('hodge-complete', 'uint32', 1),
      converged: allocate('hodge-converged', 'uint32', 1),
      iterationLimitReached: allocate('hodge-limit', 'uint32', 1)
    }
  };
}
