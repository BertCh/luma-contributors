// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUMeshMeasuresOutput} from '../../../src/gpu-spatial-analysis/mesh-measures/index';

export const INPUT_STATUS_NAMES = [
  'vertexCount',
  'count',
  'requiredVertexCount',
  'requiredCount',
  'overflow',
  'complete'
] as const;

export function makeMeshMeasuresOutput(
  allocate: <Format extends 'float32' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
): GPUMeshMeasuresOutput {
  return {
    area: allocate('area', 'float32', 1),
    minimum: allocate('minimum', 'float32x3', 1),
    maximum: allocate('maximum', 'float32x3', 1),
    signedVolume: allocate('signed-volume', 'float32', 1),
    boundaryEdgeCount: allocate('boundary-edge-count', 'uint32', 1),
    nonManifoldEdgeCount: allocate('non-manifold-edge-count', 'uint32', 1),
    inconsistentWindingEdgeCount: allocate('inconsistent-winding-edge-count', 'uint32', 1),
    validity: allocate('validity', 'uint32', 1),
    status: {
      complete: allocate('complete', 'uint32', 1),
      inputIncomplete: allocate('input-incomplete', 'uint32', 1),
      invalidCount: allocate('invalid-count', 'uint32', 1),
      converged: allocate('converged', 'uint32', 1),
      iterationLimitReached: allocate('iteration-limit-reached', 'uint32', 1),
      unresolvedCount: allocate('unresolved-count', 'uint32', 1)
    }
  };
}
