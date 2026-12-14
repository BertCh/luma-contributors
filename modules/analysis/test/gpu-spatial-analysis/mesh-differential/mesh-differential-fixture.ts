// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getMeshDifferentialEntryCapacity,
  type GPUMeshDifferentialOperatorsOutput
} from '../../../src/gpu-spatial-analysis/mesh-differential/index';

type Allocate<Format extends GraphDataView['format']> = (
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function createMeshOutputs(
  allocate: Allocate<'uint32'> & Allocate<'float32'> & Allocate<'float32x3'>,
  vertexCount: number,
  triangleCount: number,
  options: {fields?: boolean; heat?: boolean} = {}
): GPUMeshDifferentialOperatorsOutput {
  const capacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
  const assembly = {
    laplacian: {
      rowOffsets: allocate('row-offsets', 'uint32', vertexCount + 1),
      columnIndices: allocate('column-indices', 'uint32', capacity),
      values: allocate('stiffness', 'float32', capacity)
    },
    mass: allocate('mass', 'float32', vertexCount),
    status: {
      code: allocate('mesh-code', 'uint32', 1),
      complete: allocate('mesh-complete', 'uint32', 1),
      invalidCount: allocate('mesh-invalid', 'uint32', 1)
    }
  };
  return {
    ...assembly,
    ...(options.fields
      ? {
          gradient: allocate('gradient', 'float32x3', triangleCount),
          divergence: allocate('divergence', 'float32', vertexCount)
        }
      : {}),
    ...(options.heat
      ? {
          geodesic: {
            distance: allocate('distance', 'float32', vertexCount),
            validity: allocate('validity', 'uint32', vertexCount),
            status: {
              code: allocate('heat-code', 'uint32', 1),
              complete: allocate('heat-complete', 'uint32', 1),
              converged: allocate('heat-converged', 'uint32', 1),
              iterationLimitReached: allocate('heat-limit', 'uint32', 1),
              approximation: allocate('heat-approximation', 'uint32', 1)
            }
          }
        }
      : {})
  };
}
