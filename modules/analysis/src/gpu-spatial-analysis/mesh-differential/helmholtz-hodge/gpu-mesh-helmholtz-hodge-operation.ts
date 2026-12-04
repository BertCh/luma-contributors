// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT
} from '../mesh-differential-parameters';
import {
  GPUMeshHelmholtzHodge,
  type GPUMeshHelmholtzHodgeOutput,
  type GPUMeshHelmholtzHodgeProps,
  type GPUMeshHelmholtzHodgeStatus
} from './gpu-mesh-helmholtz-hodge';
import {MESH_HODGE_ID, MESH_HODGE_STATUS_FIELDS} from './mesh-helmholtz-hodge-parameters';

/** Named graph values and exact output sizes for a surface flow projection. */
export type MeshHelmholtzHodgeOperationProps = Pick<
  GPUMeshHelmholtzHodgeProps,
  'id' | 'spatialContext' | 'maximumIterations' | 'toleranceSquared'
> & {
  vertexCount: number;
  triangleCount: number;
  positions: string;
  triangles: string;
  faceVectors: string;
  output: Record<Exclude<keyof GPUMeshHelmholtzHodgeOutput, 'status'>, string> & {
    status: Record<keyof GPUMeshHelmholtzHodgeStatus, string>;
  };
};

/** Surface Helmholtz–Hodge projection as a named-value GPUGraph operation. */
export class GPUMeshHelmholtzHodgeOperation extends GPUContributorOperation {
  constructor(input: MeshHelmholtzHodgeOperationProps) {
    const props = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'maximumIterations',
      'toleranceSquared',
      'vertexCount',
      'triangleCount',
      'positions',
      'triangles',
      'faceVectors',
      'output'
    ]);
    const id = props.id ?? MESH_HODGE_ID;
    const {vertexCount, triangleCount, maximumIterations, toleranceSquared} = props;
    validateCapacity(id, 'vertexCount', vertexCount, 3, MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT);
    validateCapacity(
      id,
      'triangleCount',
      triangleCount,
      1,
      MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT
    );
    const spatialContext = props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined;
    validateRequirement(
      id,
      props.output && typeof props.output === 'object',
      'output must name graph values'
    );
    const output = captureConstructionFields(props.output, [
      'potential',
      'gradient',
      'residual',
      'residualSquared',
      'status'
    ]);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must name graph values'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      MESH_HODGE_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );

    super({
      id,
      inputs: {
        positions: props.positions,
        triangles: props.triangles,
        faceVectors: props.faceVectors
      },
      outputs: {
        potential: {value: output.potential, format: 'float32', length: vertexCount},
        gradient: {value: output.gradient, format: 'float32x3', length: triangleCount},
        residual: {value: output.residual, format: 'float32x3', length: triangleCount},
        residualSquared: {value: output.residualSquared, format: 'float32', length: 1},
        code: {value: status.code, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUMeshHelmholtzHodge({
          id,
          spatialContext,
          maximumIterations,
          toleranceSquared,
          positions: getView('positions', 'float32x3'),
          triangles: getView('triangles', 'uint32x3'),
          faceVectors: getView('faceVectors', 'float32x3'),
          output: {
            potential: getView('potential', 'float32'),
            gradient: getView('gradient', 'float32x3'),
            residual: getView('residual', 'float32x3'),
            residualSquared: getView('residualSquared', 'float32'),
            status: {
              code: getView('code', 'uint32'),
              complete: getView('complete', 'uint32'),
              converged: getView('converged', 'uint32'),
              iterationLimitReached: getView('iterationLimitReached', 'uint32')
            }
          }
        })
    });
  }
}
