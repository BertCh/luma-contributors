// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUMeshDifferentialOperators,
  type GPUMeshDifferentialOperatorsProps,
  type GPUMeshDifferentialStatus,
  type GPUMeshHeatGeodesicOptions,
  type GPUMeshHeatGeodesicStatus
} from './gpu-mesh-differential-operators';
import {
  getMeshDifferentialEntryCapacity,
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT
} from './mesh-differential-parameters';

const ASSEMBLY_FIELDS = ['code', 'complete', 'invalidCount'] as const;
const GEODESIC_FIELDS = [
  'code',
  'complete',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

/** Named graph values for the mesh differential contributor. */
export type MeshDifferentialOperatorsOperationProps = Pick<
  GPUMeshDifferentialOperatorsProps,
  'id' | 'spatialContext'
> & {
  vertexCount: number;
  triangleCount: number;
  positions: string;
  triangles: string;
  vertexValues?: string;
  faceVectors?: string;
  geodesic?: Omit<GPUMeshHeatGeodesicOptions, 'parameters'> & {parameters: string};
  output: {
    laplacian: {rowOffsets: string; columnIndices: string; values: string};
    mass: string;
    gradient?: string;
    divergence?: string;
    status: Record<keyof GPUMeshDifferentialStatus, string>;
    geodesic?: {
      distance: string;
      validity: string;
      status: Record<keyof GPUMeshHeatGeodesicStatus, string>;
    };
  };
};

/** Mesh differential operators as a named-value GPUGraph operation. */
export class GPUMeshDifferentialOperatorsOperation extends GPUContributorOperation {
  constructor(input: MeshDifferentialOperatorsOperationProps) {
    const props = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'vertexCount',
      'triangleCount',
      'positions',
      'triangles',
      'vertexValues',
      'faceVectors',
      'geodesic',
      'output'
    ]);
    const id = props.id ?? 'mesh-differential-operators';
    const {vertexCount, triangleCount} = props;
    validateCapacity(id, 'vertexCount', vertexCount, 3, MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT);
    validateCapacity(
      id,
      'triangleCount',
      triangleCount,
      1,
      MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT
    );
    const capacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
    const spatialContext = props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined;
    validateRequirement(
      id,
      props.output && typeof props.output === 'object',
      'output must name graph values'
    );
    const output = captureConstructionFields(props.output, [
      'laplacian',
      'mass',
      'gradient',
      'divergence',
      'status',
      'geodesic'
    ]);
    validateRequirement(
      id,
      output.laplacian && typeof output.laplacian === 'object',
      'output.laplacian must name graph values'
    );
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must name graph values'
    );
    const laplacian = captureConstructionFields(output.laplacian, [
      'rowOffsets',
      'columnIndices',
      'values'
    ]);
    const status = captureWritableStatusFields(
      id,
      output.status,
      ASSEMBLY_FIELDS,
      'output.status',
      'resource-names'
    );
    validateRequirement(
      id,
      (props.vertexValues === undefined) === (output.gradient === undefined),
      'vertexValues and output.gradient must be supplied together'
    );
    validateRequirement(
      id,
      (props.faceVectors === undefined) === (output.divergence === undefined),
      'faceVectors and output.divergence must be supplied together'
    );
    validateRequirement(
      id,
      (props.geodesic === undefined) === (output.geodesic === undefined),
      'geodesic and output.geodesic must be supplied together'
    );
    if (props.geodesic !== undefined) {
      validateRequirement(
        id,
        props.geodesic !== null && typeof props.geodesic === 'object',
        'geodesic must name its parameter view and solver options'
      );
    }
    if (output.geodesic !== undefined) {
      validateRequirement(
        id,
        output.geodesic !== null && typeof output.geodesic === 'object',
        'output.geodesic must name graph values'
      );
    }
    const geodesic =
      props.geodesic &&
      captureConstructionFields(props.geodesic, [
        'parameters',
        'maximumIterations',
        'toleranceSquared'
      ]);
    const geodesicOutput =
      output.geodesic &&
      captureConstructionFields(output.geodesic, ['distance', 'validity', 'status']);
    if (geodesicOutput) {
      validateRequirement(
        id,
        geodesicOutput.status && typeof geodesicOutput.status === 'object',
        'output.geodesic.status must name graph values'
      );
    }
    const geodesicStatus =
      geodesicOutput &&
      captureWritableStatusFields(
        id,
        geodesicOutput.status,
        GEODESIC_FIELDS,
        'output.geodesic.status',
        'resource-names'
      );

    super({
      id,
      inputs: {
        positions: props.positions,
        triangles: props.triangles,
        ...(props.vertexValues !== undefined ? {vertexValues: props.vertexValues} : {}),
        ...(props.faceVectors !== undefined ? {faceVectors: props.faceVectors} : {}),
        ...(geodesic ? {parameters: geodesic.parameters} : {})
      },
      outputs: {
        rowOffsets: {value: laplacian.rowOffsets, format: 'uint32', length: vertexCount + 1},
        columnIndices: {value: laplacian.columnIndices, format: 'uint32', length: capacity},
        stiffness: {value: laplacian.values, format: 'float32', length: capacity},
        mass: {value: output.mass, format: 'float32', length: vertexCount},
        code: {value: status.code, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1},
        invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
        ...(output.gradient !== undefined
          ? {
              gradient: {value: output.gradient, format: 'float32x3', length: triangleCount}
            }
          : {}),
        ...(output.divergence !== undefined
          ? {
              divergence: {value: output.divergence, format: 'float32', length: vertexCount}
            }
          : {}),
        ...(geodesicOutput && geodesicStatus
          ? {
              distance: {value: geodesicOutput.distance, format: 'float32', length: vertexCount},
              validity: {value: geodesicOutput.validity, format: 'uint32', length: vertexCount},
              geodesicCode: {value: geodesicStatus.code, format: 'uint32', length: 1},
              geodesicComplete: {value: geodesicStatus.complete, format: 'uint32', length: 1},
              converged: {value: geodesicStatus.converged, format: 'uint32', length: 1},
              iterationLimitReached: {
                value: geodesicStatus.iterationLimitReached,
                format: 'uint32',
                length: 1
              },
              approximation: {value: geodesicStatus.approximation, format: 'uint32', length: 1}
            }
          : {})
      },
      createContributor: getView =>
        new GPUMeshDifferentialOperators({
          id,
          spatialContext,
          positions: getView('positions', 'float32x3'),
          triangles: getView('triangles', 'uint32x3'),
          vertexValues:
            props.vertexValues === undefined ? undefined : getView('vertexValues', 'float32'),
          faceVectors:
            props.faceVectors === undefined ? undefined : getView('faceVectors', 'float32x3'),
          geodesic: geodesic && {
            ...geodesic,
            parameters: getView('parameters', 'float32')
          },
          output: {
            laplacian: {
              rowOffsets: getView('rowOffsets', 'uint32'),
              columnIndices: getView('columnIndices', 'uint32'),
              values: getView('stiffness', 'float32')
            },
            mass: getView('mass', 'float32'),
            gradient: output.gradient === undefined ? undefined : getView('gradient', 'float32x3'),
            divergence:
              output.divergence === undefined ? undefined : getView('divergence', 'float32'),
            status: {
              code: getView('code', 'uint32'),
              complete: getView('complete', 'uint32'),
              invalidCount: getView('invalidCount', 'uint32')
            },
            geodesic: geodesicOutput && {
              distance: getView('distance', 'float32'),
              validity: getView('validity', 'uint32'),
              status: {
                code: getView('geodesicCode', 'uint32'),
                complete: getView('geodesicComplete', 'uint32'),
                converged: getView('converged', 'uint32'),
                iterationLimitReached: getView('iterationLimitReached', 'uint32'),
                approximation: getView('approximation', 'uint32')
              }
            }
          }
        })
    });
  }
}
