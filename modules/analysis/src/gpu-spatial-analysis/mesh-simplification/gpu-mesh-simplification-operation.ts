// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {GPUIndexedMeshStatus} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import {validateGPURepresentationFrame} from '../../analysis-core/representation-contract/representation-frame';
import {
  captureMeshSimplificationStatus,
  GPUMeshSimplification,
  MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS,
  MESH_SIMPLIFICATION_STATUS_FIELDS,
  resolveMeshSimplificationContext,
  validateMeshSimplificationCapacities,
  validateMeshSimplificationOutputCapacities,
  type GPUMeshSimplificationOutput,
  type GPUMeshSimplificationProps
} from './gpu-mesh-simplification';

const SMOOTHING_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;
const INPUT_STATUS_FIELDS = [
  ...MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS,
  ...SMOOTHING_FIELDS
] as const;
type GeometryStatusField = (typeof MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS)[number];
type NamedInputStatus = Readonly<
  Record<GeometryStatusField, string> & Partial<Record<(typeof SMOOTHING_FIELDS)[number], string>>
>;
type NamedOutputStatus = Readonly<Record<keyof GPUMeshSimplificationOutput['status'], string>>;

export type MeshSimplificationOperationProps = Omit<
  GPUMeshSimplificationProps,
  'input' | 'output' | 'parameters'
> & {
  parameters: string;
  input: {
    frame: GPURepresentationFrame;
    positions: string;
    triangles: string;
    vertexCapacity: number;
    triangleCapacity: number;
    status: NamedInputStatus;
  };
  output: Readonly<Record<Exclude<keyof GPUMeshSimplificationOutput, 'status'>, string>> & {
    /** Defaults to the corresponding input capacity. */
    vertexCapacity?: number;
    triangleCapacity?: number;
    status: NamedOutputStatus;
  };
};

/** One mesh simplification round over logical graph values. */
export class GPUMeshSimplificationOperation extends GPUContributorOperation {
  constructor(props: MeshSimplificationOperationProps) {
    const {
      id = 'mesh-simplification',
      input,
      parameters,
      output,
      spatialContext
    } = captureConstructionFields(props, ['id', 'input', 'parameters', 'output', 'spatialContext']);
    validateRequirement(id, input != null, 'input must supply a named mesh port');
    validateRequirement(id, output != null, 'output must supply graph value names');
    const source = captureConstructionFields(input, [
      'frame',
      'positions',
      'triangles',
      'vertexCapacity',
      'triangleCapacity',
      'status'
    ]);
    const destination = captureConstructionFields(output, [
      'positions',
      'triangles',
      'vertexSourceRows',
      'triangleSourceRows',
      'remap',
      'maximumDisplacement',
      'vertexCapacity',
      'triangleCapacity',
      'status'
    ]);
    const sourceVertexCapacity = source.vertexCapacity;
    const sourceTriangleCapacity = source.triangleCapacity;
    const vertexCapacity = destination.vertexCapacity ?? sourceVertexCapacity;
    const triangleCapacity = destination.triangleCapacity ?? sourceTriangleCapacity;
    validateMeshSimplificationCapacities(id, sourceVertexCapacity, sourceTriangleCapacity);
    validateMeshSimplificationOutputCapacities(
      id,
      sourceVertexCapacity,
      sourceTriangleCapacity,
      vertexCapacity,
      triangleCapacity
    );

    validateGPURepresentationFrame(id, source.frame);
    const frame = structuredClone(
      captureConstructionFields(source.frame, [
        'id',
        'axes',
        'units',
        'origin',
        'spatialContext',
        'coordinateReferenceSystem',
        'verticalDatum',
        'epoch'
      ])
    );
    validateRequirement(
      id,
      frame.axes.length === 3,
      'input.frame.axes must have three labels in storage order'
    );
    const context =
      spatialContext === undefined ? undefined : snapshotConstructionSpatialContext(spatialContext);
    resolveMeshSimplificationContext(id, frame, context);
    validateRequirement(
      id,
      source.status != null,
      'input.status must supply six graph value names'
    );
    const sourceStatus = captureConstructionFields(source.status, INPUT_STATUS_FIELDS);
    const hasSmoothing = SMOOTHING_FIELDS.some(name => sourceStatus[name] !== undefined);
    if (hasSmoothing) {
      for (const name of SMOOTHING_FIELDS) {
        validateRequirement(
          id,
          sourceStatus[name] !== undefined,
          `input.status.${name} must be supplied with smoothing status`
        );
      }
    }
    const destinationStatus = captureMeshSimplificationStatus(id, destination.status);
    const inputStatusKeys = hasSmoothing
      ? INPUT_STATUS_FIELDS
      : MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS;
    const inputs = {
      parameters,
      inputPositions: source.positions,
      inputTriangles: source.triangles,
      ...Object.fromEntries(
        inputStatusKeys.map(name => [`inputStatus_${name}`, sourceStatus[name]!])
      )
    };
    const outputs: Record<string, GPUContributorOperationOutput> = {
      positions: {value: destination.positions, format: 'float32x3', length: vertexCapacity},
      triangles: {value: destination.triangles, format: 'uint32x3', length: triangleCapacity},
      vertexSourceRows: {
        value: destination.vertexSourceRows,
        format: 'uint32',
        length: vertexCapacity
      },
      triangleSourceRows: {
        value: destination.triangleSourceRows,
        format: 'uint32',
        length: triangleCapacity
      },
      remap: {value: destination.remap, format: 'uint32', length: sourceVertexCapacity},
      maximumDisplacement: {value: destination.maximumDisplacement, format: 'float32', length: 1},
      ...Object.fromEntries(
        MESH_SIMPLIFICATION_STATUS_FIELDS.map(name => [
          name,
          {value: destinationStatus[name], format: 'uint32' as const, length: 1}
        ])
      )
    };
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: [
        'positions',
        'triangles',
        'vertexSourceRows',
        'triangleSourceRows',
        'remap'
      ],
      createContributor: getView => {
        const positions = getView('inputPositions', 'float32x3');
        const triangles = getView('inputTriangles', 'uint32x3');
        validateViewLength(id, 'input.positions', positions, sourceVertexCapacity);
        validateViewLength(id, 'input.triangles', triangles, sourceTriangleCapacity);
        const inputStatus = Object.fromEntries(
          inputStatusKeys.map(name => [name, getView(`inputStatus_${name}`, 'uint32')])
        ) as GPUIndexedMeshStatus;
        return new GPUMeshSimplification({
          id,
          spatialContext: context,
          input: {frame, positions, triangles, status: inputStatus},
          parameters: getView('parameters', 'float32'),
          output: {
            positions: getView<'float32x3'>('positions'),
            triangles: getView<'uint32x3'>('triangles'),
            vertexSourceRows: getView<'uint32'>('vertexSourceRows'),
            triangleSourceRows: getView<'uint32'>('triangleSourceRows'),
            remap: getView<'uint32'>('remap'),
            maximumDisplacement: getView<'float32'>('maximumDisplacement'),
            status: Object.fromEntries(
              MESH_SIMPLIFICATION_STATUS_FIELDS.map(name => [name, getView<'uint32'>(name)])
            ) as GPUMeshSimplificationOutput['status']
          }
        });
      }
    });
  }
}
