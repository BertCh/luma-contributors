// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import {
  MAXIMUM_MESH_SCAN_COMMAND_NODES,
  validateMeshCompactStatusBindings
} from './mesh-conversion-kernels';
import {
  COMPACT_STATUS_FIELDS,
  validateIndexedMeshCapacity,
  validateMeshConversionBindings,
  validateMeshConversionScratch,
  validateMeshSoupCapacity,
  validateMeshStatusWord
} from './mesh-conversion-layout';
import {getMeshExpansionNodes} from './mesh-expansion-kernels';

const IDENTIFIER = 'gpu-mesh-expansion';
const STATUS_FIELDS = [...COMPACT_STATUS_FIELDS, 'invalidCount'] as const;

export type GPUMeshExpansionStatus = Readonly<
  Required<
    GPUCardinalityPort & GPUOverflowStatusPort & GPUCompletenessStatusPort & GPUInvalidStatusPort
  >
>;

export type GPUMeshExpansionOutput = Readonly<{
  /** Packed float32x3 positions, three consecutive rows per triangle. */
  positions: GraphDataView<'float32x3'>;
  /** Immediate input face row for each written triangle. */
  triangleSourceRows: GraphDataView<'uint32'>;
  status: GPUMeshExpansionStatus;
}>;

export type GPUMeshExpansionProps = {
  id?: string;
  /** Positions and indexed triangles. The frame and live counts travel with the mesh port. */
  input: GPUIndexedMeshPort;
  /** Caller-owned destinations. Only the prefixes delimited by status.count are readable. */
  output: GPUMeshExpansionOutput;
};

/**
 * Gathers the live indexed triangles into consecutive XYZ positions, preserving face order,
 * winding and degenerates. A face with any index outside the live vertex prefix is omitted in
 * full and counts toward invalidCount. requiredCount counts valid live faces before the soup
 * capacity is applied. overflow is local soup capacity loss. complete accounts for invalid
 * indices, output overflow, upstream count or completeness loss, and a supplied smoothing limit.
 * Live counts outside an input binding are safely clamped and clear complete. The copied values
 * are the indexed mesh positions, including any substitutions made by a previous weld.
 *
 * Compile-time inputs are id, input frame, view identities and shapes. Expansion preserves
 * the declared frame and works with every coordinate space and metric accepted by the mesh port.
 * Per-frame inputs are positions, indices and input status. Source row companions address the
 * immediate input mesh. The gather copies only indexed positions.
 */
export class GPUMeshExpansion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly frame: GPURepresentationFrame;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly input: GPUIndexedMesh;
  private readonly output: GPUMeshExpansionOutput;
  private readonly declaredViews: readonly (GraphDataView | undefined)[];
  private readonly bindings: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUMeshExpansionProps) {
    const {
      id = IDENTIFIER,
      input,
      output
    } = captureConstructionFields(props, ['id', 'input', 'output']);
    this.id = id;
    const mesh = new GPUIndexedMesh(id, input);
    validateIndexedMeshCapacity(id, 'input', mesh.positions, mesh.triangles);
    this.frame = mesh.frame;
    this.spatialContext = mesh.frame.spatialContext ?? GPU_PLANAR_SPATIAL_CONTEXT;
    this.input = mesh;

    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must be a triangle soup destination'
    );
    const {
      positions,
      triangleSourceRows,
      status: suppliedStatus
    } = captureConstructionFields(output, ['positions', 'triangleSourceRows', 'status']);
    const capacity = validateMeshSoupCapacity(id, 'output.positions', positions);
    validateSinglePackedView(
      triangleSourceRows,
      ['uint32'],
      {id, contributor: 'GPUMeshExpansion'},
      'output.triangleSourceRows'
    );
    validateViewLength(id, 'output.triangleSourceRows', triangleSourceRows, capacity);
    validateRequirement(
      id,
      suppliedStatus != null && typeof suppliedStatus === 'object',
      'output.status must give the triangle soup status views'
    );
    validateStatusFields(
      id,
      suppliedStatus,
      STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; accepted fields are ${STATUS_FIELDS.join(', ')}`
    );
    const status = captureWritableStatusFields(id, suppliedStatus, STATUS_FIELDS);
    for (const name of STATUS_FIELDS)
      validateMeshStatusWord(id, `output.status.${name}`, status[name]);
    this.output = {positions, triangleSourceRows, status};

    const hasFaces = mesh.triangles.length > 0;
    const emitsFaces = hasFaces && mesh.positions.length > 0 && capacity > 0;
    const inputStatus = captureConstructionFields(mesh.status, [
      ...COMPACT_STATUS_FIELDS,
      'vertexCount',
      'requiredVertexCount',
      'iterationLimitReached'
    ]);
    const inputs = {
      'input.positions': emitsFaces ? mesh.positions : undefined,
      'input.triangles': hasFaces ? mesh.triangles : undefined,
      ...Object.fromEntries(
        Object.entries(inputStatus).map(([name, view]) => [`input.status.${name}`, view])
      )
    };
    const outputs = {
      'output.positions': emitsFaces ? positions : undefined,
      'output.triangleSourceRows': emitsFaces ? triangleSourceRows : undefined,
      ...Object.fromEntries(
        Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
      )
    };
    const declaredOutputs = {
      ...outputs,
      'output.positions': positions,
      'output.triangleSourceRows': triangleSourceRows
    };
    const declaredInputs = {
      ...inputs,
      'input.positions': mesh.positions,
      'input.triangles': mesh.triangles,
      'input.normals': mesh.normals,
      'input.vertexSourceRows': mesh.vertexSourceRows,
      'input.triangleSourceRows': mesh.triangleSourceRows,
      'input.status.iterationCount': mesh.status.iterationCount,
      'input.status.converged': mesh.status.converged
    };
    validateGraphOutputsDisjointFromInputs(id, declaredOutputs, declaredInputs);
    validateDisjointWritableViews(id, declaredOutputs, {separateDispatches: true});
    validateMeshCompactStatusBindings(id, status);
    if (emitsFaces) {
      validateDisjointWritableViews(id, {
        'output.positions': positions,
        'output.triangleSourceRows': triangleSourceRows
      });
    }
    this.declaredViews = Object.values({...declaredInputs, ...declaredOutputs});
    this.bindings = {...inputs, ...outputs};

    this.estimatedCommandNodeCount = hasFaces
      ? MAXIMUM_MESH_SCAN_COMMAND_NODES + 4 + Number(emitsFaces)
      : 3;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, output} = this;
    validateMeshConversionBindings(graph, id, this.declaredViews, this.bindings);
    validateMeshConversionScratch(graph, id, Math.max(3, input.triangles.length));
    return getMeshExpansionNodes(graph, id, input, output);
  }
}
