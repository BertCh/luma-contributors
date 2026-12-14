// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {validateIndexedMeshCartesianFrame} from '../../analysis-core/representation-contract/indexed-mesh-cartesian-frame';
import {createMeshSamplingNodes, MESH_SAMPLING_STATE_WORD_COUNT} from './mesh-sampling-kernels';
import {
  GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT,
  GPU_MESH_SAMPLING_PARAMETER_LENGTH,
  MESH_SAMPLING_ID,
  MESH_SAMPLING_OPERATION,
  MESH_SAMPLING_PRIMITIVE_NODE_ALLOWANCE
} from './mesh-sampling-parameters';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'inputIncomplete',
  'invalidCount',
  'approximation',
  'unresolvedCount'
] as const;

/** Caller-owned, one-row uint32 words. */
export type GPUMeshSamplingStatus = Readonly<
  Required<
    Pick<GPUBoundedResultStatusPort, Exclude<(typeof STATUS_FIELDS)[number], 'inputIncomplete'>>
  > & {
    /** One for upstream loss, inconsistent live counts, a smoothing budget exit or a bad sample ID range. */
    inputIncomplete: GraphDataView<'uint32'>;
  }
>;

/** The same capacity for each packed field. Only [0, status.count) contains samples. */
export type GPUMeshSamplingOutput = Readonly<
  Pick<GPUCompactOutput, 'ids'> & {
    positions: GraphDataView<'float32x3'>;
    /** Row in mesh.triangles, independent of the mesh's optional source-domain mapping. */
    sourceTriangleRows: GraphDataView<'uint32'>;
    /** Weights in the selected triangle's vertex index order. */
    barycentricCoordinates: GraphDataView<'float32x3'>;
    /** One in the live prefix, zero throughout spare capacity. */
    validity: GraphDataView<'uint32'>;
    status: GPUMeshSamplingStatus;
  }
>;

export type GPUMeshSamplingProps = {
  id?: string;
  /** A live indexed mesh in a Cartesian frame with equal linear scales on all axes. */
  mesh: GPUIndexedMeshPort;
  /** Requested draws, from zero through GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT. */
  sampleCount: number;
  /** Three packed uint32 words from getGPUMeshSamplingParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPUMeshSamplingOutput;
};

/**
 * Draws independent samples with replacement from the area distribution of the live mesh, then
 * draws uniform barycentric coordinates within each selected face. Uses float32 geometry and a
 * relative fixed-point area CDF. Ambiguous cross-product components use the exact orientation
 * helper. A face with an unsupported coordinate or determinant magnitude can be unresolved.
 *
 * Construction fixes the ID, mesh frame, sampleCount, view identities and layouts. Per-frame
 * inputs are positions, triangles, mesh status, seed, scenario and sample ID offset. Keep the
 * mesh's live geometry, triangle order, seed and scenario fixed and partition the requested ID
 * range arbitrarily. On the same device, each absolute ID produces the same result in packed
 * output slices.
 *
 * A mesh with no positive weight yields a zero count and zero requiredCount. Bad live faces are
 * skipped and counted in invalidCount. Available live support may still be sampled on input loss.
 * complete certifies the requested result under the documented precision, including the empty
 * distribution, when the input is certified, no live faces were rejected or unresolved and
 * capacity suffices. A parameter range that reaches reserved ID 0xffffffff suppresses the request.
 * approximation is one when at least one sample was emitted. Every submission rewrites all
 * status words and invalidates the unused output rows (zero validity, NaN floats, all-ones keys).
 */
export class GPUMeshSampling implements GPUCommandNodeProducer {
  readonly id: string;
  readonly frame: GPUIndexedMeshPort['frame'];
  readonly estimatedCommandNodeCount: number;
  private readonly mesh: GPUIndexedMesh;
  private readonly parameters: GraphDataView<'uint32'>;
  private readonly sampleCount: number;
  private readonly output: GPUMeshSamplingOutput;

  constructor(props: GPUMeshSamplingProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'mesh',
      'parameters',
      'sampleCount',
      'output'
    ]);
    const id = fields.id ?? MESH_SAMPLING_ID;
    const identity = {id, contributor: MESH_SAMPLING_OPERATION};
    const mesh = new GPUIndexedMesh(id, fields.mesh);
    const spatialContext = resolveGPUSpatialContext(
      `${id} mesh.frame.spatialContext`,
      mesh.frame.spatialContext,
      {coordinateSpaces: ['planar'], metrics: ['native']}
    );
    validateIndexedMeshCartesianFrame(id, mesh.frame, spatialContext);
    validateCapacity(
      id,
      'mesh.triangles.length',
      mesh.triangles.length,
      0,
      GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT
    );
    validateCapacity(
      id,
      'mesh.positions.length',
      mesh.positions.length,
      0,
      GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT
    );

    const {parameters, sampleCount} = fields;
    validateCapacity(id, 'sampleCount', sampleCount, 0, GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT);
    validateSinglePackedView(parameters, ['uint32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_MESH_SAMPLING_PARAMETER_LENGTH);

    validateRequirement(
      id,
      fields.output != null && typeof fields.output === 'object',
      'output must provide caller-owned packed sample views and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'ids',
      'positions',
      'sourceTriangleRows',
      'barycentricCoordinates',
      'validity',
      'status'
    ]);
    const rawStatus = outputFields.status;
    validateRequirement(
      id,
      rawStatus != null && typeof rawStatus === 'object',
      'output.status must provide the named one-row uint32 views'
    );
    const status = captureWritableStatusFields(identity, rawStatus, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    validateSinglePackedView(output.ids, ['uint32'], identity, 'output.ids');
    const capacity = output.ids.length;
    validateCapacity(id, 'output.ids.length', capacity, 0, GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT);
    for (const [name, format] of [
      ['positions', 'float32x3'],
      ['sourceTriangleRows', 'uint32'],
      ['barycentricCoordinates', 'float32x3'],
      ['validity', 'uint32']
    ] as const) {
      validateSinglePackedView(output[name], [format], identity, `output.${name}`);
      validateViewLength(id, `output.${name}`, output[name], capacity);
    }
    for (const name of STATUS_FIELDS) {
      validateSinglePackedView(status[name], ['uint32'], identity, `output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }

    this.id = id;
    this.frame = mesh.frame;
    this.mesh = mesh;
    this.parameters = parameters;
    this.sampleCount = sampleCount;
    this.output = output;
    const {inputs, counts, diagnostics, geometry} = this.getViews();
    const outputs = {...counts, ...diagnostics, ...geometry};
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...inputs,
      'mesh.positions': mesh.positions.length > 0 ? mesh.positions : undefined,
      'mesh.triangles': mesh.triangles.length > 0 ? mesh.triangles : undefined,
      'mesh.normals': mesh.normals,
      'mesh.vertexSourceRows': mesh.vertexSourceRows,
      'mesh.triangleSourceRows': mesh.triangleSourceRows,
      'mesh.status.iterationCount': mesh.status.iterationCount,
      'mesh.status.converged': mesh.status.converged
    });
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    for (const dispatchOutputs of [counts, diagnostics, geometry]) {
      validateDisjointWritableViews(id, dispatchOutputs, {strictAlignedBindings: true});
    }
    validateWritableImportHandles(id, outputs, inputs);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (view && view.length > 0) {
        validateRequirement(
          id,
          (view.buffer.usage & Buffer.STORAGE) !== 0,
          `${name} buffer usage must include Buffer.STORAGE`
        );
      }
    }
    // At most two mesh-state kernels, three distribution kernels, two publishers and one emitter.
    this.estimatedCommandNodeCount =
      8 +
      (mesh.triangles.length > 0 && mesh.positions.length > 0
        ? MESH_SAMPLING_PRIMITIVE_NODE_ALLOWANCE
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, mesh, parameters, sampleCount, output} = this;
    const {inputs, counts, diagnostics, geometry} = this.getViews();
    const views = {...inputs, ...counts, ...diagnostics, ...geometry};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh area CDF scratch',
      Math.max(
        MESH_SAMPLING_STATE_WORD_COUNT * 4,
        mesh.positions.length > 0 ? mesh.triangles.length * 8 : 0
      ),
      'reduce the triangle capacity'
    );
    return createMeshSamplingNodes(graph, {id, mesh, parameters, sampleCount, output});
  }

  private getViews() {
    const {mesh, output, parameters} = this;
    const hasMeshStorage = mesh.positions.length > 0 && mesh.triangles.length > 0;
    const hasOutput = output.ids.length > 0;
    const meshStatus = mesh.status;
    const status = output.status;
    return {
      inputs: {
        'mesh.positions': hasMeshStorage ? mesh.positions : undefined,
        'mesh.triangles': hasMeshStorage ? mesh.triangles : undefined,
        'mesh.status.count': meshStatus.count,
        'mesh.status.requiredCount': meshStatus.requiredCount,
        'mesh.status.vertexCount': meshStatus.vertexCount,
        'mesh.status.requiredVertexCount': meshStatus.requiredVertexCount,
        'mesh.status.overflow': meshStatus.overflow,
        'mesh.status.complete': meshStatus.complete,
        'mesh.status.iterationLimitReached': meshStatus.iterationLimitReached,
        parameters
      },
      counts: {
        'output.ids': hasOutput ? output.ids : undefined,
        'output.validity': hasOutput ? output.validity : undefined,
        'output.status.count': status.count,
        'output.status.requiredCount': status.requiredCount,
        'output.status.overflow': status.overflow
      },
      diagnostics: {
        'output.status.complete': status.complete,
        'output.status.inputIncomplete': status.inputIncomplete,
        'output.status.invalidCount': status.invalidCount,
        'output.status.approximation': status.approximation,
        'output.status.unresolvedCount': status.unresolvedCount
      },
      geometry: {
        'output.positions': hasOutput ? output.positions : undefined,
        'output.sourceTriangleRows': hasOutput ? output.sourceTriangleRows : undefined,
        'output.barycentricCoordinates': hasOutput ? output.barycentricCoordinates : undefined
      }
    };
  }
}
