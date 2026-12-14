// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getGraphFourierNodes} from './graph-fourier-nodes';
import {
  GRAPH_FOURIER_COMMAND_NODE_ALLOWANCE,
  GRAPH_FOURIER_ID,
  GRAPH_FOURIER_WORKGROUP_SIZE,
  GRAPH_FOURIER_WORKGROUP_STORAGE_BYTE_LENGTH,
  GPU_GRAPH_FOURIER_MAXIMUM_BASIS_ELEMENT_COUNT,
  GPU_GRAPH_FOURIER_MAXIMUM_VERTEX_COUNT
} from './graph-fourier-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete'] as const;

export type GPUGraphFourierBasis = {
  /** Packed float32 eigenvectors, with the vertex index varying fastest. */
  vectors: GraphDataView<'float32'>;
  /** Optional upstream status for the supplied basis or its source graph. Reads only `complete`. */
  status?: {complete: GraphDataView<'uint32'>};
};

/** Each status view contains one uint32. */
export type GPUGraphFourierStatus = Required<
  Pick<GPUBoundedResultStatusPort, 'complete' | 'invalidCount'>
> & {
  /** One when a supplied basis certificate differs from one. */
  inputIncomplete: GraphDataView<'uint32'>;
};

export type GPUGraphFourierOutput = {
  /** One float32 inner product per supplied mode, in caller order. NaN if invalid. */
  coefficients: GraphDataView<'float32'>;
  /** Measured squared norm per mode passing the unit-norm check, otherwise NaN. */
  basisNormSquared: GraphDataView<'float32'>;
  /** One uint32 per coefficient, one when usable and zero otherwise. */
  validity: GraphDataView<'uint32'>;
  status: GPUGraphFourierStatus;
};

export type GPUGraphFourierProps = {
  id?: string;
  /** One finite float32 value of magnitude at most 2^60 per vertex. */
  signal: GraphDataView<'float32'>;
  basis: GPUGraphFourierBasis;
  output: GPUGraphFourierOutput;
};

/**
 * Projects a real vertex signal onto supplied orthonormal eigenvectors of the weighted
 * undirected graph's symmetric normalized Laplacian. Uses the convention of
 * GPUGraphSignalFilter: L = D^(-1/2) (D - W) D^(-1/2), with zero rows for isolated vertices.
 * A self loop contributes once to D and cancels in D - W. Each basis vector uses the signal's
 * vertex order. The caller supplies the graph eigenvectors and guarantees their mutual
 * orthogonality and graph provenance. This operator checks individual squared norms using
 * the GPU's float32 sum of squares and float32 distance from one.
 *
 * Coefficients are Euclidean inner products without extra scaling or renormalization. Supply
 * a full basis or a subset. Signs and coordinates in repeated eigenspaces follow that basis.
 * `complete` certifies usable coefficients for all supplied modes, including when a subset was
 * requested. `invalidCount` counts bad signal vertices. One bad signal vertex or an incomplete
 * input certificate invalidates every coefficient. A bad basis norm invalidates its own mode.
 * Norm diagnostics are independent of signal validity and the input certificate.
 *
 * Per-frame: contents of signal, basis vectors, input certificate and output views.
 * Compile-time: ID, view identities, lengths, and presence of the basis certificate.
 * All views are packed. Pass outputs with exactly one row per mode or status scalar.
 */
export class GPUGraphFourier implements GPUCommandNodeProducer {
  readonly id: string;
  readonly vertexCount: number;
  readonly modeCount: number;
  readonly normalization = 'orthonormal';
  readonly estimatedCommandNodeCount = GRAPH_FOURIER_COMMAND_NODE_ALLOWANCE;

  private readonly plan: Readonly<Omit<GPUGraphFourierProps, 'id'>>;

  constructor(props: GPUGraphFourierProps) {
    const captured = captureConstructionFields(props, ['id', 'signal', 'basis', 'output']);
    const id = captured.id ?? GRAPH_FOURIER_ID;
    const {signal} = captured;
    validateView(id, 'signal', signal, 'float32');
    const vertexCount = signal.length;
    validateCapacity(
      id,
      'signal.length',
      vertexCount,
      1,
      GPU_GRAPH_FOURIER_MAXIMUM_VERTEX_COUNT,
      'GPU_GRAPH_FOURIER_MAXIMUM_VERTEX_COUNT'
    );

    validateRequirement(
      id,
      captured.basis != null && typeof captured.basis === 'object',
      'basis must supply packed eigenvectors'
    );
    const basisPorts = captureConstructionFields(captured.basis, ['vectors', 'status']);
    validateView(id, 'basis.vectors', basisPorts.vectors, 'float32');
    validateMaximumCount(
      id,
      'basis.vectors.length',
      basisPorts.vectors.length,
      GPU_GRAPH_FOURIER_MAXIMUM_BASIS_ELEMENT_COUNT,
      'GPU_GRAPH_FOURIER_MAXIMUM_BASIS_ELEMENT_COUNT'
    );
    const modeCount = basisPorts.vectors.length / vertexCount;
    validateCapacity(id, 'basis.vectors.length / signal.length', modeCount, 1, vertexCount);
    const inputStatus = basisPorts.status;
    if (inputStatus !== undefined) {
      validateRequirement(
        id,
        inputStatus != null && typeof inputStatus === 'object',
        'basis.status must supply complete'
      );
    }
    const basis = {
      vectors: basisPorts.vectors,
      status: inputStatus ? captureConstructionFields(inputStatus, ['complete']) : undefined
    };
    if (basis.status) validateView(id, 'basis.status.complete', basis.status.complete, 'uint32', 1);

    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must be supplied'
    );
    const outputPorts = captureConstructionFields(captured.output, [
      'coefficients',
      'basisNormSquared',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputPorts.status != null && typeof outputPorts.status === 'object',
      'output.status must supply complete, invalidCount and inputIncomplete'
    );
    validateStatusFields(
      id,
      outputPorts.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureWritableStatusFields(id, outputPorts.status, STATUS_FIELDS);
    const output = {...outputPorts, status};
    validateView(id, 'output.coefficients', output.coefficients, 'float32', modeCount);
    validateView(id, 'output.basisNormSquared', output.basisNormSquared, 'float32', modeCount);
    validateView(id, 'output.validity', output.validity, 'uint32', modeCount);
    for (const name of STATUS_FIELDS) {
      validateView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }

    const plan = {signal, basis, output};
    const {inputs, outputs} = getNamedViews(plan);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.vertexCount = vertexCount;
    this.modeCount = modeCount;
    this.plan = plan;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {inputs, outputs} = getNamedViews(this.plan);
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {...inputs, ...outputs});
    const {device} = graph;
    const {limits} = device;
    validateRequirement(this.id, device.type === 'webgpu', 'device.type must be webgpu');
    validateMaximumCount(
      this.id,
      'workgroupSize against device.limits.maxComputeWorkgroupSizeX',
      GRAPH_FOURIER_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(
      this.id,
      'workgroupSize against device.limits.maxComputeInvocationsPerWorkgroup',
      GRAPH_FOURIER_WORKGROUP_SIZE,
      limits.maxComputeInvocationsPerWorkgroup
    );
    validateMaximumCount(
      this.id,
      'workgroup scratch byteLength against device.limits.maxComputeWorkgroupStorageSize',
      GRAPH_FOURIER_WORKGROUP_STORAGE_BYTE_LENGTH,
      limits.maxComputeWorkgroupStorageSize
    );
    // The mode publication kernel binds six views plus the optional basis certificate.
    validateMaximumCount(
      this.id,
      'storage binding count against device.limits.maxStorageBuffersPerShaderStage',
      this.plan.basis.status ? 7 : 6,
      limits.maxStorageBuffersPerShaderStage
    );
    for (const [name, view] of [
      ['signal', this.plan.signal],
      ['basis.vectors', this.plan.basis.vectors]
    ] as const) {
      validateMaximumCount(
        this.id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        limits.maxBufferSize
      );
    }
    for (const [name, wordCount] of [
      ['basis squared terms scratch', this.plan.basis.vectors.length],
      ['mode offsets scratch', this.modeCount + 1],
      ['mode sums scratch', this.modeCount],
      ['signal validation scratch', this.vertexCount]
    ] as const) {
      const byteLength = wordCount * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        device,
        this.id,
        name,
        byteLength,
        'reduce the basis shape'
      );
      validateMaximumCount(this.id, `${name} byteLength`, byteLength, limits.maxBufferSize);
    }
    return getGraphFourierNodes(graph, this.id, this.plan, this.vertexCount, this.modeCount);
  }
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

function getNamedViews({signal, basis, output}: Omit<GPUGraphFourierProps, 'id'>) {
  return {
    inputs: {
      signal,
      'basis.vectors': basis.vectors,
      'basis.status.complete': basis.status?.complete
    },
    outputs: {
      'output.coefficients': output.coefficients,
      'output.basisNormSquared': output.basisNormSquared,
      'output.validity': output.validity,
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount,
      'output.status.inputIncomplete': output.status.inputIncomplete
    }
  };
}
