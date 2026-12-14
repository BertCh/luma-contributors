// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatTransformReductionNodeCount} from '../operations/gpu-splat-transform-validity';
import {validateSplatWritableStatus} from '../operations/splat-scene';
import type {GPUSplatSHDegree} from './splat-sh-parameters';

const STATUS_FIELDS = ['invalidCount'] as const;

// The 3DGS basis ends at band 3 (16 basis functions).
const SPLAT_SH_MAXIMUM_DEGREE = 3;
// Three packed float32 channels per basis function.
const SPLAT_SH_COEFFICIENT_BYTE_LENGTH = 12;

type SplatSHInputPorts = {
  degree: GPUSplatSHDegree;
  coefficients: GraphDataView<'float32x3'>;
  mask?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
};

type SplatSHResultPorts = {
  validity: GraphDataView<'uint32'>;
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
};

type NamedViews = Record<string, GraphDataView | undefined>;

/** @internal Validate the packed coefficient batch and shared input ports. */
export function validateSplatSHInputs(
  id: string,
  ports: SplatSHInputPorts,
  parameterLength: number
) {
  validateCapacity(
    id,
    'degree',
    ports.degree,
    0,
    SPLAT_SH_MAXIMUM_DEGREE,
    'SPLAT_SH_MAXIMUM_DEGREE'
  );
  validateSinglePackedView(ports.coefficients, ['float32x3'], `${id} coefficients`, id);
  const coefficientCount = (ports.degree + 1) ** 2;
  const rowCount = ports.coefficients.length / coefficientCount;
  // The full coefficient column must fit the default WebGPU storage binding size.
  const maximumRows = Math.floor(
    GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / (coefficientCount * SPLAT_SH_COEFFICIENT_BYTE_LENGTH)
  );
  validateCapacity(
    id,
    `coefficients.length / ${coefficientCount} (Gaussian rows)`,
    rowCount,
    0,
    maximumRows,
    'degree-dependent packed storage binding row limit'
  );
  validateSinglePackedView(ports.parameters, ['float32'], `${id} parameters`, id);
  validateViewLength(id, 'parameters', ports.parameters, parameterLength);
  if (ports.mask !== undefined) {
    validateSinglePackedView(ports.mask, ['uint32'], `${id} mask`, id);
    validateViewLength(id, 'mask', ports.mask, rowCount);
  }
  return {coefficientCount, rowCount};
}

/** @internal Snapshot the writable status before graph declaration. */
export function captureSplatSHStatus(id: string, status: SplatSHResultPorts['status']) {
  validateSplatWritableStatus(id, status, STATUS_FIELDS);
  return captureConstructionFields(status, STATUS_FIELDS);
}

/** @internal Validate shared result views and require distinct, caller-owned output buffers. */
export function validateSplatSHOutput(
  id: string,
  rowCount: number,
  output: SplatSHResultPorts,
  result: NamedViews,
  inputs: NamedViews
): void {
  const invalidCount = output.status.invalidCount;
  validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`, id);
  validateViewLength(id, 'output.validity', output.validity, rowCount);
  validateSinglePackedView(invalidCount, ['uint32'], `${id} output.status.invalidCount`, id);
  validateViewLength(id, 'output.status.invalidCount', invalidCount, 1);
  validateGraphOutputsDisjointFromInputs(
    id,
    {...result, 'output.validity': output.validity, 'output.status.invalidCount': invalidCount},
    inputs
  );
  validateGraphOutputsDisjointFromInputs(id, result, {
    'output.validity': output.validity,
    'output.status.invalidCount': invalidCount
  });
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.validity': output.validity},
    {'output.status.invalidCount': invalidCount}
  );
}

/** @internal Fixed-stage node estimate with the published packed reduction's 256-row levels. */
export function getSplatSHCommandNodeCount(rowCount: number, kernelCount: number): number {
  return rowCount === 0 ? 1 : kernelCount + getSplatTransformReductionNodeCount(rowCount);
}

/** @internal Shared preflight and invalid-row reduction for the two SH batch operations. */
export function createSplatSHBatchNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  rowCount: number,
  invalidCount: GraphDataView<'uint32'>,
  views: NamedViews,
  makeBatchNodes: (invalidRows: GraphDataView<'uint32'>) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  if (rowCount === 0) {
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, {'output.status.invalidCount': invalidCount});
    return [
      createFillNode(graph, {
        id: `${id}-clear-invalid`,
        operation,
        view: invalidCount,
        type: 'u32',
        value: '0u'
      })
    ];
  }
  validateGraphChunkBindingRanges(graph, id, {
    ...views,
    'output.status.invalidCount': invalidCount
  });
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'invalidRows',
    rowCount * 4,
    'reduce the Gaussian row count'
  );
  const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', rowCount);
  return [
    ...makeBatchNodes(invalidRows),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalidRows,
      output: invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
}
