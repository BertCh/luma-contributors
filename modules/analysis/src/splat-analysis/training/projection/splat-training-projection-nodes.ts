// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {resolveGPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {captureWritableStatusFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from '../../operations/splat-limits';
import {
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS,
  type GPUSplatTrainingProjectionStatus,
  type SplatTrainingProjectionInput
} from './splat-training-projection-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount', 'approximation'] as const;

// GPUReduction uses one level at up to 256 rows and one scalar copy to publish its sum.
export const PROJECTION_INVALID_REDUCTION_NODES = 2;

export function validateProjectionView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x3' | 'float32x4' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

export function validateSplatTrainingProjectionInput(
  id: string,
  input: SplatTrainingProjectionInput
) {
  const {positions, covariances, camera} = input;
  validateSinglePackedView(positions, ['float32x3'], `${id} positions`, id);
  const splatCount = positions.length;
  validateCapacity(
    id,
    'positions.length',
    splatCount,
    1,
    GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS,
    'GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS'
  );
  validateProjectionView(
    id,
    'covariances',
    covariances,
    'float32',
    splatCount * GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH
  );
  validateProjectionView(id, 'camera', camera, 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  const spatialContext = resolveGPUSpatialContext(id, input.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native']
  });
  return {splatCount, spatialContext};
}

export function captureProjectionStatus(id: string, inputStatus: GPUSplatTrainingProjectionStatus) {
  validateRequirement(
    id,
    inputStatus != null && typeof inputStatus === 'object',
    'output.status must be an object'
  );
  const status = captureWritableStatusFields(id, inputStatus, STATUS_FIELDS);
  for (const field of STATUS_FIELDS) {
    validateProjectionView(id, `output.status.${field}`, status[field], 'uint32', 1);
  }
  return status;
}

export function validateProjectionBindings(
  id: string,
  inputs: Record<string, GraphDataView | undefined>,
  rowOutputs: Record<string, GraphDataView>,
  status: GPUSplatTrainingProjectionStatus,
  publicationOutputs?: Record<string, GraphDataView>
) {
  const statusViews = {
    'output.status.complete': status.complete,
    'output.status.invalidCount': status.invalidCount,
    'output.status.approximation': status.approximation
  };
  const publication = {...publicationOutputs, ...statusViews};
  validateDisjointWritableViews(id, {...rowOutputs, ...publication}, {separateDispatches: true});
  validateDisjointWritableViews(id, rowOutputs);
  validateDisjointWritableViews(id, publication);
  validateWritableBuffersDisjointFromReadOnly(id, rowOutputs, inputs);
  for (const [name, view] of Object.entries(inputs)) {
    validateDisjointWritableViews(id, {...publication, [name]: view}, {separateDispatches: true});
  }
  return {...inputs, ...rowOutputs, ...publication};
}

export function preflightProjection<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  bindings: Record<string, GraphDataView | undefined>,
  storageCount: number,
  splatCount: number,
  cameraGradient: boolean
): void {
  validateGraphChunkBindingRanges(graph, id, bindings);
  validateMaximumCount(
    id,
    'storage bindings per projection kernel',
    storageCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const scratchWords = cameraGradient
    ? splatCount * (GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH + 1)
    : splatCount;
  // The adjoint packs one rejection word after each camera-gradient row.
  const byteLength = scratchWords * Uint32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'projection scratch',
    byteLength,
    'reduce positions.length'
  );
  validateCapacity(
    id,
    'projection scratch byteLength',
    byteLength,
    0,
    graph.device.limits.maxBufferSize
  );
}

export function createProjectionPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  invalidRows: GraphDataView<'uint32'>,
  status: GPUSplatTrainingProjectionStatus
): GPUCommandNode<Parameters>[] {
  const invalidCount = createTransientView(graph, `${id}-invalid-count`, 'uint32', 1);
  const binding = getWGSLKernelBinding;
  return [
    ...new GPUReduction({
      id: `${id}-reduce-invalid`,
      input: invalidRows,
      output: invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation,
      variant: 'publish',
      invocationCount: 1,
      bindings: [
        binding('invalidCount', invalidCount),
        binding('complete', status.complete, 'read_write'),
        binding('publishedInvalidCount', status.invalidCount, 'read_write'),
        binding('approximation', status.approximation, 'read_write')
      ],
      body: /* wgsl */ `
  let rejected = invalidCount[invalidCountOffset];
  complete[completeOffset] = select(0u, 1u, rejected == 0u);
  publishedInvalidCount[publishedInvalidCountOffset] = rejected;
  approximation[approximationOffset] = 1u;`
    })
  ];
}
