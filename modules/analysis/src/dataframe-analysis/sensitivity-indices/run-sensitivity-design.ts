// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer, type Device} from '@luma.gl/core/api';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSensitivityDesign} from './sensitivity-design';
import {
  GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT,
  GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT,
  GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT,
  SENSITIVITY_INDICES_ID
} from './sensitivity-indices-parameters';

export type GPUSensitivityEvaluation = Readonly<{sampleIndex: number}>;

/** A caller-owned model with fixed graph topology and writable per-frame parameters. */
export interface GPUSensitivityModelAdapter {
  /** Add a model and its output writer. Write every column of sampleOutput on every submission. */
  addNodes(
    graph: GPUCommandGraph<GPUSensitivityEvaluation>,
    sampleOutput: GraphDataView<'float32'>
  ): void;
  /** Apply these borrowed values synchronously, for example by writing a GPUParameterBuffer. */
  setParameters(values: Readonly<ArrayLike<number>>, sampleIndex: number): void;
}

export type GPUSensitivityDesignRunProps = {
  device: Device;
  design: GPUSensitivityDesign;
  adapter: GPUSensitivityModelAdapter;
  columnCount: number;
  /** Refuse the run before adding any model nodes if the design has more samples. */
  maximumSampleCount: number;
  /** Maximum submissions queued before waiting for the batch to finish. */
  batchSize: number;
  /** Packed sample-major float32 destination with COPY_DST usage. Trailing bytes stay untouched. */
  modelOutputs: Buffer;
};

// A batch submits one command buffer per sample to order parameter writes against reuse of model
// scratch. The cap bounds how far the host can enqueue work before yielding back to the caller.
export const GPU_SENSITIVITY_MAXIMUM_BATCH_SIZE = 1024;

/**
 * Compiles one model graph, replays it once per design sample, and copies each GPU result into
 * the caller's packed matrix without readback. Counts are preflighted before any GPU submission.
 * The adapter must use the supplied device's queue and remain exclusive to this run until it
 * settles. A failed model callback can leave a prefix of the output matrix written.
 */
export async function runGPUSensitivityDesign({
  device,
  design,
  adapter,
  columnCount,
  maximumSampleCount,
  batchSize,
  modelOutputs
}: GPUSensitivityDesignRunProps): Promise<void> {
  const id = SENSITIVITY_INDICES_ID;
  validateCapacity(
    id,
    'maximumSampleCount',
    maximumSampleCount,
    1,
    GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT
  );
  validateCapacity(id, 'batchSize', batchSize, 1, GPU_SENSITIVITY_MAXIMUM_BATCH_SIZE);
  validateCapacity(id, 'columnCount', columnCount, 1, GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT);
  const {parameterCount, sampleCount, values} = design;
  validateCapacity(
    id,
    'design.parameterCount',
    parameterCount,
    1,
    GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT
  );
  validateCapacity(id, 'design.sampleCount', sampleCount, 1, maximumSampleCount);
  validateRequirement(
    id,
    values instanceof Float64Array && values.length === sampleCount * parameterCount,
    'design.values must be Float64Array with design.sampleCount * design.parameterCount elements'
  );
  const elementCount = sampleCount * columnCount;
  validateMaximumCount(
    id,
    'design.sampleCount * columnCount',
    elementCount,
    GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT
  );
  const sampleByteLength = columnCount * Float32Array.BYTES_PER_ELEMENT;
  const outputByteLength = sampleCount * sampleByteLength;
  validateRequirement(
    id,
    device.type === 'webgpu' && device.handle != null,
    'device must be a WebGPU device'
  );
  validateRequirement(
    id,
    modelOutputs?.device === device &&
      Boolean(modelOutputs.usage & Buffer.COPY_DST) &&
      modelOutputs.byteLength >= outputByteLength,
    `modelOutputs must be a buffer on device with COPY_DST usage and at least ${outputByteLength} bytes`
  );
  validateRequirement(
    id,
    typeof adapter?.addNodes === 'function' && typeof adapter?.setParameters === 'function',
    'adapter must provide addNodes and setParameters'
  );
  validateMaximumCount(
    id,
    'sample output bytes',
    sampleByteLength,
    Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)
  );

  const queue = (device.handle as GPUDevice).queue;
  const graph = new GPUCommandGraph<GPUSensitivityEvaluation>(device);
  const sampleOutput = createTransientView(
    graph,
    'sensitivity-sample',
    'float32',
    columnCount,
    Buffer.STORAGE | Buffer.COPY_SRC
  );
  const outputHandle = graph.importBuffer(
    {id: 'sensitivity-model-outputs', byteLength: outputByteLength, usage: Buffer.COPY_DST},
    modelOutputs
  );
  const outputView = graph.createDataView(outputHandle, {format: 'float32', length: elementCount});
  adapter.addNodes(graph, sampleOutput);
  graph.add({
    type: 'copy',
    id: 'sensitivity-store-sample',
    resources: [
      {buffer: sampleOutput, usage: 'copy-source'},
      {buffer: outputView, usage: 'copy-destination'}
    ],
    workload: {
      operation: SENSITIVITY_INDICES_ID,
      commandCount: 1,
      maximumInvocationCount: 0,
      readByteLength: sampleByteLength,
      writeByteLength: sampleByteLength
    },
    compile: () => ({
      encode: ({commandEncoder, getBuffer, parameters}) => {
        commandEncoder.copyBufferToBuffer({
          sourceBuffer: getBuffer(sampleOutput),
          sourceOffset: sampleOutput.byteOffset,
          destinationBuffer: getBuffer(outputView),
          destinationOffset: parameters.sampleIndex * sampleByteLength,
          size: sampleByteLength
        });
      }
    })
  } satisfies GPUCommandGraphCopyNode<GPUSensitivityEvaluation>);
  const compiled = await graph.compileAsync();
  try {
    for (let batchStart = 0; batchStart < sampleCount; batchStart += batchSize) {
      const batchEnd = Math.min(batchStart + batchSize, sampleCount);
      for (let sampleIndex = batchStart; sampleIndex < batchEnd; sampleIndex++) {
        const offset = sampleIndex * parameterCount;
        adapter.setParameters(values.subarray(offset, offset + parameterCount), sampleIndex);
        const encoder = device.createCommandEncoder();
        try {
          compiled.encode(encoder, {parameters: {sampleIndex}});
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
      }
      await queue.onSubmittedWorkDone();
    }
  } finally {
    // Drain any submitted prefix even when a later sample failed during setup or encoding.
    try {
      await queue.onSubmittedWorkDone();
    } finally {
      compiled.destroy();
    }
  }
}
