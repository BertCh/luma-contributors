// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUParameterBuffer,
  readPackedBuffer,
  validateCapacity,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUClassBreaks,
  getGPUClassBreaksParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import type {TiledJenksWorkerRequest} from './native-jenks-breaks';
import {getTiledJenksGPUByteLength, TILED_JENKS_ID, TILED_JENKS_OPTIONS} from './tiled-jenks-plan';

/** Runs the tiled GPU contributor on a worker-owned device and returns its interior edges. */
export async function computeTiledJenksBreaks(
  request: TiledJenksWorkerRequest,
  signal?: AbortSignal
): Promise<number[]> {
  const {values, classCount} = request;
  const rowCount = values.length;
  const reservedByteLength = getTiledJenksGPUByteLength(rowCount, classCount);
  signal?.throwIfAborted();
  if (!rowCount) return [];

  let deviceError: Error | undefined;
  const device = await webgpuAdapter.create({
    id: TILED_JENKS_ID,
    onError: error => {
      deviceError ??= error;
    }
  });
  const buffers: Buffer[] = [];
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  let submitted = false;
  try {
    signal?.throwIfAborted();
    const graph = new GPUCommandGraph(device, {id: TILED_JENKS_ID});
    const importView = <Format extends 'float32' | 'uint32'>(
      buffer: Buffer,
      format: Format,
      length: number
    ) =>
      graph.createDataView(
        graph.importBuffer(
          {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
          buffer
        ),
        {format, length}
      );
    const createBuffer = (props: Parameters<typeof device.createBuffer>[0]) => {
      const buffer = device.createBuffer(props);
      buffers.push(buffer);
      return buffer;
    };
    const input = createBuffer({id: 'values', data: values, usage: Buffer.STORAGE});
    const breaks = createBuffer({
      id: 'breaks',
      byteLength: (classCount + 1) * Float32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    const producedClassCount = createBuffer({
      id: 'class-count',
      byteLength: Uint32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    const parameterValues = getGPUClassBreaksParameterValues(
      {method: 'natural-breaks', classCount},
      classCount
    );
    parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: parameterValues.length,
      values: parameterValues
    });
    graph.add(
      new GPUClassBreaks({
        id: TILED_JENKS_ID,
        values: importView(input, 'float32', rowCount),
        parameters: parameters.importToGraph(graph),
        maximumClassCount: classCount,
        ...TILED_JENKS_OPTIONS,
        output: {
          breaks: importView(breaks, 'float32', classCount + 1),
          classCount: importView(producedClassCount, 'uint32', 1)
        }
      })
    );
    compiled = await graph.compileAsync();
    signal?.throwIfAborted();
    validateRequirement(
      TILED_JENKS_ID,
      compiled.stats.logicalBufferBytes + (classCount + 1) * 4 <= reservedByteLength,
      `GPU buffer bytes must fit the planned reservation of ${reservedByteLength} bytes`
    );
    const encoder = device.createCommandEncoder({id: TILED_JENKS_ID});
    try {
      compiled.encode(encoder, {parameters: undefined});
      const commands = encoder.finish();
      submitted = true;
      device.submit(commands);
    } finally {
      encoder.destroy();
    }
    const [count] = await readPackedBuffer(producedClassCount, 0, 'uint32', 1);
    signal?.throwIfAborted();
    if (deviceError) throw deviceError;
    validateCapacity(TILED_JENKS_ID, 'output.classCount', count, 1, Math.min(classCount, rowCount));
    // The last interior edge can equal the terminal maximum. Slice by position to retain it.
    const thresholds = await readPackedBuffer(
      breaks,
      Float32Array.BYTES_PER_ELEMENT,
      'float32',
      count - 1
    );
    signal?.throwIfAborted();
    if (deviceError) throw deviceError;
    validateRequirement(
      TILED_JENKS_ID,
      thresholds.every(
        (value, index) => Number.isFinite(value) && (index === 0 || value > thresholds[index - 1])
      ),
      'output.breaks must contain finite, strictly increasing interior thresholds'
    );
    return Array.from(thresholds);
  } finally {
    try {
      if (submitted) {
        const fence = device.createFence();
        try {
          await fence.signaled;
        } finally {
          fence.destroy();
        }
      }
    } finally {
      try {
        compiled?.destroy();
        parameters?.destroy();
        for (const buffer of buffers) buffer.destroy();
      } finally {
        device.destroy();
      }
    }
  }
}
