// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineCommandPipeline, type CommandPipelineContext} from '../../../core/command-graph';
import {allocate, bind} from '../../../statistics/commands';
import type {ToolRun} from '../types';
import {createRasterStorage} from './raster-graph';

const MAXIMUM_CELLS = 65_536;
const BYTE_BUDGET = 128 * 1024 ** 2;

export function requireRasterDevice({device, signal}: ToolRun) {
  signal.throwIfAborted();
  if (device?.type !== 'webgpu' || device.isLost)
    throw new Error('Raster analysis requires a live WebGPU device.');
  return device;
}

export function checkRasterCount(count: number, label: string, limit = MAXIMUM_CELLS) {
  if (count > limit)
    throw new RangeError(
      `${label} exceeds the ${limit.toLocaleString()} limit. Filter the input or choose CPU.`
    );
}

export function checkRasterStorage(device: Device, largestBinding: number, estimatedBytes: number) {
  const bindingLimit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize
  );
  if (largestBinding > bindingLimit)
    throw new RangeError(
      `Raster analysis exceeds the ${bindingLimit.toLocaleString()}-byte device buffer limit. Choose CPU.`
    );
  if (estimatedBytes > BYTE_BUDGET)
    throw new RangeError(
      'Raster analysis exceeds its 128 MiB byte budget. Filter the input or choose CPU.'
    );
}

export function packThreshold(value: unknown) {
  const threshold = Math.fround(Number(value));
  if (!Number.isFinite(threshold))
    throw new Error('Choose a finite float32 threshold or use the CPU engine.');
  return threshold;
}

/** Packed selected cells and component rows preserve their order on a synthetic unit grid. */
export function getTableGrid(length: number): GPURasterMetadata {
  return {width: length, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'};
}

function createPassStorage(context: CommandPipelineContext, grid: GPURasterMetadata) {
  const {device, graph, own} = context;
  function column<Format extends 'uint32' | 'float32' | 'float32x2'>(
    id: string,
    format: Format,
    source: number | Float32Array | Uint32Array
  ) {
    const buffer = own(allocate(device, [], id, source));
    return {buffer, view: bind(graph, buffer, format)};
  }
  return {...createRasterStorage(context, grid), column};
}

export type RasterPass = ReturnType<typeof createPassStorage>;

export async function runRasterPass<Outputs extends object, Result>(
  input: ToolRun,
  id: string,
  grid: GPURasterMetadata,
  build: (pass: RasterPass) => Outputs,
  read: (outputs: Readonly<Outputs>) => Promise<Result>
) {
  const device = requireRasterDevice(input);
  const pipeline = defineCommandPipeline<void, void, Outputs>({
    id,
    build(context) {
      return {
        outputs: build(createPassStorage(context, grid)),
        bind: () => ({parameters: undefined})
      };
    }
  });
  const session = await pipeline.create(device);
  try {
    input.signal.throwIfAborted();
    const result = await read(session.run().outputs);
    if (device.isLost) throw new Error('The WebGPU device was lost during raster analysis.');
    return result;
  } finally {
    session.destroy();
  }
}
