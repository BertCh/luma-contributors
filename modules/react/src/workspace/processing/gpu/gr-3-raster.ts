// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateMaximumCount} from '@luma-contributors/analysis/analysis-core';
import {Buffer, type Device} from '@luma.gl/core/api';
import {defineCommandPipeline, type CommandPipelineContext} from '../../../core/command-graph';
import type {RasterGrid} from '../raster-grid';
import {getColumn} from '../statistics-input';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {packRegularGrid} from './pack';

const MAXIMUM_CELLS = 65_536;
const MAXIMUM_GPU_BYTES = 64 * 1024 * 1024;
type RasterFormat = 'float32' | 'uint32' | 'float32x2' | 'uint32x2' | 'float32x4';
export type RasterDeviceLimits = Pick<
  Device['limits'],
  'maxBufferSize' | 'maxStorageBufferBindingSize'
>;
export type RasterOutputRun = ToolRun & {outputLimits?: Parameters<typeof createWorkflowBudget>[0]};

/** Count the feature row and both property slots and indexed columns for each output field. */
export function createRasterOutputCheck(input: RasterOutputRun, fields: number) {
  const budget = createWorkflowBudget(input.outputLimits);
  return (rows: number) => {
    budget.check(rows, rows * (1 + 2 * fields));
  };
}

export function requireRasterDevice(input: ToolRun, operation: string) {
  input.signal.throwIfAborted();
  if (input.device?.type !== 'webgpu' || input.device.isLost)
    throw new Error(operation + ' requires a live shared WebGPU device.');
  return input.device;
}

export function getRasterLayout(input: ToolRun, operation: string) {
  validateCapacity(operation, 'selected row count', input.rows.length, 1, MAXIMUM_CELLS);
  const grid = packRegularGrid(input);
  validateCapacity(operation, 'grid cell count', grid.width * grid.height, 1, MAXIMUM_CELLS);
  return grid;
}

export function validateRasterStorage(
  operation: string,
  limits: RasterDeviceLimits,
  largestBinding: number,
  workingBytes: number
) {
  validateMaximumCount(
    operation,
    'storage binding byte count',
    largestBinding,
    Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)
  );
  validateMaximumCount(operation, 'working byte count', workingBytes, MAXIMUM_GPU_BYTES);
}

/** Preserve missing cells and reduce the finite range while packing the contributor input. */
export function packRasterBand(input: ToolRun, grid: RasterGrid) {
  const column = getColumn(input, input.values['field']);
  let minimum = Infinity;
  let maximum = -Infinity;
  const values = Float32Array.from(grid.rows, row => {
    const value = column[row];
    if (row < 0 || !Number.isFinite(value)) return NaN;
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
    return value;
  });
  if (minimum !== Infinity) {
    minimum = Math.fround(minimum);
    maximum = Math.fround(maximum);
    if (!Number.isFinite(minimum) || !Number.isFinite(maximum))
      throw new Error('Choose CPU or reduce grid values to fit float32 precision.');
  }
  return {values, minimum, maximum};
}

function createRasterBindings({device, graph, own}: CommandPipelineContext) {
  function storage<Format extends RasterFormat>(
    id: string,
    format: Format,
    sizeOrData: number | Float32Array | Uint32Array
  ) {
    const wordsPerRow = format === 'float32x4' ? 4 : format.endsWith('x2') ? 2 : 1;
    const data = typeof sizeOrData === 'number' ? undefined : sizeOrData;
    const length = typeof sizeOrData === 'number' ? sizeOrData : sizeOrData.length / wordsPerRow;
    const byteLength = length * wordsPerRow * 4;
    const usage = Buffer.STORAGE | Buffer.COPY_SRC;
    const buffer = own(device.createBuffer({id, usage, byteLength, data}));
    const view = graph.createDataView(graph.importBuffer({id, usage, byteLength}, buffer), {
      format,
      length
    });
    return {buffer, view};
  }
  return {graph, storage};
}

export async function runRasterPass<Outputs extends object, Result>(
  input: ToolRun,
  device: Device,
  id: string,
  message: string,
  build: (bindings: ReturnType<typeof createRasterBindings>) => Outputs,
  read: (outputs: Readonly<Outputs>) => Promise<Result>,
  progress: readonly [number, number] = [0.1, 0.65]
) {
  input.signal.throwIfAborted();
  input.progress?.(progress[0], message);
  input.signal.throwIfAborted();
  const pipeline = defineCommandPipeline<void, void, Outputs>({
    id,
    build(context) {
      return {
        outputs: build(createRasterBindings(context)),
        bind: () => ({parameters: undefined})
      };
    }
  });
  const session = await pipeline.create(device);
  try {
    input.signal.throwIfAborted();
    const {outputs} = session.run();
    input.progress?.(progress[1], 'Reading WebGPU results');
    input.signal.throwIfAborted();
    return await read(outputs);
  } finally {
    session.destroy();
  }
}
