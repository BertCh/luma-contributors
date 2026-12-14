// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core/api';
import {
  getGPUGroupStatisticsMaximumGroupCount,
  GPUGroupStatistics
} from '@luma-contributors/analysis/dataframe-analysis';
import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {defineCommandPipeline} from '../../../core/command-graph';
import {cellIndex} from '../points-grid';
import {prepareRasterization, rasterizedResult} from '../raster-local';
import type {ToolImplementation, ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {checkRasterBudget, MAXIMUM_RASTER_CELLS, requireRasterDevice} from './gr-1-limits';
import {publishGridPrecision} from './gr-1-precision';
import {checkStatusWord, packRegularGrid, readFloat32Buffer, readUint32Buffer} from './pack';
import {createRasterStorage, packRasterValues} from './raster-graph';

const OPERATION = 'rasterize-points';
const MAXIMUM_LOCATIONS = 100_000;
const OUTPUT_FIELDS = 3;

type RasterizeRun = ToolRun & {outputLimits?: Parameters<typeof createWorkflowBudget>[0]};

export function packRasterization(input: RasterizeRun, device: Device) {
  const {statistic, observations, grid, skipped} = prepareRasterization(input);
  const measure = statistic === 'max' ? 'maximum' : statistic === 'min' ? 'minimum' : statistic;
  if (
    measure !== 'count' &&
    measure !== 'maximum' &&
    measure !== 'minimum' &&
    measure !== 'mean' &&
    measure !== 'sum'
  )
    throw new Error('Choose a point summary.');

  const locationCount = observations.length;
  validateCapacity(OPERATION, 'location count', locationCount, 1, MAXIMUM_LOCATIONS);
  validateCapacity(
    OPERATION,
    'grid cell count',
    grid.size,
    1,
    Math.min(MAXIMUM_RASTER_CELLS, getGPUGroupStatisticsMaximumGroupCount(device))
  );
  if (input.outputLimits) {
    // The dense output has a name, a cell value, and a sample count for every cell.
    createWorkflowBudget(input.outputLimits).check(grid.size, grid.size * (1 + 2 * OUTPUT_FIELDS));
  }
  // Dense group offsets need an extra word. Per-group float sums use four words per cell.
  // Include room for the contributor's row sort, scans and reduction scratch.
  const groupWords = measure === 'sum' || measure === 'mean' ? grid.size * 4 : grid.size + 1;
  checkRasterBudget(
    OPERATION,
    device.limits,
    4 * Math.max(locationCount, groupWords),
    4 * (locationCount * 32 + grid.size * 16 + 2)
  );
  return {
    measure,
    grid,
    skipped,
    keys: Uint32Array.from(observations, item => cellIndex(grid, item.point)),
    samples:
      measure === 'count'
        ? undefined
        : packRasterValues(Float64Array.from(observations, item => item.value))
  } as const;
}

export function assembleRasterization(
  input: ToolRun,
  {grid, skipped, keys}: ReturnType<typeof packRasterization>,
  counts: Uint32Array,
  summary?: Float32Array
) {
  const locationCount = counts.reduce((total, count) => total + count, 0);
  if (counts.length !== grid.size || locationCount !== keys.length)
    throw new Error('GPUGroupStatistics did not account for every rasterized location.');
  const result = rasterizedResult(input, grid, skipped, counts, index => {
    const value = summary?.[index];
    if (value === undefined || !Number.isFinite(value))
      throw new Error(
        'The WebGPU cell statistic exceeds float32 range. Choose CPU or smaller values.'
      );
    return value;
  });
  result.source += ' · WebGPU (GPUGroupStatistics)';
  const {origin, spacing, width, height} = packRegularGrid(grid);
  return publishGridPrecision(
    result,
    {
      width,
      height,
      spacing,
      firstCenter: [origin[0] + spacing[0] / 2, origin[1] - spacing[1] / 2],
      float32Bands: []
    },
    [],
    input.values['statistic'] === 'count' ? [] : ['Cell value']
  );
}

export default {
  contributors: ['GPUGroupStatistics'],
  difference:
    'Both engines use the same geographic cell boundaries. WebGPU rounds measurements and numeric summaries to float32 and accumulates sums and means separately for each cell.',
  async run(input: RasterizeRun) {
    const {signal, progress} = input;
    const device = requireRasterDevice(input, 'Point rasterization');
    progress?.(0.1, 'Packing point locations');
    signal.throwIfAborted();
    const packed = packRasterization(input, device);
    const {measure, grid, keys, samples} = packed;
    const {origin, spacing, width, height} = packRegularGrid(grid);
    const metadata = {
      width,
      height,
      affine: [spacing[0], 0, origin[0], 0, -spacing[1], origin[1]],
      pixelInterpretation: 'area'
    } as const;
    const pipeline = defineCommandPipeline({
      id: OPERATION,
      build(context) {
        const {graph, storage} = createRasterStorage(context, metadata);
        const groupKeys = storage('locations', 'uint32', keys);
        const rowCount = storage('sample-count', 'uint32');
        const count = storage('group-count', 'uint32', Uint32Array.of(0));
        const overflow = storage('group-overflow', 'uint32', Uint32Array.of(0));
        const summary = samples && storage('cell-value', 'float32');
        graph.add(
          new GPUGroupStatistics({
            keys: groupKeys.view,
            keyCount: grid.size,
            scaleMode: 'per-group',
            columns:
              summary && samples
                ? [
                    {
                      values: storage('measurements', 'float32', samples).view,
                      statistics: [measure],
                      output: {[measure]: summary.view}
                    }
                  ]
                : [],
            output: {
              keys: createTransientView(graph, 'dense-cell-keys', 'uint32', grid.size),
              rowCount: rowCount.view,
              status: {count: count.view, overflow: overflow.view}
            }
          })
        );
        return {
          outputs: {
            counts: rowCount.buffer,
            count: count.buffer,
            overflow: overflow.buffer,
            summary: summary?.buffer
          },
          bind: () => ({parameters: undefined})
        };
      }
    });
    const session = await pipeline.create(device, undefined);
    try {
      progress?.(0.55, 'Reducing cell values on WebGPU');
      signal.throwIfAborted();
      const outputs = session.run(undefined).outputs;
      checkStatusWord(await readUint32Buffer(outputs.overflow, signal, 1), 'GPUGroupStatistics');
      const [groupCount] = await readUint32Buffer(outputs.count, signal, 1);
      if (groupCount !== grid.size)
        throw new Error('GPUGroupStatistics returned an incomplete grid.');
      const counts = await readUint32Buffer(outputs.counts, signal, grid.size);
      const summary =
        outputs.summary && (await readFloat32Buffer(outputs.summary, signal, grid.size));
      const result = assembleRasterization(input, packed, counts, summary);
      progress?.(1, 'Rasterization complete');
      signal.throwIfAborted();
      return result;
    } finally {
      session.destroy();
    }
  }
} satisfies ToolImplementation;
