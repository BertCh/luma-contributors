// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  decodeRasterWindowIntegerSum,
  GPURasterWindow,
  GPURasterWindowReduction,
  planRasterWindowExecution,
  RasterWindowExecution,
  type RasterWindowExecutionInput,
  type RasterWindowExecutionOutput,
  type RasterWindowReduction
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {createEmptyStorageBuffer, importBufferView} from '../../../demos/kit';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './raster-window-execution.parameters';

const GRID = {
  width: 17,
  height: 11,
  affine: [2, 1, 100, -1, -3, 200] as const,
  pixelInterpretation: 'area' as const
};
const EDGES = [0, 8, 16, 24, 32];
const BIN_COUNT = EDGES.length - 1;
const NODATA = 0xffffffff;
const SOURCE_PANEL = [0.04, 0.17, 0.49, 0.88] as const;
const CHART_PANEL = [0.58, 0.21, 0.96, 0.88] as const;
const COUNT_RANGE = [0, 100] as const;

async function reduceWindow(
  device: Device,
  input: RasterWindowExecutionInput
): Promise<RasterWindowReduction> {
  const {raster, window, windowOptions, description, histogramEdges, signal, deferRelease} = input;
  const graph = new GPUCommandGraph<void>(device, {id: `window-${window.index}`});
  const allocate = (length: number) => {
    const buffer = createEmptyStorageBuffer(device, length);
    deferRelease(() => buffer.destroy());
    return buffer;
  };
  const samples = importBufferView(
    graph,
    'samples',
    allocate(description.pixelCount),
    'uint32',
    description.pixelCount
  );
  const validity = importBufferView(
    graph,
    'validity',
    allocate(description.pixelCount),
    'uint32',
    description.pixelCount
  );
  const inputComplete = importBufferView(graph, 'uploaded', allocate(1), 'uint32', 1);
  const resident = new GPURasterWindow({
    raster,
    window: windowOptions,
    output: {bands: [{values: samples, validity}], status: {complete: inputComplete}}
  });
  const band = resident.raster.bands[0];
  if (band.storage.kind !== 'buffer' || band.format !== 'uint32') {
    throw new Error('Expected a resident uint32 buffer band');
  }
  graph.add(resident);

  const edges = allocate(histogramEdges.length);
  edges.write(Uint32Array.from(histogramEdges));
  const extentOffset = 4;
  const histogramOffset = extentOffset + 2;
  const countOffset = histogramOffset + BIN_COUNT;
  const completeOffset = countOffset + 1;
  const packed = allocate(completeOffset + 1);
  const handle = graph.importBuffer(
    {id: 'statistics', byteLength: packed.byteLength, usage: packed.usage},
    packed
  );
  const view = (offset: number, length: number) =>
    graph.createDataView(handle, {format: 'uint32', byteOffset: offset * 4, length});
  graph.add(
    new GPURasterWindowReduction({
      band: band as GPURasterBufferBand<'uint32'>,
      availablePixelBounds: window.availablePixelBounds,
      corePixelBounds: window.corePixelBounds,
      histogramEdges: importBufferView(graph, 'edges', edges, 'uint32', histogramEdges.length),
      inputComplete,
      output: {
        sum: view(0, extentOffset),
        extent: view(extentOffset, 2),
        histogram: view(histogramOffset, BIN_COUNT),
        validCount: view(countOffset, 1),
        status: {complete: view(completeOffset, 1)}
      }
    })
  );
  const compiled = await graph.compileAsync();
  deferRelease(() => compiled.destroy());
  signal.throwIfAborted();
  const encoder = device.createCommandEncoder();
  try {
    compiled.encode(encoder, {parameters: undefined});
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
  const fence = device.createFence();
  deferRelease(() => fence.destroy());
  await fence.signaled;
  const bytes = await packed.readAsync();
  const words = new Uint32Array(bytes.buffer, bytes.byteOffset, completeOffset + 1);
  return {
    sum: decodeRasterWindowIntegerSum(
      words.subarray(0, extentOffset),
      words[countOffset],
      'uint32'
    ),
    minimum: words[extentOffset],
    maximum: words[extentOffset + 1],
    histogram: words.subarray(histogramOffset, countOffset),
    validCount: words[countOffset],
    status: {complete: words[completeOffset]}
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic raster and folded histogram. Change the core size to repartition the same cells.',
  createInputs() {
    // As in the headless fixture, ragged boundary cores have clipped halos and independent masks.
    const samples = Uint32Array.from({length: GRID.width * GRID.height}, (_, cell) => {
      const column = cell % GRID.width;
      const row = Math.floor(cell / GRID.width);
      if ((column - 13) ** 2 + (row - 8) ** 2 < 6) return NODATA;
      return Math.round(16 + 10 * Math.cos(column * 0.36) + 6 * Math.sin(row * 0.52));
    });
    const validity = Uint8Array.from(samples, (_, cell) => Number(cell % 19 !== 0));
    const display = Float32Array.from(samples, (value, cell) =>
      validity[cell] && value !== NODATA ? value : NaN
    );
    return {samples, validity, display};
  },
  build(builder, {display}) {
    return {
      outputs: {source: builder.upload('source-display', 'float32', display)},
      update() {}
    };
  },
  async afterRun({device, inputs, values, upload}) {
    const plan = planRasterWindowExecution(
      {
        grid: GRID,
        halo: [2, 1],
        maximumByteLength: 64 * 1024,
        concurrentSlots: 2,
        maximumCoreWidth: values.maximumCoreWidth,
        maximumCoreHeight: values.maximumCoreHeight,
        input: {bandByteWidths: [4], validity: 'per-band'},
        scratch: {bytesPerClippedInputCell: 16, bytesPerCoreCell: 40, fixedByteLength: 1024}
      },
      1
    );
    const output: RasterWindowExecutionOutput = {
      sum: new Float64Array(1),
      minimum: new Float64Array(1),
      maximum: new Float64Array(1),
      validCount: new Float64Array(1),
      histogram: new Float64Array(BIN_COUNT),
      status: {complete: new Uint32Array(1)}
    };
    const counts = new Uint32Array(plan.windowCount);
    await new RasterWindowExecution({
      plan,
      decodedBandCount: 1,
      format: 'uint32',
      histogramEdges: EDGES,
      output,
      readWindow({window}): RasterWindowExecutionInput['raster'] {
        const [left, top, right, bottom] = window.availablePixelBounds;
        const {width, height, affine} = window.inputGrid;
        const data = new Uint32Array(width * height);
        const mask = new Uint8Array(width * height);
        for (let row = top; row < bottom; row++) {
          const start = row * GRID.width + left;
          const end = row * GRID.width + right;
          data.set(inputs.samples.subarray(start, end), (row - top) * width);
          mask.set(inputs.validity.subarray(start, end), (row - top) * width);
        }
        return {
          width,
          height,
          bandCount: 1,
          dtype: 'uint32',
          data,
          noData: NODATA,
          transform: [...affine],
          pixelRegistration: GRID.pixelInterpretation,
          validityMasks: [{data: mask, width, height}]
        };
      },
      async executeWindow(input) {
        const partial = await reduceWindow(device, input);
        counts[input.window.index] = partial.validCount;
        return partial;
      }
    }).run();
    const windowIds = Uint32Array.from(inputs.samples, (_, cell) => {
      const column = Math.floor((cell % GRID.width) / plan.coreWidth);
      const row = Math.floor(Math.floor(cell / GRID.width) / plan.coreHeight);
      return row * plan.windowColumns + column;
    });
    return {
      plan,
      counts,
      output,
      windowIds: upload('window-ids', 'uint32', windowIds),
      histogram: upload('folded-histogram', 'uint32', Uint32Array.from(output.histogram))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an owned core',
    rest: [0.28, 0.48],
    resolveAfterRun: true,
    resolve(pointer, {extra, world}) {
      if (!extra) return {readout: 'Reducing windows…'};
      const bounds = getChartRectangle(world, SOURCE_PANEL);
      const {column, row} = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const index =
        Math.floor(row / extra.plan.coreHeight) * extra.plan.windowColumns +
        Math.floor(column / extra.plan.coreWidth);
      const [left, top, right, bottom] = extra.plan.getWindow(index).corePixelBounds;
      const [minimumX, minimumY, maximumX, maximumY] = bounds;
      const cellWidth = (maximumX - minimumX) / GRID.width;
      const cellHeight = (maximumY - minimumY) / GRID.height;
      return {
        spotlight: null,
        glyphs: [
          {
            shape: 'box',
            minimum: [minimumX + left * cellWidth, maximumY - bottom * cellHeight],
            maximum: [minimumX + right * cellWidth, maximumY - top * cellHeight]
          }
        ],
        readout: `Core ${index + 1}/${extra.plan.windowCount} · ${extra.counts[index]} valid | total ${extra.output.validCount[0]} · sum ${extra.output.sum[0]}`
      };
    }
  },
  draw: ({extra, outputs, world}) => {
    const source = {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      panel: SOURCE_PANEL
    } as const;
    if (!extra) return [{...source, context: true, values: outputs.source, range: [0, 32]}];
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, CHART_PANEL),
      x: {categories: ['0–8', '8–16', '16–24', '24–32'], title: 'Sample bins'},
      y: {range: COUNT_RANGE, ticks: [0, 25, 50, 75, 100], title: 'Cells'}
    });
    return [
      {...source, context: true, values: outputs.source, range: [0, 32]},
      {...source, values: extra.windowIds, ramp: 'categorical', alpha: 0.27},
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: extra.histogram,
        range: COUNT_RANGE,
        ramp: 'categorical',
        panel: CHART_PANEL
      },
      {layer: 'text', ...axes}
    ];
  }
});
