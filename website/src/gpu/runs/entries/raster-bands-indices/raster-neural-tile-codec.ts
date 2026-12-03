// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAdamStepParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURepresentationErrorReportParameterValues,
  getGPURasterNeuralTileCodecLayout,
  GPURasterNeuralTileCodec,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldModel
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RasterRunLayer} from '../../define-run';
import {formatNumber} from '../../interaction';
import {parameters} from './raster-neural-tile-codec.parameters';

const GRID = {
  width: 24,
  height: 16,
  affine: [1, 0, 0, 0, -1, 16] as const,
  pixelInterpretation: 'area' as const
};
const RESOLUTION = {width: 72, height: 48};
const CELL_COUNT = GRID.width * GRID.height;
const MODEL: GPURasterNeuralFieldModel = {
  bandCount: 1,
  hiddenWidths: [],
  encoding: {kind: 'fourier', frequencyCount: 4}
};
const LOOK = {ramp: 'sequential', range: [0, 1], alpha: 1} satisfies Partial<RasterRunLayer>;

export default defineOperationRun({
  parameters,
  rebuildOn: ['tileSize', 'maximumIterations'],
  caption:
    'The codec fits seeded illustrative weights to a synthetic raster. Swipe to compare the source and finer decode. RMSE is measured on the source grid.',
  createInputs() {
    const samples = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const horizontal = (cell % GRID.width) / (GRID.width - 1);
      const vertical = Math.floor(cell / GRID.width) / (GRID.height - 1);
      const ridge = vertical - 0.43 - 0.19 * Math.sin(5 * horizontal);
      return 0.16 + 0.17 * horizontal + 0.58 * Math.exp(-25 * ridge ** 2);
    });
    const initialization = initializeGPURasterNeuralField(MODEL, {
      seed: [92, 19],
      frequencyScale: 0.42
    });
    return {
      samples,
      ...initialization,
      initialWeights: initialization.initialWeights.map(weight => weight * 0.1)
    };
  },
  build(builder, inputs, {tileSize, maximumIterations}) {
    const haloSize = 2;
    const layout = getGPURasterNeuralTileCodecLayout(GRID, MODEL, tileSize, haloSize);
    const source = builder.upload('source', 'float32', inputs.samples);
    const uploadFloat = (id: string, data: Float32Array) =>
      builder.upload(id, 'float32', data).view;
    const word = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const status = (id: string) => ({
      complete: word(`${id}-complete`),
      approximation: word(`${id}-approximation`)
    });
    const table = (id: string, length: number) => ({
      metrics: builder.allocate(`${id}-metrics`, 'float32x4', length),
      counts: builder.allocate(`${id}-counts`, 'uint32x4', length),
      diagnostics: builder.allocate(`${id}-diagnostics`, 'uint32x4', length)
    });
    const tableViews = (report: ReturnType<typeof table>) => ({
      metrics: report.metrics.view,
      counts: report.counts.view,
      diagnostics: report.diagnostics.view
    });
    const common = {
      grid: GRID,
      model: MODEL,
      tileSize,
      haloSize,
      denseControls: uploadFloat('dense-controls', inputs.denseControls),
      frequencies: inputs.frequencies && uploadFloat('frequencies', inputs.frequencies)
    };
    const encoded = {
      models: builder.allocate('models', 'uint32', layout.modelWordCount).view,
      validity: builder.allocate('packed-validity', 'uint32', layout.validityWordCount).view
    };
    const global = table('global', 1);
    builder.graph.add(
      new GPURasterNeuralTileCodec({
        ...common,
        mode: 'encode',
        maximumIterations,
        warmStart: {kind: 'neighbor'},
        band: {id: 'source', format: 'float32', storage: {kind: 'buffer', values: source.view}},
        initialWeights: uploadFloat('initial-weights', inputs.initialWeights),
        minibatchParameters: builder.upload('minibatch', 'uint32', inputs.minibatchParameters).view,
        adamParameters: uploadFloat('adam', getGPUAdamStepParameterValues({learningRate: 0.055})),
        errorParameters: uploadFloat(
          'error-parameters',
          getGPURepresentationErrorReportParameterValues({dataRange: 1, tolerance: 0.1})
        ),
        output: {
          encoded,
          reconstruction: {
            values: builder.allocate('reconstruction', 'float32', CELL_COUNT).view,
            validity: builder.allocate('reconstruction-validity', 'uint32', CELL_COUNT).view
          },
          error: {
            tiles: tableViews(table('tiles', layout.tileCount)),
            global: tableViews(global),
            status: {
              complete: word('error-complete'),
              validity: word('error-validity'),
              invalidCount: word('error-invalid')
            }
          },
          status: {
            ...status('encode'),
            iterationCount: word('iterations'),
            iterationLimitReached: word('limit'),
            converged: word('converged'),
            invalidCount: word('invalid')
          }
        }
      })
    );
    const decodeCells = RESOLUTION.width * RESOLUTION.height;
    const decoded = builder.allocate('decoded', 'float32', decodeCells);
    builder.graph.add(
      new GPURasterNeuralTileCodec({
        ...common,
        mode: 'decode',
        encoded,
        resolution: RESOLUTION,
        output: {
          values: decoded.view,
          validity: builder.allocate('decoded-validity', 'uint32', decodeCells).view,
          status: status('decode')
        }
      })
    );
    return {outputs: {source, decoded, global, ratio: layout.ratio}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare the decode',
    rest: [0.4, 0.5],
    resolve(pointer, {outputs, peek}) {
      const metrics = peek(outputs.global.metrics);
      const diagnostics = peek(outputs.global.diagnostics);
      const ratio = `${formatNumber(outputs.ratio, 1)}×`;
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout:
          metrics && diagnostics?.[2] ? `${ratio} · RMSE ${formatNumber(metrics[1], 3)}` : ratio
      };
    }
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width * 0.4;
    const source = {
      ...LOOK,
      layer: 'raster',
      values: outputs.source,
      columns: GRID.width,
      rows: GRID.height
    } as const;
    return [
      {...source, context: true},
      {...source, clip: {side: 'left', x: curtain}},
      {
        ...LOOK,
        layer: 'raster',
        values: outputs.decoded,
        columns: RESOLUTION.width,
        rows: RESOLUTION.height,
        smoothing: true,
        clip: {side: 'right', x: curtain}
      }
    ];
  }
});
