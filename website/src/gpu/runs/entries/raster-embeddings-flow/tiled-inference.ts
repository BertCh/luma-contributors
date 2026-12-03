// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNeuralKernelSet} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTiledInference,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {drawRaster} from '../raster-bands-indices/support/bands';
import {getCellAt, getCellCenter, getCurtainX} from '../raster-bands-indices/support/gestures';
import {parameters} from './tiled-inference.parameters';

const BLEND_MODES = ['none', 'linear', 'cosine', 'gaussian'] as const;
const RASTER = {columns: 47, rows: 29};
const TILE_WIDTH = 12;
const TILE_HEIGHT = 10;

export default defineOperationRun({
  parameters,
  rebuildOn: ['halo', 'blend'],
  caption:
    'Stitched 3×3 convolution with illustrative weights (left) and blend weight sum (right).',
  createInputs({world}) {
    const {columns, rows} = RASTER;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const source = Float32Array.from({length: columns * rows}, (_, cell) => {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const stripe = Math.floor((column + row) / 6) % 2;
      return 0.22 + 0.58 * stripe + 0.1 * Math.cos((column - row) * 0.35);
    });
    const taps = [1, 2, 1];
    const weights = Float32Array.from(
      {length: 9},
      (_, index) => (taps[Math.floor(index / 3)] * taps[index % 3]) / 16
    );
    return {grid, source, weights};
  },
  build(builder, inputs, values) {
    const {grid} = inputs;
    const cellCount = inputs.source.length;
    const source = builder.upload('source', 'float32', inputs.source);
    const weights = builder.upload('illustrative-weights', 'float32', inputs.weights).view;
    const mosaic = builder.allocate('mosaic', 'float32', cellCount);
    const weightSum = builder.allocate('weight-sum', 'float32', cellCount);
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUTiledInference({
        grid,
        input: [makeGPURasterBand(source.view, grid, {id: 'source'})],
        tileWidth: TILE_WIDTH,
        tileHeight: TILE_HEIGHT,
        halo: values.halo,
        blend: BLEND_MODES[values.blend],
        maximumTileBatchByteLength: 16 * 1024,
        model: {
          receptiveFieldRadius: 1,
          predictionChannelCount: 1,
          scratchByteLengths: [Uint32Array.BYTES_PER_ELEMENT],
          maximumCommandNodeCount: 3,
          addTileToGraph(graph, tile) {
            graph.add(
              new GPUNeuralKernelSet({
                kind: 'convolution',
                props: {
                  id: `${tile.id}-convolution`,
                  device: builder.device,
                  shape: {
                    batchSize: 1,
                    inputChannels: tile.inputChannelCount,
                    outputChannels: tile.predictionChannelCount,
                    inputHeight: tile.tile.grid.height,
                    inputWidth: tile.tile.grid.width,
                    kernelHeight: 3,
                    kernelWidth: 3,
                    paddingY: 1,
                    paddingX: 1
                  },
                  input: tile.input,
                  weights: {format: 'float32', values: weights},
                  output: {values: tile.prediction, status: {complete: tile.scratch[0]}}
                }
              })
            );
          }
        },
        output: {
          values: mosaic.view,
          weightSum: weightSum.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {
            tileCount: scalar('tile-count'),
            batchCount: scalar('batch-count'),
            budgetLimitedBatchCount: scalar('budget-limited-batch-count'),
            complete: scalar('complete'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {outputs: {source, mosaic, weightSum}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'reveal overlap weights',
    rest: [0.55, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const cell = getCellAt(RASTER, world, pointer);
      const weight = peek(outputs.weightSum)?.[cell.index];
      const prediction = peek(outputs.mosaic)?.[cell.index];
      return {
        curtain: pointer.x,
        glyphs: [
          {shape: 'curtain', x: pointer.x},
          {shape: 'dot', at: getCellCenter(RASTER, world, cell.column, cell.row)}
        ],
        readout:
          weight === undefined || prediction === undefined
            ? 'mosaic | weightSum'
            : `value ${prediction.toFixed(2)} · weightSum ${weight.toFixed(2)}`
      };
    }
  },
  draw({outputs, interaction, world}) {
    const curtain = getCurtainX(interaction, world);
    return [
      drawRaster(RASTER, outputs.source, {context: true, range: [0, 1]}),
      drawRaster(RASTER, outputs.mosaic, {range: [0, 1], clip: {side: 'left', x: curtain}}),
      drawRaster(RASTER, outputs.weightSum, {
        range: [1, 4],
        ramp: 'grey',
        clip: {side: 'right', x: curtain}
      })
    ];
  }
});
