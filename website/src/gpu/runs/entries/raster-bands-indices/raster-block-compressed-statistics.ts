// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterBlockCodecLayout,
  GPURasterBlockCodec,
  GPURasterBlockCompressedStatistics,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getRasterCell} from '../../pick';
import {parameters} from './raster-block-compressed-statistics.parameters';

const HEIGHT = 35;
const RANGE: [number, number] = [0, 8];

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius', 'grid.width'],
  caption: 'Focal means from compressed blocks of a synthetic raster.',
  createInputs: () => undefined,
  build(builder, _inputs, settings) {
    const width = settings['grid.width'];
    const grid = makeGPURasterMetadata({width, height: HEIGHT});
    const {cellCount, blockCount, compressedWordCount} = getGPURasterBlockCodecLayout(grid);
    // The GPU fixture mixes sharp and smooth changes across block edges and includes NoData.
    const mask = new Uint32Array(cellCount);
    const samples = Float32Array.from({length: cellCount}, (_, index) => {
      const horizontal = (index % width) / (width - 1);
      const vertical = Math.floor(index / width) / (HEIGHT - 1);
      const valid = Math.hypot(horizontal - 0.71, vertical - 0.36) > 0.12;
      mask[index] = Number(valid);
      const seam = 0.48 + 0.13 * Math.sin(12 * vertical);
      const wave = Math.sin(31 * horizontal + 7 * vertical) * Math.cos(15 * vertical);
      return valid ? (horizontal < seam ? 2 : 6) + 1.8 * wave : Number.NaN;
    });
    const source = builder.upload('source', 'float32', samples);
    const sourceValidity = builder.upload('source-validity', 'uint32', mask);
    const compressed = builder.allocate('compressed', 'uint32', compressedWordCount);
    const blockError = builder.allocate('block-error', 'float32', blockCount);
    builder.graph.add(
      new GPURasterBlockCodec({
        mode: 'encode',
        grid,
        band: makeGPURasterBand(source.view, grid, {validity: sourceValidity.view}),
        output: {compressed: compressed.view, maximumError: blockError.view}
      })
    );
    const mean = builder.allocate('mean', 'float32', cellCount);
    const maximumError = builder.allocate('maximum-error', 'float32', cellCount);
    builder.graph.add(
      new GPURasterBlockCompressedStatistics({
        mode: 'focal',
        grid,
        radius: settings.radius,
        compressed: compressed.view,
        maximumError: blockError.view,
        output: {
          minimum: builder.allocate('minimum', 'float32', cellCount).view,
          maximum: builder.allocate('maximum', 'float32', cellCount).view,
          mean: mean.view,
          validCount: builder.allocate('valid-count', 'uint32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          maximumError: maximumError.view
        }
      })
    );
    return {outputs: {width, source, mean, maximumError}};
  },
  interaction: {
    kind: 'window',
    hint: 'move the window',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, values, peek}) {
      const {width, mean, maximumError} = outputs;
      const {column, row, index} = getRasterCell(
        width,
        HEIGHT,
        [0, 0, world.width, 1],
        pointer.x,
        pointer.y
      );
      const radius = values.radius;
      const cellWidth = world.width / width;
      const minimum: [number, number] = [
        Math.max(0, column - radius) * cellWidth,
        1 - Math.min(HEIGHT, row + radius + 1) / HEIGHT
      ];
      const maximum: [number, number] = [
        Math.min(width, column + radius + 1) * cellWidth,
        1 - Math.max(0, row - radius) / HEIGHT
      ];
      const means = peek(mean);
      const errors = peek(maximumError);
      const readout =
        means && errors
          ? Number.isFinite(means[index])
            ? `Mean ${formatNumber(means[index], 2)} · codec ≤${formatNumber(Math.ceil(errors[index] * 1000) / 1000, 3)}`
            : 'No valid cells'
          : `radius ${radius} cells`;
      return {
        glyphs: [{shape: 'box', minimum, maximum}],
        spotlight: {
          at: [(minimum[0] + maximum[0]) / 2, (minimum[1] + maximum[1]) / 2],
          radius: Math.hypot(maximum[0] - minimum[0], maximum[1] - minimum[1]) / 2
        },
        readout
      };
    }
  },
  draw: ({outputs: {width, source, mean}}) => [
    {layer: 'raster', context: true, values: source, columns: width, rows: HEIGHT, range: RANGE},
    {layer: 'raster', values: mean, columns: width, rows: HEIGHT, range: RANGE}
  ]
});
