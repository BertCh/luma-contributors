// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterBlockCodecLayout,
  getGPURasterBlockCodecParameterValues,
  GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH,
  GPURasterBlockCodec,
  makeGPURasterBand,
  makeGPURasterMetadata,
  RASTER_BLOCK_CODEC_EDGE
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getRasterCell} from '../../pick';
import {parameters} from './raster-block-codec.parameters';

const HEIGHT = 35;
const RANGE: [number, number] = [0, 8];

export default defineOperationRun({
  parameters,
  rebuildOn: ['grid.width'],
  caption: 'Swipe from the input band to the decoded 4 × 4 blocks.',
  createInputs: () => undefined,
  build(builder, _inputs, settings) {
    const width = settings['grid.width'];
    const grid = makeGPURasterMetadata({width, height: HEIGHT});
    const layout = getGPURasterBlockCodecLayout(grid);
    // As in the GPU fixture, mix a separate validity mask, finite sentinels and clipped blocks.
    const validity = new Uint32Array(layout.cellCount);
    const values = Float32Array.from({length: layout.cellCount}, (_, index) => {
      const horizontal = (index % width) / (width - 1);
      const vertical = Math.floor(index / width) / (HEIGHT - 1);
      validity[index] = Number(Math.hypot(horizontal - 0.21, vertical - 0.31) > 0.09);
      const wave = 4 + 2.6 * Math.sin(19 * horizontal + 5 * vertical) * Math.cos(8 * vertical);
      const terrace = Math.round(wave / 2) * 2;
      return Math.abs(wave - terrace) < 0.3 && terrace >= 2 && terrace <= 6 ? terrace : wave;
    });
    const source = builder.upload('source', 'float32', values);
    const reference = builder.allocate('reference', 'float32', layout.cellCount);
    const mask = builder.upload('source-validity', 'uint32', validity);
    const sentinel = builder.allocate(
      'sentinel',
      'uint32',
      GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH
    );
    const compressed = builder.allocate('compressed', 'uint32', layout.compressedWordCount);
    const maximumError = builder.allocate('maximum-error', 'float32', layout.blockCount);
    const decoded = builder.allocate('decoded', 'float32', layout.cellCount);
    builder.graph.add(
      new GPURasterBlockCodec({
        mode: 'encode',
        grid,
        band: makeGPURasterBand(source.view, grid, {validity: mask.view}),
        parameters: sentinel.view,
        output: {compressed: compressed.view, maximumError: maximumError.view}
      })
    );
    builder.graph.add(
      new GPURasterBlockCodec({
        mode: 'decode',
        grid,
        compressed: compressed.view,
        output: {
          values: decoded.view,
          validity: builder.allocate('decoded-validity', 'uint32', layout.cellCount).view
        }
      })
    );
    return {
      outputs: {width, blockColumns: layout.blockColumns, reference, decoded, maximumError},
      update: ({noDataValue}) => {
        sentinel.write(getGPURasterBlockCodecParameterValues({noDataValue}));
        const roundedSentinel = Math.fround(noDataValue);
        reference.write(
          values.map((value, index) =>
            validity[index] && Number.isFinite(value) && value !== roundedSentinel
              ? value
              : Number.NaN
          )
        );
      }
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe input and decoded',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const {column, row} = getRasterCell(
        outputs.width,
        HEIGHT,
        [0, 0, world.width, 1],
        pointer.x,
        pointer.y
      );
      const block =
        Math.floor(row / RASTER_BLOCK_CODEC_EDGE) * outputs.blockColumns +
        Math.floor(column / RASTER_BLOCK_CODEC_EDGE);
      const errors = peek(outputs.maximumError);
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout: errors ? `Block max error ${formatNumber(errors[block], 3)}` : 'Input | decoded'
      };
    }
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width / 2;
    return [
      {
        layer: 'raster',
        values: outputs.reference,
        columns: outputs.width,
        rows: HEIGHT,
        range: RANGE,
        clip: {side: 'left', x: curtain}
      },
      {
        layer: 'raster',
        values: outputs.decoded,
        columns: outputs.width,
        rows: HEIGHT,
        range: RANGE,
        clip: {side: 'right', x: curtain}
      }
    ];
  }
});
