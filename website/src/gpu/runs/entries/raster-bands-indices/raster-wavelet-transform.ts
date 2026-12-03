// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterWaveletLayout,
  GPURasterWaveletTransform,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {getRasterCell} from '../../pick';
import {parameters} from './raster-wavelet-transform.parameters';

const WIDTH = 49;
const HEIGHT = 25;
const RANGE = [-64, 64] as const;

function allocateResult(builder: RunBuilder, id: string, length: number) {
  const values = builder.allocate(id, 'sint32', length);
  const status = {
    complete: builder.allocate(`${id}-complete`, 'uint32', 1).view,
    overflow: builder.allocate(`${id}-overflow`, 'uint32', 1).view
  };
  return {values, output: {values: values.view, status}};
}

// Raster layers consume float32 values. The graph casts the integer products only for display.
function addDisplay(builder: RunBuilder, id: string, values: RunBuffer<'sint32'>) {
  const display = builder.allocate(id, 'float32', values.length);
  builder.graph.add({
    getCommandNodes: graph => [
      createWGSLKernelNode(graph, {
        id: `${id}-cast`,
        operation: 'WaveletRunDisplay',
        invocationCount: values.length,
        workgroupSize: 64,
        bindings: [
          {name: 'samples', view: values.view, type: 'i32', access: 'read'},
          {name: 'display', view: display.view, type: 'f32', access: 'read_write'}
        ],
        body: 'display[displayOffset + index] = f32(samples[samplesOffset + index]);'
      })
    ]
  });
  return display;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['levelCount', 'reconstructionLevel'],
  caption: 'Swipe between the CDF 5/3 coefficient atlas and the reconstructed synthetic raster.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: WIDTH,
      height: HEIGHT,
      cellSize: [world.width / WIDTH, 1 / HEIGHT],
      origin: [0, 1]
    });
    // An odd rectangle with broad waves and thin ridges makes both low and high bands visible.
    const samples = Int32Array.from({length: WIDTH * HEIGHT}, (_, index) => {
      const column = index % WIDTH;
      const row = Math.floor(index / WIDTH);
      const ridge = (column + 2 * row) % 9 < 2 ? 26 : -8;
      return Math.round(36 * Math.sin(column / 5 + row / 6) * Math.cos(row / 4) + ridge);
    });
    return {grid, samples};
  },
  build(builder, {grid, samples}, {levelCount, reconstructionLevel}) {
    const layout = getGPURasterWaveletLayout(grid, levelCount);
    const source = builder.upload('samples', 'sint32', samples);
    const atlas = allocateResult(builder, 'atlas', layout.length);
    const size = layout.levels[reconstructionLevel];
    const reconstructed = allocateResult(builder, 'reconstructed', size.width * size.height);
    builder.graph.add(
      new GPURasterWaveletTransform({
        id: 'decompose',
        grid,
        direction: 'forward',
        levelCount,
        input: makeGPURasterBand(source.view, grid),
        output: atlas.output
      })
    );
    builder.graph.add(
      new GPURasterWaveletTransform({
        id: 'reconstruct',
        grid,
        direction: 'inverse',
        levelCount,
        reconstructionLevel,
        input: makeGPURasterBand(atlas.values.view, grid),
        inputStatus: atlas.output.status,
        output: reconstructed.output
      })
    );
    return {
      outputs: {
        layout,
        size,
        source: builder.upload('source-display', 'float32', Float32Array.from(samples)),
        coefficients: atlas.values,
        atlas: addDisplay(builder, 'atlas-display', atlas.values),
        reconstructed: addDisplay(builder, 'reconstruction-display', reconstructed.values)
      }
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare atlas and reconstruction',
    rest: [0.55, 0.35],
    resolve(pointer, {world, outputs, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(WIDTH, HEIGHT, bounds, pointer.x, pointer.y);
      const detail = outputs.layout.levels.find(
        level => column >= level.width || row >= level.height
      );
      const band = detail
        ? `${column >= detail.width ? 'H' : 'L'}${row >= detail.height ? 'H' : 'L'}`
        : 'LL';
      const coefficient = peek(outputs.coefficients)?.[index];
      const level = detail?.level ?? outputs.layout.levels.length - 1;
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout: `L${level} ${band}${coefficient === undefined ? '' : ` ${coefficient}`} | inverse L${outputs.size.level}`
      };
    }
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width * 0.55;
    const fullRaster = {
      layer: 'raster',
      columns: WIDTH,
      rows: HEIGHT,
      ramp: 'diverging',
      range: RANGE
    } as const;
    return [
      {...fullRaster, values: outputs.source, context: true},
      {...fullRaster, values: outputs.atlas, clip: {side: 'left', x: curtain}},
      {
        ...fullRaster,
        values: outputs.reconstructed,
        columns: outputs.size.width,
        rows: outputs.size.height,
        clip: {side: 'right', x: curtain}
      }
    ];
  }
});
