// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterTemporalWaveletTransform,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-temporal-wavelet-transform.parameters';

const WIDTH = 17;
const HEIGHT = 9;
const FRAME_STRIDE = WIDTH * HEIGHT;
const PANEL_STRIDE = WIDTH + 1;
const SOURCE_PANEL = [0.04, 0.55, 0.96, 0.91] as const;
const RESULT_PANEL = [0.04, 0.16, 0.96, 0.52] as const;

function allocateResult(builder: RunBuilder, id: string, length: number) {
  const values = builder.allocate(id, 'sint32', length);
  const status = {
    complete: builder.allocate(`${id}-complete`, 'uint32', 1).view,
    overflow: builder.allocate(`${id}-overflow`, 'uint32', 1).view
  };
  return {values, output: {values: values.view, status}};
}

// Reorder frame-major words into a strip and cast them for the raster layer.
function addFilmstrip(
  builder: RunBuilder,
  id: string,
  words: RunBuffer<'sint32'>,
  columns: number
) {
  const strip = builder.allocate(id, 'float32', columns * HEIGHT);
  builder.graph.add({
    getCommandNodes: graph => [
      createWGSLKernelNode(graph, {
        id: `${id}-arrange`,
        operation: 'TemporalWaveletFilmstrip',
        invocationCount: strip.length,
        workgroupSize: 64,
        bindings: [
          {name: 'words', view: words.view, type: 'i32', access: 'read'},
          {name: 'strip', view: strip.view, type: 'f32', access: 'read_write'}
        ],
        body: `let stripColumn = index % ${columns}u;
let sampleColumn = stripColumn % ${PANEL_STRIDE}u;
if (sampleColumn == ${WIDTH}u) {
  // A runtime operand keeps the NaN gap out of constant evaluation, which rejects NaN.
  strip[stripOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
  return;
}
let frameNumber = stripColumn / ${PANEL_STRIDE}u;
let sampleRow = index / ${columns}u;
let sampleIndex = frameNumber * ${FRAME_STRIDE}u + sampleRow * ${WIDTH}u + sampleColumn;
strip[stripOffset + index] = f32(words[wordsOffset + sampleIndex]);`
      })
    ]
  });
  return strip;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['frameCount', 'direction'],
  caption:
    'Synthetic frames above. The forward strip shows approximation frames first, then details. Inverse restores frame order.',
  createInputs() {
    const grid = makeGPURasterMetadata({width: WIDTH, height: HEIGHT});
    // Use the signed 17 × 9, five-frame fixture shape with a moving signal to expose the details.
    const samples = Int32Array.from({length: 5 * FRAME_STRIDE}, (_, index) => {
      const frame = Math.floor(index / FRAME_STRIDE);
      const column = index % WIDTH;
      const row = Math.floor((index % FRAME_STRIDE) / WIDTH);
      const distance = Math.hypot(column - 3 - frame * 2.5, (row - 4) * 1.4);
      return Math.round(
        58 * Math.exp(-(distance * distance) / 10) - 26 + 9 * Math.cos(row + frame)
      );
    });
    return {grid, samples};
  },
  build(builder, {grid, samples}, {frameCount, direction}) {
    const length = frameCount * FRAME_STRIDE;
    const source = builder.upload('frames', 'sint32', samples.subarray(0, length));
    const coefficients = allocateResult(builder, 'coefficients', length);
    const inverse = direction === 1;
    const forward = new GPURasterTemporalWaveletTransform({
      id: 'decompose-time',
      grid,
      frameCount,
      direction: 'forward',
      input: source.view,
      output: coefficients.output
    });
    builder.graph.add(forward);
    const result = inverse ? allocateResult(builder, 'reconstruction', length) : coefficients;
    if (inverse) {
      builder.graph.add(
        new GPURasterTemporalWaveletTransform({
          id: 'reconstruct-time',
          grid,
          frameCount,
          direction: 'inverse',
          input: coefficients.output.values,
          inputStatus: coefficients.output.status,
          output: result.output
        })
      );
    }
    const columns = frameCount * PANEL_STRIDE - 1;
    return {
      outputs: {
        columns,
        inverse,
        lowFrameCount: forward.layout.lowFrameCount,
        values: result.values,
        sourceStrip: addFilmstrip(builder, 'source-strip', source, columns),
        resultStrip: addFilmstrip(builder, 'result-strip', result.values, columns)
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a frame cell',
    rest: [0.62, 0.66],
    resolve(pointer, {outputs, world, peek}) {
      const {columns, inverse, lowFrameCount} = outputs;
      const [left, bottom, right, top] = RESULT_PANEL;
      const bounds = [
        left * world.width,
        bottom * world.height,
        right * world.width,
        top * world.height
      ] as const;
      const {column, row} = getRasterCell(columns, HEIGHT, bounds, pointer.x, pointer.y);
      const frame = Math.floor(column / PANEL_STRIDE);
      const sampleColumn = Math.min(column % PANEL_STRIDE, WIDTH - 1);
      const index = frame * FRAME_STRIDE + row * WIDTH + sampleColumn;
      const band = inverse
        ? `Frame ${frame + 1}`
        : frame < lowFrameCount
          ? `Approximation ${frame + 1}`
          : `Detail ${frame - lowFrameCount + 1}`;
      const value = peek(outputs.values)?.[index];
      const at = getRasterCellCenter(
        columns,
        HEIGHT,
        bounds,
        frame * PANEL_STRIDE + sampleColumn,
        row
      );
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout: value === undefined ? band : `${band}: ${value}`
      };
    }
  },
  draw: ({outputs}) => {
    const raster = {
      layer: 'raster',
      columns: outputs.columns,
      rows: HEIGHT,
      ramp: 'diverging',
      range: [-64, 64]
    } as const;
    return [
      {...raster, values: outputs.sourceStrip, panel: SOURCE_PANEL, context: true},
      {...raster, values: outputs.resultStrip, panel: RESULT_PANEL}
    ];
  }
});
