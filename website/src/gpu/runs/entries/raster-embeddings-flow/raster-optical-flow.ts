// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getRaftSmallWeightLayout,
  GPURasterOpticalFlow
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {parameters} from './raster-optical-flow.parameters';

const GRID = {width: 64, height: 64};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;

function band(values: RunBuffer<'float32'>) {
  return {
    id: values.id,
    format: 'float32',
    storage: {kind: 'buffer', values: values.view}
  } as const;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'normalization'],
  caption: 'Horizontal flow from a synthetic image pair with illustrative weights.',
  createInputs: ({random}) => {
    const layout = getRaftSmallWeightLayout();
    const weights = new Float32Array(layout.elementCount);
    for (const {offset, shape} of Object.values(layout.tensors)) {
      const length = shape.reduce((product, dimension) => product * dimension, 1);
      const amplitude = shape.length === 4 ? 0.95 / Math.sqrt(length / shape[0]) : 0.04;
      for (let index = offset; index < offset + length; index++) {
        weights[index] = (2 * random() - 1) * amplitude;
      }
    }
    // The synthetic parity fixture uses a planar RGB first frame and a grey second frame.
    const [red, green, blue] = [0, 1, 2].map(channel =>
      Float32Array.from({length: PIXEL_COUNT}, (_, index) => {
        const column = index % GRID.width;
        const row = Math.floor(index / GRID.width);
        const sample =
          (13 + 3 * channel) * column +
          (9 + channel) * row +
          column * row * (channel + 1) +
          31 * channel;
        return (sample % 257) / 256;
      })
    );
    const grey = Float32Array.from({length: PIXEL_COUNT}, (_, index) => {
      const column = index % GRID.width;
      const row = Math.floor(index / GRID.width);
      return ((11 * column + 5 * row * row + column * row + 53) % 257) / 256;
    });
    return {red, green, blue, grey, layout, weights};
  },
  build(builder, inputs, values) {
    const red = builder.upload('first-red', 'float32', inputs.red);
    const green = builder.upload('first-green', 'float32', inputs.green);
    const blue = builder.upload('first-blue', 'float32', inputs.blue);
    const grey = builder.upload('second-grey', 'float32', inputs.grey);
    const u = builder.allocate('flow-u', 'float32', PIXEL_COUNT);
    const v = builder.allocate('flow-v', 'float32', PIXEL_COUNT);
    builder.graph.add(
      new GPURasterOpticalFlow({
        grid: GRID,
        first: [band(red), band(green), band(blue)],
        second: [band(grey)],
        weights: {
          layout: inputs.layout,
          values: builder.upload('weights', 'float32', inputs.weights).view
        },
        normalization: values.normalization === 0 ? 'zero-to-one' : 'minus-one-to-one',
        maximumIterations: values.maximumIterations,
        output: {flow: {u: u.view, v: v.view}}
      })
    );
    return {outputs: {grey, u, v}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe flow',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const {index} = getPixelAt(RASTER, world, pointer.x, pointer.y);
      const horizontal = peek(outputs.u)?.[index];
      const vertical = peek(outputs.v)?.[index];
      return {
        glyphs: [getPixelBox(RASTER, world, index, 1)],
        readout:
          horizontal === undefined || vertical === undefined
            ? 'Flow in pixels'
            : Number.isFinite(horizontal) && Number.isFinite(vertical)
              ? `u ${horizontal.toFixed(3)} · v ${vertical.toFixed(3)} px`
              : 'NoData pixel'
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'raster', context: true, values: outputs.grey, ...RASTER, ramp: 'grey', range: [0, 1]},
    {layer: 'raster', values: outputs.u, ...RASTER, ramp: 'diverging', smoothing: true}
  ]
});
