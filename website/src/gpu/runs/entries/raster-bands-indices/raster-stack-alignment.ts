// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  addRasterStackAlignmentRecipe,
  getGPURasterStackAlignmentPixelBounds
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {
  DESTINATION_COLUMNS,
  DESTINATION_ROWS,
  parameters
} from './raster-stack-alignment.parameters';

const PANELS = [
  [0.02, 0.18, 0.32, 0.84],
  [0.35, 0.18, 0.65, 0.84],
  [0.68, 0.18, 0.98, 0.84]
] as const;
const SOURCE_GRID: GPURasterMetadata = {
  width: 30,
  height: 24,
  affine: [1, 0, 0, 0, -1, 24],
  pixelInterpretation: 'area'
};
const DESTINATION_GRID: GPURasterMetadata = {
  width: DESTINATION_COLUMNS,
  height: DESTINATION_ROWS,
  affine: [2, 0, -2, 0, -2, 24],
  pixelInterpretation: 'area'
};
// Shift the total grid off the overview lattice to show fractional overlap.
const TOTAL_GRID: GPURasterMetadata = {
  width: 8,
  height: 6,
  affine: [4, 0, -0.5, 0, -4, 24],
  pixelInterpretation: 'area'
};
const DESTINATION_COUNT = DESTINATION_COLUMNS * DESTINATION_ROWS;

function makeBand<Format extends 'float32' | 'uint32'>(
  source: RunBuffer<Format>
): GPURasterBufferBand<Format> {
  return {id: source.id, format: source.format, storage: {kind: 'buffer', values: source.view}};
}

function packWindow(values: Record<string, number>) {
  return getGPURasterStackAlignmentPixelBounds(DESTINATION_GRID, [
    0,
    0,
    values['pixelBounds[2]'],
    values['pixelBounds[3]']
  ]);
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic bands from left to right: continuous mean, categorical mode, and apportioned total.',
  createInputs() {
    const sourceLength = SOURCE_GRID.width * SOURCE_GRID.height;
    const continuous = Float32Array.from({length: sourceLength}, (_, index) => {
      const column = index % SOURCE_GRID.width;
      const row = Math.floor(index / SOURCE_GRID.width);
      return 0.5 + 0.24 * Math.sin(column * 0.36 + row * 0.31) + 0.22 * Math.cos(row * 0.49);
    });
    const categories = Uint32Array.from(continuous, value =>
      value < 0.34 ? 1 : value < 0.64 ? 3 : 5
    );
    const totals = Float32Array.from({length: TOTAL_GRID.width * TOTAL_GRID.height}, (_, index) => {
      const column = index % TOTAL_GRID.width;
      const row = Math.floor(index / TOTAL_GRID.width);
      return 5 + 30 * Math.exp(-((column - 4) ** 2 + (row - 2) ** 2) / 6);
    });
    // Destination polygon zone rows, including feature row zero and an exterior sentinel.
    const zones = Uint32Array.from({length: DESTINATION_COUNT}, (_, index) => {
      const column = index % DESTINATION_COLUMNS;
      const row = Math.floor(index / DESTINATION_COLUMNS);
      return column + row < 3 || column + row > 23 || (column > 8 && column < 12 && row < 4)
        ? 0xffffffff
        : 0;
    });
    return {continuous, categories, totals, zones};
  },
  build(builder, inputs, values) {
    const continuous = builder.upload('source-continuous', 'float32', inputs.continuous);
    const categories = builder.upload('source-categories', 'uint32', inputs.categories);
    const totals = builder.upload('source-totals', 'float32', inputs.totals);
    const alignedContinuous = builder.allocate('aligned-continuous', 'float32', DESTINATION_COUNT);
    const alignedCategories = builder.allocate('aligned-categories', 'uint32', DESTINATION_COUNT);
    const alignedTotals = builder.allocate('aligned-totals', 'float32', DESTINATION_COUNT);
    const window = builder.upload('window', 'uint32', packWindow(values));
    builder.own(
      addRasterStackAlignmentRecipe(builder.graph, {
        destinationGrid: DESTINATION_GRID,
        bands: [
          {
            kind: 'continuous',
            method: 'average',
            cellSizeMode: 'uniform',
            sourceGrid: SOURCE_GRID,
            input: makeBand(continuous)
          },
          {kind: 'categorical', sourceGrid: SOURCE_GRID, input: makeBand(categories)},
          {kind: 'total', cellSizeMode: 'uniform', sourceGrid: TOTAL_GRID, input: makeBand(totals)}
        ],
        pixelBounds: window.view,
        clip: {zones: builder.upload('zones', 'uint32', inputs.zones).view},
        output: {
          bands: [alignedContinuous, alignedCategories, alignedTotals].map(
            ({id, view, length}) => ({
              id,
              values: view,
              validity: builder.allocate(`${id}-validity`, 'uint32', length).view,
              status: {invalidCount: builder.allocate(`${id}-invalid-count`, 'uint32', 1).view}
            })
          )
        }
      })
    );
    return {
      outputs: {continuous, alignedContinuous, alignedCategories, alignedTotals},
      update: current => window.write(packWindow(current))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'window',
    hint: 'resize the window',
    x: 'pixelBounds[2]',
    y: {parameter: 'pixelBounds[3]', flip: true},
    decorate(values, _pointer, {world}) {
      const right = values['pixelBounds[2]'];
      const bottom = values['pixelBounds[3]'];
      return {
        glyphs: PANELS.map(([left, low, high, top]) => ({
          shape: 'box',
          minimum: [left * world.width, top - ((top - low) * bottom) / DESTINATION_ROWS],
          maximum: [(left + ((high - left) * right) / DESTINATION_COLUMNS) * world.width, top]
        })),
        readout: `pixelBounds: ${right} × ${bottom} cells`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.continuous,
      columns: SOURCE_GRID.width,
      rows: SOURCE_GRID.height,
      panel: PANELS[0],
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.alignedContinuous,
      columns: DESTINATION_COLUMNS,
      rows: DESTINATION_ROWS,
      panel: PANELS[0],
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.alignedCategories,
      columns: DESTINATION_COLUMNS,
      rows: DESTINATION_ROWS,
      panel: PANELS[1]
    },
    {
      layer: 'raster',
      values: outputs.alignedTotals,
      columns: DESTINATION_COLUMNS,
      rows: DESTINATION_ROWS,
      panel: PANELS[2],
      range: [0, 9]
    }
  ]
});
