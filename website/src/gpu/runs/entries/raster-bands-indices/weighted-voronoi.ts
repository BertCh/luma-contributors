// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUWeightedVoronoiFieldParameterValues,
  GPUWeightedVoronoiField
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './weighted-voronoi.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

const METRICS = ['additive', 'multiplicative', 'power'] as const;
const REST = [0.78, 0.48] as const;
const FIXED_SEED_WEIGHT = 0.24;

export default defineOperationRun({
  parameters,
  rebuildOn: ['metric'],
  buildCache: METRICS.length,
  caption: 'Color shows the winning seed. The cutout excludes cells from allocation.',
  createInputs({world}) {
    const raster = makeWorldGrid(world, Math.min(72, Math.max(8, Math.round(56 * world.width))));
    const {columns, rows, cellCount} = raster;
    const bounds = [0, 0, world.width, world.height] as const;
    const seedCell = getRasterCell(columns, rows, bounds, REST[0] * world.width, 1 - REST[1]);
    // Expand the headless multiplicative fixture to a 2D grid with a masked patch.
    const positions = Float32Array.of(
      ...getRasterCellCenter(columns, rows, bounds, seedCell.column, seedCell.row),
      0.24 * world.width,
      0.52
    );
    const mask = Uint32Array.from({length: cellCount}, (_, cell) => {
      const columnFraction = ((cell % columns) + 0.5) / columns;
      const rowFraction = (Math.floor(cell / columns) + 0.5) / rows;
      return Number(((columnFraction - 0.48) / 0.1) ** 2 + ((rowFraction - 0.69) / 0.16) ** 2 > 1);
    });
    return {...raster, bounds, positions, mask, seedCell: seedCell.index};
  },
  build(builder, inputs, values) {
    const {cellCount, grid} = inputs;
    const seedCount = inputs.positions.length / 2;
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const weights = builder.allocate('weights', 'float32', seedCount);
    const allocation = builder.allocate('allocation', 'uint32', cellCount);
    const counts = builder.allocate('cell-count', 'uint32', seedCount);
    builder.graph.add(
      new GPUWeightedVoronoiField({
        grid,
        metric: METRICS[values.metric],
        seedPositions: positions.view,
        seedWeights: weights.view,
        parameters: builder.upload(
          'parameters',
          'float32',
          getGPUWeightedVoronoiFieldParameterValues({}, grid)
        ).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        output: {
          allocation: allocation.view,
          distances: builder.allocate('distances', 'float32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          cellCount: counts.view,
          status: {approximation: builder.allocate('approximation', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {positions, allocation, counts},
      update({seedWeights}) {
        positions.write(inputs.positions);
        weights.write(Float32Array.of(seedWeights, FIXED_SEED_WEIGHT));
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move weighted seed',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const {columns, rows, bounds} = inputs;
      const cell = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(columns, rows, bounds, cell.column, cell.row);
      const rerun = cell.index !== inputs.seedCell;
      if (rerun) {
        inputs.seedCell = cell.index;
        inputs.positions.set(center);
      }
      const count = peek(outputs.counts)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: center}],
        readout: count === undefined ? 'Allocating cells' : `Seed 0 · ${count} cells`
      };
    }
  },
  draw: ({inputs, outputs, theme}) => [
    drawRaster(inputs, outputs.allocation, {ramp: 'categorical'}),
    {
      layer: 'dots',
      context: true,
      positions: outputs.positions,
      radius: 5,
      color: [...theme.ink, 1]
    }
  ]
});
