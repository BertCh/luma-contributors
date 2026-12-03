// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainTraversabilityCostParameterValues,
  GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS,
  GPUTerrainTraversabilityCost,
  type GPUTerrainTraversabilityProfileName
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-traversability-cost.parameters';

const PROFILES = [
  'pedestrian',
  'wheelchair',
  'vehicle',
  'robot'
] as const satisfies readonly GPUTerrainTraversabilityProfileName[];
const DIRECTIONS = GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS;

export default defineOperationRun({
  parameters,
  caption: 'A synthetic ramp and ledge show profile barriers and the cost of rough ground.',
  createInputs({world}) {
    const columns = 48;
    const rows = 30;
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 1});
    const elevation = new Float32Array(columns * rows);
    const classes = new Uint32Array(elevation.length);
    const centers = new Float32Array(elevation.length * 2);
    for (let cell = 0; cell < elevation.length; cell++) {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const ridge = 1.6 * Math.exp(-(((column - 28 + 4 * Math.sin(row / 6)) / 5) ** 2));
      const ledge = column >= 37 + Math.floor(3 * Math.cos(row / 5)) ? 0.2 : 0;
      elevation[cell] = column * 0.01 + 0.012 * Math.sin(column / 2 + row / 4) + ridge + ledge;
      const creek = Math.abs(column - 15 - 3 * Math.sin(row / 5)) < 1 && (row < 13 || row > 16);
      const roughGround = Math.hypot((column - 20) / 14, (row - 8) / 9) < 1;
      classes[cell] = creek ? 2 : Number(roughGround);
      centers.set(
        getRasterCellCenter(columns, rows, [0, 0, world.width, world.height], column, row),
        cell * 2
      );
    }
    return {grid, elevation, classes, centers, index: createPointIndex(centers), probeCell: -1};
  },
  build(builder, {grid, elevation, classes}, values) {
    const heights = builder.upload('elevation', 'float32', elevation);
    const surface = builder.upload('surface-classes', 'uint32', classes);
    const isotropicCost = builder.allocate('isotropic-cost', 'float32', elevation.length);
    const directionalCosts = builder.allocate(
      'directional-costs',
      'float32',
      elevation.length * DIRECTIONS.length
    );
    const impassableMask = builder.allocate('impassable-mask', 'uint32', elevation.length);
    const validity = builder.allocate('validity', 'uint32', elevation.length);
    const pack = (current: typeof values) =>
      getGPUTerrainTraversabilityCostParameterValues(
        {
          profile: PROFILES[current.profile],
          classMultipliers: [1, current.classMultipliers, null]
        },
        grid
      );
    const settings = builder.upload('parameters', 'float32', pack(values));
    builder.graph.add(
      new GPUTerrainTraversabilityCost({
        grid,
        elevation: makeGPURasterBand(heights.view, grid, {id: 'elevation'}),
        surfaceClasses: makeGPURasterBand(surface.view, grid, {id: 'surface-classes'}),
        parameters: settings.view,
        output: {
          isotropicCost: isotropicCost.view,
          directionalCosts: directionalCosts.view,
          impassableMask: impassableMask.view,
          validity: validity.view
        }
      })
    );
    return {
      outputs: {heights, isotropicCost, directionalCosts, impassableMask},
      update: current => settings.write(pack(current))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a move',
    rest: [0.22, 0.53],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const cell = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const at = [inputs.centers[cell * 2], inputs.centers[cell * 2 + 1]] as const;
      const glyph = {shape: 'dot', at} as const;
      const moves = peek(outputs.directionalCosts);
      if (!moves) return {glyphs: [glyph], readout: 'Reading transition costs'};
      const moveCost = (direction: number) => moves[direction * inputs.elevation.length + cell];
      const cheapest = DIRECTIONS.reduce(
        (best, _, direction) => (moveCost(direction) < moveCost(best) ? direction : best),
        0
      );
      if (!Number.isFinite(moveCost(cheapest)))
        return {glyphs: [glyph], readout: 'No passable moves'};
      const [columnOffset, rowOffset] = DIRECTIONS[cheapest];
      const to = [
        at[0] + (columnOffset * world.width) / inputs.grid.width,
        at[1] - (rowOffset * world.height) / inputs.grid.height
      ] as const;
      const label = (cost: number) => (Number.isFinite(cost) ? `${cost.toFixed(2)} s` : 'blocked');
      return {
        glyphs: [glyph, {shape: 'arrow', from: at, to}],
        readout: `W ${label(moveCost(4))} · E ${label(moveCost(0))}`
      };
    }
  },
  draw: ({inputs: {grid}, outputs, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.heights,
      columns: grid.width,
      rows: grid.height,
      ramp: 'grey',
      hillshade: 0.7
    },
    {
      layer: 'raster',
      values: outputs.isotropicCost,
      columns: grid.width,
      rows: grid.height,
      range: [0.25, 2.7],
      alpha: 0.9
    },
    {
      layer: 'raster',
      values: outputs.impassableMask,
      columns: grid.width,
      rows: grid.height,
      categories: [[0, 0, 0, 0], theme.muted]
    }
  ]
});
