// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The ray grid lists candidate splats at each level of the synthetic mountain survey.
// Summing its cell-list lengths over height shows where a ray walk has more boxes to check.

import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatDisplayKernel, formatFloat, getSplatPixel} from './_lib/display';
import {getSplatMapGrid, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {addSceneRayGrid} from './_lib/splat-ray-grid-support';
import {parameters, RAY_GRID_CELL_SIZES} from './splat-ray-grid.parameters';

const PAIRS_PER_ROW = [18, 12, 7, 6] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic mountain survey. Color uses a log scale from 16 to 1,024 pairs per vertical ' +
    'column. A splat can be counted at several heights.',
  createInputs: ({aspect}) => {
    const data = createSplatSceneData(aspect);
    return {data, map: getSplatMapGrid(data, 96)};
  },
  build(builder, {data, map}, values) {
    const {scene} = uploadSplatScene(builder, data);
    const cellSize = RAY_GRID_CELL_SIZES[values.cellSize] ?? 40;
    const grid = addSceneRayGrid(
      builder,
      data,
      scene,
      cellSize,
      PAIRS_PER_ROW[values.cellSize] ?? 12
    );
    const [columns, rows, levels] = grid.dimensions;
    const planeSize = columns * rows;
    const columnCounts = builder.allocate('ray-grid-column-counts', 'uint32', planeSize);
    addSplatDisplayKernel(builder, {
      id: 'ray-grid-column-sums',
      count: planeSize,
      bindings: {
        offsets: {buffer: grid.cellOffsets, type: 'u32', access: 'read'},
        counts: {buffer: columnCounts, type: 'u32', access: 'read_write'}
      },
      body: `var total = 0u;
for (var level = 0u; level < ${levels}u; level++) {
  let cell = offsetsOffset + index + ${planeSize}u * level;
  total += offsets[cell + 1u] - offsets[cell];
}
counts[countsOffset + index] = total;`
    });
    const raster = builder.allocate('ray-grid-map', 'float32', map.width * map.height);
    const eastOffset = map.westEdge - grid.origin[0];
    const northOffset = map.northEdge - grid.origin[1];
    // Map pixels run from north to south, while the grid's y increases northward.
    addSplatDisplayKernel(builder, {
      id: 'ray-grid-map-sampling',
      count: raster.length,
      bindings: {
        counts: {buffer: columnCounts, type: 'u32', access: 'read'},
        raster: {buffer: raster, type: 'f32', access: 'read_write'}
      },
      body: `let east = (f32(index % ${map.width}u) + 0.5) * ${formatFloat(map.cellSize)};
let north = (f32(index / ${map.width}u) + 0.5) * ${formatFloat(map.cellSize)};
let column = u32((east + ${formatFloat(eastOffset)}) /
  ${formatFloat(cellSize)});
let row = u32((${formatFloat(northOffset)} - north) /
  ${formatFloat(cellSize)});
raster[rasterOffset + index] = f32(counts[countsOffset + column + ${columns}u * row]);`
    });
    return {
      outputs: {raster, columnCounts, grid, eastOffset, northOffset},
      update: current => grid.writeSupportSigma(current.supportSigma)
    };
  },
  rebuildOn: ['cellSize'],
  interaction: {
    kind: 'probe',
    hint: 'probe a column',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs: {map}, outputs, world, peek}) {
      const {cellSize, dimensions, pairCapacity, status} = outputs.grid;
      const {eastOffset, northOffset} = outputs;
      // Use the displayed pixel and the same centre-to-cell mapping as the raster kernel.
      const pixel = getSplatPixel(map, world, pointer.x, pointer.y);
      const east = eastOffset + (pixel.column + 0.5) * map.cellSize;
      const north = northOffset - (pixel.row + 0.5) * map.cellSize;
      const column = Math.floor(east / cellSize);
      const row = Math.floor(north / cellSize);
      const index = column + dimensions[0] * row;
      const metresToWorldX = world.width / (map.width * map.cellSize);
      const metresToWorldY = world.height / (map.height * map.cellSize);
      const west = (column * cellSize - eastOffset) * metresToWorldX;
      const south = world.height + (row * cellSize - northOffset) * metresToWorldY;
      const minimum: [number, number] = [Math.max(0, west), Math.max(0, south)];
      const maximum: [number, number] = [
        Math.min(world.width, west + cellSize * metresToWorldX),
        Math.min(world.height, south + cellSize * metresToWorldY)
      ];
      const centre: [number, number] = [
        (minimum[0] + maximum[0]) / 2,
        (minimum[1] + maximum[1]) / 2
      ];
      const candidates = peek(outputs.columnCounts)?.[index] ?? '…';
      const count = peek(status.count)?.[0] ?? '…';
      const overflow = peek(status.overflow)?.[0];
      const candidateOverflow = peek(status.candidateOverflow)?.[0];
      const loss = overflow || candidateOverflow ? ' (overflow)' : '';
      return {
        glyphs: [{shape: 'box', minimum, maximum}],
        spotlight: {at: centre, radius: Math.max(0.11, 1.5 * cellSize * metresToWorldY)},
        readout: `${candidates} here${loss} · ${count}/${pairCapacity} pairs`
      };
    }
  },
  draw: ({inputs, outputs, theme}) => [
    {
      layer: 'raster',
      values: outputs.raster,
      columns: inputs.map.width,
      rows: inputs.map.height,
      logarithmic: true,
      range: [4, 10]
    },
    {
      layer: 'text',
      ...createLegend({
        title: 'Pairs per column',
        entries: [
          {label: '16', swatch: theme.ramp[0]},
          {
            label: '128',
            swatch: [
              (theme.ramp[2][0] + theme.ramp[3][0]) / 2,
              (theme.ramp[2][1] + theme.ramp[3][1]) / 2,
              (theme.ramp[2][2] + theme.ramp[3][2]) / 2
            ]
          },
          {label: '1,024', swatch: theme.ramp[5]}
        ]
      })
    }
  ]
});
