// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TerrainPagedD8Accumulation} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-paged-d8-accumulation.parameters';

const GRID = {
  width: 7,
  height: 6,
  affine: [1, 0, 100, 0, -1, 200] as const,
  pixelInterpretation: 'area' as const
};
const NO_DATA = 0xffffffff;

export default defineOperationRun({
  parameters,
  caption: 'A synthetic D8 route leaves and re-enters a tile. Lines mark tile seams.',
  createInputs({world}) {
    // Re-entry fixture from terrain-paged-d8-accumulation-fixture.ts.
    const route = [1, 2, 3, 4, 12, 19, 25, 24, 23, 22, 28, 35];
    const codes = [1, 1, 1, 2, 4, 8, 16, 16, 16, 8, 4, 0];
    const directions = new Uint32Array(GRID.width * GRID.height).fill(NO_DATA);
    route.forEach((cell, index) => {
      directions[cell] = codes[index];
    });
    directions[31] = 64; // Second donor to the re-entry cell.
    directions[41] = 0; // Separate terminal.
    return {directions, world};
  },
  build: () => ({outputs: {}}),
  async afterRun({inputs: {directions, world}, values: {tileSize}, upload}) {
    const counts = new Uint32Array(directions.length);
    const accumulation = new Float32Array(directions.length);
    const pager = new TerrainPagedD8Accumulation({
      grid: GRID,
      tileSize,
      readTile(tile) {
        const flowDirections = new Uint32Array(tile.width * tile.height);
        for (let row = 0; row < tile.height; row++) {
          const source = (tile.row + row) * GRID.width + tile.column;
          flowDirections.set(directions.subarray(source, source + tile.width), row * tile.width);
        }
        return {flowDirections};
      },
      output: {
        writeTile(tile, page) {
          for (let row = 0; row < tile.height; row++) {
            const source = row * tile.width;
            const end = source + tile.width;
            const destination = (tile.row + row) * GRID.width + tile.column;
            counts.set(page.cellCount.subarray(source, end), destination);
            accumulation.set(page.accumulation.subarray(source, end), destination);
          }
        }
      }
    });
    await pager.run();

    const seams: number[] = [];
    for (let column = tileSize; column < GRID.width; column += tileSize) {
      const x = (column / GRID.width) * world.width;
      seams.push(x, 0, x, world.height);
    }
    for (let row = tileSize; row < GRID.height; row += tileSize) {
      const y = (1 - row / GRID.height) * world.height;
      seams.push(0, y, world.width, y);
    }
    const routedCells = Float32Array.from(directions, code => (code === NO_DATA ? NaN : 1));
    return {
      counts,
      routedCells: upload('routed-cells', 'float32', routedCells),
      accumulation: upload('accumulation', 'float32', accumulation),
      seams: upload('tile-seams', 'float32x4', Float32Array.from(seams))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a cell',
    rest: [0.5, 3.5 / 6],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(
        GRID.width,
        GRID.height,
        bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(GRID.width, GRID.height, bounds, column, row);
      const glyphs = [{shape: 'crosshair' as const, at}];
      if (inputs.directions[index] === NO_DATA) return {glyphs, readout: 'No data'};
      if (!extra) return {glyphs, readout: 'Accumulating cells'};
      const count = extra.counts[index];
      const label = inputs.directions[index] === 0 ? 'Terminal' : 'Contributing cells';
      return {glyphs, readout: `${label} ${count}`};
    }
  },
  draw: ({extra}) => {
    if (!extra) return [];
    const raster = {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      range: [0, 13]
    } as const;
    return [
      {...raster, context: true, values: extra.routedCells},
      {...raster, values: extra.accumulation},
      {layer: 'lines', segments: extra.seams, count: extra.seams.length, alpha: 0.45}
    ];
  }
});
