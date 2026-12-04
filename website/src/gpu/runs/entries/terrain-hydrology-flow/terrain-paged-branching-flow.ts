// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TerrainPagedBranchingFlow} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-paged-branching-flow.parameters';

const GRID = {
  width: 5,
  height: 3,
  affine: [2, 1, 73, 0, -3, 21] as const,
  pixelInterpretation: 'area' as const
};

// Split-and-rejoin basin from terrain-paged-branching-flow.spec.ts.
function createBasin() {
  const injection = Float32Array.of(0, 0, 0, 0, 0, 0, 16, 2, 0, 0, 0, 1, 3, 4, 5);
  const fractions = new Float32Array(injection.length * 8);
  fractions.set([0.5, 0.25, 0.25], 6 * 8); // Split east, southeast and south.
  fractions[7 * 8 + 1] = 1;
  fractions[11 * 8] = 1;
  fractions[12 * 8] = 1;
  fractions[13 * 8 + 6] = 1; // Rejoin, then return north across the seam.
  fractions[8 * 8 + 1] = 1;
  return {injection, fractions};
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic split-and-rejoin basin. Lines mark tile seams. Probe a cell for its status.',
  createInputs: ({world}) => ({...createBasin(), worldWidth: world.width}),
  build: () => ({outputs: {}}),
  async afterRun({device, inputs, values: {tileSize, maximumIterations}, upload}) {
    const transport = new Float32Array(inputs.injection.length).fill(NaN);
    const status = new Uint32Array(transport.length);
    const pager = new TerrainPagedBranchingFlow({
      device,
      grid: GRID,
      tileSize,
      maximumIterations,
      readTile(tile) {
        const values = new Float32Array(tile.width * tile.height);
        const fractions = new Float32Array(values.length * 8);
        for (let row = 0; row < tile.height; row++) {
          const start = (tile.row + row) * GRID.width + tile.column;
          const end = start + tile.width;
          values.set(inputs.injection.subarray(start, end), row * tile.width);
          fractions.set(inputs.fractions.subarray(start * 8, end * 8), row * tile.width * 8);
        }
        return {values, fractions};
      },
      output: {
        writeTile(tile, page) {
          for (let row = 0; row < tile.height; row++) {
            const start = row * tile.width;
            const end = start + tile.width;
            const destination = (tile.row + row) * GRID.width + tile.column;
            transport.set(page.values.subarray(start, end), destination);
            status.set(page.status.subarray(start, end), destination);
          }
        }
      }
    });
    await pager.run();

    const seams: number[] = [];
    for (let column = tileSize; column < GRID.width; column += tileSize) {
      const x = (column / GRID.width) * inputs.worldWidth;
      seams.push(x, 0, x, 1);
    }
    for (let row = tileSize; row < GRID.height; row += tileSize) {
      const y = 1 - row / GRID.height;
      seams.push(0, y, inputs.worldWidth, y);
    }
    return {
      transport,
      status,
      injection: upload('injection', 'float32', inputs.injection),
      accumulation: upload('accumulation', 'float32', transport),
      seams: upload('tile-seams', 'float32x4', Float32Array.from(seams))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a cell',
    rest: [0.9, 5 / 6],
    resolveAfterRun: true,
    resolve(pointer, {extra, world}) {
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
      if (!extra) return {glyphs, readout: 'Solving tiles'};
      const code = extra.status[index];
      let readout = 'Solving tiles';
      if (code === 0) readout = 'Invalid input';
      if (code === 1) readout = `Accumulation ${extra.transport[index]}`;
      if (code === 2) readout = 'Awaiting upstream flow';
      return {glyphs, readout};
    }
  },
  draw: ({extra}) => {
    if (!extra) return [];
    const raster = {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      range: [0, 31]
    } as const;
    return [
      {...raster, context: true, values: extra.injection},
      {...raster, values: extra.accumulation},
      {layer: 'lines', segments: extra.seams, alpha: 0.45}
    ];
  }
});
