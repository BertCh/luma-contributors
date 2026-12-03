// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TerrainPagedDepressionFill} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {parameters} from './terrain-paged-depression-fill.parameters';

const GRID = {
  width: 49,
  height: 35,
  affine: [10, 0, 0, 0, -10, 350] as const,
  pixelInterpretation: 'area' as const
};
const CURTAIN_REST = 0.38;

// Expand the headless fixture's diagonal outlet into a basin with a saddle on the way out.
function createElevation(spillElevation: number): Float32Array {
  return Float32Array.from({length: GRID.width * GRID.height}, (_, cell) => {
    const east = (cell % GRID.width) / (GRID.width - 1);
    const south = Math.floor(cell / GRID.width) / (GRID.height - 1);
    const radius = Math.hypot((east - 0.55) / 0.38, (south - 0.55) / 0.36);
    const terrain =
      Math.min(56, 4 + 19 * radius ** 2) + 2 * Math.sin(east * 31) * Math.cos(south * 27);
    const outlet =
      4 + (spillElevation - 4) * Math.max(0, 1 - Math.abs((east + south) / 2 - 0.28) / 0.28);
    const wall = Math.max(0, Math.abs(east - south) - 0.026) * 700;
    return east + south <= 1.1 ? Math.min(terrain, outlet + wall) : terrain;
  });
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic DEM. Swipe from original to filled elevation. Lines mark tile seams.',
  createInputs: ({world}) => ({world}),
  // The pager owns its WebGPU graph and delivers the corrected pages to the sink.
  build: () => ({outputs: {}}),
  async afterRun({device, inputs: {world}, values, upload}) {
    const {tileSize, spillElevation} = values;
    const elevation = createElevation(spillElevation);
    const filled = new Float32Array(elevation.length);
    const pager = new TerrainPagedDepressionFill({
      grid: GRID,
      tileSize,
      device,
      readTile(tile) {
        const page = new Float32Array(tile.width * tile.height);
        for (let row = 0; row < tile.height; row++) {
          const start = (tile.row + row) * GRID.width + tile.column;
          page.set(elevation.subarray(start, start + tile.width), row * tile.width);
        }
        return {elevation: page};
      },
      output: {
        writeTile(tile, page) {
          for (let row = 0; row < tile.height; row++) {
            const start = row * tile.width;
            filled.set(
              page.filledElevation.subarray(start, start + tile.width),
              (tile.row + row) * GRID.width + tile.column
            );
          }
        }
      }
    });
    await pager.run();

    const seams: number[] = [];
    for (let column = tileSize; column < GRID.width; column += tileSize) {
      const x = (world.width * column) / GRID.width;
      seams.push(x, 0, x, 1);
    }
    for (let row = tileSize; row < GRID.height; row += tileSize) {
      const y = 1 - row / GRID.height;
      seams.push(0, y, world.width, y);
    }
    return {
      elevation: upload('elevation', 'float32', elevation),
      filled: upload('filled-elevation', 'float32', filled),
      seams: upload('tile-seams', 'float32x4', Float32Array.from(seams))
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe across basin',
    rest: [CURTAIN_REST, 0.5],
    resolve: (pointer, {values}) => ({
      curtain: pointer.x,
      glyphs: [{shape: 'curtain', x: pointer.x}],
      readout: `original | filled · ${values.tileSize}-cell tiles`
    })
  },
  draw: ({extra, interaction, world}) => {
    if (!extra) return [];
    const x = interaction.curtain ?? world.width * CURTAIN_REST;
    const raster = {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      range: [0, 56]
    } as const;
    return [
      {...raster, context: true, values: extra.elevation},
      {...raster, values: extra.elevation, clip: {side: 'left', x}},
      {...raster, values: extra.filled, clip: {side: 'right', x}},
      {layer: 'lines', segments: extra.seams, count: extra.seams.length, alpha: 0.4}
    ];
  }
});
