// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  TerrainPagedDepressionFill,
  type TerrainDepressionTile
} from '../../../src/gpu-terrain/paged-depression-fill/index';
import {fillDepressionsPriorityFlood} from '../hydrology/terrain-flow-spill-fill-oracle';

export function makeDepressionGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [2, 1, 100, 0, -3, 200], pixelInterpretation: 'area'};
}

export type DepressionFixture = {
  name: string;
  grid: GPURasterMetadata;
  elevation: Float32Array;
  validity?: Uint32Array;
};

export function makeDepressionFixtures(): DepressionFixture[] {
  const diagonal = new Float32Array(49).fill(9);
  diagonal[0] = 4;
  diagonal[8] = 4;
  diagonal[16] = 1;
  diagonal[24] = 0;
  diagonal[32] = -2;
  diagonal[12] = 2;
  const masked = new Float32Array(25).fill(8);
  masked[6] = 1;
  masked[11] = -5;
  masked[12] = -3;
  const validity = new Uint32Array(25).fill(3);
  validity[18] = 0;
  return [
    {name: 'diagonal outlet', grid: makeDepressionGrid(7, 7), elevation: diagonal},
    {name: 'masked corner', grid: makeDepressionGrid(5, 5), elevation: masked, validity}
  ];
}

export function makeSignedZeroDepressionFixture(): DepressionFixture {
  const elevation = new Float32Array(9).fill(9);
  elevation[0] = 0;
  elevation[1] = -0;
  elevation[4] = -1;
  return {name: 'signed-zero spill', grid: makeDepressionGrid(3, 3), elevation};
}

export function getUntiledElevation(fixture: DepressionFixture): Float32Array {
  return fixture.elevation.map((value, cell) =>
    fixture.validity?.[cell] !== 0 && Number.isFinite(value) ? value : NaN
  );
}

/** Independent whole-raster Priority-Flood used by the existing untiled spill fill specs. */
export function fillDepressionFixtureOnCPU(fixture: DepressionFixture): Float32Array {
  return fillDepressionsPriorityFlood(
    getUntiledElevation(fixture),
    fixture.grid.width,
    fixture.grid.height
  );
}

function getTileRows<ArrayType extends Float32Array | Uint32Array>(
  values: ArrayType,
  rasterWidth: number,
  tile: TerrainDepressionTile,
  page: ArrayType
): ArrayType {
  for (let row = 0; row < tile.height; row++) {
    const start = (tile.row + row) * rasterWidth + tile.column;
    page.set(values.subarray(start, start + tile.width), row * tile.width);
  }
  return page;
}

export async function fillDepressionFixturePaged(
  fixture: DepressionFixture,
  tileSize: number,
  device?: Device,
  id?: string
) {
  const {grid, elevation, validity} = fixture;
  const result = new Float32Array(elevation.length).fill(Infinity);
  const resultValidity = new Uint32Array(elevation.length).fill(99);
  const events: string[] = [];
  const pager = new TerrainPagedDepressionFill({
    id,
    grid,
    tileSize,
    device,
    readTile(tile) {
      events.push(`read ${tile.column},${tile.row} ${tile.width}x${tile.height}`);
      const cells = tile.width * tile.height;
      return {
        elevation: getTileRows(elevation, grid.width, tile, new Float32Array(cells)),
        validity: validity && getTileRows(validity, grid.width, tile, new Uint32Array(cells))
      };
    },
    output: {
      writeTile(tile, page) {
        events.push(`write ${tile.column},${tile.row} ${tile.width}x${tile.height}`);
        for (let row = 0; row < tile.height; row++) {
          const start = row * tile.width;
          const destination = (tile.row + row) * grid.width + tile.column;
          result.set(page.filledElevation.subarray(start, start + tile.width), destination);
          resultValidity.set(page.validity.subarray(start, start + tile.width), destination);
        }
      }
    }
  });
  const status = await pager.run();
  return {result, resultValidity, status, events};
}
