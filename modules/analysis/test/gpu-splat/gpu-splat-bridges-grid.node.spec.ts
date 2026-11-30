// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUTerrainDerivativesParameterValues} from '@luma-contributors/analysis/gpu-terrain';
import {getRasterMetadataFromPointCloudGrid} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPUIsolinesParameterValues,
  getGPURasterProfileParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {
  getGPUSplatCrossSectionPosition,
  getRasterGridAffineFromSplatGrid,
  getSplatSliceCamera,
  getSplatVoxelCellIndex
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';

it('aligns north-up DSM, point surfaces, terrain derivative and profile grid parameters', () => {
  const width = 8;
  const height = 6;
  const cellSize = 0.5;
  const west = -2;
  const north = 5;
  const south = 2;
  const metadata = getRasterGridAffineFromSplatGrid({
    width,
    height,
    cellSize,
    westEdge: west,
    northEdge: north
  });
  expect(metadata).toEqual({
    width,
    height,
    affine: [cellSize, 0, west, 0, -cellSize, north],
    pixelInterpretation: 'area'
  });
  expect(
    getRasterMetadataFromPointCloudGrid({
      origin: [west, south],
      width,
      height,
      cellSize,
      rowDirection: 'south'
    })
  ).toEqual(metadata);
  const derivative = getGPUTerrainDerivativesParameterValues({}, metadata);
  expect(Array.from(derivative.slice(0, 2)), 'terrain takes positive cell lengths').toEqual([
    0.5, 0.5
  ]);
  expect(Array.from(derivative.slice(5, 7)), 'terrain north and south edges').toEqual([5, 2]);
  const profile = getGPURasterProfileParameterValues({spacing: cellSize}, metadata);
  expect(Array.from(profile.slice(0, 4)), 'profile outer extent').toEqual([-2, 2, 2, 5]);
  expect([profile[7], profile[11]], 'profile signed reciprocal and row-zero edge').toEqual([-2, 5]);
});

it('aligns a north-growing slice and voxel layer with raster column and row indices', () => {
  const cellSize = 0.5;
  const grid = {
    width: 4,
    height: 3,
    affine: [cellSize, 0, 2, 0, cellSize, 3],
    pixelInterpretation: 'area'
  } as const;
  const camera = getSplatSliceCamera({
    origin: [2, 3, 5.25],
    columnDirection: [1, 0, 0],
    rowDirection: [0, 1, 0],
    pixelSize: cellSize
  });
  const parameters = getGPUIsolinesParameterValues({levelCount: 1, extent: [2, 3, 4, 4.5]}, grid);
  for (const [column, row] of [
    [0, 0],
    [1, 2]
  ]) {
    const rasterPosition = [
      parameters[1] + (column + 0.5) * parameters[3],
      parameters[2] + (row + 0.5) * parameters[4],
      5.25
    ];
    expect(getGPUSplatCrossSectionPosition(camera, column, row)).toEqual(rasterPosition);
    expect(getSplatVoxelCellIndex([grid.width, grid.height, 1], column, row, 0)).toBe(
      row * grid.width + column
    );
  }
});

it('aligns decimal DSM and point-grid cell centres within float32 coordinate error', () => {
  const width = 8;
  const height = 6;
  const cellSize = 0.1;
  const westEdge = -2;
  const northEdge = 5;
  const southEdge = northEdge - height * cellSize;
  const authored = getRasterGridAffineFromSplatGrid({width, height, cellSize, westEdge, northEdge});
  const pointGrid = getRasterMetadataFromPointCloudGrid({
    origin: [westEdge, southEdge],
    width,
    height,
    cellSize,
    rowDirection: 'south'
  });
  expect(authored.affine).toEqual([0.1, 0, -2, 0, -0.1, 5]);
  expect(pointGrid.affine).toEqual([
    0.10000000149011612, 0, -2, 0, -0.10000000149011612, 5.000000104308128
  ]);
  // A normal float32 rounding has relative error at most one half ULP, bounded by
  // 2^-24 times its magnitude. The point affine accumulates the rounded origin and step.
  const unitRoundoff = 2 ** -24;
  const eastTolerance = unitRoundoff * (Math.abs(westEdge) + width * cellSize);
  const northTolerance = unitRoundoff * (Math.abs(southEdge) + height * cellSize);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const east = (column + 0.5) * authored.affine[0] + authored.affine[2];
      const north = (row + 0.5) * authored.affine[4] + authored.affine[5];
      const pointEast = (column + 0.5) * pointGrid.affine[0] + pointGrid.affine[2];
      const pointNorth = (row + 0.5) * pointGrid.affine[4] + pointGrid.affine[5];
      expect(Math.abs(east - pointEast), `cell (${column}, ${row}) east alignment`).toBeLessThan(
        eastTolerance
      );
      expect(Math.abs(north - pointNorth), `cell (${column}, ${row}) north alignment`).toBeLessThan(
        northTolerance
      );
    }
  }
});
