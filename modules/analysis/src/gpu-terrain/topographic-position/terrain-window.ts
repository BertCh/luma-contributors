// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  canReuseRasterBufferBand,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterInputBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterBandConversionDispatch} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import type {TerrainAtLeastOne} from '../hydrology/terrain-output';

// The WGSL window computes signed pixel + radius before clipping to the grid.
const MAXIMUM_SIGNED_COORDINATE = 0x7fffffff;

export function validateTerrainWindowRadius(
  id: string,
  name: string,
  radius: number,
  grid: GPURasterMetadata
): void {
  validateMaximumCount(
    id,
    name,
    radius,
    MAXIMUM_SIGNED_COORDINATE - (Math.max(grid.width, grid.height) - 1)
  );
}

/** Narrow only the selected view fields after confirming that at least one is present. */
export function validateTerrainWindowOutput<Ports extends object>(
  id: string,
  output: Ports
): asserts output is TerrainAtLeastOne<Ports> {
  validateRequirement(id, Object.values(output).some(Boolean), 'requires at least one output');
}

export function captureTerrainWindow(
  id: string,
  props: {grid: GPURasterMetadata; elevation: GPURasterBand}
) {
  const grid = snapshotRasterGrid(props.grid);
  const cellCount = validateRasterGrid(id, grid);
  const elevation = Object.freeze(snapshotRasterBand(props.elevation));
  if (elevation.storage.kind === 'buffer') {
    validateSinglePackedView(
      elevation.storage.values,
      [elevation.format],
      id,
      'elevation.storage.values'
    );
  }
  if (elevation.validity)
    validateSinglePackedView(elevation.validity, ['uint32'], id, 'elevation.validity');
  validateRasterInputBand(id, elevation, grid, 'elevation');
  return {grid, elevation, cellCount};
}

/** Window readers test both the live validity mask and finite sample bits. */
export function getTerrainWindowElevation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {grid: GPURasterMetadata; elevation: GPURasterBand}
) {
  const {grid, elevation} = props;
  if (!canReuseRasterBufferBand(elevation)) {
    validateRasterBandConversionDispatch(id, 'elevation', graph.device.limits, elevation, grid);
  }
  return getRasterBufferBandNodes(graph, id, elevation, grid, 'reuse-canonical');
}
