// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {MapDataset} from '../../session';
import {publishGridPrecision} from '../gpu/gr-1-precision';
import {getCloudHeightPrecision, packReturns} from '../motion-cloud';
import {reportProgress} from '../motion-progress';
import {gridPolygon} from '../raster-grid';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';

export const CLOUD_PRECISION_DIFFERENCE =
  'WebGPU arithmetic may round differently at float32 cell boundaries or flush subnormal elevations to zero.';

export async function runCloudOnCPU(
  input: ToolRun,
  product: 'surfaces' | 'heights'
): Promise<MapDataset> {
  const {layer, rows, values, outputLimits} = input;
  await reportProgress(input, 0.05, 'Checking elevations and local cell size');
  const {positions, classifications, grid, bounds, groundClass, units} = packReturns(input, values);
  const {width, height, cellSize} = grid;
  const cellCount = width * height;
  if (outputLimits) {
    const budget = createWorkflowBudget(outputLimits);
    if (product === 'surfaces') {
      // Each cell has three elevation bands and one coverage field.
      budget.check(cellCount, cellCount * (1 + 2 * 4));
    } else {
      const maximumFields = layer.keys.length + 2;
      budget.check(rows.length, rows.length * (1 + 2 * maximumFields), () => {
        const selectedFields = new Set(['heightMeters', 'heightStatus']);
        for (const row of rows)
          for (const key of Object.keys(layer.features[row].properties)) selectedFields.add(key);
        return rows.length * (1 + 2 * selectedFields.size);
      });
    }
  }
  const {
    GPU_POINT_CLOUD_COVERAGE_ANY_POINT,
    GPU_POINT_CLOUD_COVERAGE_GROUND,
    GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW,
    GPU_POINT_CLOUD_HEIGHT_STATUS_INVALID_POINT,
    GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN,
    GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE,
    GPU_POINT_CLOUD_HEIGHT_STATUS_VALID
  } = await import('@luma-contributors/analysis/pointcloud-analysis');

  const minimums = new Float32Array(cellCount).fill(Infinity);
  const maximums = new Float32Array(cellCount).fill(-Infinity);
  const cells = new Int32Array(rows.length).fill(-1);
  for (let index = 0; index < rows.length; index++) {
    if (index % 8192 === 0)
      await reportProgress(input, 0.25 + (0.35 * index) / rows.length, 'Binning cloud returns');
    // The packed grid has a zero origin. Half-open cells use the rounded quotient,
    // then reverse the integer northward row so index zero is at the northwest.
    const column = Math.floor(Math.fround(positions[index * 3] / cellSize));
    const northRow = Math.floor(Math.fround(positions[index * 3 + 1] / cellSize));
    if (!(column >= 0 && column < width && northRow >= 0 && northRow < height)) continue;
    const cell = (height - 1 - northRow) * width + column;
    const elevation = positions[index * 3 + 2];
    cells[index] = cell;
    maximums[cell] = Math.max(maximums[cell], elevation);
    if (classifications[index] === groundClass)
      minimums[cell] = Math.min(minimums[cell], elevation);
  }

  const source =
    layer.name +
    ' · ' +
    rows.length +
    ' returns · local equirectangular grid · ' +
    cellSize +
    ' m · input ' +
    units +
    ' · ' +
    (values['classification'] ? 'ground class ' + groundClass : 'all-return minimum as ground');
  const features: MapFeature[] = [];
  if (product === 'heights') {
    let available = 0;
    for (const [index, row] of rows.entries()) {
      if (index % 8192 === 0)
        await reportProgress(input, 0.6 + (0.4 * index) / rows.length, 'Mapping relative heights');
      const cell = cells[index];
      const terrain = minimums[cell];
      const relativeHeight = Math.fround(positions[index * 3 + 2] - terrain);
      let heightStatus = GPU_POINT_CLOUD_HEIGHT_STATUS_VALID;
      if (cell < 0) heightStatus = GPU_POINT_CLOUD_HEIGHT_STATUS_INVALID_POINT;
      else if (!Number.isFinite(terrain))
        heightStatus = GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN;
      else if (!Number.isFinite(relativeHeight))
        heightStatus = GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE;
      const valid = heightStatus === GPU_POINT_CLOUD_HEIGHT_STATUS_VALID;
      if (valid) available++;
      const feature = layer.features[row];
      features.push({
        ...feature,
        properties: {
          ...feature.properties,
          heightMeters: valid ? relativeHeight : null,
          heightStatus
        }
      });
    }
    await reportProgress(input, 1, 'Mapped relative heights');
    return {
      name: 'Relative heights · ' + layer.name,
      source,
      features,
      summary: [
        {label: 'Returns', value: rows.length},
        {label: 'Heights available', value: available},
        ...(getCloudHeightPrecision(layer) ?? [])
      ],
      style: {field: 'heightMeters', palette: 'Viridis'}
    };
  }

  let occupiedCells = 0;
  let groundCells = 0;
  for (let index = 0; index < minimums.length; index++) {
    if (index % 4096 === 0)
      await reportProgress(
        input,
        0.6 + (0.4 * index) / minimums.length,
        'Mapping elevation and canopy'
      );
    const minimum = minimums[index];
    const maximum = maximums[index];
    const hasPoint = Number.isFinite(maximum);
    const hasGround = Number.isFinite(minimum);
    const canopy = Math.fround(maximum - minimum);
    let coverage = 0;
    if (hasPoint) {
      occupiedCells++;
      coverage |= GPU_POINT_CLOUD_COVERAGE_ANY_POINT;
    }
    if (hasGround) {
      groundCells++;
      coverage |= GPU_POINT_CLOUD_COVERAGE_GROUND;
      if (!Number.isFinite(canopy)) coverage |= GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW;
    }
    features.push({
      type: 'Feature',
      geometry: gridPolygon(bounds, width, height, index),
      properties: {
        terrain: hasGround ? minimum : null,
        surface: hasPoint ? maximum : null,
        canopy: hasGround && Number.isFinite(canopy) ? canopy : null,
        coverage
      }
    });
  }
  await reportProgress(input, 1, 'Mapped elevation and canopy');
  const [west, south, east, north] = bounds;
  const spacing: [number, number] = [(east - west) / width, (north - south) / height];
  return publishGridPrecision(
    {
      name: 'Cloud surfaces · ' + layer.name,
      source,
      features,
      summary: [
        {label: 'Grid', value: width + ' × ' + height},
        {label: 'Occupied cells', value: occupiedCells},
        {label: 'Ground cells', value: groundCells}
      ],
      style: {field: String(values['band']), palette: 'Viridis', outline: false}
    },
    {
      width,
      height,
      spacing,
      firstCenter: [west + spacing[0] / 2, north - spacing[1] / 2],
      float32Bands: []
    },
    [],
    ['canopy', 'surface', 'terrain']
  );
}
