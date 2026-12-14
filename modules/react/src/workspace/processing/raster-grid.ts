// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Polygon} from 'geojson';
import {assignGridCell, getFeatureBounds, type MapFeature} from '../../map/features';
import {EARTH_CIRCUMFERENCE_METERS, type Bounds} from '../../map/projection';
import type {MapDataset, MapLayer} from '../session';
import {publishGridPrecision, type BandPrecision} from './gpu/gr-1-precision';
import type {ToolInput, ToolRun} from './types';

const MAXIMUM_CELLS = 65536;
const GRID_HINT =
  'Choose a regular longitude/latitude grid of points or rectangular cells. For scattered samples, run Rasterize points first.';
const INVALID_LAYOUT =
  'Invalid saved raster grid metadata. Check the dimensions, spacing and center.';

/** Row-major from the north-west corner. Adjacent cells share exact vertex coordinates. */
export function gridPolygon(bounds: Bounds, width: number, height: number, index: number): Polygon {
  const {
    bounds: [left, bottom, right, top]
  } = assignGridCell(index, bounds, width, height);
  return {
    type: 'Polygon',
    coordinates: [
      [
        [left, bottom],
        [right, bottom],
        [right, top],
        [left, top],
        [left, bottom]
      ]
    ]
  };
}

type RasterLayout = {
  width: number;
  height: number;
  /** Geographic cell dimensions in degrees. */
  spacing: [number, number];
  /** Center of the north-west cell, even if it is off selection. */
  firstCenter: [number, number];
  /** Bands whose stored observations were quantized to float32. */
  float32Bands: readonly string[];
  /** Row-major indices of float32 observations in bands with mixed precision. */
  float32Cells?: Record<string, readonly number[]>;
};

export type RasterGrid = RasterLayout & {
  /** North-west corner of the first cell. */
  origin: [number, number];
  /** Input row for each pixel. A negative row means the pixel is off selection. */
  rows: Int32Array;
  /** Original point coordinates or rectangular bounds midpoints for geometric membership. */
  centers: Map<number, [number, number]>;
};

export function cellCenter(grid: RasterGrid, index: number): [number, number] {
  return grid.centers.get(index) ?? latticeCellCenter(grid, index);
}

export function latticeCellCenter(grid: RasterGrid, index: number): [number, number] {
  return [
    grid.origin[0] + grid.spacing[0] * ((index % grid.width) + 0.5),
    grid.origin[1] - grid.spacing[1] * (Math.floor(index / grid.width) + 0.5)
  ];
}

export function cellMeters(grid: RasterGrid, index: number) {
  const latitude = latticeCellCenter(grid, index)[1];
  const scale = EARTH_CIRCUMFERENCE_METERS / 360;
  return {
    east: grid.spacing[0] * scale * Math.cos((latitude * Math.PI) / 180),
    south: grid.spacing[1] * scale
  };
}

export function getNeighbors(grid: RasterGrid, index: number, diagonal = true) {
  const neighbors: number[] = [];
  const row = Math.floor(index / grid.width);
  const column = index % grid.width;
  for (let vertical = -1; vertical <= 1; vertical++) {
    if (row + vertical < 0 || row + vertical >= grid.height) continue;
    for (let horizontal = -1; horizontal <= 1; horizontal++) {
      if (column + horizontal < 0 || column + horizontal >= grid.width) continue;
      if ((!vertical && !horizontal) || (!diagonal && vertical && horizontal)) continue;
      neighbors.push(index + vertical * grid.width + horizontal);
    }
  }
  return neighbors;
}

function checkRectangle(feature: MapFeature) {
  const {geometry} = feature;
  if (
    geometry.type !== 'Polygon' ||
    geometry.coordinates.length !== 1 ||
    geometry.coordinates[0].length !== 5
  )
    throw new Error(GRID_HINT);
  const ring = geometry.coordinates[0];
  const [west, south, east, north] = getFeatureBounds([feature]);
  if (!(east > west && north > south)) throw new Error(GRID_HINT);
  let corners = 0;
  for (let index = 0; index < 4; index++) {
    const [longitude, latitude] = ring[index];
    const [nextLongitude, nextLatitude] = ring[index + 1];
    if (
      (longitude !== west && longitude !== east) ||
      (latitude !== south && latitude !== north) ||
      (longitude !== nextLongitude && latitude !== nextLatitude)
    )
      throw new Error(GRID_HINT);
    corners |= 1 << (Number(longitude === east) + 2 * Number(latitude === north));
  }
  if (corners !== 15) throw new Error(GRID_HINT);
  return {
    longitude: (west + east) / 2,
    latitude: (south + north) / 2,
    width: east - west,
    height: north - south
  };
}

/** Recover spacing from all source points, including those outside the selection. */
function inferStep(values: number[]) {
  const ordered = [...new Set(values)].sort((first, second) => first - second);
  let step = Infinity;
  for (let index = 1; index < ordered.length; index++)
    step = Math.min(step, ordered[index] - ordered[index - 1]);
  if (!Number.isFinite(step))
    throw new Error('Gridded points must span at least two longitudes and latitudes.');
  return step;
}

/** Summaries survive workflow publication and project serialization along with the features. */
function readRasterLayout(layer: MapLayer): RasterLayout | undefined {
  const entry = layer.summary?.find(({label}) => label === 'grid');
  if (!entry) return undefined;
  if (typeof entry.value !== 'string') throw new Error(INVALID_LAYOUT);
  let layout: Partial<RasterLayout> | null;
  try {
    layout = JSON.parse(entry.value);
  } catch {
    throw new Error(INVALID_LAYOUT);
  }
  if (
    !layout ||
    !layout.width ||
    !layout.height ||
    !Number.isSafeInteger(layout.width) ||
    !Number.isSafeInteger(layout.height) ||
    layout.width < 1 ||
    layout.height < 1 ||
    layout.width * layout.height > MAXIMUM_CELLS ||
    !Array.isArray(layout.firstCenter) ||
    layout.firstCenter.length !== 2 ||
    !layout.firstCenter.every(Number.isFinite) ||
    !Array.isArray(layout.spacing) ||
    layout.spacing.length !== 2 ||
    !layout.spacing.every(value => Number.isFinite(value) && value > 0) ||
    (layout.float32Bands !== undefined &&
      (!Array.isArray(layout.float32Bands) ||
        !layout.float32Bands.every(name => typeof name === 'string'))) ||
    (layout.float32Cells !== undefined &&
      !checkFloat32Cells(layout.float32Cells, layout.width * layout.height))
  )
    throw new Error(INVALID_LAYOUT);
  const {width, height, firstCenter, spacing, float32Bands = [], float32Cells} = layout;
  return {width, height, firstCenter, spacing, float32Bands, float32Cells};
}

function checkFloat32Cells(cells: unknown, cellCount: number) {
  return (
    cells !== null &&
    typeof cells === 'object' &&
    !Array.isArray(cells) &&
    Object.values(cells).every(
      indices =>
        Array.isArray(indices) &&
        indices.length <= cellCount &&
        indices.every(index => Number.isInteger(index) && index >= 0 && index < cellCount)
    )
  );
}

function getRasterFloat32Bands(layer: MapLayer, layout?: RasterLayout) {
  const fields = new Set(layout?.float32Bands);
  const declared = layer.summary?.find(({label}) => label === 'float32Fields')?.value;
  if (typeof declared === 'string') {
    try {
      const names: unknown = JSON.parse(declared);
      if (Array.isArray(names)) {
        const keys = new Set(layer.keys);
        for (const name of names) {
          if (typeof name === 'string' && keys.has(name)) fields.add(name);
        }
      }
    } catch {
      // An unreadable field marker has no effect on the validated raster layout.
    }
  }
  return [...fields].sort();
}

function reconstructGrid({layer, rows, kind}: ToolInput): RasterGrid {
  const layout = readRasterLayout(layer);
  const selected = kind === 'point' && !layout ? new Set(rows) : undefined;
  if (selected && selected.size !== rows.length) throw new Error(GRID_HINT);
  // Ignore other geometry kinds in mixed layers. All individual points must fit a
  // single lattice, since a filter alone cannot identify a second point collection.
  let indices = rows;
  if (selected) {
    const pointRows: number[] = [];
    for (const [row, feature] of layer.features.entries()) {
      if (!feature)
        throw new Error('The complete source point grid is required to recover spacing.');
      if (feature.geometry.type === 'Point') pointRows.push(row);
      else if (selected.has(row)) throw new Error(GRID_HINT);
    }
    indices = pointRows;
  }
  if (!indices.length || indices.length > MAXIMUM_CELLS)
    throw new Error('Choose a grid with 1 to 65,536 cells.');
  let west = Infinity,
    east = -Infinity,
    north = -Infinity,
    south = Infinity;
  const positions = indices.map(row => {
    const feature = layer.features[row];
    const {geometry} = feature;
    if (kind === 'point' && geometry.type !== 'Point') throw new Error(GRID_HINT);
    const position =
      geometry.type === 'Point'
        ? {
            longitude: geometry.coordinates[0],
            latitude: geometry.coordinates[1],
            width: 0,
            height: 0
          }
        : checkRectangle(feature);
    west = Math.min(west, position.longitude);
    east = Math.max(east, position.longitude);
    north = Math.max(north, position.latitude);
    south = Math.min(south, position.latitude);
    return position;
  });
  const horizontal =
    layout?.spacing[0] ||
    positions[0].width ||
    inferStep(positions.map(position => position.longitude));
  const vertical =
    layout?.spacing[1] ||
    positions[0].height ||
    inferStep(positions.map(position => position.latitude));
  const width = layout?.width ?? Math.round((east - west) / horizontal) + 1;
  const height = layout?.height ?? Math.round((north - south) / vertical) + 1;
  const [firstLongitude, firstLatitude] = layout?.firstCenter ?? [west, north];
  const left = firstLongitude - horizontal / 2;
  const top = firstLatitude + vertical / 2;
  if (
    !Number.isSafeInteger(width * height) ||
    width * height > MAXIMUM_CELLS ||
    left < -180.0000001 ||
    left + width * horizontal > 180.0000001 ||
    top > 90.0000001 ||
    top - height * vertical < -90.0000001
  )
    throw new Error(layout ? INVALID_LAYOUT : GRID_HINT);
  const cells = new Int32Array(width * height).fill(-1);
  const centers: RasterGrid['centers'] = new Map();
  for (const [index, position] of positions.entries()) {
    const horizontalOffset = (position.longitude - firstLongitude) / horizontal;
    const verticalOffset = (firstLatitude - position.latitude) / vertical;
    const column = Math.round(horizontalOffset);
    const row = Math.round(verticalOffset);
    const pixel = row * width + column;
    if (
      column < 0 ||
      column >= width ||
      row < 0 ||
      row >= height ||
      Math.abs(horizontalOffset - column) > 1e-5 ||
      Math.abs(verticalOffset - row) > 1e-5 ||
      (position.width > 0 && Math.abs(position.width / horizontal - 1) > 1e-5) ||
      (position.height > 0 && Math.abs(position.height / vertical - 1) > 1e-5) ||
      cells[pixel] !== -1
    )
      throw new Error(GRID_HINT);
    const inputRow = indices[index];
    cells[pixel] = selected && !selected.has(inputRow) ? -2 : inputRow;
    if (cells[pixel] >= 0) centers.set(pixel, [position.longitude, position.latitude]);
  }
  return {
    width,
    height,
    rows: cells,
    origin: [left, top],
    spacing: [horizontal, vertical],
    firstCenter: [firstLongitude, firstLatitude],
    float32Bands: getRasterFloat32Bands(layer, layout),
    float32Cells: layout?.float32Cells,
    centers
  };
}

// The same immutable row selection is inspected by several tools in one toolbox render.
const grids = new WeakMap<
  readonly number[],
  {layer: MapLayer; kind: ToolInput['kind']; result: RasterGrid | Error}
>();
export function getGrid(input: ToolInput): RasterGrid {
  let saved = grids.get(input.rows);
  if (saved?.layer !== input.layer || saved.kind !== input.kind) {
    let result: RasterGrid | Error;
    try {
      result = reconstructGrid(input);
    } catch (error) {
      result = error instanceof Error ? error : new Error(GRID_HINT);
    }
    saved = {layer: input.layer, kind: input.kind, result};
    grids.set(input.rows, saved);
  }
  if (saved.result instanceof Error) throw saved.result;
  return saved.result;
}

export function checkGrid(input: ToolInput) {
  try {
    getGrid(input);
    return undefined;
  } catch (error) {
    return error instanceof Error ? error.message : GRID_HINT;
  }
}

export function getBand(layer: MapLayer, grid: RasterGrid, field: unknown) {
  const column = layer.columns.find(item => item.key === field);
  if (!column) throw new Error('Choose a numeric band on ' + layer.name + '.');
  return Float64Array.from(grid.rows, row => (row < 0 ? NaN : column.values[row]));
}

export function getRasterBandPrecision(grid: RasterGrid, field: unknown): BandPrecision {
  if (typeof field !== 'string') return undefined;
  if (grid.float32Bands.includes(field)) return true;
  const cells = grid.float32Cells;
  return cells && Object.hasOwn(cells, field) ? new Set(cells[field]) : undefined;
}

export function getTarget(input: ToolRun, key: string) {
  const target = input.layers.find(layer => layer.id === input.values[key]);
  if (!target) throw new Error('Choose a second input layer.');
  return target;
}

export function rasterResult(
  input: ToolRun,
  grid: RasterGrid,
  name: string,
  field: string,
  bands: Record<string, ArrayLike<number>>,
  source: string,
  palette = 'Viridis',
  mixedFields?: RasterLayout['float32Cells'],
  copiedFloat32Bands: readonly string[] = []
): MapDataset {
  input.signal.throwIfAborted();
  const entries = Object.entries(bands);
  const features: MapFeature[] = [];
  let hasValue = false;
  for (const [index, row] of grid.rows.entries()) {
    if (row < 0) continue;
    const feature = input.layer.features[row];
    const properties = {...feature.properties};
    for (const [key, data] of entries)
      properties[key] = Number.isFinite(data[index]) ? data[index] : null;
    hasValue ||= Number.isFinite(properties[field]);
    features.push({...feature, properties});
  }
  if (!hasValue)
    throw new Error(
      'No valid ' + field + ' values. Check the selected grid cells and missing data.'
    );
  return publishGridPrecision(
    {
      name: name + ' · ' + input.layer.name,
      features,
      source: input.layer.name + ' · ' + grid.width + ' × ' + grid.height + ' · ' + source,
      style: {
        field,
        palette,
        outline: false,
        method: palette === 'Diverging' ? 'symmetric' : 'quantile'
      }
    },
    grid,
    Object.keys(bands),
    [
      ...entries.filter(([, data]) => data instanceof Float32Array).map(([name]) => name),
      ...copiedFloat32Bands
    ],
    input.layer,
    mixedFields
  );
}
