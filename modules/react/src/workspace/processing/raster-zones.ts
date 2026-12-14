// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import KDBush from 'kdbush';
import {getFeatureBounds, type MapFeature} from '../../map/features';
import {createSum} from '../../statistics/numeric';
import type {MapLayer} from '../session';
import {publishGridPrecision, type BandPrecision} from './gpu/gr-1-precision';
import {checkZoneOutput} from './gpu/gr-2-zone-output';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import {yieldPointWork} from './points-grid';
import {
  cellCenter,
  cellMeters,
  getBand,
  getGrid,
  getRasterBandPrecision,
  getTarget,
  rasterResult,
  type RasterGrid
} from './raster-grid';
import {bandField, gridRequirement} from './raster-local';
import type {ProcessingTool, ToolField, ToolRun} from './types';
import {createCandidateBudget, createCheckpoint} from './vector-common';

const zoneField: ToolField = {
  type: 'layer',
  key: 'zones',
  label: 'Zone polygons',
  kinds: ['polygon'],
  hint: 'A cell belongs to the first polygon containing its center, in feature order.'
};

async function allocateZones(input: ToolRun, grid: RasterGrid, zones: MapLayer) {
  const pixels = Array.from(grid.rows.keys()).filter(index => grid.rows[index] >= 0);
  const index = new KDBush(pixels.length);
  for (const pixel of pixels) index.add(...cellCenter(grid, pixel));
  index.finish();
  const owners = new Uint8Array(grid.rows.length);
  const allocations: number[][] = [];
  const charge = createCandidateBudget(
    5_000_000,
    'More than five million potential cell-center matches. Filter the cells or choose fewer zones.'
  );
  const checkpoint = createCheckpoint(input, 'Assigning cells to zones');
  let remaining = pixels.length;
  for (const [row, zone] of zones.features.entries()) {
    if (row % 128 === 0) await yieldPointWork(input, row / zones.count, 'Assigning cells to zones');
    if (zone.geometry.type !== 'Polygon' && zone.geometry.type !== 'MultiPolygon')
      throw new Error('Choose polygon zones.');
    const assigned: number[] = [];
    allocations.push(assigned);
    if (!remaining) continue;
    const polygon = {...zone.geometry, bbox: undefined};
    const candidates = index.range(...getFeatureBounds([zone]));
    charge(candidates.length);
    for (const [position, candidate] of candidates.entries()) {
      if (position > 0 && position % 1024 === 0)
        await checkpoint(row + position / candidates.length, zones.count);
      const pixel = pixels[candidate];
      if (owners[pixel] || !booleanPointInPolygon(cellCenter(grid, pixel), polygon)) continue;
      owners[pixel] = 1;
      assigned.push(pixel);
      if (--remaining === 0) break;
    }
  }
  if (remaining === pixels.length)
    throw new Error('No selected cell centers fell inside the zones. Check the extents.');
  return allocations;
}

async function summarizeZones(
  input: ToolRun,
  grid: RasterGrid,
  band: Float64Array,
  change = false,
  flags?: Float32Array
) {
  const zones = getTarget(input, 'zones');
  const populationField = change ? undefined : input.values['population'];
  checkZoneOutput(input, zones, change, Boolean(populationField));
  const assigned = await allocateZones(input, grid, zones);
  const limit = Number(input.values['threshold']);
  const field = change ? 'Mean change' : 'Zone mean';
  const areaField = change ? 'Changed km²' : 'Above threshold km²';
  const population = populationField ? getBand(input.layer, grid, populationField) : undefined;
  const features: MapFeature[] = assigned.map((pixels, row) => {
    const area = createSum();
    let above = 0;
    let observed = 0;
    const total = createSum();
    let maximum = -Infinity;
    let minimum = Infinity;
    const exposure = createSum();
    const observedPopulation = createSum();
    const totalPopulation = createSum();
    let knownPopulation = 0;
    let measuredPopulationCells = 0;
    for (const pixel of pixels) {
      const {east, south} = cellMeters(grid, pixel);
      const squareKilometers = (east * south) / 1e6;
      const amount =
        (population?.[pixel] ?? NaN) * (input.values['density'] ? squareKilometers : 1);
      if (amount < 0) throw new Error('Population counts must be nonnegative.');
      if (Number.isFinite(amount)) {
        knownPopulation++;
        totalPopulation.add(amount);
      }
      const value = band[pixel];
      if (!Number.isFinite(value)) continue;
      observed++;
      total.add(value);
      maximum = Math.max(maximum, value);
      minimum = Math.min(minimum, value);
      const qualifies = flags
        ? flags[pixel] === 1
        : compareWithThreshold(change ? Math.abs(value) : value, '>=', limit);
      if (qualifies) {
        area.add(squareKilometers);
        above++;
      }
      if (Number.isFinite(amount)) {
        measuredPopulationCells++;
        observedPopulation.add(amount);
        if (qualifies) exposure.add(amount);
      }
    }
    const sum = total.value();
    const populationTotal = totalPopulation.value();
    const populationObserved = observedPopulation.value();
    const populationExposed = exposure.value();
    if (![sum, populationTotal, populationObserved, populationExposed].every(Number.isFinite))
      throw new Error('Zone sum exceeds numeric range.');
    const zone = zones.features[row];
    return {
      ...zone,
      properties: {
        ...zone.properties,
        'Assigned cells': pixels.length,
        'Observed cells': observed,
        'Coverage (%)': pixels.length ? (100 * observed) / pixels.length : null,
        [field]: observed ? sum / observed : null,
        'Zone sum': observed ? sum : null,
        'Zone maximum': observed ? maximum : null,
        'Zone minimum': observed ? minimum : null,
        'Above threshold': observed ? above : null,
        [areaField]: observed ? area.value() : null,
        ...(population && {
          'Total population':
            knownPopulation === pixels.length && pixels.length ? populationTotal : null,
          'Population cells': knownPopulation,
          'Observed population': knownPopulation ? populationObserved : null,
          'Exposed population': measuredPopulationCells ? populationExposed : null,
          'Exposed share (%)':
            populationObserved > 0 ? (populationExposed / populationObserved) * 100 : null
        })
      }
    };
  });
  if (!features.some(feature => Number.isFinite(feature.properties[field])))
    throw new Error('Zones contain no valid observations.');
  const dataset = {
    name: (change ? 'Regional change' : 'Grid summary') + ' · ' + zones.name,
    features,
    style: {
      field,
      palette: change ? 'Diverging' : 'Ocean',
      method: change ? ('symmetric' as const) : ('quantile' as const)
    },
    source:
      input.layer.name +
      ' · ' +
      input.values['field'] +
      (change
        ? ' against ' + getTarget(input, 'before').name + ' · ' + input.values['earlier']
        : '') +
      ' · center assignment · threshold ≥ ' +
      limit
  };
  const overwritten = [
    'Assigned cells',
    'Observed cells',
    'Coverage (%)',
    field,
    'Zone sum',
    'Zone maximum',
    'Zone minimum',
    'Above threshold',
    areaField
  ];
  if (population)
    overwritten.push(
      'Total population',
      'Population cells',
      'Observed population',
      'Exposed population',
      'Exposed share (%)'
    );
  let zoneGrid: RasterGrid;
  try {
    zoneGrid = getLayerGrid(zones);
  } catch {
    const retained = getPreservedFieldSummary({
      ...zones,
      keys: zones.keys.filter(field => !overwritten.includes(field))
    });
    // Arbitrary polygon zones carry field precision without a lattice.
    return {...dataset, summary: retained?.filter(entry => entry.label !== 'grid')};
  }
  return publishGridPrecision(dataset, zoneGrid, overwritten, [], zones);
}

export const zonesTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-zones',
  name: 'Zonal statistics and exposure',
  group: 'Raster',
  question: 'Which zones have high values and who is exposed?',
  description:
    'Assign whole cells by center to polygon zones. Missing observations reduce coverage. Exposed share uses only residents with both population and measurements. The area estimate uses local geographic spacing.',
  output:
    'Zone summaries, approximate area at or above threshold and optional population exposure.',
  contributors: ['addExposureByZoneRecipe'],
  templates: ['zonal-exposure'],
  fields: [
    bandField,
    zoneField,
    {
      type: 'number',
      key: 'threshold',
      label: 'Exposure threshold (inclusive)',
      default: 0
    },
    {
      type: 'numeric',
      key: 'population',
      label: 'Population',
      optional: true
    },
    {
      type: 'boolean',
      key: 'density',
      label: 'Population values are people per km²',
      optional: true,
      default: false,
      hint: 'Leave off for counts per cell. Densities use the approximate area at the latitude of each cell.'
    }
  ],
  run(input) {
    const grid = getGrid(input);
    return summarizeZones(input, grid, getBand(input.layer, grid, input.values['field']));
  }
};

const selections = new WeakMap<readonly MapFeature[], number[]>();

function getLayerGrid(layer: MapLayer) {
  let rows = selections.get(layer.features);
  if (!rows) {
    rows = layer.features.map((_, index) => index);
    selections.set(layer.features, rows);
  }
  return getGrid({
    layer,
    layers: [layer],
    rows,
    kind: layer.kind
  });
}

/** Integer offsets allow a filtered subwindow of the same physical grid. Never resample silently. */
function getAlignment(before: MapLayer, grid: RasterGrid) {
  const original = getLayerGrid(before);
  const horizontal = (grid.origin[0] - original.origin[0]) / original.spacing[0];
  const vertical = (original.origin[1] - grid.origin[1]) / original.spacing[1];
  if (
    Math.abs(Math.round(horizontal) - horizontal) > 1e-5 ||
    Math.abs(Math.round(vertical) - vertical) > 1e-5 ||
    Math.abs(grid.spacing[0] / original.spacing[0] - 1) * grid.width > 1e-5 ||
    Math.abs(grid.spacing[1] / original.spacing[1] - 1) * grid.height > 1e-5
  )
    throw new Error('The two grids need matching cell sizes and aligned edges.');
  const left = Math.round(horizontal);
  const top = Math.round(vertical);
  if (
    left >= original.width ||
    top >= original.height ||
    left + grid.width <= 0 ||
    top + grid.height <= 0
  )
    throw new Error('The grids do not overlap. Choose observations of the same region.');
  return {original, left, top};
}

export function getAlignedBand(input: ToolRun, grid: RasterGrid) {
  const before = getTarget(input, 'before');
  if (before.id === input.layer.id) return getBand(input.layer, grid, input.values['earlier']);
  const alignment = getAlignment(before, grid);
  const values = getBand(before, alignment.original, input.values['earlier']);
  return Float64Array.from(grid.rows, (_, index) => {
    return values[getAlignedPixel(index, grid, alignment)] ?? NaN;
  });
}

function getAlignedPixel(
  index: number,
  grid: RasterGrid,
  {original, left, top}: ReturnType<typeof getAlignment>
) {
  const column = left + (index % grid.width);
  const row = top + Math.floor(index / grid.width);
  if (column < 0 || column >= original.width || row < 0 || row >= original.height) return -1;
  return row * original.width + column;
}

export function getAlignedBandPrecision(input: ToolRun, grid: RasterGrid): BandPrecision {
  const earlierLayer = getTarget(input, 'before');
  const alignment =
    earlierLayer.id === input.layer.id ? undefined : getAlignment(earlierLayer, grid);
  const precision = getRasterBandPrecision(alignment?.original ?? grid, input.values['earlier']);
  if (!precision || precision === true) return precision;
  const indices = new Set<number>();
  for (const [index, row] of grid.rows.entries()) {
    if (row >= 0 && precision.has(alignment ? getAlignedPixel(index, grid, alignment) : index))
      indices.add(index);
  }
  return indices.size ? indices : undefined;
}

export const changeTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-change',
  name: 'Raster change by cell or zone',
  group: 'Remote sensing',
  question: 'Where did the surface change between two dates?',
  description:
    'Subtract earlier values from the active grid on common valid cells. Both grids must have the same calibration, spacing and aligned edges. A zone layer switches the output to regional summaries.',
  output:
    'Cell differences and absolute change flags, or coverage, mean change and approximate changed km² by zone.',
  contributors: ['addRegionalRasterChangeRecipe'],
  templates: ['regional-raster-change'],
  fields: [
    {...bandField, label: 'Later band'},
    {
      type: 'layer',
      key: 'before',
      label: 'Earlier grid',
      kinds: ['polygon', 'point'],
      allowSelf: true
    },
    {
      type: 'numeric',
      key: 'earlier',
      from: 'before',
      label: 'Earlier band',
      default: 'Earlier elevation (m)'
    },
    {
      type: 'number',
      key: 'threshold',
      label: 'Absolute change threshold (inclusive)',
      min: 0,
      default: 1
    },
    {...zoneField, optional: true}
  ],
  validate(input, values) {
    if (values['before'] === input.layer.id && values['earlier'] === values['field'])
      return 'Choose two dates or bands to compare.';
    const before = input.layers.find(layer => layer.id === values['before']);
    if (before && before.id !== input.layer.id) {
      try {
        getAlignment(before, getGrid(input));
      } catch (error) {
        return error instanceof Error ? error.message : 'Choose an aligned earlier grid.';
      }
    }
    return undefined;
  },
  async run(input) {
    const grid = getGrid(input);
    const before = getAlignedBand(input, grid);
    const after = getBand(input.layer, grid, input.values['field']);
    const difference = after.map((value, index) => value - before[index]);
    return changeResult(input, grid, before, difference);
  }
};

export function changeResult(
  input: ToolRun,
  grid: RasterGrid,
  before: Float64Array,
  difference: Float64Array,
  flags?: Float32Array
) {
  if (input.values['zones']) return summarizeZones(input, grid, difference, true, flags);
  const threshold = Number(input.values['threshold']);
  const changed =
    flags ??
    difference.map(value =>
      Number.isFinite(value) ? Number(compareWithThreshold(Math.abs(value), '>=', threshold)) : NaN
    );
  const earlierLayer = getTarget(input, 'before');
  const earlierField = String(input.values['earlier']);
  const precision = getAlignedBandPrecision(input, grid);
  return rasterResult(
    input,
    grid,
    'Change',
    'Change',
    {
      Change: flags ? Float32Array.from(difference) : difference,
      Changed: changed,
      Earlier: before
    },
    String(input.values['field']) +
      ' − ' +
      earlierLayer.name +
      ' · ' +
      earlierField +
      ' · absolute change ≥ ' +
      threshold,
    'Diverging',
    precision && precision !== true ? {Earlier: [...precision]} : undefined,
    precision === true ? ['Earlier'] : undefined
  );
}
