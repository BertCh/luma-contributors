// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import KDBush from 'kdbush';
import {getFeatureBounds, readNumericAttribute, type MapFeature} from '../../map/features';
import {getQuantiles} from '../../statistics/descriptive';
import {createSum} from '../../statistics/numeric';
import {getPointJoinLayerConflict, pointJoinResult, preparePointJoinAreas} from '../operations';
import type {MapLayer} from '../session';
import {cellIndex, collectObservations, createPointGrid, gridResult} from './points-grid';
import type {ProcessingTool, ToolInput, ToolRun} from './types';
import {
  createCandidateBudget,
  createCheckpoint,
  getOutputFieldConflict,
  getPointPositions,
  getTarget,
  preserveVectorSummary,
  requireOutputFields
} from './vector-common';
import {hasCrossingEdges} from './vector-topology';

type PointObservation = {point: number[]; value: number};
const POINT_JOIN_FIELDS = ['count', 'validCount', 'sum', 'mean', 'min', 'max'];
const DISTRIBUTION_FIELDS = ['count', 'validCount', 'lowerQuantile', 'median', 'upperQuantile'];
const FACILITY_FIELDS = ['facilityNumber', 'allocatedCells', 'occupiedCells', 'occupiedMean'];

export function getPointZoneJoinConflict({layer, rows, kind}: ToolInput, target: MapLayer) {
  const areas = kind === 'point' ? target : layer;
  const areaRows = kind === 'point' ? undefined : rows;
  return getPointJoinLayerConflict(areas, areaRows);
}

async function summarizePointZones(
  input: ToolRun,
  areas: readonly MapFeature[],
  observations: readonly PointObservation[],
  label: string,
  summarize: (count: number, sample: number[]) => Record<string, unknown>
) {
  const checkpoint = createCheckpoint(input, label);
  const charge = createCandidateBudget(
    5_000_000,
    'More than five million potential point matches. Filter the areas or reduce the point layer.'
  );
  const index = new KDBush(observations.length);
  for (const {
    point: [longitude, latitude]
  } of observations)
    index.add(longitude, latitude);
  index.finish();
  const features: MapFeature[] = [];
  for (const [row, area] of areas.entries()) {
    await checkpoint(row, areas.length);
    const {geometry} = area;
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('Choose only polygons to summarize.');
    const polygon = geometry.bbox ? {...geometry, bbox: undefined} : geometry;
    const sample: number[] = [];
    let count = 0;
    const nearby = index.range(...getFeatureBounds([area]));
    charge(nearby.length);
    for (const [position, candidate] of nearby.entries()) {
      if (position > 0 && position % 1024 === 0)
        await checkpoint(row + position / nearby.length, areas.length);
      const {point, value} = observations[candidate];
      if (!booleanPointInPolygon(point, polygon)) continue;
      count++;
      if (Number.isFinite(value)) sample.push(value);
    }
    features.push({...area, properties: {...area.properties, ...summarize(count, sample)}});
  }
  return features;
}

export async function runPointZoneJoin(input: ToolRun, target: MapLayer, field?: string) {
  const {layer, rows, kind, signal} = input;
  signal.throwIfAborted();
  const conflict = getPointZoneJoinConflict(input, target);
  if (conflict) throw new Error(conflict);
  const selected = rows.map(row => layer.features[row]);
  const [points, areas] =
    kind === 'point' ? [selected, target.features] : [target.features, selected];
  const crossing = areas.findIndex(area => hasCrossingEdges(area.geometry));
  if (crossing >= 0)
    throw new Error(
      `Area ${crossing + 1} crosses the antimeridian. Split it before a planar join.`
    );
  const pointLayer = kind === 'point' ? layer : target;
  if (field !== undefined) {
    if (!pointLayer.columns.some(column => column.key === field))
      throw new Error(`Unknown numeric point field: ${field}`);
    if (!field.trim()) throw new Error('Choose a numeric point field.');
  }
  const observations = points.flatMap(feature => {
    const value = field === undefined ? NaN : readNumericAttribute(feature.properties[field]);
    return getPointPositions(feature).map(point => ({point, value}));
  });
  const joined = await summarizePointZones(
    input,
    preparePointJoinAreas(areas),
    observations,
    'Joining points',
    (count, sample) => {
      if (field === undefined) return {count};
      const total = createSum();
      let minimum = Infinity;
      let maximum = -Infinity;
      for (const value of sample) {
        total.add(value);
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
      }
      const sum = total.value();
      if (!Number.isFinite(sum))
        throw new RangeError(`Point sum for "${field}" exceeds numeric range.`);
      const validCount = sample.length;
      return {
        count,
        validCount,
        sum: validCount ? sum : null,
        mean: validCount ? sum / validCount : null,
        min: validCount ? minimum : null,
        max: validCount ? maximum : null
      };
    }
  );
  return preserveVectorSummary(
    kind === 'point' ? target : layer,
    pointJoinResult(
      `${layer.name} · ${rows.length.toLocaleString()} features`,
      target,
      joined,
      field
    ),
    POINT_JOIN_FIELDS
  );
}

function getObservations(input: ToolRun) {
  const target = getTarget(input, input.values);
  const column = target.columns.find(item => item.key === input.values['field']);
  if (input.values['field'] && !column) throw new Error('Choose a numeric observation field.');
  const {observations} = collectObservations(
    target,
    Array.from({length: target.count}, (_, row) => row)
  );
  return {target, observations, column};
}

async function summarizeZones(input: ToolRun) {
  const {layer, rows} = input;
  requireOutputFields(layer, DISTRIBUTION_FIELDS);
  const {target, observations, column} = getObservations(input);
  if (!column) throw new Error('Choose a numeric observation field.');
  const lower = Number(input.values['lower']);
  const upper = Number(input.values['upper']);
  if (!(lower >= 0 && lower <= 50 && upper >= 50 && upper <= 100))
    throw new Error('Choose percentiles on either side of the median.');
  const features = await summarizePointZones(
    input,
    rows.map(row => layer.features[row]),
    observations.map(({point, row}) => ({point, value: column.values[row]})),
    'Summarizing zones',
    (count, sample) => {
      const [low, median, high] = sample.length
        ? getQuantiles(sample, [lower / 100, 0.5, upper / 100])
        : [null, null, null];
      return {
        count,
        validCount: sample.length,
        lowerQuantile: low,
        median,
        upperQuantile: high
      };
    }
  );
  return preserveVectorSummary(
    layer,
    {
      name: 'Distribution · ' + column.key,
      features,
      source: `${layer.name} × ${target.name} · percentiles ${lower}, 50, ${upper} · inclusive polygon boundaries`,
      style: {
        field: features.some(feature => feature.properties['validCount']) ? 'median' : 'count'
      }
    },
    DISTRIBUTION_FIELDS
  );
}

async function allocateCells(input: ToolRun) {
  const checkpoint = createCheckpoint(input, 'Allocating service cells');
  if (!input.values['surface']) requireOutputFields(input.layer, FACILITY_FIELDS);
  const {target, observations, column} = getObservations(input);
  const facilities = collectObservations(input.layer, input.rows).observations;
  const grid = createPointGrid(
    [...facilities, ...observations],
    Number(input.values['resolution'])
  );
  const {
    width,
    height,
    size,
    bounds: [west, south, east, north]
  } = grid;
  const horizontal = ((east - west) * Math.cos(((north + south) * Math.PI) / 360)) / width;
  const vertical = (north - south) / height;
  const seeds = new Map<number, number>();
  for (const facility of facilities) {
    const index = cellIndex(grid, facility.point);
    if (!seeds.has(index)) seeds.set(index, facility.row);
  }
  const totals = Array.from({length: size}, createSum);
  const counts = new Uint32Array(size);
  for (const observation of observations) {
    const value = column ? column.values[observation.row] : 1;
    if (!Number.isFinite(value)) continue;
    const index = cellIndex(grid, observation.point);
    totals[index].add(value);
    counts[index]++;
  }
  const summaries = new Map(
    input.rows.map(row => [row, {allocatedCells: 0, occupiedCells: 0, total: createSum()}])
  );
  const owners = new Uint32Array(size);
  const means: (number | null)[] = [];
  for (let index = 0; index < size; index++) {
    if (index % width === 0) await checkpoint(index, size);
    let distance = Infinity;
    let owner = -1;
    for (const [seed, row] of seeds) {
      const horizontalDistance = ((index % width) - (seed % width)) * horizontal;
      const verticalDistance = (Math.floor(index / width) - Math.floor(seed / width)) * vertical;
      const squared = horizontalDistance ** 2 + verticalDistance ** 2;
      if (squared < distance) {
        owner = row;
        distance = squared;
      }
    }
    owners[index] = owner;
    const summary = summaries.get(owner)!;
    summary.allocatedCells++;
    const mean = counts[index] ? totals[index].value() / counts[index] : null;
    if (mean !== null) {
      if (!Number.isFinite(mean)) throw new Error('Observation sum exceeds numeric range.');
      summary.occupiedCells++;
      summary.total.add(mean);
    }
    means.push(mean);
  }
  const details = `${input.layer.name} × ${target.name} · local planar distance to facility cells · ${column?.key ?? 'unit observations'}`;
  if (input.values['surface']) {
    return gridResult(grid, input, 'Service areas', 'facilityNumber', details, index => ({
      facilityNumber: owners[index] + 1,
      facility: input.layer.labels[owners[index]],
      observationCount: counts[index],
      cellMean: means[index]
    }));
  }
  const features = input.rows.map(row => {
    const facility = input.layer.features[row];
    const {allocatedCells, occupiedCells, total} = summaries.get(row)!;
    const mean = occupiedCells ? total.value() / occupiedCells : null;
    if (mean !== null && !Number.isFinite(mean))
      throw new Error('Catchment sum exceeds numeric range.');
    return {
      ...facility,
      properties: {
        ...facility.properties,
        facilityNumber: row + 1,
        allocatedCells,
        occupiedCells,
        occupiedMean: mean
      }
    };
  });
  return preserveVectorSummary(
    input.layer,
    {
      name: 'Service by facility · ' + target.name,
      source: details + ` · ${width} × ${height} cells · mean weights occupied cells equally`,
      features,
      style: {field: 'allocatedCells'}
    },
    FACILITY_FIELDS
  );
}

export const zoneTools: ProcessingTool[] = [
  {
    id: 'distribution-by-zone',
    name: 'Distribution by zone',
    group: 'Proximity and summaries',
    question: 'How do median values and spreads differ between areas?',
    description:
      'Calculate percentiles across finite observations in each polygon. Shared boundaries count for each zone. Supports up to 100,000 point locations.',
    output: 'Zones with total and valid counts, median and two quantiles.',
    contributors: ['addZonalDistributionRecipe'],
    templates: ['distribution-by-zone'],
    engine: 'CPU',
    kinds: ['polygon'],
    fields: [
      {type: 'layer', key: 'target', label: 'Observations', kinds: ['point']},
      {type: 'numeric', key: 'field', label: 'Point value', from: 'target'},
      {type: 'number', key: 'lower', label: 'Lower percentile', min: 0, max: 50, default: 25},
      {type: 'number', key: 'upper', label: 'Upper percentile', min: 50, max: 100, default: 75}
    ],
    validate: ({layer}) => getOutputFieldConflict(layer, DISTRIBUTION_FIELDS),
    run: summarizeZones
  },
  {
    id: 'straight-line-catchments',
    name: 'Straight-line catchments',
    group: 'Proximity and summaries',
    question: 'Which areas are closest to each facility?',
    description:
      'Use the filtered points as facilities. Snap locations to a regional grid. Each cell goes to the nearest facility cell, with ties assigned to the first input. Each occupied cell has equal weight in the final mean.',
    output: 'Facilities with allocated and occupied counts and mean, or a service grid.',
    contributors: ['addStraightLineCatchmentsRecipe'],
    templates: ['straight-line-catchments'],
    engine: 'CPU',
    kinds: ['point'],
    fields: [
      {type: 'layer', key: 'target', label: 'Demand points', kinds: ['point']},
      {
        type: 'numeric',
        key: 'field',
        label: 'Demand value',
        from: 'target',
        optional: true,
        hint: 'Blank gives each location a value of one. Missing values are skipped.'
      },
      {
        type: 'number',
        key: 'resolution',
        label: 'Cells on longest axis',
        min: 2,
        max: 96,
        step: 1,
        default: 48
      },
      {
        type: 'boolean',
        key: 'surface',
        label: 'Map service cells instead of facilities',
        default: false
      }
    ],
    validate: ({layer}, values) =>
      values['surface'] ? undefined : getOutputFieldConflict(layer, FACILITY_FIELDS),
    run: allocateCells
  }
];
