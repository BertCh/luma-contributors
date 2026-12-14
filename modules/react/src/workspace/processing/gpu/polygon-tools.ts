// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readNumericAttribute, type MapFeature} from '../../../map/features';
import {MAX_LATITUDE} from '../../../map/projection';
import {pointJoinResult, preparePointJoinAreas} from '../../operations';
import type {ToolImplementation, ToolInput, ToolRun} from '../types';
import {getTarget, preserveVectorSummary} from '../vector-common';
import {hasCrossingEdges, loadTopology} from '../vector-topology';
import {
  checkSpatialOutputBudget,
  getPolygonWorkIssue,
  getSpatialRowIssue,
  requireSpatialDevice,
  supportsSpatialLimits
} from './gv-5-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {packPointPositions, packPolygonRings} from './pack';

type Mode = 'join' | 'distribution' | 'selection';

const POINT_JOIN = ['GPUPointInPolygonJoin'] as const;
const POINT_STATISTICS = [
  'GPUSpatialPredicateJoin',
  'GPUPairGather',
  'GPUGroupStatistics'
] as const;

function supportsPolygon(
  input: Parameters<NonNullable<ToolImplementation['supports']>>[0] & Pick<ToolRun, 'engine'>,
  mode: Mode
) {
  const {kind, layer, layers, rows, values} = input;
  const target = layers.find(item => item.id === values['target']);
  if (
    !target ||
    !(
      (kind === 'point' && target.kind === 'polygon') ||
      (kind === 'polygon' && target.kind === 'point')
    )
  )
    return false;
  if (
    !supportsSpatialLimits(
      input,
      getSpatialRowIssue('Polygon membership', rows.length, target.features.length)
    )
  )
    return false;
  const activePoints = kind === 'point';
  const points = activePoints ? layer : target;
  const polygonCount = activePoints ? target.features.length : rows.length;
  const pointRowCount = activePoints ? rows.length : target.features.length;
  if (!supportsSpatialLimits(input, getPolygonWorkIssue(pointRowCount, polygonCount))) return false;
  const pointRows = activePoints ? rows : points.features.keys();
  // Layer bounds already cover coordinate eligibility in the common case. Inspect selected
  // positions only when the full layer extends beyond the shared packer's coordinate domain.
  const latitudeLimit = mode === 'distribution' ? MAX_LATITUDE : 90;
  const [west, south, east, north] = points.bounds;
  const checkPositions =
    west < -180 || east > 180 || south < -latitudeLimit || north > latitudeLimit;
  let count = 0;
  for (const row of pointRows) {
    const {geometry} = points.features[row];
    if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint') return false;
    count += geometry.type === 'Point' ? 1 : geometry.coordinates.length;
    if (!supportsSpatialLimits(input, getPolygonWorkIssue(count, polygonCount))) return false;
    if (checkPositions) {
      const positions = geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates;
      if (
        positions.some(
          ([longitude, latitude]) =>
            !(Math.abs(longitude) <= 180 && Math.abs(latitude) <= latitudeLimit)
        )
      )
        return supportsSpatialLimits(
          input,
          mode === 'distribution'
            ? 'Polygon membership requires points within the Web Mercator map. Choose CPU.'
            : 'Polygon membership requires points within ±180° longitude and ±90° latitude. Choose CPU.'
        );
    }
  }
  const polygons = activePoints ? target : layer;
  const polygonRows = activePoints ? target.features.keys() : rows;
  return supportsSpatialLimits(input, getPolygonPackingIssue(polygons.features, polygonRows));
}

function getPolygonPackingIssue(areas: readonly MapFeature[], rows: Iterable<number>) {
  let vertices = 0;
  let rings = 0;
  let parts = 0;
  for (const row of rows) {
    const {geometry} = areas[row];
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      return 'Choose polygon areas.';
    for (const part of geometry.type === 'Polygon'
      ? [geometry.coordinates]
      : geometry.coordinates) {
      parts++;
      rings += part.length;
      for (const ring of part) vertices += ring.length;
      if (parts + rings + vertices > 1_000_000)
        return 'Polygon join exceeds one million vertices, rings and parts combined. Choose CPU.';
    }
  }
  return undefined;
}

export function checkPolygonGeometry(areas: readonly MapFeature[]) {
  const issue = getPolygonPackingIssue(areas, areas.keys());
  if (issue) throw new RangeError(issue);
  for (const [index, {geometry}] of areas.entries()) {
    if (hasCrossingEdges(geometry))
      throw new Error(`Area ${index + 1} crosses the antimeridian. Split it before a planar join.`);
  }
}

async function runPolygonTool(input: ToolRun, mode: Mode) {
  const {layer, rows, signal, values, progress} = input;
  signal.throwIfAborted();
  const device = requireSpatialDevice(input.device, 'Polygon membership');
  const target = getTarget(input, values);
  const activePoints = input.kind === 'point';
  const issue =
    getSpatialRowIssue('Polygon membership', rows.length, target.features.length) ??
    getPolygonWorkIssue(
      activePoints ? rows.length : target.features.length,
      activePoints ? target.features.length : rows.length
    );
  if (issue) throw new RangeError(issue);
  const other: ToolInput = {
    layer: target,
    kind: target.kind,
    layers: input.layers,
    rows: target.features.map((_, row) => row)
  };
  const points = activePoints ? input : other;
  const polygons = activePoints ? other : input;
  progress?.(0, 'Packing points and polygons');
  const selected = polygons.rows.map(row => polygons.layer.features[row]);
  const areas = mode === 'join' ? preparePointJoinAreas(selected) : selected;
  checkPolygonGeometry(selected);

  const lower = Number(values['lower']);
  const upper = Number(values['upper']);
  if (mode === 'distribution' && !(lower >= 0 && lower <= 50 && upper >= 50 && upper <= 100))
    throw new Error('Choose percentiles on either side of the median.');
  const field = mode !== 'selection' && values['field'] ? String(values['field']) : undefined;
  const column = points.layer.columns.find(item => item.key === field);
  if ((field || mode === 'distribution') && !column)
    throw new Error('Choose a numeric observation field.');
  if (mode === 'join' && field !== undefined && !field.trim())
    throw new Error('Choose a numeric point field.');
  if (mode === 'join')
    checkSpatialOutputBudget(
      input.outputLimits,
      polygons.layer,
      areas.length,
      field === undefined ? 1 : 6,
      () => areas
    );

  const byPoint = mode === 'selection' && activePoints;
  const hasInputs = points.rows.length > 0 && areas.length > 0;
  let pointRows: Uint32Array | undefined;
  let summaries;
  if (hasInputs) {
    const originals = new Map<string, readonly number[]>();
    const data = packPolygonRings(polygons, undefined, originals);
    const packed = packPointPositions(points, data.origin, originals, {
      planar: mode !== 'distribution'
    });
    pointRows = packed.rows;
    const pointIssue = getPolygonWorkIssue(pointRows.length, areas.length);
    if (pointIssue) throw new RangeError(pointIssue);
    if (mode === 'selection') {
      // The membership contributor cannot certify polygon topology. Preserve the CPU
      // selection contract for disconnected interiors and nested holes as well as crossings.
      const topology = await loadTopology(input);
      for (const area of areas) topology.read(area.geometry);
    }
    const samples =
      field && column
        ? Float32Array.from(pointRows, row => {
            const value =
              mode === 'distribution'
                ? column.values[row]
                : readNumericAttribute(points.layer.features[row].properties[field]);
            if (Number.isFinite(value) && !Number.isFinite(Math.fround(value)))
              throw new Error('Point value exceeds float32 range. Choose CPU.');
            return value;
          })
        : undefined;
    progress?.(0.35, 'Joining points and polygons on WebGPU');
    const {getPolygonMembership} = await import('./polygon-membership');
    summaries = await getPolygonMembership({
      device,
      signal,
      progress,
      data,
      positions: packed.positions,
      values: samples,
      byPoint,
      probabilities:
        mode === 'distribution' ? Float32Array.of(lower / 100, 0.5, upper / 100) : undefined
    });
  } else {
    summaries = areas.map(() =>
      mode === 'distribution'
        ? {count: 0, validCount: 0, lowerQuantile: null, median: null, upperQuantile: null}
        : field
          ? {count: 0, validCount: 0, sum: null, mean: null, min: null, max: null}
          : {count: 0}
    );
  }

  signal.throwIfAborted();
  progress?.(1, 'Polygon membership');
  const contributors = field && mode !== 'selection' ? POINT_STATISTICS : POINT_JOIN;
  const method = ` · WebGPU (${contributors.join(', ')})${hasInputs ? '' : ' · empty input'}`;
  if (mode === 'selection') {
    const hits = new Set<number>();
    if (hasInputs)
      summaries.forEach(({count}, index) => {
        if (count) hits.add(byPoint ? pointRows![index] : rows[index]);
      });
    const features = rows.filter(row => hits.has(row)).map(row => layer.features[row]);
    if (!features.length)
      throw new Error('No features remain. Check the layer extents and selection.');
    return preserveVectorSummary(layer, {
      name: 'Select by location · ' + layer.name,
      source:
        layer.name +
        ' · Select by location × ' +
        target.name +
        ' · planar longitude/latitude' +
        method,
      features,
      style: {field: layer.style.field}
    });
  }

  const features = areas.map((area, index) => ({
    ...area,
    properties: {...area.properties, ...summaries[index]}
  }));
  const distribution = mode === 'distribution';
  const result = distribution
    ? {
        name: 'Distribution · ' + field,
        source: `${layer.name} × ${target.name} · percentiles ${lower}, 50, ${upper} · inclusive polygon boundaries${method}`,
        features,
        style: {
          field: summaries.some(summary => 'validCount' in summary && summary.validCount)
            ? 'median'
            : 'count'
        }
      }
    : pointJoinResult(
        layer.name + ' · ' + rows.length.toLocaleString() + ' features',
        target,
        features,
        field
      );
  const float32Fields = distribution
    ? ['lowerQuantile', 'median', 'upperQuantile']
    : field
      ? ['sum', 'mean', 'min', 'max']
      : [];
  // Refresh can remove old generated fields even when this run only publishes counts.
  const overwritten = distribution
    ? ['count', 'validCount', ...float32Fields]
    : ['count', 'validCount', 'sum', 'mean', 'min', 'max'];
  const retained = preserveVectorSummary(polygons.layer, result, overwritten);
  const inherited = {
    ...polygons.layer,
    keys: polygons.layer.keys.filter(key => !overwritten.includes(key)),
    summary: retained.summary
  };
  return {
    ...result,
    source: distribution ? result.source : result.source + method,
    summary: getPreservedFieldSummary(inherited, float32Fields)
  };
}

export function polygonTool(mode: Mode): ToolImplementation {
  return {
    supports: input => supportsPolygon(input, mode),
    contributors:
      mode === 'distribution'
        ? POINT_STATISTICS
        : mode === 'join'
          ? [...POINT_JOIN, ...POINT_STATISTICS]
          : POINT_JOIN,
    difference:
      mode === 'selection'
        ? 'Points very close to a polygon edge can change membership when their coordinates are rounded to float32.'
        : 'Points very close to a polygon edge can change membership when their coordinates are rounded to float32. Numeric summaries use float32.',
    run: input => runPolygonTool(input, mode)
  };
}
