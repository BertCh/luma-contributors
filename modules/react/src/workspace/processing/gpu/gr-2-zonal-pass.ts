// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUGraphDataView} from '@luma.gl/graph/api';
import {
  getGPUGroupStatisticsMaximumGroupCount,
  GPUGroupStatistics
} from '@luma-contributors/analysis/dataframe-analysis';
import {GPUPointInPolygonJoin} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterArithmeticParameterValues,
  getGPURasterConditionalParameterValues,
  getGPURasterZonalStatisticsMaximumSortedZoneCapacity,
  GPURasterArithmetic,
  GPURasterConditional,
  GPURasterZonalStatistics
} from '@luma-contributors/analysis/raster-analysis';
import {cellCenter, cellMeters, getTarget, type RasterGrid} from '../raster-grid';
import type {MapLayer} from '../../session';
import type {ToolImplementation, ToolRun} from '../types';
import {
  checkRasterCount,
  checkRasterStorage,
  getTableGrid,
  type RasterPass,
  requireRasterDevice,
  runRasterPass
} from './gr-2-raster-pass';
import {assembleZones, checkZoneOutput} from './gr-2-zone-output';
import {supportsSpatialLimits} from './gv-5-graph';
import {checkStatusWord, packPolygonRings, readFloat32Buffer, readUint32Buffer} from './pack';
import {packRasterValues} from './raster-graph';

const MAXIMUM_ZONES = 10_000;
const MAXIMUM_VERTICES = 250_000;
const MAXIMUM_PAIRS = 500_000;

type ZoneWorkInput = Parameters<NonNullable<ToolImplementation['supports']>>[0] &
  Pick<ToolRun, 'engine'>;

function getZoneWorkIssue(input: ZoneWorkInput) {
  if (!input.values['zones']) return undefined;
  const zones = input.layers.find(layer => layer.id === input.values['zones']);
  if (!zones) return undefined;
  if (input.rows.length * zones.features.length > MAXIMUM_PAIRS)
    return 'Zonal analysis exceeds 500,000 possible cell–zone pairs. Filter the input or choose CPU.';
  const count = getZoneVertexCount(zones.features);
  return count instanceof Error ? count.message : undefined;
}

export function supportsZoneWork(input: ZoneWorkInput) {
  return supportsSpatialLimits(input, getZoneWorkIssue(input));
}

export function checkZoneWork(input: ToolRun) {
  const issue = getZoneWorkIssue(input);
  if (issue) throw new RangeError(issue);
}

export function checkZoneJoinStatus(
  overflow: Uint32Array,
  uncertain: Uint32Array,
  pairCapacity: number
) {
  checkStatusWord(
    overflow,
    `GPUPointInPolygonJoin (limit ${pairCapacity.toLocaleString()} candidate pairs, filter the input or choose CPU)`
  );
  checkStatusWord(uncertain, 'GPUPointInPolygonJoin uncertain membership (choose CPU)');
}

type FloatView = GPUGraphDataView<'float32'>;
type UintView = GPUGraphDataView<'uint32'>;

// Auto selection and execution share the same immutable zone geometry snapshot.
const zoneVertexCounts = new WeakMap<MapLayer['features'], number | Error>();

function getZoneVertexCount(features: MapLayer['features']) {
  let count = zoneVertexCounts.get(features);
  if (count === undefined) {
    try {
      count = measureZoneVertices(features);
    } catch (error) {
      if (!(error instanceof Error)) throw error;
      count = error;
    }
    zoneVertexCounts.set(features, count);
  }
  return count;
}

function measureZoneVertices(features: MapLayer['features']) {
  checkRasterCount(features.length, 'Zone row count', MAXIMUM_ZONES);
  let count = 0;
  for (const {geometry} of features) {
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('Choose polygon zones.');
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) {
      for (const ring of polygon) {
        count += ring.length;
        checkRasterCount(count, 'Zone vertex count', MAXIMUM_VERTICES);
      }
    }
  }
  return count;
}

export function countZoneVertices(zones: MapLayer) {
  const count = getZoneVertexCount(zones.features);
  if (count instanceof Error) throw count;
  return count;
}

export function packZoneCells(grid: RasterGrid, selected: readonly number[]) {
  const positions = new Float32Array(selected.length * 2);
  const areas = new Float32Array(selected.length);
  for (const [row, pixel] of selected.entries()) {
    const [longitude, latitude] = cellCenter(grid, pixel);
    positions[row * 2] = longitude - grid.origin[0];
    positions[row * 2 + 1] = latitude - grid.origin[1];
    const {east, south} = cellMeters(grid, pixel);
    const area = Math.fround((east * south) / 1e6);
    if (!(area > 0) || !Number.isFinite(area))
      throw new Error('Cell area is outside the positive float32 range. Choose CPU.');
    areas[row] = area;
  }
  return {positions, areas};
}

function addArithmetic(
  pass: RasterPass,
  id: string,
  operation: 'subtract' | 'absolute' | 'multiply',
  a: FloatView,
  b?: FloatView
) {
  const {graph, cellCount, parameters, temporary} = pass;
  const values = temporary(id);
  graph.add(
    new GPURasterArithmetic({
      id: id + '-arithmetic',
      cellCount,
      a,
      b,
      parameters: parameters(
        id + '-parameters',
        getGPURasterArithmeticParameterValues({operation})
      ),
      output: {values}
    })
  );
  return values;
}

function addConditional(
  pass: RasterPass,
  id: string,
  threshold: number,
  conditionValues: FloatView,
  a?: FloatView,
  b?: FloatView
) {
  const {graph, cellCount, parameters, temporary} = pass;
  const values = temporary(id);
  graph.add(
    new GPURasterConditional({
      id: id + '-conditional',
      cellCount,
      conditionValues,
      a,
      b,
      parameters: parameters(
        id + '-parameters',
        getGPURasterConditionalParameterValues({comparison: '>=', threshold})
      ),
      output: {values}
    })
  );
  return values;
}

const ZONE_FORMATS = {
  validCount: 'uint32',
  sum: 'float32',
  minimum: 'float32'
} as const;

type ZoneColumn = keyof typeof ZONE_FORMATS;
type ZoneColumns<Names extends ZoneColumn> = {
  [Name in Names]: (typeof ZONE_FORMATS)[Name] extends 'uint32' ? Uint32Array : Float32Array;
};

function addZoneMeasurements(
  pass: RasterPass,
  signal: AbortSignal,
  keys: UintView,
  keyCount: number,
  values: FloatView
) {
  const {graph, column} = pass;
  const assigned = column('measurements-assigned', 'uint32', keyCount);
  const observed = column('measurements-observed', 'uint32', keyCount);
  const sum = column('measurements-sum', 'float32', keyCount);
  const mean = column('measurements-mean', 'float32', keyCount);
  const minimum = column('measurements-minimum', 'float32', keyCount);
  const maximum = column('measurements-maximum', 'float32', keyCount);
  const count = column('measurement-group-count', 'uint32', 1);
  const overflow = column('measurement-group-overflow', 'uint32', 1);
  graph.add(
    new GPUGroupStatistics({
      id: 'zone-measurements',
      keys,
      keyCount,
      scaleMode: 'per-group',
      columns: [
        {
          values,
          statistics: ['count', 'sum', 'mean', 'minimum', 'maximum'],
          output: {
            validCount: observed.view,
            sum: sum.view,
            mean: mean.view,
            minimum: minimum.view,
            maximum: maximum.view
          }
        }
      ],
      output: {
        keys: createTransientView(graph, 'measurement-group-keys', 'uint32', keyCount),
        rowCount: assigned.view,
        status: {count: count.view, overflow: overflow.view}
      }
    })
  );
  return async () => {
    const [[publishedCount], loss] = await Promise.all([
      readUint32Buffer(count.buffer, signal, 1),
      readUint32Buffer(overflow.buffer, signal, 1)
    ]);
    checkStatusWord(loss, 'GPUGroupStatistics zone capacity');
    if (publishedCount !== keyCount)
      throw new Error('GPUGroupStatistics returned an incomplete zone table.');
    const [assignedRows, observedRows, sums, means, minima, maxima] = await Promise.all([
      readUint32Buffer(assigned.buffer, signal, keyCount),
      readUint32Buffer(observed.buffer, signal, keyCount),
      readFloat32Buffer(sum.buffer, signal, keyCount),
      readFloat32Buffer(mean.buffer, signal, keyCount),
      readFloat32Buffer(minimum.buffer, signal, keyCount),
      readFloat32Buffer(maximum.buffer, signal, keyCount)
    ]);
    return {
      assigned: assignedRows,
      observed: observedRows,
      sum: sums,
      mean: means,
      minimum: minima,
      maximum: maxima
    };
  };
}

function createZoneReducer(
  pass: RasterPass,
  signal: AbortSignal,
  zones: UintView,
  producerOverflow: UintView,
  zoneCapacity: number
) {
  const {graph, grid, column} = pass;
  return function reduce<Name extends ZoneColumn>(
    id: string,
    values: FloatView,
    names: readonly [Name, ...Name[]]
  ) {
    const outputs = names.map(name => ({
      name,
      format: ZONE_FORMATS[name],
      ...column(id + '-' + name, ZONE_FORMATS[name], zoneCapacity)
    }));
    const overflow = column(id + '-overflow', 'uint32', 1);
    const incomplete = column(id + '-incomplete', 'uint32', 1);
    graph.add(
      new GPURasterZonalStatistics({
        id,
        grid,
        zones,
        zoneCapacity,
        producerOverflow,
        values: {id, format: 'float32', storage: {kind: 'buffer', values}},
        output: {
          ...Object.fromEntries(outputs.map(({name, view}) => [name, view])),
          status: {overflow: overflow.view, incomplete: incomplete.view}
        } as ConstructorParameters<typeof GPURasterZonalStatistics>[0]['output']
      })
    );
    return async () => {
      const [capacityLoss, producerLoss] = await Promise.all([
        readUint32Buffer(overflow.buffer, signal, 1),
        readUint32Buffer(incomplete.buffer, signal, 1)
      ]);
      checkStatusWord(capacityLoss, id + ' zone capacity');
      checkStatusWord(producerLoss, id + ' incomplete polygon assignment');
      const entries = await Promise.all(
        outputs.map(
          async ({name, format, buffer}) =>
            [
              name,
              await (format === 'uint32' ? readUint32Buffer : readFloat32Buffer)(
                buffer,
                signal,
                zoneCapacity
              )
            ] as const
        )
      );
      return Object.fromEntries(entries) as ZoneColumns<Name>;
    };
  };
}

function addPopulation(
  pass: RasterPass,
  reduce: ReturnType<typeof createZoneReducer>,
  hazard: FloatView,
  population: Float32Array,
  threshold: number,
  densityAreas?: FloatView
) {
  const raw = pass.storage('raw-population', 'float32', population).view;
  const amount = densityAreas
    ? addArithmetic(pass, 'population-count', 'multiply', raw, densityAreas)
    : raw;
  const observed = addConditional(pass, 'observed-population', threshold, hazard, amount, amount);
  const exposed = addConditional(pass, 'exposed-population', threshold, hazard, amount);
  const readRaw = densityAreas ? reduce('raw-population', raw, ['validCount']) : undefined;
  const readTotal = reduce('total-population', amount, ['validCount', 'sum', 'minimum']);
  const readObserved = reduce('observed-population', observed, ['validCount', 'sum']);
  const readExposed = reduce('exposed-population', exposed, ['sum']);
  return async () => {
    const [raw, total, observed, exposed] = await Promise.all([
      readRaw?.(),
      readTotal(),
      readObserved(),
      readExposed()
    ]);
    if (total.minimum.some(value => value < 0))
      throw new Error('Population counts must be nonnegative.');
    if (raw && raw.validCount.some((count, row) => count !== total.validCount[row]))
      throw new Error('Population density conversion exceeds float32 range. Choose CPU.');
    return {
      known: total.validCount,
      jointlyKnown: observed.validCount,
      total: total.sum,
      observed: observed.sum,
      exposed: exposed.sum
    };
  };
}

const ZONE_MEASUREMENT_CONTRIBUTORS = [
  'GPUPointInPolygonJoin',
  'GPUGroupStatistics',
  'GPURasterZonalStatistics',
  'GPURasterConditional'
];

export const ZONAL_CONTRIBUTORS = [...ZONE_MEASUREMENT_CONTRIBUTORS, 'GPURasterArithmetic'];

export async function runZonalGrid(
  input: ToolRun,
  grid: RasterGrid,
  threshold: number,
  later: Float64Array,
  earlier?: Float64Array,
  population?: Float64Array
) {
  const device = requireRasterDevice(input);
  const zones = getTarget(input, 'zones');
  const zoneCount = zones.features.length;
  const vertexCount = countZoneVertices(zones);
  const selected: number[] = [];
  for (const [pixel, row] of grid.rows.entries()) if (row >= 0) selected.push(pixel);
  if (!selected.length || !zoneCount || !vertexCount)
    throw new Error('No selected cell centers fell inside the zones. Check the extents.');
  checkZoneOutput(input, zones, Boolean(earlier), Boolean(population));
  checkRasterCount(
    zoneCount,
    'Zonal statistics zone capacity',
    Math.min(
      getGPURasterZonalStatisticsMaximumSortedZoneCapacity(device),
      getGPUGroupStatisticsMaximumGroupCount(device)
    )
  );
  const candidateCapacity = selected.length * zoneCount;
  checkRasterStorage(
    device,
    Math.max(candidateCapacity * 16, vertexCount * 8, selected.length * 16, (zoneCount + 1) * 4),
    candidateCapacity * 64 + vertexCount * 96 + selected.length * 768 + zoneCount * 768
  );
  const {positions, areas} = packZoneCells(grid, selected);
  const geometry = packPolygonRings(
    {
      layer: zones,
      kind: zones.kind,
      layers: [zones],
      rows: zones.features.map((_, row) => row)
    },
    grid.origin
  );
  const pack = (values: Float64Array) =>
    packRasterValues(Float64Array.from(selected, pixel => values[pixel]));
  const laterValues = pack(later);
  const earlierValues = earlier && pack(earlier);
  const populationValues = population && pack(population);
  const useDensity = Boolean(populationValues && input.values['density']);
  const {signal, progress} = input;
  progress?.(0.35, 'Assigning cell centers and reducing zones on WebGPU');
  return runRasterPass(
    input,
    'atlas-raster-zones',
    getTableGrid(selected.length),
    pass => {
      const {graph, cellCount, column, storage} = pass;
      const owner = createTransientView(graph, 'zone-owner', 'uint32', cellCount);
      const overflow = column('join-overflow', 'uint32', 1);
      const uncertain = column('join-uncertain', 'uint32', 1);
      graph.add(
        new GPUPointInPolygonJoin({
          points: {kind: 'points', positions: column('zone-centers', 'float32x2', positions).view},
          polygons: {
            kind: 'polygons',
            positions: column('zone-vertices', 'float32x2', geometry.vertices).view,
            ringOffsets: column('ring-offsets', 'uint32', geometry.ringOffsets).view,
            polygonOffsets: column('polygon-offsets', 'uint32', geometry.polygonOffsets).view,
            featureOffsets: column('feature-offsets', 'uint32', geometry.featureOffsets).view
          },
          boundaryRule: 'closed',
          candidateCapacity,
          output: {
            pointFeatureRows: owner,
            status: {overflow: overflow.view, uncertainCount: uncertain.view}
          }
        })
      );
      const reduce = createZoneReducer(pass, signal, owner, overflow.view, zoneCount);
      const after = storage('later-values', 'float32', laterValues).view;
      const before = earlierValues && storage('earlier-values', 'float32', earlierValues).view;
      const values = before ? addArithmetic(pass, 'change', 'subtract', after, before) : after;
      const tested = before ? addArithmetic(pass, 'change-magnitude', 'absolute', values) : values;
      const cellAreas = storage('cell-areas', 'float32', areas).view;
      const flags = addConditional(pass, 'above-threshold', threshold, tested);
      const qualifyingAreas = addConditional(pass, 'qualifying-area', threshold, tested, cellAreas);
      const readValues = addZoneMeasurements(pass, signal, owner, zoneCount, values);
      const readFlags = reduce('flags', flags, ['sum']);
      const readAreas = reduce('area', qualifyingAreas, ['sum']);
      // Count common valid input pairs independently to detect subtraction overflow masked as NaN.
      const readCommon =
        before &&
        reduce(
          'common-support',
          addConditional(pass, 'valid-pairs', threshold, after, before, before),
          ['validCount']
        );
      const readPopulation =
        populationValues &&
        addPopulation(
          pass,
          reduce,
          after,
          populationValues,
          threshold,
          useDensity ? cellAreas : undefined
        );
      return {overflow, uncertain, readValues, readFlags, readAreas, readCommon, readPopulation};
    },
    async ({overflow, uncertain, readValues, readFlags, readAreas, readCommon, readPopulation}) => {
      const [joinLoss, uncertainCount] = await Promise.all([
        readUint32Buffer(overflow.buffer, signal, 1),
        readUint32Buffer(uncertain.buffer, signal, 1)
      ]);
      checkZoneJoinStatus(joinLoss, uncertainCount, candidateCapacity);
      const [measures, above, area, common, populationMeasures] = await Promise.all([
        readValues(),
        readFlags(),
        readAreas(),
        readCommon?.(),
        readPopulation?.()
      ]);
      if (common?.validCount.some((count, row) => count !== measures.observed[row]))
        throw new Error('Raster change exceeds float32 range. Choose CPU or smaller values.');
      progress?.(1, 'Read WebGPU zone summaries');
      return assembleZones(
        input,
        zones,
        threshold,
        earlier || useDensity ? ZONAL_CONTRIBUTORS : ZONE_MEASUREMENT_CONTRIBUTORS,
        {
          assigned: measures.assigned,
          observed: measures.observed,
          mean: measures.mean,
          sum: measures.sum,
          minimum: measures.minimum,
          maximum: measures.maximum,
          above: above.sum,
          area: area.sum
        },
        Boolean(earlier),
        populationMeasures
      );
    }
  );
}
