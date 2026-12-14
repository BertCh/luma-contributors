// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {createTransientView, type GPUGraphDataView} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPUGeometryValidity,
  GPUSpatialPredicateJoin
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  type GPURasterArithmeticSettings
} from '@luma-contributors/analysis/raster-analysis';
import type {CommandPipelineContext} from '../../../core/command-graph';
import {getFeatureBounds, type MapFeature} from '../../../map/features';
import type {Coordinate} from '../../../map/projection';
import type {MapLayer} from '../../session';
import {getBand, cellCenter, type RasterGrid} from '../raster-grid';
import type {ToolInput, ToolRun, ToolValues} from '../types';
import {getTarget, requireOutputFields} from '../vector-common';
import {hasCrossingEdges} from '../vector-topology';
import {bindStorage, checkCapacity, checkOutputBudget} from './gv-8-graph';
import {checkStatusWord, packNumericColumn, packPolygonRings, readUint32Buffer} from './pack';

const MAXIMUM_PARTITION_PAIRS = 250_000;
const MAXIMUM_VERTICES = 40_000;
const MAXIMUM_ROWS = 10_000;
const TOPOLOGY_ISSUE =
  'WebGPU transfer requires single polygons without holes. Choose CPU for holes or multipart areas.';

export function checkTransferPartitions(sourceCount: number, targetCount: number) {
  checkCapacity(
    'Transfer validation',
    'partition candidate pairs',
    Math.max(sourceCount, targetCount) ** 2,
    MAXIMUM_PARTITION_PAIRS
  );
}

export function prepareTransfer(input: ToolRun, weighted: boolean) {
  const {layer, rows, values} = input;
  const target = getTarget(input, values);
  const rate = !weighted && values['mode'] === 'rate';
  const ledger = Boolean(values['ledger']) && !rate;
  requireOutputFields(
    ledger ? layer : target,
    ledger
      ? ['coverage', 'allocated', 'unallocated']
      : ['transferred', weighted ? 'sourceShares' : 'coverage']
  );
  const column = layer.columns.find(item => item.key === values['field']);
  if (!column) throw new Error('Choose a numeric source field.');
  const field = column.key;
  checkCapacity('Polygon transfer', 'source rows', rows.length, MAXIMUM_ROWS);
  checkCapacity('Polygon transfer', 'target rows', target.count, MAXIMUM_ROWS);
  if (!target.count) throw new Error('Choose at least one target zone.');
  const sourceValues = packNumericColumn(input, field);
  if (sourceValues.missing.some(Boolean) || (weighted && rows.some(row => column.values[row] < 0)))
    throw new Error(
      'Filter out missing source values. Density redistribution also needs nonnegative totals.'
    );
  return {target, field, rate, ledger, totals: sourceValues.values};
}

export function checkTransferOutputBudget(input: ToolRun, target: MapLayer, ledger: boolean) {
  if (ledger) {
    checkOutputBudget(input, input.rows.length, 3, input);
  } else {
    checkOutputBudget(input, target.count, 2, {layer: target});
  }
}

function getShell({geometry}: MapFeature) {
  if (geometry.type === 'Polygon' && geometry.coordinates.length === 1)
    return geometry.coordinates[0];
  if (
    geometry.type === 'MultiPolygon' &&
    geometry.coordinates.length === 1 &&
    geometry.coordinates[0].length === 1
  )
    return geometry.coordinates[0][0];
  throw new Error(TOPOLOGY_ISSUE);
}

/** Equal packed ordinates can erase an overlap even when no complete vertices coincide. */
function checkBoundaryPrecision(shells: readonly number[][][], packed: Float32Array) {
  const longitudes = new Map<number, number>();
  const latitudes = new Map<number, number>();
  let offset = 0;
  for (const shell of shells) {
    for (const [longitude, latitude] of shell) {
      const packedLongitude = packed[offset++];
      const packedLatitude = packed[offset++];
      const previousLongitude = longitudes.get(packedLongitude);
      const previousLatitude = latitudes.get(packedLatitude);
      if (
        (previousLongitude !== undefined && previousLongitude !== longitude) ||
        (previousLatitude !== undefined && previousLatitude !== latitude)
      )
        throw new Error(
          'Distinct transfer boundary coordinates coincide at float32 precision. Choose CPU.'
        );
      longitudes.set(packedLongitude, longitude);
      latitudes.set(packedLatitude, latitude);
    }
  }
}

export function packTransferPolygons(input: ToolInput, target: ToolInput, origin?: Coordinate) {
  checkTransferPartitions(input.rows.length, target.rows.length);
  let vertices = 0;
  function collectShells(partition: ToolInput) {
    return partition.rows.map(row => {
      const feature = partition.layer.features[row];
      const shell = getShell(feature);
      vertices += shell.length;
      checkCapacity('Polygon transfer', 'vertices', vertices, MAXIMUM_VERTICES);
      if (hasCrossingEdges(feature.geometry))
        throw new Error('Split edges that cross the date line before a planar operation.');
      return shell;
    });
  }
  const sourceShells = collectShells(input);
  const targetShells = collectShells(target);
  const originals = new Map<string, readonly number[]>();
  const sources = packPolygonRings(input, origin, originals);
  const targets = packPolygonRings(target, sources.origin, originals);
  checkBoundaryPrecision(sourceShells, sources.vertices);
  checkBoundaryPrecision(targetShells, targets.vertices);
  return {sources, targets, vertices};
}

export function bindPolygons(
  context: CommandPipelineContext,
  label: string,
  packed: ReturnType<typeof packPolygonRings>
) {
  return {
    kind: 'polygons' as const,
    positions: bindStorage(context, label + '-vertices', 'float32x2', packed.vertices).view,
    ringOffsets: bindStorage(context, label + '-rings', 'uint32', packed.ringOffsets).view,
    polygonOffsets: bindStorage(context, label + '-parts', 'uint32', packed.polygonOffsets).view,
    featureOffsets: bindStorage(context, label + '-features', 'uint32', packed.featureOffsets).view
  };
}

export function checkPartitionOnGpu(
  context: CommandPipelineContext,
  label: string,
  polygons: ReturnType<typeof bindPolygons>
) {
  const {graph} = context;
  const rows = polygons.featureOffsets.length - 1;
  const capacity = rows ** 2;
  const validity = bindStorage(context, label + '-validity', 'uint32', rows);
  const validityLoss = bindStorage(context, label + '-validity-loss', 'uint32', 1);
  graph.add(
    new GPUGeometryValidity({
      id: label + '-geometry-validity',
      polygons,
      ringClosure: 'explicit',
      intersectionCapacity: Math.max(1, polygons.positions.length * 2),
      output: {
        issueCode: createTransientView(graph, label + '-geometry-issues', 'uint32', rows),
        validity: validity.view,
        status: {overflow: validityLoss.view}
      }
    })
  );

  const overlaps = bindStorage(context, label + '-overlaps', 'uint32', 1);
  const overlapLoss = bindStorage(context, label + '-overlap-loss', 'uint32', 1);
  const candidateLoss = bindStorage(context, label + '-candidate-loss', 'uint32', 1);
  const uncertain = bindStorage(context, label + '-overlap-uncertain', 'uint32', 1);
  if (rows > 1) {
    graph.add(
      new GPUSpatialPredicateJoin({
        id: label + '-partition-overlap',
        left: polygons,
        right: polygons,
        predicate: 'relate',
        pattern: '2********',
        excludeSameRow: true,
        candidateCapacity: capacity,
        output: {
          pairs: {
            leftRows: createTransientView(graph, label + '-overlap-left', 'uint32', capacity),
            rightRows: createTransientView(graph, label + '-overlap-right', 'uint32', capacity),
            status: {
              count: overlaps.view,
              overflow: overlapLoss.view,
              candidateOverflow: candidateLoss.view
            }
          },
          status: {uncertainCount: uncertain.view}
        }
      })
    );
  }

  return async (signal: AbortSignal, layerName: string) => {
    checkStatusWord(
      await readUint32Buffer(validityLoss.buffer, signal, 1),
      layerName + ' geometry validity capacity'
    );
    const flags = await readUint32Buffer(validity.buffer, signal, rows);
    if (flags.some(flag => !flag))
      throw new Error(
        'Invalid geometry in ' + layerName + '. Run Check validity and repair the layer first.'
      );
    if (rows > 1) {
      checkStatusWord(
        await readUint32Buffer(candidateLoss.buffer, signal, 1),
        layerName + ' overlap candidate capacity'
      );
      checkStatusWord(
        await readUint32Buffer(overlapLoss.buffer, signal, 1),
        layerName + ' overlap pair capacity'
      );
      checkStatusWord(
        await readUint32Buffer(uncertain.buffer, signal, 1),
        layerName + ' uncertain overlap classification'
      );
      const [count] = await readUint32Buffer(overlaps.buffer, signal, 1);
      if (count)
        throw new Error(
          `Overlapping areas in ${layerName}. Use non-overlapping zones for transfers.`
        );
    }
  };
}

/** On an equal-angle grid the spherical areas differ only by cos(latitude). */
export function packRowAreas(grid: GPURasterMetadata, north: number, values?: Float64Array) {
  return Float32Array.from({length: grid.width * grid.height}, (_, cell) => {
    const latitude = north + (Math.floor(cell / grid.width) + 0.5) * grid.affine[4];
    const value = values ? values[cell] : 1;
    const weight = Math.fround(value * Math.cos((latitude * Math.PI) / 180));
    if (!(Number.isFinite(value) && value >= 0 && Number.isFinite(weight) && weight >= 0))
      throw new Error(
        'WebGPU requires a finite, nonnegative density in every grid cell. Choose CPU for gaps outside the source areas.'
      );
    if (value > 0 && weight === 0)
      throw new Error('Density is below the WebGPU float32 range. Choose CPU.');
    return weight;
  });
}

function getDensityValues(
  input: ToolInput & {values: ToolValues},
  grid: RasterGrid,
  layer: ToolInput['layer']
) {
  const {
    origin: [west, north],
    spacing,
    width,
    height
  } = grid;
  const east = west + width * spacing[0];
  const south = north - height * spacing[1];
  const [sourceWest, sourceSouth, sourceEast, sourceNorth] = getFeatureBounds(
    input.rows.map(row => input.layer.features[row])
  );
  // Reconstruction involves subtraction, scaling the spacing, and adding it back to the origin.
  // Allow a handful of binary64 rounding steps at the scale of each axis, far below a cell.
  const longitudeTolerance = Math.min(
    spacing[0] / 1024,
    8 * Number.EPSILON * Math.max(Math.abs(west), Math.abs(east), width * spacing[0])
  );
  const latitudeTolerance = Math.min(
    spacing[1] / 1024,
    8 * Number.EPSILON * Math.max(Math.abs(south), Math.abs(north), height * spacing[1])
  );
  if (
    west - sourceWest > longitudeTolerance ||
    sourceEast - east > longitudeTolerance ||
    south - sourceSouth > latitudeTolerance ||
    sourceNorth - north > latitudeTolerance
  )
    throw new Error(
      'WebGPU density redistribution requires source areas inside the density grid. Choose CPU for partial grid coverage.'
    );
  return getBand(layer, grid, input.values['density']);
}

export function packDensity(
  input: ToolInput & {values: ToolValues},
  grid: RasterGrid,
  layer: ToolInput['layer']
) {
  const {
    origin: [west, north],
    spacing,
    width,
    height
  } = grid;
  const values = getDensityValues(input, grid, layer);
  const metadata: GPURasterMetadata = {
    width,
    height,
    affine: [spacing[0], 0, 0, 0, -spacing[1], 0],
    pixelInterpretation: 'area'
  };
  const density = packRowAreas(metadata, north, values);
  const positions = new Float32Array(width * height * 2);
  for (let cell = 0; cell < width * height; cell++) {
    const [longitude, latitude] = cellCenter(grid, cell);
    positions[cell * 2] = longitude - west;
    positions[cell * 2 + 1] = latitude - north;
  }
  return {metadata, positions, density};
}

export function addArithmetic(
  context: CommandPipelineContext,
  id: string,
  first: GPUGraphDataView<'float32'>,
  settings: GPURasterArithmeticSettings,
  second?: GPUGraphDataView<'float32'>
) {
  const output = bindStorage(context, id + '-values', 'float32', first.length);
  context.graph.add(
    new GPURasterArithmetic({
      id,
      cellCount: first.length,
      a: first,
      b: second,
      parameters: bindStorage(
        context,
        id + '-settings',
        'float32',
        getGPURasterArithmeticParameterValues(settings)
      ).view,
      output: {values: output.view}
    })
  );
  return output;
}

export function addResidualSum(
  context: CommandPipelineContext,
  input: GPUGraphDataView<'float32'>
) {
  const sum = bindStorage(context, 'total-unallocated', 'float32', 1);
  context.graph.add(
    new GPUReduction({id: 'sum-unallocated', input, output: sum.view, operation: 'sum'})
  );
  return sum;
}

export function getResultValue(value: number) {
  if (!Number.isFinite(value))
    throw new RangeError('A transfer result exceeds the float32 range. Choose CPU.');
  return value;
}

export function readZeroStatus(status: {buffer: Buffer}, signal: AbortSignal, name: string) {
  return readUint32Buffer(status.buffer, signal, 1).then(word => checkStatusWord(word, name));
}
