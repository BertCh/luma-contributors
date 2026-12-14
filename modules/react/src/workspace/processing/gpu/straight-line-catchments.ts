// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUGroupStatisticsMaximumGroupCount,
  GPUGroupStatistics
} from '@luma-contributors/analysis/dataframe-analysis';
import {addStraightLineCatchmentsRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION,
  getGPUDistanceFieldParameterValues,
  getGPURasterZonalStatisticsMaximumSortedZoneCapacity
} from '@luma-contributors/analysis/raster-analysis';
import {cellIndex, collectObservations, createPointGrid, gridResult} from '../points-grid';
import type {ToolImplementation, ToolRun} from '../types';
import {getTarget, requireOutputFields} from '../vector-common';
import {
  bindStorage,
  checkCapacity,
  checkMemory,
  checkOutputBudget,
  createExecutionPreflight,
  getAllRows,
  type PreflightInput,
  requireGpu,
  runGraph
} from './gv-8-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {checkStatusWord, packRegularGrid, readFloat32Buffer, readUint32Buffer} from './pack';

const OPERATION = 'Straight-line catchments';
const CONTRIBUTORS = [
  'GPUGroupStatistics',
  'addStraightLineCatchmentsRecipe',
  'GPUDistanceField',
  'GPURasterZonalStatistics'
] as const;
const FACILITY_FIELDS = ['facilityNumber', 'allocatedCells', 'occupiedCells', 'occupiedMean'];
const LOCATION_LIMIT = 100_000;

function prepareCatchments(input: PreflightInput) {
  if (!input.rows.length) throw new Error('Select at least one facility.');
  if (!input.values['surface']) requireOutputFields(input.layer, FACILITY_FIELDS);
  const target = getTarget(input, input.values);
  const column = target.columns.find(item => item.key === input.values['field']);
  if (input.values['field'] && !column) throw new Error('Choose a numeric observation field.');
  checkCapacity(OPERATION, 'facility rows', input.rows.length, LOCATION_LIMIT);
  checkCapacity(OPERATION, 'demand rows', target.count, LOCATION_LIMIT);
  const facilities = collectObservations(input.layer, input.rows).observations;
  const observations = collectObservations(target, getAllRows(input, target).rows).observations;
  const grid = createPointGrid(
    [...facilities, ...observations],
    Number(input.values['resolution'])
  );
  const {width, height, spacing} = packRegularGrid(grid);
  checkCapacity(
    OPERATION,
    'cells per axis',
    Math.max(width, height),
    GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION
  );
  checkCapacity(OPERATION, 'grid cells', grid.size, 96 ** 2);
  checkCatchmentStorage(input.device, grid.size, facilities.length, observations.length);
  const [, south, , north] = grid.bounds;
  const middleLatitude = (south + north) / 2;
  const horizontal = spacing[0] * Math.cos((middleLatitude * Math.PI) / 180);
  const vertical = spacing[1];
  const scale = Math.max(horizontal, vertical);
  const stepX = Math.fround(horizontal / scale);
  const stepY = Math.fround(vertical / scale);
  if (!(Math.fround(stepX ** 2) > 0 && Math.fround(stepY ** 2) > 0))
    throw new Error('Catchment grid spacing exceeds float32 distance precision. Choose CPU.');
  const metadata: GPURasterMetadata = {
    width,
    height,
    affine: [stepX, 0, 0, 0, stepY, 0],
    pixelInterpretation: 'area'
  };
  // Pack facility cell centers. Dense IDs follow the selection order, including multipart rows.
  const denseRows = new Map(input.rows.map((row, index) => [row, index]));
  const seedIds = new Uint32Array(facilities.length);
  const seedPositions = new Float32Array(facilities.length * 2);
  for (const [index, {point, row}] of facilities.entries()) {
    const cell = cellIndex(grid, point);
    seedIds[index] = denseRows.get(row)!;
    seedPositions[2 * index] = ((cell % width) + 0.5) * stepX;
    seedPositions[2 * index + 1] = (Math.floor(cell / width) + 0.5) * stepY;
  }
  const keys = Uint32Array.from(observations, ({point}) => cellIndex(grid, point));
  const samples = Float32Array.from(observations, ({row}) => {
    const value = column ? column.values[row] : 1;
    if (!Number.isFinite(value)) return NaN;
    if (!Number.isFinite(Math.fround(value)))
      throw new RangeError('Demand value exceeds the float32 range. Choose CPU.');
    return value;
  });
  return {grid, metadata, seedIds, seedPositions, keys, samples, target, field: column?.key};
}

const preflight = createExecutionPreflight(prepareCatchments);

export function packCatchments(input: ToolRun) {
  const packed = preflight.take(input);
  if (input.values['surface']) {
    // gridResult adds the cell name to the four service-grid fields.
    checkOutputBudget(input, packed.grid.size, 5);
  } else {
    checkOutputBudget(input, input.rows.length, FACILITY_FIELDS.length, input);
  }
  return packed;
}

type PackedCatchments = ReturnType<typeof packCatchments>;

type CatchmentColumns =
  | {owners: Uint32Array; counts: Uint32Array; means: Float32Array}
  | {allocated: Uint32Array; occupied: Uint32Array; means: Float32Array};

export function assembleCatchments(
  input: ToolRun,
  packed: PackedCatchments,
  columns: CatchmentColumns
) {
  const {layer, rows} = input;
  const {grid, target, field} = packed;
  const provenance = 'WebGPU (' + CONTRIBUTORS.join(', ') + ')';
  const details = `${layer.name} × ${target.name} · local planar distance to facility cells · ${field ?? 'unit observations'}`;
  function meanAt(index: number, count: number) {
    if (!count) return null;
    const value = columns.means[index];
    if (!Number.isFinite(value))
      throw new RangeError('A catchment mean exceeds float32 range. Choose CPU.');
    return value;
  }
  if ('owners' in columns) {
    return gridResult(
      grid,
      input,
      'Service areas',
      'facilityNumber',
      details + ' · ' + provenance,
      index => {
        const row = rows[columns.owners[index]];
        if (row === undefined) throw new Error('WebGPU returned an unallocated catchment cell.');
        const count = columns.counts[index];
        return {
          facilityNumber: row + 1,
          facility: layer.labels[row],
          observationCount: count,
          cellMean: meanAt(index, count)
        };
      },
      false,
      ['cellMean']
    );
  }
  return {
    name: 'Service by facility · ' + target.name,
    source:
      details +
      ` · ${grid.width} × ${grid.height} cells · mean weights occupied cells equally · ` +
      provenance,
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      const occupiedCells = columns.occupied[index];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          facilityNumber: row + 1,
          allocatedCells: columns.allocated[index],
          occupiedCells,
          occupiedMean: meanAt(index, occupiedCells)
        }
      };
    }),
    style: {field: 'allocatedCells'},
    summary: getPreservedFieldSummary(layer, ['occupiedMean'])
  };
}

function checkCatchmentStorage(
  device: Device | undefined,
  cells: number,
  facilities: number,
  observations: number
) {
  if (device?.type === 'webgpu') {
    checkCapacity(
      OPERATION,
      'demand groups',
      cells,
      getGPUGroupStatisticsMaximumGroupCount(device)
    );
    checkCapacity(
      OPERATION,
      'facility slots',
      facilities,
      getGPURasterZonalStatisticsMaximumSortedZoneCapacity(device)
    );
  }
  checkMemory(
    device,
    OPERATION,
    Math.max(observations * 16, cells * 32, facilities * 32),
    observations * 128 + (cells + facilities) * 512
  );
}

async function computeCatchments(input: ToolRun, device: Device, packed: PackedCatchments) {
  const {grid, metadata, seedIds, seedPositions, keys, samples} = packed;
  const {size} = grid;
  const {signal} = input;
  const surface = Boolean(input.values['surface']);
  checkCatchmentStorage(device, size, seedIds.length, samples.length);
  input.progress?.(0.35, 'Allocating facilities and summarizing demand on WebGPU');
  return runGraph(
    input,
    device,
    'workspace-straight-line-catchments',
    context => {
      const {graph} = context;
      const storage = <Format extends 'uint32' | 'float32' | 'float32x2'>(
        id: string,
        format: Format,
        source: number | Uint32Array | Float32Array
      ) => bindStorage(context, id, format, source);
      const cellMean = storage('demand-cell-means', 'float32', size);
      const cellCount = storage('demand-cell-counts', 'uint32', size);
      const groupLoss = storage('demand-group-loss', 'uint32', 1);
      const groupRequired = storage('demand-group-required-count', 'uint32', 1);
      graph.add(
        new GPUGroupStatistics({
          keys: storage('demand-cell-keys', 'uint32', keys).view,
          keyCount: size,
          scaleMode: 'per-group',
          columns: [
            {
              values: storage('demand-samples', 'float32', samples).view,
              statistics: ['count', 'mean'],
              output: {validCount: cellCount.view, mean: cellMean.view}
            }
          ],
          output: {
            keys: createTransientView(graph, 'demand-group-keys', 'uint32', size),
            rowCount: createTransientView(graph, 'demand-group-row-counts', 'uint32', size),
            status: {
              count: createTransientView(graph, 'demand-group-count', 'uint32', 1),
              requiredCount: groupRequired.view,
              overflow: groupLoss.view
            }
          }
        })
      );
      const owners = storage('facility-owners', 'uint32', size);
      const allocated = storage('allocated-cell-counts', 'uint32', seedIds.length);
      const occupied = storage('occupied-cell-counts', 'uint32', seedIds.length);
      const facilityMean = storage('occupied-cell-means', 'float32', seedIds.length);
      const catchmentLoss = storage('catchment-loss', 'uint32', 1);
      addStraightLineCatchmentsRecipe(graph, {
        grid: metadata,
        mode: 'exact',
        parameters: storage(
          'distance-settings',
          'float32',
          getGPUDistanceFieldParameterValues({}, metadata)
        ).view,
        facilities: {
          kind: 'points',
          positions: storage('facility-positions', 'float32x2', seedPositions).view,
          sourceIds: storage('facility-ids', 'uint32', seedIds).view
        },
        values: cellMean.view,
        output: {
          allocation: owners.view,
          statistics: {
            cellCount: allocated.view,
            validCount: occupied.view,
            mean: facilityMean.view
          },
          status: {overflow: catchmentLoss.view}
        }
      });
      return {
        cellMean,
        cellCount,
        owners,
        allocated,
        occupied,
        facilityMean,
        groupLoss,
        groupRequired,
        catchmentLoss
      };
    },
    async columns => {
      checkStatusWord(
        await readUint32Buffer(columns.groupLoss.buffer, signal, 1),
        'GPUGroupStatistics group capacity'
      );
      const [required] = await readUint32Buffer(columns.groupRequired.buffer, signal, 1);
      if (required !== size) throw new Error('WebGPU demand groups do not match the grid size.');
      checkStatusWord(
        await readUint32Buffer(columns.catchmentLoss.buffer, signal, 1),
        'GPURasterZonalStatistics zone capacity'
      );
      input.progress?.(0.85, 'Reading catchment results');
      if (surface) {
        const [owners, counts, means] = await Promise.all([
          readUint32Buffer(columns.owners.buffer, signal, size),
          readUint32Buffer(columns.cellCount.buffer, signal, size),
          readFloat32Buffer(columns.cellMean.buffer, signal, size)
        ]);
        return {owners, counts, means};
      }
      const [allocated, occupied, means] = await Promise.all([
        readUint32Buffer(columns.allocated.buffer, signal, input.rows.length),
        readUint32Buffer(columns.occupied.buffer, signal, input.rows.length),
        readFloat32Buffer(columns.facilityMean.buffer, signal, input.rows.length)
      ]);
      if (allocated.reduce((total, count) => total + count, 0) !== size)
        throw new Error('WebGPU returned an incomplete catchment allocation.');
      return {allocated, occupied, means};
    }
  );
}

const straightLineCatchments: ToolImplementation = {
  contributors: CONTRIBUTORS,
  supports: preflight.supports,
  difference:
    'With unequal cell sizes, nearly equal distances can give a cell to a different facility after float32 rounding. Demand and occupied-cell means use float32.',
  async run(input) {
    const device = requireGpu(input, OPERATION);
    input.progress?.(0, 'Packing facilities and demand');
    const packed = packCatchments(input);
    const columns = await computeCatchments(input, device, packed);
    const result = assembleCatchments(input, packed, columns);
    input.progress?.(1, 'Catchments ready');
    return result;
  }
};

export default straightLineCatchments;
