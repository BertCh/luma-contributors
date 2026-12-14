// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {
  getGPUNeighborSearchParameterValues,
  GPUNeighborSearch,
  GPUSpatialLag,
  type GPUSpatialWeights
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {readScalars} from '../../../statistics/commands';
import {getFeatureCenter} from '../../../map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../../../map/projection';
import type {ToolRun} from '../types';
import {
  bind,
  checkColumnField,
  type ColumnGraph,
  getColumnCapacityIssue,
  publishColumn,
  requireColumnDevice,
  runColumnGraph
} from './column-graph';
import {checkStatusWord, packNumericColumn, readFloat32Buffer, readUint32Buffer} from './pack';

const MAXIMUM_EDGES = 1_000_000;
const MAXIMUM_ROWS = 50_000;
const MINIMUM_RADIUS_METERS = 17;
const RADIUS_ISSUE =
  'WebGPU spatial lag requires a finite float32 radius of at least 17 m. Choose the CPU engine.';

type LagAdmission = Pick<ToolRun, 'values'> & Partial<Pick<ToolRun, 'rows' | 'device'>>;

function getDistanceLagRadiusIssue({values}: Pick<ToolRun, 'values'>) {
  const radius = Math.fround(Number(values['meters']));
  return radius >= MINIMUM_RADIUS_METERS && Number.isFinite(radius) ? undefined : RADIUS_ISSUE;
}

function planDistanceLag(count: number) {
  const capacity = Math.max(1, Math.min(MAXIMUM_EDGES, count * (count - 1)));
  const gridHeight = Math.min(512, Math.ceil(Math.sqrt(count)));
  const gridCells = 2 * gridHeight * gridHeight;
  return {
    capacity,
    gridHeight,
    largestBinding: Math.max(capacity * 4, count * 12, (gridCells + 1) * 4),
    estimatedBytes: capacity * 32 + count * 128 + gridCells * 24
  };
}

export function getDistanceLagIssue(
  input: LagAdmission,
  plan = input.rows && planDistanceLag(input.rows.length)
) {
  const radiusIssue = getDistanceLagRadiusIssue(input);
  if (radiusIssue || !input.rows || !plan) return radiusIssue;
  return getColumnCapacityIssue(
    input.device,
    'Distance-band spatial lag',
    input.rows.length,
    MAXIMUM_ROWS,
    plan.largestBinding,
    plan.estimatedBytes
  );
}

export function supportsDistanceLag(input: LagAdmission) {
  return !getDistanceLagIssue(input);
}

export function packLagObservations(input: ToolRun) {
  let column: ReturnType<typeof packNumericColumn>;
  try {
    column = packNumericColumn(input, input.values['field']);
  } catch (error) {
    if (error instanceof Error)
      throw new Error(error.message + ' Choose the CPU engine.', {cause: error});
    throw error;
  }
  const values = new Float32Array(input.rows.length * 2);
  const mask = new Uint32Array(input.rows.length);
  // The mean of a constant one distinguishes genuine zero means from isolates.
  // Both columns use the same mask, including at the focal feature.
  for (const [index, value] of column.values.entries()) {
    if (column.missing[index]) continue;
    values[2 * index] = value;
    values[2 * index + 1] = 1;
    mask[index] = 1;
  }
  return {values, mask};
}

function allocateNeighborhood(
  {graph, storage}: ColumnGraph,
  count: number,
  capacity: number,
  id: string
) {
  const offsets = storage(id + '-offsets', count + 1);
  const neighbors = storage(id + '-neighbors', capacity);
  const overflow = storage(id + '-overflow', 1);
  const candidateOverflow = storage(id + '-candidate-overflow', 1);
  return {
    offsets,
    neighbors,
    overflow,
    candidateOverflow,
    output: {
      offsets: bind(graph, offsets, 'uint32'),
      neighbors: bind(graph, neighbors, 'uint32'),
      weights: createTransientView(graph, id + '-weights', 'float32', capacity),
      status: {
        overflow: bind(graph, overflow, 'uint32'),
        candidateOverflow: bind(graph, candidateOverflow, 'uint32')
      }
    }
  };
}

async function calculateLag(
  input: ToolRun,
  {graph, storage, submit}: ColumnGraph,
  weights: GPUSpatialWeights,
  neighborhood: ReturnType<typeof allocateNeighborhood>,
  invalidCenters: ReturnType<ColumnGraph['storage']>
) {
  const {rows, signal} = input;
  const {values, mask} = packLagObservations(input);
  const result = storage('means', values.length);
  const lagOverflow = storage('lag-overflow', 1);
  const lagCandidateOverflow = storage('lag-candidate-overflow', 1);
  graph.add(
    new GPUSpatialLag({
      values: bind(graph, storage('observations', values), 'float32'),
      columnCount: 2,
      mask: bind(graph, storage('mask', mask), 'uint32'),
      weights,
      normalize: true,
      output: bind(graph, result, 'float32'),
      status: {
        overflow: bind(graph, lagOverflow, 'uint32'),
        candidateOverflow: bind(graph, lagCandidateOverflow, 'uint32')
      }
    })
  );
  await submit();
  signal.throwIfAborted();

  // The map publishes CSR links alongside means. Only map them after the
  // whole graph has finished and every capacity certificate is available.
  const flags = [
    neighborhood.overflow,
    neighborhood.candidateOverflow,
    lagOverflow,
    lagCandidateOverflow
  ];
  const capacityWords = flags.length;
  flags.push(invalidCenters);
  const status = await readScalars(graph.device, flags, 0);
  signal.throwIfAborted();
  for (let index = 0; index < capacityWords; index++) {
    checkStatusWord(
      status.getUint32(index * 4, true),
      'WebGPU neighborhood edge or candidate capacity'
    );
  }
  if (status.getUint32(capacityWords * 4, true))
    throw new Error('Some feature centers are outside the geographic bounds.');

  const [offsets, output] = await Promise.all([
    readUint32Buffer(neighborhood.offsets, signal, rows.length + 1),
    readFloat32Buffer(result, signal, values.length)
  ]);
  const neighbors = await readUint32Buffer(neighborhood.neighbors, signal, offsets[rows.length]);
  const mean = Float32Array.from(rows, (_, index) =>
    output[2 * index + 1] > 0 ? output[2 * index] : NaN
  );
  return {mean, spatialWeights: {offsets, neighbors}};
}

export function requireDistanceLagRadius(input: Pick<ToolRun, 'values'>) {
  const issue = getDistanceLagRadiusIssue(input);
  if (issue) throw new Error(issue);
}

export async function runDistanceLag(input: ToolRun) {
  requireColumnDevice(input);
  const {layer, rows, values} = input;
  const count = rows.length;
  if (!count) throw new Error('Select at least one feature.');
  const plan = planDistanceLag(count);
  const issue = getDistanceLagIssue(input, plan);
  if (issue) throw new Error(issue);
  checkColumnField(input, 'lag');
  const {capacity, gridHeight} = plan;
  return runColumnGraph(input, 'atlas-distance-lag', async context => {
    const {graph, storage} = context;
    const positions = new Float32Array(count * 2);
    for (const [index, row] of rows.entries())
      positions.set(getFeatureCenter(layer.features[row]), index * 2);
    const spatialContext = {
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters',
      sphereRadius: EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI)
    } as const;
    const parameters = getGPUNeighborSearchParameterValues({
      mode: 'radius',
      spatialContext,
      searchRadius: Math.fround(Number(values['meters'])),
      bounds: [-180, -90, 180, 90],
      weightType: 'binary',
      rowStandardize: false
    });
    const neighborhood = allocateNeighborhood(context, count, capacity, 'band');
    const invalidCenters = storage('invalid-centers', 1);
    const search = new GPUNeighborSearch({
      mode: 'radius',
      spatialContext,
      weightTransform: 'binary',
      gridSize: [2 * gridHeight, gridHeight],
      positions: bind(graph, storage('centers', positions), 'float32x2'),
      parameters: bind(graph, storage('parameters', parameters), 'float32'),
      output: {
        ...neighborhood.output,
        status: {
          ...neighborhood.output.status,
          invalidCount: bind(graph, invalidCenters, 'uint32')
        }
      }
    });
    graph.add(search);
    const {mean, spatialWeights} = await calculateLag(
      input,
      context,
      search.outputWeights,
      neighborhood,
      invalidCenters
    );
    if (!mean.some(Number.isFinite))
      throw new Error('No finite neighbor pairs. Increase the radius or change the filter.');
    return publishColumn(input, 'lag', mean, spatialWeights);
  });
}

export async function runContiguityLag(input: ToolRun) {
  const {default: contiguityLag} = await import('./contiguity-lag');
  return contiguityLag.run(input);
}
