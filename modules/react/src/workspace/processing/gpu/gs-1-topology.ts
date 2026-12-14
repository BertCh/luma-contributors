// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUContiguityWeights,
  GPUSpatialLag,
  type GPUSpatialWeights
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {readScalars} from '../../../statistics/commands';
import {getCriterion} from '../statistics-input';
import type {ToolRun} from '../types';
import {bind, type ColumnGraph} from './column-graph';
import type {estimateContiguity} from './gs-1-admission';
import {checkStatusWord, packNumericColumn, packPolygonRings, readFloat32Buffer} from './pack';

type StatusCheck = readonly [buffer: Buffer, operation: string];

export function allocateAreaWeights(
  context: ColumnGraph,
  rows: number,
  capacity: number,
  id: string
) {
  const {graph, storage} = context;
  const offsets = storage(id + '-offsets', rows + 1);
  const neighbors = storage(id + '-neighbors', capacity);
  const overflow = storage(id + '-overflow', 1);
  const candidateOverflow = storage(id + '-candidate-overflow', 1);
  return {
    offsets,
    neighbors,
    checks: [
      [overflow, id + ' ' + capacity + '-edge output capacity'],
      [candidateOverflow, id + ' candidate capacity']
    ] as const satisfies readonly StatusCheck[],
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

export function addContiguity(
  input: ToolRun,
  context: ColumnGraph,
  {edgeCapacity, pairCapacity}: ReturnType<typeof estimateContiguity>
) {
  const {graph, storage} = context;
  let polygons: ReturnType<typeof packPolygonRings>;
  try {
    polygons = packPolygonRings(input);
  } catch (error) {
    if (error instanceof Error)
      throw new Error(error.message + ' Choose the CPU engine or a smaller extent.', {
        cause: error
      });
    throw error;
  }
  const {vertices, ringOffsets, polygonOffsets, featureOffsets} = polygons;
  const neighborhood = allocateAreaWeights(context, input.rows.length, edgeCapacity, 'adjacency');
  const contributor = new GPUContiguityWeights({
    criterion: getCriterion(input.values),
    snapTolerance: 0,
    pairCapacity,
    polygons: {
      kind: 'polygons',
      positions: bind(graph, storage('vertices', vertices), 'float32x2'),
      ringOffsets: bind(graph, storage('rings', ringOffsets), 'uint32'),
      polygonOffsets: bind(graph, storage('polygons', polygonOffsets), 'uint32'),
      featureOffsets: bind(graph, storage('features', featureOffsets), 'uint32')
    },
    output: neighborhood.output
  });
  graph.add(contributor);
  const [edgeCheck, [pairStatus]] = neighborhood.checks;
  return {
    ...neighborhood,
    weights: contributor.outputWeights,
    checks: [edgeCheck, [pairStatus, 'adjacency ' + pairCapacity + '-pair capacity']] as const
  };
}

export function bindAreaObservations(input: ToolRun, {graph, storage}: ColumnGraph) {
  const column = packNumericColumn(input, input.values['field']);
  return {
    values: bind(graph, storage('measurements', column.values), 'float32'),
    mask: bind(
      graph,
      storage(
        'present',
        Uint32Array.from(column.missing, missing => 1 - missing)
      ),
      'uint32'
    )
  };
}

export function addAreaLag(
  {graph, storage}: ColumnGraph,
  weights: GPUSpatialWeights,
  {values, mask}: ReturnType<typeof bindAreaObservations>
) {
  const rowCount = values.length;
  const means = storage('means', rowCount);
  const eligibility = storage('lag-eligibility', rowCount);
  const overflow = storage('lag-overflow', 1);
  const candidateOverflow = storage('lag-candidate-overflow', 1);
  const output = bind(graph, means, 'float32');
  graph.add(
    new GPUSpatialLag({
      weights,
      values,
      mask,
      normalize: true,
      output,
      status: {
        overflow: bind(graph, overflow, 'uint32'),
        candidateOverflow: bind(graph, candidateOverflow, 'uint32')
      }
    })
  );
  // A lag of ones distinguishes a genuine zero mean from an island or masked row.
  graph.add(
    new GPUSpatialLag({
      id: 'spatial-lag-eligibility',
      weights,
      values: bind(graph, storage('ones', new Float32Array(rowCount).fill(1)), 'float32'),
      mask,
      normalize: true,
      output: bind(graph, eligibility, 'float32')
    })
  );
  return {
    output,
    checks: [
      [overflow, 'spatial lag edge capacity'],
      [candidateOverflow, 'spatial lag candidate capacity']
    ] as const satisfies readonly StatusCheck[],
    async read(signal: AbortSignal) {
      return Promise.all([
        readFloat32Buffer(means, signal, rowCount),
        readFloat32Buffer(eligibility, signal, rowCount)
      ]);
    }
  };
}

export async function checkAreaStatuses(
  {signal}: ToolRun,
  device: Device,
  checks: readonly StatusCheck[]
) {
  signal.throwIfAborted();
  const words = await readScalars(
    device,
    checks.map(([buffer]) => buffer),
    0
  );
  signal.throwIfAborted();
  checks.forEach(([, operation], index) => {
    checkStatusWord(words.getUint32(index * 4, true), operation);
  });
}
