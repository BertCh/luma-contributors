// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPUComputationKeySpace} from '@luma-contributors/analysis/computation-record';
import type {GPUSpatialWeights} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {destroyLensResources} from '../../../lens-view-snapshot';
import {
  createSpatialRecordingGraph,
  describeSpatialScenario,
  runSpatialScenario,
  uploadSpatialView,
  type SpatialCaptureTag,
  type SpatialScenarioRun
} from '../spatial-scenario-utils';
import {runExample} from './chunked-spatial-weights-algebra.example';
import {
  CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_DATASET,
  CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID
} from './chunked-spatial-weights-algebra.lens';
import {CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_OPERATOR} from './operator';

// Row 1 is masked, row 2 is an unmasked island, and surviving edges cross the chunk boundary
// in both directions. Null denotes absence. Row 0 has a stored zero-weight edge to row 4.
export const MATRIX = [
  [null, 1.25, null, 2.5, 0],
  [3.25, null, null, null, 4.5],
  [null, null, null, null, null],
  [4.75, 5.25, null, null, 6.5],
  [null, 7.75, null, 8.25, null]
] as const;
export const MASK = [2, 0, 3, 1, 4] as const;
const CHUNK_RANGES = [
  {rowStart: 0, rowCount: 2},
  {rowStart: 2, rowCount: 3}
] as const;

type RowRange = {rowStart: number; rowCount: number};

export async function buildChunkedSpatialWeightsAlgebraLens(
  device: Device,
  secondChunkCapacity?: number
) {
  const id = CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID;
  const graph = createSpatialRecordingGraph(device, id);
  const uploads: {destroy(): void}[] = [];
  const upload = <Format extends 'float32' | 'uint32'>(
    name: string,
    data: Uint32Array | Float32Array,
    format: Format
  ) => {
    const resource = uploadSpatialView(graph, name, data, format);
    uploads.push(resource);
    return resource.view;
  };
  const rowCount = MATRIX.length;
  const views: Record<string, GraphDataView> = {};
  const tags: Record<string, SpatialCaptureTag> = {};
  const csrSlotCaptures: Record<string, readonly string[]> = {};
  const keySpaces: GPUComputationKeySpace[] = [
    {id: 'row', label: 'Global matrix row', size: rowCount, indexSpace: '1d'},
    {id: 'status', label: 'Status word', size: 1, indexSpace: '1d'}
  ];
  const capture = (
    name: string,
    view: GraphDataView,
    role: 'input' | 'output',
    keySpace: string,
    meaning: string
  ) => {
    views[name] = view;
    tags[name] = {role, keySpace, meaning};
  };
  const createInput = (name: string, range: RowRange): GPUSpatialWeights => {
    const offsets = [0];
    const neighbors: number[] = [];
    const weights: number[] = [];
    for (const row of MATRIX.slice(range.rowStart, range.rowStart + range.rowCount)) {
      row.forEach((weight, neighbor) => {
        if (weight === null) return;
        neighbors.push(neighbor);
        weights.push(weight);
      });
      offsets.push(neighbors.length);
    }
    return {
      offsets: upload(`${name}SourceOffsets`, Uint32Array.from(offsets), 'uint32'),
      neighbors: upload(`${name}SourceNeighbors`, Uint32Array.from(neighbors), 'uint32'),
      weights: upload(`${name}SourceWeights`, Float32Array.from(weights), 'float32')
    };
  };
  const createOutput = (name: string, range: RowRange, capacity: number) => ({
    offsets: createTransientView(graph, `${name}Offsets`, 'uint32', range.rowCount + 1),
    neighbors: createTransientView(graph, `${name}Neighbors`, 'uint32', capacity),
    weights: createTransientView(graph, `${name}Weights`, 'float32', capacity),
    status: {
      overflow: createTransientView(graph, `${name}Overflow`, 'uint32', 1),
      requiredCount: createTransientView(graph, `${name}RequiredCount`, 'uint32', 1)
    }
  });
  const createCsrPair = (name: string, range: RowRange, outputCapacity?: number) => {
    const source = createInput(name, range);
    const output = createOutput(name, range, outputCapacity ?? source.neighbors.length);
    const endRow = range.rowStart + range.rowCount;
    const offsetSpace = `${name}-offset`;
    keySpaces.push({
      id: offsetSpace,
      label: `CSR boundaries for global rows ${range.rowStart}–${endRow - 1}, plus sentinel`,
      size: range.rowCount + 1,
      indexSpace: '1d'
    });
    for (const [role, weights] of [
      ['input', source],
      ['output', output]
    ] as const) {
      const prefix = role === 'input' ? `${name}Source` : name;
      const slotSpace = `${prefix}-slot`;
      keySpaces.push({id: slotSpace, label: `Stored edge slots in ${prefix}`, indexSpace: '1d'});
      capture(`${prefix}Offsets`, weights.offsets, role, offsetSpace, 'Local CSR row offsets');
      capture(`${prefix}Neighbors`, weights.neighbors, role, slotSpace, 'Global neighbor row IDs');
      capture(`${prefix}Weights`, weights.weights, role, slotSpace, 'Weights in CSR slot order');
      csrSlotCaptures[`${prefix}Offsets`] = [`${prefix}Neighbors`, `${prefix}Weights`];
    }
    capture(`${name}Overflow`, output.status.overflow, 'output', 'status', 'CSR capacity loss');
    capture(
      `${name}RequiredCount`,
      output.status.requiredCount,
      'output',
      'status',
      'Required edge slots'
    );
    return {range, source, output};
  };
  const destroy = () => destroyLensResources(uploads);
  try {
    const mask = upload('mask', Uint32Array.from(MASK), 'uint32');
    capture('mask', mask, 'input', 'row', 'Nonzero keeps a global row as a source and a neighbor');
    const chunks = CHUNK_RANGES.map((range, index) =>
      createCsrPair(`chunk${index}`, range, index === 1 ? secondChunkCapacity : undefined)
    );
    const whole = createCsrPair('whole', {rowStart: 0, rowCount});
    const contributors = await runExample(graph, {
      chunkedWeights: {
        rowCount,
        chunks: chunks.map(({range, source}) => ({...range, weights: source}))
      },
      wholeWeights: whole.source,
      mask,
      chunkedOutput: {chunks: chunks.map(({range, output}) => ({...range, weights: output}))},
      wholeOutput: whole.output
    });
    const status = contributors.chunked.outputWeights.status!;
    capture(
      'weightsOverflow',
      status.overflow!,
      'output',
      'status',
      'Aggregate output capacity loss'
    );
    capture(
      'weightsCandidateOverflow',
      status.candidateOverflow!,
      'output',
      'status',
      'Inherited capacity loss'
    );
    const props = {
      id,
      graph,
      encodeOptions: {parameters: undefined},
      entry: CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_OPERATOR,
      choices: {operation: 'subgraph'},
      datasetVersion: CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_DATASET.id,
      seed: 0,
      axes: {
        axes: [
          {id: 'entity', label: 'Global matrix row', kind: 'data', keySpace: 'row', size: rowCount}
        ],
        keySpaces
      },
      views,
      tags,
      csrSlotCaptures
    } as const satisfies SpatialScenarioRun;
    return {props, contributors, destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Compile the observation graph, including its snapshot tap, without submitting GPU work. */
export async function describeStructure(device: Device) {
  const {props, destroy} = await buildChunkedSpatialWeightsAlgebraLens(device);
  try {
    return await describeSpatialScenario(props);
  } finally {
    destroy();
  }
}

/** Capture actual GPU readbacks for both layouts, trimming each CSR to its own sentinel. */
export async function run(device: Device, secondChunkCapacity?: number) {
  const {props, destroy} = await buildChunkedSpatialWeightsAlgebraLens(device, secondChunkCapacity);
  try {
    const result = await runSpatialScenario(props);
    for (const name of ['chunk0Overflow', 'chunk1Overflow', 'wholeOverflow']) {
      const overflow = result.captures?.snapshots.find(capture => capture.name === name);
      validateRequirement(
        props.id,
        overflow?.values[0] === 0,
        `${name} must be zero to record a complete CSR`
      );
    }
    return result;
  } finally {
    destroy();
  }
}
