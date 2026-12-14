// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LensScenarioRunOptions} from '../../types';
import type {Device} from '@luma.gl/core/api';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPUComputationCapture} from '@luma-contributors/analysis/computation-record';
import {runExample} from './time-window-filter.example';
import {
  createDataFrameChoice,
  createDataFrameLensGraph,
  loadDataFrameLensData,
  runDataFrameContributorLens
} from './dataframe-lens-support';

const SCENARIO_ID = 'gpu-dataframe.time-window-filter';

/** Only the live prefix contains source IDs. Release the unused capacity after readback. */
function retainAcceptedRows(captures: readonly GPUComputationCapture[]): GPUComputationCapture[] {
  const count = captures.find(capture => capture.name === 'count')?.values[0];
  const rows = captures.find(capture => capture.name === 'rows');
  validateRequirement(
    SCENARIO_ID,
    rows?.values instanceof Uint32Array &&
      count !== undefined &&
      Number.isSafeInteger(count) &&
      count >= 0 &&
      count <= rows.values.length,
    'count must fit the captured rows capacity'
  );
  const accepted = count === rows.values.length ? rows.values : rows.values.slice(0, count);
  return captures.map(capture => (capture === rows ? {...rows, values: accepted} : capture));
}

/** Executes the recorded time window once and reads inputs and outputs from GPU buffers. */
export async function run(device: Device, options?: LensScenarioRunOptions) {
  options?.signal?.throwIfAborted();
  const dataset = await loadDataFrameLensData('f-chicago-nature', options?.datasetResolver);
  const timestamp = Float64Array.from(dataset.columns.timestamp, value => value ?? NaN);
  const graph = createDataFrameLensGraph<undefined>(device, 'gpu-dataframe-time-window-filter');
  const example = await runExample(device, {graph, observations: {timestamp}});
  try {
    options?.signal?.throwIfAborted();
    return await runDataFrameContributorLens(device, {
      scenarioId: SCENARIO_ID,
      element: 'GPUTimeWindowFilter',
      graph,
      specs: {
        timestamps: {
          view: example.timestamps,
          role: 'input',
          keySpace: 'row',
          meaning:
            'High float32 part of the double-single timestamp, seconds since 2023-01-01 local clock.'
        },
        outputMask: {
          view: example.outputMask,
          role: 'output',
          keySpace: 'row',
          meaning: '1 when start <= timestamp <= end, both ends inclusive.'
        },
        count: {
          view: example.count,
          role: 'output',
          keySpace: 'summary',
          meaning: 'count Accepted row total.'
        },
        rows: {
          view: example.rows,
          role: 'output',
          keySpace: 'compactSlot',
          meaning: 'compact Accepted source-row indices; unused trailing slots are omitted.'
        }
      },
      keySpaces: [
        {id: 'row', label: 'Observation', size: timestamp.length, indexSpace: '1d'},
        {id: 'invocation', label: 'Compute invocation', size: timestamp.length, indexSpace: '1d'},
        {id: 'summary', label: 'Whole-column summary', size: 1, indexSpace: '1d'},
        {id: 'compactSlot', label: 'Compacted row slot', size: timestamp.length, indexSpace: '1d'}
      ],
      relations: [
        {
          id: 'invocation-row',
          from: 'invocation',
          to: 'row',
          cardinality: '1:1',
          kind: 'function',
          ref: {function: 'identity'},
          timeDependent: false
        }
      ],
      datumKeySpace: 'row',
      choices: [
        createDataFrameChoice('filter', 'validateOrder', false),
        createDataFrameChoice('filter', 'start', example.window.start, {
          unit: 's',
          sweepable: true
        }),
        createDataFrameChoice('filter', 'end', example.window.end, {unit: 's', sweepable: true}),
        createDataFrameChoice('filter', 'startFadeDuration', 0, {unit: 's'}),
        createDataFrameChoice('filter', 'endFadeDuration', 0, {unit: 's'}),
        createDataFrameChoice('filter', 'sorted', false, {alternatives: [false, true]})
      ],
      datasetVersion: `${dataset.id}:${dataset.rowCount}`,
      deriveCaptures: retainAcceptedRows,
      derivedCaptureNames: ['timestamps', 'outputMask', 'count', 'rows']
    });
  } finally {
    example.destroy();
  }
}
