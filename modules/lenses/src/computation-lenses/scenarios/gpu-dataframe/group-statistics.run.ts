// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LensScenarioRunOptions} from '../../types';
import type {Device} from '@luma.gl/core/api';
import {runExample} from './group-statistics.example';
import {
  createDataFrameChoice,
  createDataFrameLensGraph,
  loadDataFrameLensData,
  runDataFrameContributorLens
} from './dataframe-lens-support';

const SCENARIO_ID = 'gpu-dataframe.group-statistics';
/** Transient outputs the capture reads; they must be retained because transients can alias. */
/** Executes the recorded grouped statistics once and reads inputs and outputs from GPU buffers. */
export async function run(device: Device, options?: LensScenarioRunOptions) {
  options?.signal?.throwIfAborted();
  const dataset = await loadDataFrameLensData('f-chicago-tracts', options?.datasetResolver);
  const communityArea = Uint32Array.from(dataset.columns.communityArea);
  const poverty = Float32Array.from(dataset.columns.poverty150Pct, value => value ?? NaN);
  const groupCount = new Set(communityArea).size;
  const graph = createDataFrameLensGraph<undefined>(device, 'gpu-dataframe-group-statistics');
  const example = await runExample(device, {
    graph,
    tracts: {communityArea, poverty150Pct: poverty},
    groupCount
  });
  try {
    options?.signal?.throwIfAborted();
    return await runDataFrameContributorLens(device, {
      scenarioId: SCENARIO_ID,
      element: 'GPUGroupStatistics',
      graph,
      specs: {
        communityArea: {
          view: example.keys,
          role: 'input',
          keySpace: 'row',
          meaning: 'Community area (1 to 77) of each tract; the group key.'
        },
        poverty150Pct: {
          view: example.poverty,
          role: 'input',
          keySpace: 'row',
          meaning:
            'Share of residents below 150% of the poverty line; suppressed estimates are NaN.'
        },
        groupKeys: {
          view: example.groupKeys,
          role: 'output',
          keySpace: 'group',
          meaning: 'Distinct community areas in ascending order.'
        },
        rowCount: {
          view: example.rowCount,
          role: 'output',
          keySpace: 'group',
          meaning: 'Tracts per community area, including tracts with a suppressed estimate.'
        },
        validCount: {
          view: example.validCount,
          role: 'output',
          keySpace: 'group',
          meaning: 'Tracts with a finite poverty estimate per community area.'
        },
        mean: {view: example.mean, role: 'output', keySpace: 'group'},
        variance: {
          view: example.variance,
          role: 'output',
          keySpace: 'group',
          meaning: 'Sample variance (n - 1); NaN for a group with a single finite value.'
        },
        median: {view: example.median, role: 'output', keySpace: 'group'}
      },
      keySpaces: [
        {id: 'row', label: 'Census tract', size: poverty.length, indexSpace: '1d'},
        {id: 'group', label: 'Community area', size: groupCount, indexSpace: '1d'}
      ],
      datumKeySpace: 'group',
      choices: [
        createDataFrameChoice('aggregate', 'percentiles', 'disabled: median statistic only'),
        createDataFrameChoice('group', 'keyCount', 'disabled: sparse observed-key mode'),
        createDataFrameChoice('aggregate', 'statistics', 'count, mean, variance, median'),
        createDataFrameChoice('aggregate', 'variance', 'sample', {
          alternatives: ['sample', 'population']
        }),
        createDataFrameChoice('aggregate', 'sumScale', 65536),
        createDataFrameChoice('group', 'groupCount', groupCount)
      ],
      datasetVersion: `${dataset.id}:${dataset.rowCount}`
    });
  } finally {
    example.buffers.forEach(buffer => buffer.destroy());
  }
}
