// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {addQuakeCountTables} from '../../../../../examples/deck/spatial-analysis-showcase/src/scenes/time/quake-count-tables';
import {GPUGroupStatistics} from '../../../src/dataframe-analysis/group-statistics';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([
  {rowCount: 1, maximumInvocationCount: 1532, countNodes: 8},
  {rowCount: 512, maximumInvocationCount: 512, countNodes: 2},
  {rowCount: 513, maximumInvocationCount: 513, countNodes: 13}
])('quake counts at $rowCount rows preserve the legacy submission budget', ({
  rowCount,
  maximumInvocationCount,
  countNodes
}) => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  const createPipeline = vi
    .spyOn(device, 'createComputePipeline')
    .mockImplementation(({id}) => ({id, destroy() {}}) as ComputePipeline);
  const build = (useSceneRoute: boolean) => {
    const graph = new GPUCommandGraph(device);
    const view = (id: string, length: number) => createTransientView(graph, id, 'uint32', length);
    const createLegacyOutput = (name: string, rows: number) => ({
      keys: view(`${name}-keys`, rows),
      status: {count: view(`${name}-count`, 1), overflow: view(`${name}-overflow`, 1)}
    });
    const mask = view('mask', rowCount);
    const classKeys = view('key-class', rowCount);
    const magnitudeKeys = view('key-magnitude', rowCount);
    const classCounts = view('class-counts', 192);
    const magnitudeCounts = view('magnitude-table-counts', 50);
    graph.add(
      new GPUGroupStatistics({
        id: 'quake-depth-by-distance',
        keys: view('key-distance', rowCount),
        mask,
        keyCount: 64,
        probabilities: createTransientView(graph, 'probabilities', 'float32', 3),
        columns: [
          {
            values: createTransientView(graph, 'depths', 'float32', rowCount),
            statistics: ['mean', 'standardDeviation', 'percentiles'],
            output: {
              mean: createTransientView(graph, 'means', 'float32', 64),
              standardDeviation: createTransientView(graph, 'deviations', 'float32', 64),
              quantiles: createTransientView(graph, 'quantiles', 'float32', 192)
            }
          }
        ],
        output: {...createLegacyOutput('distance', 64), rowCount: view('distance-counts', 64)}
      })
    );
    if (useSceneRoute) {
      const props = {
        id: 'quake',
        classKeys,
        magnitudeKeys,
        mask,
        classCounts,
        magnitudeCounts,
        createLegacyOutput
      };
      addQuakeCountTables(graph, props);
    } else {
      graph.add(
        new GPUGroupStatistics({
          id: 'quake-class-by-distance',
          keys: classKeys,
          mask,
          keyCount: classCounts.length,
          columns: [],
          output: {...createLegacyOutput('class', classCounts.length), rowCount: classCounts}
        })
      );
      graph.add(
        new GPUGroupStatistics({
          id: 'quake-magnitude-counts',
          keys: magnitudeKeys,
          keyCount: magnitudeCounts.length,
          columns: [],
          output: {
            ...createLegacyOutput('magnitude-table', magnitudeCounts.length),
            rowCount: magnitudeCounts
          }
        })
      );
    }
    const compiled = graph.compile();
    try {
      return {
        plan: compiled.getExecutionPlan({maximumInvocationCount}),
        nodeIds: compiled.preflight.nodes.map(node => node.id)
      };
    } finally {
      compiled.destroy();
    }
  };
  try {
    const legacy = build(false);
    const scene = build(true);
    if (rowCount === 1) {
      expect(legacy.plan.maximumInvocationCount).toBe(1532);
      expect(legacy.plan.stepCount).toBe(1);
    }
    expect(scene.plan.maximumInvocationCount).toBeLessThanOrEqual(
      legacy.plan.maximumInvocationCount
    );
    expect(scene.plan.stepCount).toBeLessThanOrEqual(legacy.plan.stepCount);
    expect(scene.plan.oversizedStepCount).toBe(legacy.plan.oversizedStepCount);
    for (const prefix of ['quake-class-by-distance-', 'quake-magnitude-counts-']) {
      expect(scene.nodeIds.filter(id => id.startsWith(prefix))).toHaveLength(countNodes);
    }
    if (countNodes !== 2) expect(scene.nodeIds).toEqual(legacy.nodeIds);
  } finally {
    createPipeline.mockRestore();
    device.destroy();
  }
});
