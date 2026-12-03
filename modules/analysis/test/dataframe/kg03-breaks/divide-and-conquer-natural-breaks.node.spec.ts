// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUClassBreaks,
  type GPUClassBreaksProps
} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {getGPUClassBreaksParameterLength} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {GPUClassBreaksOperation} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks-operation';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeNaturalBreaksOracle} from './natural-breaks-oracle';

const OPTIONS = {
  methods: ['natural-breaks'],
  naturalBreaksMode: 'exact',
  naturalBreaksExactStorage: 'divide-and-conquer'
} as const;

function createProps(
  graph: GPUCommandGraph,
  rowCount: number,
  maximumClassCount: number
): GPUClassBreaksProps {
  return {
    ...OPTIONS,
    id: 'GPUClassBreaks',
    maximumClassCount,
    values: createTransientView(graph, 'values', 'float32', rowCount),
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      getGPUClassBreaksParameterLength(maximumClassCount)
    ),
    output: {
      breaks: createTransientView(graph, 'breaks', 'float32', maximumClassCount + 1),
      classCount: createTransientView(graph, 'class-count', 'uint32', 1)
    }
  };
}

it('chooses weighted cuts, forbids splitting ties, and assigns infinities only after fitting', () => {
  const values = Float32Array.of(4, 4, 2, 0, 2, 4, 2, -Infinity, Infinity, NaN, -5);
  const mask = Uint32Array.from({length: values.length}, (_, index) => Number(index !== 10));
  // Cut at 2 costs 6 (three twos and three fours); cut at 4 costs 3 (one zero and three twos).
  expect(computeNaturalBreaksOracle(values, mask, 2, 4)).toEqual({
    breaks: [0, 4, 4, NaN, NaN],
    classCount: 2,
    classCounts: [5, 4, 0, 0]
  });
  expect(computeNaturalBreaksOracle(values, mask, 4, 4)).toEqual({
    breaks: [0, 2, 4, 4, NaN],
    classCount: 3,
    classCounts: [2, 3, 4, 0]
  });
  expect(
    computeNaturalBreaksOracle(Float32Array.of(-1, 0, 1), Uint32Array.of(1, 1, 1), 2, 2).breaks
  ).toEqual([-1, 0, 1]);
});

it('admits 16384 rows and 128 classes only on the opted-in route', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 16384, 128);
    expect(() => new GPUClassBreaks(props)).not.toThrow();
    const plan = GPUClassBreaks.getExecutionPlan(
      {...OPTIONS, rowCount: 16384, maximumClassCount: 128},
      device.limits
    );
    expect(plan.feasible).toBe(true);
    expect(plan.route).toBe('exact-divide-and-conquer');
    expect(plan.scratchWordCounts['exact costs']).toBe(0);
    expect(plan.scratchWordCounts).toHaveProperty('divide-and-conquer summaries', 16384 * 15 * 12);
    for (const [rowCount, route] of [
      [1024, 'exact-materialized'],
      [8192, 'exact-recompute']
    ] as const) {
      expect(
        GPUClassBreaks.getExecutionPlan({
          ...OPTIONS,
          naturalBreaksExactStorage: undefined,
          rowCount,
          maximumClassCount: 64
        })
      ).toMatchObject({feasible: true, route});
    }
    expect(() => new GPUClassBreaks({...props, naturalBreaksExactStorage: undefined})).toThrow(
      /GPUClassBreaks.*maximumClassCount.*\[1, 64\]/
    );
    expect(() => new GPUClassBreaks({...props, maximumClassCount: 129})).toThrow(
      /GPUClassBreaks.*maximumClassCount.*\[1, 128\]/
    );
    expect(
      () => new GPUClassBreaks({...props, methods: ['natural-breaks', 'equal-interval']})
    ).toThrow(/GPUClassBreaks.*maximumClassCount.*\[1, 64\]/);
    const excess = createTransientView(graph, 'excess-values', 'float32', 16385);
    expect(() => new GPUClassBreaks({...props, values: excess})).toThrow(
      /GPUClassBreaks.*divide-and-conquer-rows.*values rows.*16384/
    );
    expect(
      () => new GPUClassBreaks({...props, maximumClassCount: 2, naturalBreaksMode: 'monotone'})
    ).toThrow(/GPUClassBreaks.*naturalBreaksExactStorage requires exact mode/);
    const vector = createVectorView('chunked', 'float32', [props.values as typeof excess]);
    expect(() => new GPUClassBreaks({...props, values: vector})).toThrow(
      /GPUClassBreaks.*natural-breaks requires one packed view/
    );
  } finally {
    device.destroy();
  }
});

it('preflights scratch and searches split tiles before reducing an entire endpoint', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 6, 3);
    const contributor = new GPUClassBreaks(props);
    const declared = contributor.getCommandNodes(graph);
    expect(declared.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const searches = declared.filter(node => node.id.includes('-search-tiles-'));
    const reductions = declared.filter(node => node.id.includes('-reduce-tiles-'));
    expect(searches).toHaveLength(2);
    expect(reductions).toHaveLength(2);
    const [search, reduce] = getGPUCommandNodeKernelSources([searches[0], reductions[0]]);
    expect(search.source).toContain('workgroupBarrier()');
    expect(search.source).toContain('let start = layer - 1u + tile * SPLIT_TILE_SIZE');
    expect(search.source).toContain('let stop = min(start + SPLIT_TILE_SIZE, end)');
    expect(search.source).toContain('addBreakNumbers(readBreakScore');
    expect(search.source).toContain('fn sum_fp64');
    expect(search.source).toContain('firstLeadingBit(first ^ last)');
    expect(search.source).not.toContain('partitionsOffset');
    expect(reduce.source).toContain('getBreakTileCount(end - (layer - 1u))');
    expect(reduce.source).toContain('tile < tiles');
    const plan = GPUClassBreaks.getExecutionPlan(
      {
        ...OPTIONS,
        rowCount: 8193,
        maximumClassCount: 2
      },
      {...device.limits, maxStorageBufferBindingSize: 2 ** 20}
    );
    expect(
      plan.constraints.find(
        constraint => constraint.name === 'scratch.divide-and-conquer summaries'
      )
    ).toMatchObject({satisfied: false});
    expect(
      plan.constraints.find(
        constraint => constraint.name === 'scratch.divide-and-conquer split partials'
      )
    ).toMatchObject({satisfied: false, received: 8193 * 33 * 16});
  } finally {
    device.destroy();
  }
});

it('validates an asserted operation row count before lowering and exposes the exhaustive route', () => {
  const props = {
    ...OPTIONS,
    id: 'GPUClassBreaksOperation',
    values: 'values',
    parameters: 'parameters',
    maximumClassCount: 65,
    output: {breaks: 'breaks', classCount: 'classes'}
  };
  const operation = new GPUClassBreaksOperation({...props, rowCount: 16384});
  expect(operation.provenance.naturalBreaksAlgorithm).toBe(
    'fisher-jenks-tiled-exhaustive-double-single'
  );
  expect(() => new GPUClassBreaksOperation({...props, rowCount: 16385})).toThrow(
    /GPUClassBreaksOperation.*rowCount.*\[1, 16384\]/
  );
  expect(() => new GPUClassBreaksOperation({...props, rowCount: 0})).toThrow(
    /GPUClassBreaksOperation.*rowCount.*\[1, 16384\]/
  );
  expect(
    () =>
      new GPUClassBreaksOperation({
        ...props,
        maximumClassCount: 2,
        rowCount: 16385,
        methods: ['equal-interval']
      })
  ).not.toThrow();
});
