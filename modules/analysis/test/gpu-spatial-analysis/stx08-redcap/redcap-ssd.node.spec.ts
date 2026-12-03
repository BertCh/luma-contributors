// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURedcapSSDRegions,
  getGPURedcapSSDParameterValues
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  COMPLETE_BRIDGE_EDGES,
  COMPLETE_BRIDGE_VALUES,
  FOUR_ROW_CYCLE,
  PATH_WITH_ISLAND,
  referenceRedcapSSD,
  SIX_ROW_PATH,
  WARD_SELECTION_VALUES
} from './redcap-ssd-oracle';

it('finds the feasible three-way cut that a best-bisection-first search misses', () => {
  const values = [[0], [1], [2], [3], [4], [5]];
  expect(referenceRedcapSSD(values, SIX_ROW_PATH, 'single', 'first-order', 2, 2).best).toEqual({
    labels: [0, 0, 0, 3, 3, 3],
    objective: 4
  });
  expect(referenceRedcapSSD(values, SIX_ROW_PATH, 'single', 'first-order', 3, 2).best).toEqual({
    labels: [0, 0, 2, 2, 4, 4],
    objective: 1.5
  });
});

it('distinguishes all-pair average linkage from complete and Ward', () => {
  const values = [
    [0, 0],
    [2, 0],
    [3.9, 0],
    [2.5, 2.65]
  ];
  expect(
    referenceRedcapSSD(values, FOUR_ROW_CYCLE, 'average', 'full-order', 2, 2).best?.labels
  ).toEqual([0, 1, 0, 1]);
  expect(
    referenceRedcapSSD(values, FOUR_ROW_CYCLE, 'average', 'first-order', 2, 2).best?.labels
  ).toEqual([0, 0, 2, 2]);
  for (const linkage of ['complete', 'ward'] as const) {
    expect(
      referenceRedcapSSD(values, FOUR_ROW_CYCLE, linkage, 'full-order', 2, 2).best?.labels
    ).toEqual([0, 0, 2, 2]);
  }
});

it('refuses an island below the floor, even when it is never cut', () => {
  const values = [[0], [1], [9], [10]];
  expect(
    referenceRedcapSSD(values, PATH_WITH_ISLAND, 'single', 'full-order', 2, 1).best?.labels
  ).toEqual([0, 0, 0, 3]);
  expect(
    referenceRedcapSSD(values, PATH_WITH_ISLAND, 'single', 'full-order', 2, 2).best
  ).toBeUndefined();
});

it('distinguishes Ward from complete linkage on the same contiguity cycle', () => {
  // After 01, Ward chooses {01} with 2 (increase 5.61 < 6.61 for 23).
  // Complete chooses 23 (distance sqrt(13.22) < 3.9 and sqrt(13.61)).
  expect(
    referenceRedcapSSD(WARD_SELECTION_VALUES, FOUR_ROW_CYCLE, 'ward', 'full-order', 2, 2).best
      ?.labels
  ).toEqual([0, 1, 0, 1]);
  expect(
    referenceRedcapSSD(WARD_SELECTION_VALUES, FOUR_ROW_CYCLE, 'complete', 'full-order', 2, 2).best
      ?.labels
  ).toEqual([0, 0, 2, 2]);
});

it('pins the first-order complete tree to Guo (2008), section 3.3.3', () => {
  // After 01 joins, edge 12 (distance 3) is shorter than the complete score (4).
  // The score-defining edge 02 enters the tree, leaving a star with no two-pair cut.
  const firstOrder = referenceRedcapSSD(
    COMPLETE_BRIDGE_VALUES,
    COMPLETE_BRIDGE_EDGES,
    'complete',
    'first-order',
    2,
    2
  );
  expect(firstOrder.forest).toEqual([
    [0, 1],
    [0, 2],
    [0, 3]
  ]);
  expect(firstOrder.best).toBeUndefined();
  const fullOrder = referenceRedcapSSD(
    COMPLETE_BRIDGE_VALUES,
    COMPLETE_BRIDGE_EDGES,
    'complete',
    'full-order',
    2,
    2
  );
  expect(fullOrder.forest).toEqual([
    [0, 1],
    [1, 2],
    [0, 3]
  ]);
  expect(fullOrder.best).toEqual({labels: [0, 1, 1, 0], objective: 54.5});
});

it('validates row limits, combinations, views, physical aliases and parameter words', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `redcap-view-${serial++}`, format, length);
  try {
    const props = {
      weights: {
        offsets: view('uint32', 5),
        neighbors: view('uint32', 8),
        weights: view('float32', 8)
      },
      values: view('float32', 4),
      parameters: view('uint32', 2),
      output: {labels: view('uint32', 4)}
    };
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          weights: {...props.weights, offsets: view('uint32', 18)}
        })
    ).toThrow(/GPURedcapSSDRegions weights row count must be an integer in \[1, 16\]/);
    expect(() => new GPURedcapSSDRegions({...props, columnCount: 33})).toThrow(
      /GPURedcapSSDRegions columnCount must be an integer in \[1, 32\]/
    );
    expect(() => new GPURedcapSSDRegions({...props, linkage: 'median' as 'single'})).toThrow(
      /GPURedcapSSDRegions linkage must be/
    );
    expect(() => new GPURedcapSSDRegions({...props, constraint: 'mixed' as 'full-order'})).toThrow(
      /GPURedcapSSDRegions constraint must be/
    );
    expect(
      () => new GPURedcapSSDRegions({...props, linkage: 'ward', constraint: 'first-order'})
    ).toThrow(/GPURedcapSSDRegions constraint must be 'full-order' for linkage 'ward'/);
    expect(() => new GPURedcapSSDRegions({...props, values: view('float32', 3)})).toThrow(
      /GPURedcapSSDRegions values must have 4 rows/
    );
    expect(() => new GPURedcapSSDRegions({...props, parameters: view('uint32', 1)})).toThrow(
      /GPURedcapSSDRegions parameters must have 2 rows/
    );
    expect(() => new GPURedcapSSDRegions({...props, output: {labels: view('uint32', 3)}})).toThrow(
      /GPURedcapSSDRegions output.labels must have 4 rows/
    );
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          output: {...props.output, status: {complete: view('uint32', 2)}}
        })
    ).toThrow(/GPURedcapSSDRegions output.status.complete must have 1 rows/);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          output: {labels: view('uint32', 4), objective: props.values}
        })
    ).toThrow(/GPURedcapSSDRegions output.objective must have 1 rows/);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          output: {labels: props.output.labels, regionCount: view('uint32', 2)}
        })
    ).toThrow(/GPURedcapSSDRegions output.regionCount must have 1 rows/);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          output: {labels: props.weights.offsets, regionCount: view('uint32', 1)}
        })
    ).toThrow(/output.labels must have 4 rows/);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          output: {...props.output, regionCount: props.parameters}
        })
    ).toThrow(/output.regionCount must have 1 rows/);
    const aliasedWeights = {
      ...props.weights,
      neighbors: view('uint32', 4),
      weights: view('float32', 4)
    };
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          weights: aliasedWeights,
          output: {labels: aliasedWeights.neighbors}
        })
    ).toThrow(/GPURedcapSSDRegions outputs must not share buffers with inputs/);
    const slotCount = view('uint32', 1);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          weights: {...props.weights, status: {count: slotCount}},
          output: {...props.output, regionCount: slotCount}
        })
    ).toThrow(/GPURedcapSSDRegions outputs must not share buffers with inputs/);
    const distance = view('float32', 1);
    expect(
      () =>
        new GPURedcapSSDRegions({
          ...props,
          weights: {
            offsets: props.weights.offsets,
            neighbors: view('uint32', 1),
            weights: view('float32', 1),
            distances: distance
          },
          output: {...props.output, objective: distance}
        })
    ).toThrow(/GPURedcapSSDRegions outputs must not share buffers with inputs/);
    expect(() => getGPURedcapSSDParameterValues({regionCount: 0})).toThrow(
      /GPURedcapSSDRegions regionCount/
    );
    expect(() => getGPURedcapSSDParameterValues({regionCount: 1, minimumRegionSize: 17})).toThrow(
      /GPURedcapSSDRegions minimumRegionSize/
    );

    const nodes = new GPURedcapSSDRegions({
      ...props,
      standardize: false,
      linkage: 'ward'
    }).getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    expect(
      sources.some(({source}) => source.includes('meanOffsets') && source.includes('bestBridge'))
    ).toBe(true);
    expect(
      sources.some(
        ({source}) => source.includes('countOneBits(index)') && source.includes('minimumRegionSize')
      )
    ).toBe(true);
    expect(nodes.some(node => node.id.includes('min-mask'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('declares shader-safe single logical invocations and budgets both reduction levels', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `redcap-budget-view-${serial++}`, format, length);
  try {
    const estimates = [];
    for (const rowCount of [9, 10, 16]) {
      const contributor = new GPURedcapSSDRegions({
        id: `redcap-budget-${rowCount}`,
        linkage: 'single',
        weights: {
          offsets: view('uint32', rowCount + 1),
          neighbors: view('uint32', rowCount * (rowCount - 1)),
          weights: view('float32', rowCount * (rowCount - 1))
        },
        values: view('float32', rowCount * 32),
        columnCount: 32,
        parameters: view('uint32', 2),
        output: {
          labels: view('uint32', rowCount),
          regionCount: view('uint32', 1),
          objective: view('float32', 1),
          status: {
            complete: view('uint32', 1),
            inputIncomplete: view('uint32', 1),
            invalidCount: view('uint32', 1),
            unresolvedCount: view('uint32', 1)
          }
        }
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      estimates.push(contributor.estimatedCommandNodeCount);
      if (rowCount === 16) {
        const kernels = getGPUCommandNodeKernelSources(
          nodes.filter(node => node.id.endsWith('-agglomerate') || node.id.endsWith('-labels'))
        );
        expect(kernels).toHaveLength(2);
        for (const {source} of kernels) {
          expect(source).not.toMatch(/\bfn\s+attribute\s*\(/);
          expect(source).not.toContain('4294967296u');
          expect(source).not.toMatch(/bitcast<f32>\(0x7f800000u\)/);
        }
      }
    }
    expect(estimates).toEqual([15, 17, 17]);
  } finally {
    device.destroy();
  }
});
