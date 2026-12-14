// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPURedcapSSDForestCutParameterValues,
  GPURedcapSSDForestCut,
  GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS,
  type GPURedcapSSDForestCutProps
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-forest-cut/index';
import {GPURedcapSSDRegions} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  enumerateForestCuts,
  ISLAND_EDGES,
  makeForestFixture,
  makePathEdges,
  TIE_EDGES
} from './redcap-ssd-forest-cut-oracle';

it('enumerates both sides of the split, retains uncut island SSD, and breaks ties by preorder', () => {
  const values = [[0], [0], [8], [8], [100], [102]];
  const {orderedEdges} = makeForestFixture(6, ISLAND_EDGES);
  expect(enumerateForestCuts(values, ISLAND_EDGES, orderedEdges, 3, 2)).toEqual({
    cut: 1,
    labels: [0, 0, 2, 2, 4, 4],
    objective: 2
  });
  expect(enumerateForestCuts(values, ISLAND_EDGES, orderedEdges, 2, 2)).toEqual({
    cut: -1,
    labels: [0, 0, 0, 0, 4, 4],
    objective: 66
  });
  const singleton = ISLAND_EDGES.slice(0, -1);
  const singletonOrder = makeForestFixture(6, singleton).orderedEdges;
  expect(enumerateForestCuts(values, singleton, singletonOrder, 3, 2)).toBeUndefined();
  expect(enumerateForestCuts(values, singleton, singletonOrder, 4, 2)).toBeUndefined();

  const tie = makeForestFixture(4, TIE_EDGES, 3);
  expect(tie).toEqual({
    rowOrder: [3, 2, 1, 0],
    parentPositions: [0, 0, 0, 0],
    subtreeEnds: [4, 2, 3, 4],
    orderedEdges: [0, 1, 2]
  });
  expect(enumerateForestCuts([[0], [-3], [3], [0]], TIE_EDGES, tie.orderedEdges, 2, 1)).toEqual({
    cut: 0,
    labels: [0, 0, 2, 0],
    objective: 6
  });
  const path = makePathEdges(0, 5);
  const pathOrder = makeForestFixture(6, path).orderedEdges;
  const outlier = [[0], [0], [1], [2], [2], [100]];
  expect(enumerateForestCuts(outlier, path, pathOrder, 2, 1)?.cut).toBe(4);
  expect(enumerateForestCuts(outlier, path, pathOrder, 2, 2)).toEqual({
    cut: 3,
    labels: [0, 0, 0, 0, 4, 4],
    objective: 4804.75
  });
  const separateIsland = [...makePathEdges(0, 4), [5, 6] as const];
  const separateOrder = makeForestFixture(7, separateIsland).orderedEdges;
  expect(
    enumerateForestCuts(
      [[0], [0], [0], [2], [2], [0], [2 ** 29]],
      separateIsland,
      separateOrder,
      3,
      2
    )
  ).toEqual({cut: 2, labels: [0, 0, 0, 3, 3, 5, 5], objective: 2 ** 57});
});

it('validates packed forest and status ports, all lengths, aliases and parameter bounds', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `forest-port-${serial++}`, format, length);
  const forest = {
    rowOrder: view('uint32', 4),
    parentPositions: view('uint32', 4),
    subtreeEnds: view('uint32', 4)
  };
  const output = {labels: view('uint32', 4)};
  const props: GPURedcapSSDForestCutProps = {
    forest,
    values: view('float32', 4),
    parameters: view('uint32', 2),
    output
  };
  const scalar = view('uint32', 1);
  const twoRows = view('uint32', 2);
  try {
    const cases: [Partial<GPURedcapSSDForestCutProps>, RegExp][] = [
      [
        {forest: {...forest, rowOrder: view('uint32', 0)}},
        /forest.rowOrder length must be an integer in \[1, 1048576\]/
      ],
      [
        {forest: {...forest, rowOrder: view('uint32', GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS + 1)}},
        /forest.rowOrder length must be an integer in \[1, 1048576\]/
      ],
      [{columnCount: 33}, /columnCount must be an integer in \[1, 32\]/],
      [{forest: {...forest, parentPositions: scalar}}, /forest.parentPositions must have 4 rows/],
      [{forest: {...forest, subtreeEnds: scalar}}, /forest.subtreeEnds must have 4 rows/],
      [{values: view('float32', 3)}, /values must have 4 rows/],
      [{values: view('uint32', 4) as unknown as GraphDataView<'float32'>}, /values must be packed/],
      [{parameters: scalar}, /parameters must have 2 rows/],
      [{output: {labels: scalar}}, /output.labels must have 4 rows/],
      [{output: {...output, objective: view('float32', 2)}}, /output.objective must have 1 rows/],
      [{output: {...output, regionCount: twoRows}}, /output.regionCount must have 1 rows/],
      [
        {forest: {...forest, status: {complete: twoRows}}},
        /forest.status.complete must have 1 rows/
      ],
      [
        {output: {...output, status: {invalidCount: twoRows}}},
        /output.status.invalidCount must have 1 rows/
      ],
      [{output: {labels: forest.subtreeEnds}}, /outputs must not share buffers with inputs/],
      [
        {output: {...output, regionCount: scalar, status: {complete: scalar}}},
        /output.status.complete.*output.regionCount|output.regionCount.*output.status.complete/
      ],
      [
        {
          output: {
            ...output,
            status: {complete: scalar, iterationCount: scalar} as {complete: typeof scalar}
          }
        },
        /output.status.iterationCount has no writer/
      ],
      [
        {
          forest: {
            ...forest,
            status: {complete: scalar, iterationCount: scalar} as {complete: typeof scalar}
          }
        },
        /forest.status.iterationCount has no writer/
      ]
    ];
    for (const [override, reason] of cases) {
      expect(() => new GPURedcapSSDForestCut({...props, ...override})).toThrow(
        new RegExp(`^GPURedcapSSDForestCut .*(?:${reason.source})`)
      );
    }
    expect(() => getGPURedcapSSDForestCutParameterValues({regionCount: 0})).toThrow(
      /GPURedcapSSDForestCut regionCount must be an integer in \[1, 1048576\]/
    );
    expect(() =>
      getGPURedcapSSDForestCutParameterValues({regionCount: 1, minimumRegionSize: 2 ** 20 + 1})
    ).toThrow(/GPURedcapSSDForestCut minimumRegionSize must be an integer in \[1, 1048576\]/);
    expect(getGPURedcapSSDForestCutParameterValues({regionCount: 33})).toEqual(
      Uint32Array.of(33, 1)
    );
    expect(
      () =>
        new GPURedcapSSDForestCut({
          ...props,
          id: 'redcap-custom',
          forest: undefined as unknown as GPURedcapSSDForestCutProps['forest']
        })
    ).toThrow(/^redcap-custom forest must be a port map/);
    expect(
      () =>
        new GPURedcapSSDForestCut({
          ...props,
          id: 'redcap-custom',
          output: undefined as unknown as GPURedcapSSDForestCutProps['output']
        })
    ).toThrow(/^redcap-custom output must be a port map/);
  } finally {
    device.destroy();
  }
});

it('snapshots binding shapes and budgets tile levels and reductions across a reduction boundary', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `forest-render-${serial++}`, format, length);
  try {
    const rowCount = 257;
    const props = {
      columnCount: 2,
      forest: {
        rowOrder: view('uint32', rowCount),
        parentPositions: view('uint32', rowCount),
        subtreeEnds: view('uint32', rowCount)
      },
      parameters: view('uint32', 2),
      values: view('float32', 2 * rowCount),
      output: {
        labels: view('uint32', rowCount),
        objective: view('float32', 1),
        status: {complete: view('uint32', 1)}
      }
    };
    const contributor = new GPURedcapSSDForestCut(props);
    const originalOrder = props.forest.rowOrder;
    props.columnCount = 0;
    props.forest.rowOrder = view('uint32', 1);
    expect(contributor.props.forest.rowOrder).toBe(originalOrder);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('merge-tiles-'))).toHaveLength(10);
    expect(nodes.some(node => node.id.includes('maximum-gain'))).toBe(true);
    expect(nodes.some(node => node.id.includes('minimum-position'))).toBe(true);
    const sources = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith('score-cuts'))
    );
    expect(sources).toHaveLength(1);
    expect(sources[0].source).toContain('const COLUMNS: u32 = 2u;');
    expect(sources[0].source).toContain('const TILE_ROWS: u32 = 16u;');
    expect(sources[0].source).toContain('getRangeMoments(cutPast, componentPast, column)');
    expect(sources[0].source).toContain('remainderCount < floorSize');
  } finally {
    device.destroy();
  }
});

it('keeps the exact-mask route through sixteen rows and budgets the direct tiled route above it', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `first-order-shape-${serial++}`, format, length);
  try {
    for (const rowCount of [16, 17]) {
      const slotCapacity = 2 * (rowCount - 1);
      const props = {
        id: `first-order-${rowCount}`,
        weights: {
          offsets: view('uint32', rowCount + 1),
          neighbors: view('uint32', slotCapacity),
          weights: view('float32', slotCapacity)
        },
        values: view('float32', rowCount),
        parameters: view('uint32', 2),
        output: {labels: view('uint32', rowCount), objective: view('float32', 1)}
      };
      const contributor = new GPURedcapSSDRegions({
        ...props,
        linkage: 'single',
        constraint: 'first-order'
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id.endsWith('-evaluate-cuts'))).toBe(rowCount === 16);
      expect(nodes.some(node => node.id.endsWith('-publish-preorder'))).toBe(rowCount === 17);
      expect(nodes.some(node => node.id.endsWith('-ssd-score-cuts'))).toBe(rowCount === 17);
      if (rowCount === 17) {
        expect(() => new GPURedcapSSDRegions({...props, linkage: 'single'})).toThrow(
          /first-order-17 weights row count must be an integer in \[1, 16\]/
        );
      }
    }
  } finally {
    device.destroy();
  }
});
