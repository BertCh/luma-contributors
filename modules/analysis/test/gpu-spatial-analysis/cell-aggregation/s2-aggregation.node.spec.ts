// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getS2IndexFromCell} from '@math.gl/dggs/s2';
import {expect, it} from 'vitest';
import {
  getCellKeyLayout,
  GPU_CELL_MAXIMUM_RESOLUTION
} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-keys';
import {
  GPUCellAggregation,
  type GPUCellAggregationProps
} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation';
import {GPUCellPyramid} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-pyramid';
import {GPUCellRollup} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-rollup';
import type {GPUCellTable} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-table';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {aggregateS2RowsOnCPU, getS2AggregationParent} from './s2-aggregation-oracle';

function createScene() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const table = (prefix: string): GPUCellTable => ({
    cells: createTransientView(graph, `${prefix}-cells`, 'uint32x2', 4),
    rowCount: createTransientView(graph, `${prefix}-row-count`, 'uint32', 4),
    status: {
      count: createTransientView(graph, `${prefix}-count`, 'uint32', 1),
      overflow: createTransientView(graph, `${prefix}-overflow`, 'uint32', 1),
      candidateOverflow: createTransientView(graph, `${prefix}-candidate-overflow`, 'uint32', 1)
    }
  });
  const cells = createTransientView(graph, 'input', 'uint32x2', 4);
  return {device, graph, cells, table};
}

it('validates S2 families, level ranges and pre-keyed input at construction', () => {
  const {device, graph, cells, table} = createScene();
  try {
    const output = table('output');
    const aggregate = {family: 's2', resolution: 30, cells, output} as const;
    expect(() => new GPUCellAggregation(aggregate)).not.toThrow();
    for (const resolution of [-1, 30.5, 31]) {
      expect(() => new GPUCellAggregation({...aggregate, resolution})).toThrow(
        /^cell-aggregation resolution must be an integer in \[0, 30\]$/
      );
    }
    const unsupportedFamily = 'quadkey' as GPUCellAggregationProps['family'];
    expect(() => new GPUCellAggregation({...aggregate, family: unsupportedFamily})).toThrow(
      /^cell-aggregation family must be 'quadbin', 'h3' or 's2'$/
    );
    const positions = createTransientView(graph, 'positions', 'float32x2', 4);
    expect(() => new GPUCellAggregation({...aggregate, positions, cells: undefined})).toThrow(
      /^cell-aggregation positions are supported for the quadbin family only$/
    );
    expect(() => new GPUCellAggregation({...aggregate, wordOrder: 'big-endian' as never})).toThrow(
      /^cell-aggregation wordOrder must be 'little-endian' or 'high-low'$/
    );
    const rollup = {...aggregate, sourceResolution: 30, resolution: 0, source: table('source')};
    expect(() => new GPUCellRollup(rollup)).not.toThrow();
    expect(() => new GPUCellRollup({...rollup, resolution: -1})).toThrow(
      /^cell-rollup resolution must be an integer in \[0, 30\]$/
    );
    expect(() => new GPUCellRollup({...rollup, sourceResolution: 31})).toThrow(
      /^cell-rollup sourceResolution must be an integer in \[0, 30\]$/
    );
    expect(() => new GPUCellRollup({...rollup, resolution: 2, sourceResolution: 1})).toThrow(
      /^cell-rollup resolution must not exceed sourceResolution$/
    );
    const pyramid = {
      family: 's2',
      cells,
      resolutions: [30, 0],
      output: {levels: [rollup.source, output]}
    } as const;
    expect(() => new GPUCellPyramid(pyramid)).not.toThrow();
    expect(() => new GPUCellPyramid({...pyramid, family: unsupportedFamily})).toThrow(
      /^cell-pyramid family must be 'quadbin', 'h3' or 's2'$/
    );
    expect(() => new GPUCellPyramid({...pyramid, resolutions: [30, -1]})).toThrow(
      /^cell-pyramid resolutions\[1\] must be an integer in \[0, 30\]$/
    );
    expect(() => new GPUCellPyramid({...pyramid, resolutions: [15, 15]})).toThrow(
      /^cell-pyramid resolutions must strictly decrease$/
    );
  } finally {
    device.destroy();
  }
});

it('refuses completeness evidence that aggregation, rollup and pyramid cannot handle', () => {
  const {device, graph, cells, table} = createScene();
  try {
    const complete = createTransientView(graph, 'completeness', 'uint32', 1);
    const source = table('source');
    const output = table('output');
    const certifiedSource = {...source, status: {...source.status, complete}};
    const certifiedOutput = {...output, status: {...output.status, complete}};
    const unsupportedOutput = {...output, status: {...output.status, droppedCount: complete}};
    const aggregation = {family: 's2', cells, resolution: 30} as const;
    const rollup = {family: 's2', sourceResolution: 30, resolution: 29, source, output} as const;
    expect(() => new GPUCellRollup({...rollup, source: certifiedSource})).toThrow(
      /^cell-rollup source\.status\.complete is unsupported/
    );
    expect(() => new GPUCellRollup({...rollup, output: certifiedOutput})).toThrow(
      /^cell-rollup output\.status\.complete has no writer/
    );
    expect(() => new GPUCellAggregation({...aggregation, output: certifiedOutput})).toThrow(
      /^cell-aggregation output\.status\.complete has no writer/
    );
    expect(() => new GPUCellAggregation({...aggregation, output: unsupportedOutput})).toThrow(
      /^cell-aggregation output\.status\.droppedCount has no writer/
    );
    expect(
      () =>
        new GPUCellPyramid({
          family: 's2',
          cells,
          resolutions: [30, 29],
          output: {levels: [source, certifiedOutput]}
        })
    ).toThrow(/^cell-pyramid output\.levels\[1\]\.status\.complete has no writer/);
  } finally {
    device.destroy();
  }
});

it('requires count and overflow and checks the length of each written or read status scalar', () => {
  const {device, graph, cells, table} = createScene();
  try {
    const output = table('output');
    const source = table('source');
    const twoRows = createTransientView(graph, 'two-status-words', 'uint32', 2);
    const aggregation = {family: 's2', cells, resolution: 30} as const;
    for (const field of ['count', 'overflow'] as const) {
      const status = {...output.status, [field]: undefined} as GPUCellTable['status'];
      expect(() => new GPUCellAggregation({...aggregation, output: {...output, status}})).toThrow(
        `cell-aggregation output.status.${field} must supply one uint32 row`
      );
    }
    for (const field of [
      'count',
      'overflow',
      'candidateOverflow',
      'requiredCount',
      'sumOverflow'
    ] as const) {
      const status = {...output.status, [field]: twoRows};
      expect(() => new GPUCellAggregation({...aggregation, output: {...output, status}})).toThrow(
        `cell-aggregation output.status.${field} must contain exactly one uint32 row`
      );
    }
    expect(
      () =>
        new GPUCellRollup({
          family: 's2',
          sourceResolution: 30,
          resolution: 29,
          source: {...source, status: {...source.status, count: twoRows}},
          output
        })
    ).toThrow('cell-rollup source.status.count must contain exactly one uint32 row');
  } finally {
    device.destroy();
  }
});

it('cross-checks the CPU S2 parents against math.gl at every level and on all faces', () => {
  const lastLeaf = 2 ** 30 - 1;
  for (let resolution = 0; resolution <= 30; resolution++) {
    const scale = 2 ** (30 - resolution);
    for (let face = 0; face < 6; face++) {
      for (const [column, row] of [
        [0, 0],
        [lastLeaf, 1],
        [lastLeaf, lastLeaf]
      ]) {
        const key = getS2IndexFromCell({face, ij: [column, row], level: 30});
        const parent = getS2IndexFromCell({
          face,
          ij: [Math.floor(column / scale), Math.floor(row / scale)],
          level: resolution
        });
        expect(getS2AggregationParent(key, resolution)).toBe(parent);
      }
    }
  }
});

it('groups signed totals under the correct face centers beside the unsigned sign boundary', () => {
  const faceFourFirstLeaf = 0x8000000000000001n;
  const faceThreeLastLeaf = 0x7fffffffffffffffn;
  const rows = [
    {key: faceFourFirstLeaf, value: 3.25, mask: 7},
    {key: faceThreeLastLeaf, value: -2},
    {key: faceFourFirstLeaf, value: -4.5},
    {key: faceThreeLastLeaf, value: -100, mask: 0},
    {key: 0x9000000000000000n, value: 10},
    {key: 2n, value: 1000}
  ];
  expect(aggregateS2RowsOnCPU(rows, 0)).toEqual([
    {key: 0x7000000000000000n, rowCount: 1, fixedPointSum: -8n, minimum: -2, maximum: -2},
    {key: 0x9000000000000000n, rowCount: 3, fixedPointSum: 35n, minimum: -4.5, maximum: 10}
  ]);
  expect(aggregateS2RowsOnCPU(rows, 30)).toEqual([
    {key: faceThreeLastLeaf, rowCount: 1, fixedPointSum: -8n, minimum: -2, maximum: -2},
    {key: faceFourFirstLeaf, rowCount: 2, fixedPointSum: -5n, minimum: -4.5, maximum: 3.25}
  ]);
});

it('uses one or two words at the S2 radix split and assembles the exact hierarchy shader', () => {
  expect(GPU_CELL_MAXIMUM_RESOLUTION.s2).toBe(30);
  expect(getCellKeyLayout('s2', 0)).toMatchObject({lowBit: 61, width: 3});
  expect(getCellKeyLayout('s2', 14)).toMatchObject({lowBit: 33, width: 31});
  expect(getCellKeyLayout('s2', 15)).toMatchObject({lowBit: 31, width: 33});
  expect(getCellKeyLayout('s2', 30)).toMatchObject({lowBit: 1, width: 63});
  const {device, graph, cells, table} = createScene();
  try {
    const fine = table('fine');
    const aggregation = new GPUCellAggregation({
      id: 's2-leaves',
      family: 's2',
      resolution: 30,
      cells,
      output: fine
    });
    const rollup = new GPUCellRollup({
      id: 's2-root',
      family: 's2',
      sourceResolution: 30,
      resolution: 0,
      source: fine,
      output: table('coarse')
    });
    const sources = getParsedKernelSources([
      ...aggregation.getCommandNodes(graph),
      ...rollup.getCommandNodes(graph)
    ]);
    expect(
      [...sources.values()].some(source =>
        source.includes('dggs_s2_is_valid_cell_id(key) && dggs_s2_get_level(key) >= RESOLUTION')
      )
    ).toBe(true);
    expect(sources.get('s2-leaves-cells')).toContain('return cellTopologyS2GetParent(');
    expect(sources.get('s2-root-cells')).toContain('let key = cellGetS2Key(');
    expect(sources.get('s2-root-keys')).not.toContain('RESOLUTION_MASK');
  } finally {
    device.destroy();
  }
});
