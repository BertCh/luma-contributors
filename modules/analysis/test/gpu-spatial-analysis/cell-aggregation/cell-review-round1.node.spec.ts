// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUCellAggregation} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation';
import {GPUCellPyramid} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-pyramid';
import {
  GPUCellRollup,
  type GPUCellRollupProps
} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-rollup';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createScene() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32'>(format: Format, length = 1) =>
    createTransientView(graph, `round1-${serial++}`, format, length);
  const table = (flag: boolean) => ({
    cells: view('uint32x2', 4),
    rowCount: view('uint32', 4),
    fixedPointSum: view('uint32x2', 4),
    status: {
      count: view('uint32'),
      overflow: view('uint32'),
      candidateOverflow: view('uint32'),
      ...(flag ? {sumOverflow: view('uint32')} : {})
    }
  });
  return {device, graph, view, table};
}

it('rejects an unsupported rollup family from JavaScript configuration', () => {
  const {device, table} = createScene();
  try {
    const family = JSON.parse('"geohash"') as GPUCellRollupProps['family'];
    expect(
      () =>
        new GPUCellRollup({
          id: 'checked-rollup',
          family,
          sourceResolution: 0,
          resolution: 0,
          source: table(false),
          output: table(false)
        })
    ).toThrow(/^checked-rollup family must be 'quadbin', 'h3' or 's2'$/);
  } finally {
    device.destroy();
  }
});

it('keeps cell key layouts private while exposing the captured family and resolution', () => {
  const {device, view, table} = createScene();
  try {
    const source = table(false);
    const aggregation = new GPUCellAggregation({
      family: 'h3',
      resolution: 1,
      cells: view('uint32x2'),
      values: view('float32'),
      output: source
    });
    const rollup = new GPUCellRollup({
      family: 'h3',
      sourceResolution: 1,
      resolution: 0,
      source,
      output: table(false)
    });
    // @ts-expect-error The internal cell key layout is private.
    expect(aggregation.layout).toBeUndefined();
    // @ts-expect-error The internal cell key layout is private.
    expect(rollup.layout).toBeUndefined();
    expect(aggregation.props).toMatchObject({family: 'h3', resolution: 1});
    expect(rollup.props).toMatchObject({family: 'h3', resolution: 0});
  } finally {
    device.destroy();
  }
});

it('tiles retain full signed accumulators until final publication (B5)', () => {
  const {device, graph, view, table} = createScene();
  try {
    // Exact integer fixture: four 3*2^60 rows then two -3*2^60 rows -> 6*2^60.
    // Saturating the first tile gives 2^63-1 - 6*2^60 = 2*2^60-1 instead.
    const nodes = new GPUCellAggregation({
      id: 'wide-tiles',
      family: 'quadbin',
      resolution: 0,
      sumScale: 1,
      scratchTileSize: 4,
      cells: view('uint32x2', 8),
      values: view('float32', 8),
      output: table(true)
    }).getCommandNodes(graph);
    expect(getParsedKernelSources(nodes).size).toBeGreaterThan(0);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    for (const kernel of kernels)
      expect(kernel.source.match(/@binding\(/g)?.length ?? 0).toBeLessThanOrEqual(8);
    expect(kernels.some(kernel => /^wide-tiles-tile-\d+-saturate-sums$/.test(kernel.id))).toBe(
      false
    );
    expect(kernels.find(kernel => kernel.id === 'wide-tiles-sums-merge-0')?.source).toContain(
      'sourceGuards'
    );
  } finally {
    device.destroy();
  }
});

it('tiled row-clamp status is filtered by the retained union rank (earlier-fix note)', () => {
  const {device, graph, view, table} = createScene();
  try {
    const nodes = new GPUCellAggregation({
      id: 'retained-tiles',
      family: 'quadbin',
      resolution: 0,
      scratchTileSize: 4,
      cells: view('uint32x2', 8),
      values: view('float32', 8),
      output: table(true)
    }).getCommandNodes(graph);
    const flag = getGPUCommandNodeKernelSources(nodes).find(
      kernel => kernel.id === 'retained-tiles-sums-flag-0'
    );
    expect(flag?.source).toContain('destination < cellLevelField');
    expect(flag?.source).toContain('rowOverflow');
  } finally {
    device.destroy();
  }
});

it('pyramid carries internal saturation flags through intervening levels (B6)', () => {
  const {device, graph, view, table} = createScene();
  try {
    const nodes = new GPUCellPyramid({
      id: 'flag-pyramid',
      family: 'quadbin',
      resolutions: [2, 1, 0],
      cells: view('uint32x2', 1),
      values: view('float32', 1),
      output: {levels: [table(false), table(false), table(true)]}
    }).getCommandNodes(graph);
    expect(getParsedKernelSources(nodes).size).toBeGreaterThan(0);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    for (const kernel of kernels)
      expect(kernel.source.match(/@binding\(/g)?.length ?? 0).toBeLessThanOrEqual(8);
    expect(kernels.some(kernel => kernel.id === 'flag-pyramid-level-0-sum-status')).toBe(true);
    expect(
      kernels.find(kernel => kernel.id === 'flag-pyramid-level-1-sum-status')?.source
    ).toContain('sumOverflowIn0');
    expect(
      kernels.find(kernel => kernel.id === 'flag-pyramid-level-2-sum-status')?.source
    ).toContain('sumOverflowIn0');
  } finally {
    device.destroy();
  }
});
