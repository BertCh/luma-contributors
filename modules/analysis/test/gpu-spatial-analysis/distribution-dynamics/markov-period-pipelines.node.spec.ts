// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPULISAMarkov,
  GPUSpatialMarkov
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/index';
import {GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/spatial-autocorrelation-parameters';
import {
  getPaddedPeriodStride,
  getPeriodView
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/period-views';
import {
  padToAlignedElementCount,
  getAlignedSubView
} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-maximum-likelihood-nodes';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getGPUCommandNodePipelineKeys
} from '../../utils/gpu-contributor-test-utils';
import {expectValidShaderIdentifiers} from '../../gpu-dataframe/calendar-buckets/chunk-shader-validation.test-utils';

// Rule 12: the period loop must not reach the shader text, overrides or binding offsets. Period
// transients use a 64-element-aligned stride, so every period view has the same offset residue
// and all periods share one pipeline per kernel. Distinct pipeline keys at periods 3 / 4 / 6,
// before the fix (period sub-views at `period * rows`):
//   GPULISAMarkov    rows 37 and 100: 22 / 27 / 37; rows 64 (already aligned): 12 / 12 / 12
//   GPUSpatialMarkov rows 37 and 100: 20 / 21 / 23; rows 64 (already aligned): 18 / 18 / 18
// Local Moran separates classification from its neighbor pass to fit eight storage
// bindings (row-state and integer-count buffers are included). Chunked classification uses runtime
// view offsets instead of pipeline specializations.
// After the default normalized spatial lag (release pass 2026-12-01): GPUSpatialMarkov has 23
// distinct pipeline keys at every row and period count.

const ROW_COUNTS = [37, 64, 65, 100] as const;

function createWeights(graph: GPUCommandGraph, rows: number) {
  return {
    offsets: createTransientView(graph, 'offsets', 'uint32', rows + 1),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', rows * 4),
    weights: createTransientView(graph, 'weights', 'float32', rows * 4)
  };
}

function countLisaPipelines(rows: number, periods: number): number {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id: `lisa-markov-${rows}-${periods}`});
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `v-${Math.random()}`, format, length);
  const nodes = new GPULISAMarkov({
    values: view('float32', rows * periods),
    weights: createWeights(graph, rows),
    periodCount: periods,
    parameters: view('float32', GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH),
    output: {
      counts: view('uint32', 25),
      probabilities: view('float32', 25),
      rowTotals: view('uint32', 5)
    }
  }).getCommandNodes(graph);
  const periodNodes = nodes.filter(node => /-moran-\d+-/.test(node.id));
  const variants = [
    ...new Set(periodNodes.flatMap(node => (node.workload?.variant ? [node.workload.variant] : [])))
  ];
  expect(variants).toEqual(
    expect.arrayContaining([
      'center',
      // Ungated quadrant classification fuses into the local-Moran pass when its bindings fit.
      'local-moran-classify',
      'moments-blocks',
      'moments-correct',
      'moments-deviations',
      'moments-mean',
      'moments-variance',
      'row-states'
    ])
  );
  for (const variant of variants) {
    const dispatches = periodNodes.filter(node => node.workload?.variant === variant);
    expect(dispatches).toHaveLength(periods);
    expect(getGPUCommandNodePipelineKeys(dispatches).size, variant).toBe(1);
    expect(
      new Set(getGPUCommandNodeKernelSources(dispatches).map(kernel => kernel.source)).size,
      variant
    ).toBe(1);
  }
  expectValidShaderIdentifiers(getGPUCommandNodeKernelSources(nodes).map(kernel => kernel.source));
  const count = getGPUCommandNodePipelineKeys(nodes).size;
  device.destroy();
  return count;
}

function countSpatialPipelines(rows: number, periods: number): number {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id: `spatial-markov-${rows}-${periods}`});
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `v-${Math.random()}`, format, length);
  const nodes = new GPUSpatialMarkov({
    values: view('float32', rows * periods),
    classes: view('uint32', rows * periods),
    classCount: 3,
    weights: createWeights(graph, rows),
    periodCount: periods,
    maximumLagClassCount: 2,
    lagParameters: view('float32', 16),
    output: {
      counts: view('uint32', 2 * 9),
      probabilities: view('float32', 2 * 9),
      rowTotals: view('uint32', 6),
      lagBreaks: view('float32', 3),
      lagClassCount: view('uint32', 1)
    }
  }).getCommandNodes(graph);
  const assignment = nodes.filter(node => node.workload?.operation === 'GPUClassAssignment');
  expect(assignment).toHaveLength(1);
  expect(getGPUCommandNodePipelineKeys(assignment).size).toBe(1);
  expectValidShaderIdentifiers(
    getGPUCommandNodeKernelSources(assignment).map(kernel => kernel.source)
  );
  const count = getGPUCommandNodePipelineKeys(nodes).size;
  device.destroy();
  return count;
}

for (const rows of ROW_COUNTS) {
  it(`GPULISAMarkov pipeline count is independent of the period count (rows ${rows})`, () => {
    const base = countLisaPipelines(rows, 3);
    expect(base).toBeGreaterThan(0);
    expect(countLisaPipelines(rows, 4)).toBe(base);
    expect(countLisaPipelines(rows, 6)).toBe(base);
  });

  it(`GPUSpatialMarkov pipeline count is independent of the period count (rows ${rows})`, () => {
    const base = countSpatialPipelines(rows, 3);
    expect(base).toBe(23);
    expect(countSpatialPipelines(rows, 4)).toBe(base);
    expect(countSpatialPipelines(rows, 6)).toBe(base);
  });
}

it('packs an aligned spatial Markov panel when two read-only imports share its core buffer', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 1024, usage: Buffer.STORAGE};
  const shared = device.createBuffer(descriptor);
  try {
    const graph = new GPUCommandGraph(device);
    const panel = graph.importBuffer({id: 'panel', ...descriptor}, shared);
    const edgeWeights = graph.importBuffer({id: 'edge-weights', ...descriptor}, shared);
    const view = <Format extends 'uint32' | 'float32'>(
      id: string,
      format: Format,
      length: number
    ) => createTransientView(graph, id, format, length);
    const nodes = new GPUSpatialMarkov({
      id: 'm',
      values: graph.createDataView(panel, {format: 'float32', length: 192}),
      classes: view('classes', 'uint32', 192),
      classCount: 3,
      weights: {
        offsets: view('offsets', 'uint32', 65),
        neighbors: view('neighbors', 'uint32', 64),
        weights: graph.createDataView(edgeWeights, {
          format: 'float32',
          byteOffset: 768,
          length: 64
        })
      },
      periodCount: 3,
      maximumLagClassCount: 2,
      lagParameters: view('lag-parameters', 'float32', 16),
      output: {
        counts: view('counts', 'uint32', 18),
        probabilities: view('probabilities', 'float32', 18),
        rowTotals: view('row-totals', 'uint32', 6),
        lagBreaks: view('lag-breaks', 'float32', 3),
        lagClassCount: view('lag-class-count', 'uint32', 1)
      }
    }).getCommandNodes(graph);
    expect(nodes[0].id).toBe('m-pack-values');
    expect(nodes.some(node => node.id === 'm-unpack-lag-values')).toBe(true);
    expect(getGPUCommandNodePipelineKeys(nodes).size).toBe(23);
  } finally {
    shared.destroy();
    device.destroy();
  }
});

it('stages an aligned Spatial Markov panel and admits a caller reading the lag buffer prefix', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 1024, usage: Buffer.STORAGE};
  const panel = device.createBuffer(descriptor);
  const lag = device.createBuffer(descriptor);
  try {
    const graph = new GPUCommandGraph(device);
    const panelBuffer = graph.importBuffer({id: 'panel', ...descriptor}, panel);
    const lagBuffer = graph.importBuffer({id: 'lag', ...descriptor}, lag);
    const values = graph.createDataView(panelBuffer, {
      format: 'float32',
      byteOffset: 256,
      length: 192
    });
    const lagValues = graph.createDataView(lagBuffer, {
      format: 'float32',
      byteOffset: 256,
      length: 192
    });
    const prefix = graph.createDataView(lagBuffer, {format: 'float32', length: 1});
    graph.addComputePass({
      id: 'read-lag-prefix',
      dependsOn: ['m-lag-0-lag'],
      resources: [{buffer: prefix, usage: 'storage-read'}],
      compile: () => ({encode: () => {}})
    });
    const nodes = new GPUSpatialMarkov({
      id: 'm',
      values,
      classes: createTransientView(graph, 'classes', 'uint32', 192),
      weights: createWeights(graph, 64),
      periodCount: 3,
      classCount: 3,
      maximumLagClassCount: 2,
      lagParameters: createTransientView(graph, 'lag-parameters', 'float32', 16),
      output: {
        counts: createTransientView(graph, 'counts', 'uint32', 18),
        probabilities: createTransientView(graph, 'probabilities', 'float32', 18),
        rowTotals: createTransientView(graph, 'row-totals', 'uint32', 6),
        lagBreaks: createTransientView(graph, 'lag-breaks', 'float32', 3),
        lagClassCount: createTransientView(graph, 'lag-class-count', 'uint32', 1),
        lagValues
      }
    }).getCommandNodes(graph);
    // Retain the real scheduling declarations and omit backend pipeline creation on NullDevice.
    graph.add(nodes.map(node => ({...node, compile: () => ({encode: () => {}})})));
    graph.compile().destroy();
    expect(nodes[0].id).toBe('m-pack-values');
    expect(nodes.map(node => node.id)).toContain('m-unpack-lag-values');
    expect(getGPUCommandNodePipelineKeys(nodes).size).toBe(23);
  } finally {
    panel.destroy();
    lag.destroy();
    device.destroy();
  }
});

it('packs an aligned caller-owned LISA Markov panel before its per-period Moran passes', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 1024, usage: Buffer.STORAGE};
  const panel = device.createBuffer(descriptor);
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const panelBuffer = graph.importBuffer({id: 'panel', ...descriptor}, panel);
    const values = graph.createDataView(panelBuffer, {
      format: 'float32',
      byteOffset: 256,
      length: 192
    });
    const nodes = new GPULISAMarkov({
      id: 'm',
      values,
      weights: createWeights(graph, 64),
      periodCount: 3,
      parameters: createTransientView(
        graph,
        'moran-parameters',
        'float32',
        GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH
      ),
      output: {counts: createTransientView(graph, 'counts', 'uint32', 25)}
    }).getCommandNodes(graph);
    expect(nodes[0].id).toBe('m-pack-values');
    const pack = getWGSLKernelNodeRecord(graph, 'm-pack-values');
    const secondPeriod = getWGSLKernelNodeRecord(graph, 'm-moran-1-moments-blocks');
    const source = secondPeriod?.bindings.find(binding => binding.name === 'values')?.view;
    expect(source?.buffer).toBe(
      pack?.bindings.find(binding => binding.name === 'padded')?.view.buffer
    );
    expect(source?.byteOffset).toBe(256);
    expect(nodes.map(node => node.id)).toContain('m-states');
  } finally {
    panel.destroy();
    device.destroy();
  }
});

it('rounds period and solver slots to 64 words, including empty and exact lengths', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const [length, expected] of [
      [0, 0],
      [1, 64],
      [63, 64],
      [64, 64],
      [65, 128]
    ]) {
      expect(getPaddedPeriodStride(length)).toBe(expected);
      expect(padToAlignedElementCount(length)).toBe(expected);
    }
    const graph = new GPUCommandGraph(device);
    const length = 65;
    const stride = getPaddedPeriodStride(length);
    const storage = createTransientView(graph, 'slots', 'float32', 3 * stride);
    const period = getPeriodView(graph, storage, 2, length, stride);
    const slot = getAlignedSubView(graph, storage, 2 * padToAlignedElementCount(length), length);
    expect(period.byteOffset).toBe(1024);
    expect(slot.byteOffset).toBe(period.byteOffset);
    expect(slot.length).toBe(period.length);
  } finally {
    device.destroy();
  }
});
