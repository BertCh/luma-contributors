// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUColumnProfileParameterLength,
  getGPUColumnProfileParameterValues,
  GPU_COLUMN_PROFILE_STATISTIC,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT,
  GPUColumnProfile,
  type GPUColumnProfileProps
} from '../../../src/dataframe-analysis/column-profile/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getGPUCommandNodePipelineKeys
} from '../../utils/gpu-contributor-test-utils';
import {
  computeColumnProfileOracle,
  estimateHyperLogLog,
  fmix32,
  getOracleBin,
  resolveOracleDomain
} from './column-profile-oracle';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';

let serial = 0;

function createProps(
  graph: GPUCommandGraph,
  overrides: Partial<GPUColumnProfileProps> = {}
): GPUColumnProfileProps {
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  return {
    columns: [
      {values: view('float32', 100)},
      {values: view('uint32', 100), kind: 'category', categoryCount: 7}
    ],
    mask: view('uint32', 100),
    parameters: view('float32', 4),
    histogramBinCount: 8,
    hyperLogLogPrecision: 6,
    topCategoryCount: 3,
    output: {
      statistics: view('float32', 2 * GPU_COLUMN_PROFILE_STATISTIC_COUNT),
      counts: view('uint32', 4),
      histograms: view('uint32', 16),
      hyperLogLogRegisters: view('uint32', 128),
      topCategories: view('uint32', 6),
      topCategoryCounts: view('uint32', 6)
    },
    ...overrides
  };
}

function expectThrows(
  overrides: (graph: GPUCommandGraph) => Partial<GPUColumnProfileProps>,
  message: RegExp
): void {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  expect(() => new GPUColumnProfile(createProps(graph, overrides(graph)))).toThrow(message);
  device.destroy();
}

it('GPUColumnProfile parameter helper packs domains column-major', () => {
  expect(getGPUColumnProfileParameterLength(3)).toBe(6);
  const values = getGPUColumnProfileParameterValues([[1, 2], undefined, {minimum: 5}], 3);
  expect(values[0]).toBe(1);
  expect(values[1]).toBe(2);
  expect(Number.isNaN(values[2])).toBe(true);
  expect(Number.isNaN(values[3])).toBe(true);
  expect(values[4]).toBe(5);
  expect(Number.isNaN(values[5])).toBe(true);
  expect(getGPUColumnProfileParameterValues([[1, 2]], 2).length).toBe(4);
  const target = new Float32Array(4);
  expect(
    getGPUColumnProfileParameterValues(
      [
        [3, 4],
        [5, 6]
      ],
      2,
      target
    )
  ).toBe(target);
  expect(Array.from(target)).toEqual([3, 4, 5, 6]);
  expect(() =>
    getGPUColumnProfileParameterValues(
      [
        [1, 2],
        [3, 4]
      ],
      1
    )
  ).toThrow(/exceed/);
  expect(() => getGPUColumnProfileParameterValues([], 0)).toThrow(/columnCount must be an integer/);
  expect(() => getGPUColumnProfileParameterValues([[1, 2]], 2, new Float32Array(3))).toThrow(
    /must hold 4/
  );
});

it('GPUColumnProfile statistic layout is dense and unique', () => {
  const fields = Object.values(GPU_COLUMN_PROFILE_STATISTIC).sort((a, b) => a - b);
  expect(fields).toEqual(Array.from({length: GPU_COLUMN_PROFILE_STATISTIC_COUNT}, (_, i) => i));
});

it('GPUColumnProfile emits deterministic node IDs', () => {
  const ids = () => {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUColumnProfile(createProps(graph, {id: 'profile'}));
    const nodeIds = contributor.getCommandNodes(graph).map(node => node.id);
    device.destroy();
    return nodeIds;
  };
  const first = ids();
  expect(first).toEqual(ids());
  expect(new Set(first).size).toBe(first.length);
  expect(first).toContain('profile-init');
  expect(first).toContain('profile-column-0-moments-tile');
  expect(first).toContain('profile-column-1-moments-tile');
  expect(first).toContain('profile-moments-merge');
  expect(first).toContain('profile-domain');
  expect(first).toContain('profile-column-0-histogram');
  expect(first).not.toContain('profile-column-1-histogram');
  expect(first).toContain('profile-column-1-category-counts');
  expect(first).toContain('profile-column-1-top-categories');
  expect(first).toContain('profile-column-0-finish');
  expect(first.every(id => id.startsWith('profile-'))).toBe(true);
});

it('GPUColumnProfile pipelines do not grow with the column count', () => {
  const build = (kind: 'numeric' | 'category' | 'mixed', columnCount: number) => {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const columns = Array.from({length: columnCount}, (_, column) =>
      kind === 'numeric' || (kind === 'mixed' && column === 0)
        ? {values: createTransientView(graph, `n-${serial++}`, 'float32', 100)}
        : {
            values: createTransientView(graph, `c-${serial++}`, 'uint32', 100),
            kind: 'category' as const,
            categoryCount: 11 + column
          }
    );
    const contributor = new GPUColumnProfile({
      ...props,
      columns,
      parameters: createTransientView(graph, `p-${serial++}`, 'float32', 2 * columnCount),
      output: {
        statistics: createTransientView(
          graph,
          `s-${serial++}`,
          'float32',
          columnCount * GPU_COLUMN_PROFILE_STATISTIC_COUNT
        ),
        counts: createTransientView(graph, `k-${serial++}`, 'uint32', 2 * columnCount),
        histograms: createTransientView(graph, `h-${serial++}`, 'uint32', 8 * columnCount),
        hyperLogLogRegisters: createTransientView(
          graph,
          `r-${serial++}`,
          'uint32',
          64 * columnCount
        ),
        topCategories: createTransientView(graph, `t-${serial++}`, 'uint32', 3 * columnCount),
        topCategoryCounts: createTransientView(graph, `u-${serial++}`, 'uint32', 3 * columnCount)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    device.destroy();
    return nodes;
  };
  for (const kind of ['numeric', 'category', 'mixed'] as const) {
    const two = build(kind, 2);
    const three = build(kind, 3);
    expect(getGPUCommandNodePipelineKeys(two).size, kind).toBe(
      getGPUCommandNodePipelineKeys(three).size
    );
    for (const {id, source} of getGPUCommandNodeKernelSources(three)) {
      expect(() => new WgslReflect(source), id).not.toThrow();
    }
  }
});

it('GPUColumnProfile skips optional nodes when outputs are absent', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const contributor = new GPUColumnProfile({
    ...props,
    mask: undefined,
    parameters: undefined,
    output: {statistics: props.output.statistics}
  });
  const ids = contributor.getCommandNodes(graph).map(node => node.id);
  expect(ids.some(id => id.includes('histogram'))).toBe(false);
  expect(ids.some(id => id.includes('domain'))).toBe(false);
  expect(ids.some(id => id.includes('category-counts'))).toBe(false);
  expect(ids.some(id => id.includes('top-categories'))).toBe(false);
  device.destroy();
});

it('GPUColumnProfile validates its properties', () => {
  expectThrows(() => ({columns: []}), /column count must be an integer in \[1, 16\]/);
  expectThrows(
    graph => ({
      columns: Array.from({length: 17}, () => ({
        values: createTransientView(graph, `many-${serial++}`, 'float32', 100)
      }))
    }),
    /column count must be an integer in \[1, 16\]/
  );
  expectThrows(() => ({histogramBinCount: 0}), /histogramBinCount/);
  expectThrows(() => ({histogramBinCount: 2.5}), /histogramBinCount/);
  expectThrows(() => ({hyperLogLogPrecision: 3}), /hyperLogLogPrecision/);
  expectThrows(() => ({hyperLogLogPrecision: 17}), /hyperLogLogPrecision/);
  expectThrows(() => ({topCategoryCount: 65}), /topCategoryCount/);
  expectThrows(() => ({topCategoryCount: 0}), /topCategoryCount/);
  expectThrows(
    graph => ({
      columns: [
        {values: createTransientView(graph, `a-${serial++}`, 'float32', 100)},
        {values: createTransientView(graph, `b-${serial++}`, 'float32', 99)}
      ]
    }),
    /length must equal/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: createTransientView(graph, `c-${serial++}`, 'uint32', 100),
          kind: 'category',
          categoryCount: 0
        }
      ]
    }),
    /categoryCount/
  );
  expectThrows(
    graph => ({
      columns: [{values: createTransientView(graph, `d-${serial++}`, 'uint32', 100) as never}]
    }),
    /float32/
  );
  expectThrows(
    graph => ({mask: createTransientView(graph, `m-${serial++}`, 'uint32', 99)}),
    /mask length/
  );
  expectThrows(
    graph => ({parameters: createTransientView(graph, `p-${serial++}`, 'float32', 3)}),
    /parameters must hold 4/
  );
  expectThrows(
    graph => ({
      output: {statistics: createTransientView(graph, `s-${serial++}`, 'float32', 21)}
    }),
    /output.statistics must hold 22/
  );
  expectThrows(
    graph => ({
      output: {
        statistics: createTransientView(graph, `s-${serial++}`, 'float32', 22),
        histograms: createTransientView(graph, `h-${serial++}`, 'uint32', 15)
      }
    }),
    /output.histograms must hold 16/
  );
  expectThrows(
    graph => ({
      output: {
        statistics: createTransientView(graph, `s-${serial++}`, 'float32', 22),
        topCategories: createTransientView(graph, `t-${serial++}`, 'uint32', 6)
      }
    }),
    /go together/
  );
  expectThrows(graph => {
    const column = createTransientView(graph, `alias-${serial++}`, 'float32', 100);
    return {
      columns: [{values: column}],
      output: {statistics: column as never}
    };
  }, /outputs must not share buffers|output.statistics must hold/);
});

it('GPUColumnProfile rejects views from another graph', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const other = new GPUCommandGraph(device);
  const contributor = new GPUColumnProfile(createProps(graph));
  expect(() => contributor.getCommandNodes(other)).toThrow(/must belong to the target graph/);
  device.destroy();
});

it('column profile oracle computes moments, nulls, infinities and masks', () => {
  const values = Float32Array.from([1, 2, 3, NaN, Infinity, -Infinity, 4, -0, 0, 99]);
  const mask = Uint32Array.from([1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
  const [result] = computeColumnProfileOracle({
    columns: [{kind: 'numeric', values}],
    mask,
    histogramBinCount: 4,
    precision: 6,
    topCategoryCount: 2
  });
  expect(result.count).toBe(8);
  expect(result.nullCount).toBe(1);
  expect(result.minimum).toBe(-Infinity);
  expect(result.maximum).toBe(Infinity);
  expect(result.sum).toBe(10);
  expect(result.mean).toBeCloseTo(10 / 6, 12);
  expect(result.variance).toBeCloseTo(
    [1, 2, 3, 4, 0, 0].reduce((total, value) => total + (value - 10 / 6) ** 2, 0) / 6,
    12
  );
  // Auto domain is the finite range [-0, 4]; 6 finite rows land in bins of width 1.
  expect(result.histogram.reduce((a, b) => a + b, 0)).toBe(6);
  expect(Object.is(result.minimum, -Infinity)).toBe(true);
  const [signed] = computeColumnProfileOracle({
    columns: [{kind: 'numeric', values: Float32Array.from([0, -0, 0])}],
    histogramBinCount: 2,
    precision: 4,
    topCategoryCount: 1
  });
  expect(Object.is(signed.minimum, -0)).toBe(true);
  expect(signed.trueDistinct).toBe(1);
  expect(signed.histogram.reduce((a, b) => a + b, 0)).toBe(3);
});

it('column profile oracle handles empty selections and categories', () => {
  const [categories] = computeColumnProfileOracle({
    columns: [
      {
        kind: 'category',
        values: Uint32Array.from([2, 2, 5, 0xffffffff, 9, 1, 1, 1]),
        categoryCount: 6
      }
    ],
    histogramBinCount: 4,
    precision: 5,
    topCategoryCount: 4
  });
  expect(categories.count).toBe(7);
  expect(categories.nullCount).toBe(1);
  expect(categories.overflowCount).toBe(1);
  expect(categories.topCategories).toEqual([1, 2, 5, 0xffffffff]);
  expect(categories.topCategoryCounts).toEqual([3, 2, 1, 0]);
  expect(Array.from(categories.histogram)).toEqual([0, 3, 2, 0]);
  expect(categories.minimum).toBe(1);
  expect(categories.maximum).toBe(9);
  const [none] = computeColumnProfileOracle({
    columns: [{kind: 'numeric', values: Float32Array.from([1, 2])}],
    mask: Uint32Array.from([0, 0]),
    histogramBinCount: 3,
    precision: 4,
    topCategoryCount: 1
  });
  expect(none.count).toBe(0);
  expect(Number.isNaN(none.minimum)).toBe(true);
  expect(Number.isNaN(none.mean)).toBe(true);
  expect(Array.from(none.histogram)).toEqual([0, 0, 0]);
  expect(none.distinctEstimate).toBe(0);
});

it('column profile oracle estimates HyperLogLog from known register sets', () => {
  const precision = 6;
  const m = 64;
  // All registers zero: linear counting gives zero.
  expect(estimateHyperLogLog(new Uint32Array(m), precision)).toBe(0);
  // One occupied register of rank 1: linear counting m * ln(m / (m - 1)).
  const single = new Uint32Array(m);
  single[3] = 1;
  expect(estimateHyperLogLog(single, precision)).toBeCloseTo(m * Math.log(m / (m - 1)), 12);
  // Every register at rank 3: raw = alpha * m^2 / (m / 8), above the small-range threshold.
  const full = new Uint32Array(m).fill(3);
  expect(estimateHyperLogLog(full, precision)).toBeCloseTo((0.709 * m * m) / (m / 8), 9);
  // Mixed: ten zeros out of 64, raw below 2.5 m uses linear counting.
  const mixed = new Uint32Array(m).fill(1);
  for (let index = 0; index < 10; index++) {
    mixed[index] = 0;
  }
  expect(estimateHyperLogLog(mixed, precision)).toBeCloseTo(m * Math.log(m / 10), 12);
  // Large precision alpha.
  const big = new Uint32Array(4096).fill(10);
  expect(estimateHyperLogLog(big, 12)).toBeCloseTo(
    ((0.7213 / (1 + 1.079 / 4096)) * 4096 * 4096) / (4096 / 1024),
    6
  );
  // The estimate tracks the true distinct count within a few standard errors.
  const rows = Float32Array.from({length: 50000}, (_, row) => (row * 7919) % 20011);
  const [result] = computeColumnProfileOracle({
    columns: [{kind: 'numeric', values: rows}],
    histogramBinCount: 4,
    precision: 12,
    topCategoryCount: 1
  });
  expect(result.trueDistinct).toBe(20011);
  expect(Math.abs(result.distinctEstimate - 20011) / 20011).toBeLessThan((4 * 1.04) / 64);
  expect(fmix32(0)).toBe(0);
  expect(fmix32(1)).toBe(0x514e28b7);
});

it('column profile oracle bins follow the official ratio rule', () => {
  const domain = resolveOracleDomain(0, 1, 10);
  expect(domain.mode).toBe(1);
  expect(getOracleBin(0, 0, 1, 10)).toBe(0);
  expect(getOracleBin(1, 0, 1, 10)).toBe(9);
  expect(getOracleBin(Math.fround(0.3), 0, 1, 10)).toBeGreaterThanOrEqual(2);
  // -0.875 is exactly edge 5 of 30 bins over [-3.5, 12.25] (2.625 / 15.75 = 1 / 6): bin 5.
  expect(getOracleBin(-0.875, -3.5, 12.25, 30)).toBe(5);
  // Values on a 0.125 grid sit 5 i / 21 bins from the minimum; integers give the exact bin.
  for (let index = 0; index <= 126; index++) {
    expect(getOracleBin(-3.5 + 0.125 * index, -3.5, 12.25, 30), `grid value ${index}`).toBe(
      Math.min(Math.floor((5 * index) / 21), 29)
    );
  }
  expect(resolveOracleDomain(2, 2, 4).mode).toBe(2);
  expect(resolveOracleDomain(3, 2, 4).mode).toBe(0);
  expect(resolveOracleDomain(NaN, 2, 4).mode).toBe(0);
  // Finite ordered endpoints whose float32 span overflows are a regular domain (review LUMA-102).
  expect(resolveOracleDomain(-3.4e38, 3.4e38, 4).mode).toBe(1);
});

it('review LUMA-102: a finite domain whose float32 span overflows still counts every row', () => {
  // [-2^127, 0, 2^127] over the same explicit domain, two bins: the edge is 0, which belongs to
  // the upper bin, and the maximum is in the last bin, so the hand count is [1, 2]. Before the fix
  // fround(2^127 - -2^127) = Infinity disabled the domain and the histogram was [0, 0].
  const half = 2 ** 127;
  const [explicit, automatic] = computeColumnProfileOracle({
    columns: [
      {kind: 'numeric', values: Float32Array.from([-half, 0, half])},
      {kind: 'numeric', values: Float32Array.from([-half, 0, half])}
    ],
    domains: [[-half, half], undefined],
    histogramBinCount: 2,
    precision: 4,
    topCategoryCount: 1
  });
  expect(Array.from(explicit.histogram)).toEqual([1, 2]);
  expect(Array.from(automatic.histogram)).toEqual([1, 2]);
  // [-3e38, 3e38], four bins of width 1.5e38 (edges -1.5e38, 0, 1.5e38), hand-binned with
  // floor((v + 3e38) / 6e38 * 4): -3e38 and -1.6e38 in bin 0, 0 and 1e38 in bin 2, 3e38 in bin 3.
  const [wide] = computeColumnProfileOracle({
    columns: [{kind: 'numeric', values: Float32Array.from([-3e38, -1.6e38, 0, 1e38, 3e38])}],
    // The packed domain is float32, as the GPU reads it.
    domains: [[Math.fround(-3e38), Math.fround(3e38)]],
    histogramBinCount: 4,
    precision: 4,
    topCategoryCount: 1
  });
  expect(Array.from(wide.histogram)).toEqual([2, 0, 2, 1]);
});

/** Runs the recorded lane fold, pairwise merge, record write and numeric publication arithmetic. */
function runProfileMomentPairs(pairs: readonly (readonly [number, number])[], sameLane: boolean) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const profile = new GPUColumnProfile({
      id: 'moment-pairs',
      columns: [{values: createTransientView(graph, 'column', 'float32', 257)}],
      histogramBinCount: 2,
      output: {
        statistics: createTransientView(
          graph,
          'profile',
          'float32',
          GPU_COLUMN_PROFILE_STATISTIC_COUNT
        )
      }
    });
    profile.getCommandNodes(graph);
    const tile = getWGSLKernelNodeRecord(graph, 'moment-pairs-column-0-moments-tile')!;
    const finish = getWGSLKernelNodeRecord(graph, 'moment-pairs-column-0-finish')!;
    // The interpreter cannot synchronize workgroup lanes. Run the same moment update and
    // merge directly, retaining the production moment record and its publication code.
    const declarations = tile.declarations!.split('var<workgroup> sharedMoments')[0];
    const writeRecord = tile.body
      .slice(tile.body.indexOf('partials[base] ='), tile.body.indexOf('let keyBase ='))
      .replaceAll('partials', 'records');
    const publish = finish.body.slice(
      finish.body.indexOf('let recordBase ='),
      finish.body.indexOf('let registerCountFloat =')
    );
    const pairView = createTransientView(graph, 'pairs', 'float32', pairs.length * 2);
    const statistics = createTransientView(
      graph,
      'probe-statistics',
      'float32',
      pairs.length * GPU_COLUMN_PROFILE_STATISTIC_COUNT
    );
    const memory = createCPUGraphMemory();
    memory.write(pairView, Float32Array.from(pairs.flat()));
    const probe = createWGSLKernelNode(graph, {
      id: 'run-moment-pairs',
      operation: tile.operation,
      bindings: [
        getWGSLKernelBinding('pairs', pairView),
        getWGSLKernelBinding('statistics', statistics, 'read_write')
      ],
      invocationCount: pairs.length,
      declarations,
      body: `let first = pairs[pairsOffset + 2u * index];
  let second = pairs[pairsOffset + 2u * index + 1u];
  let leftMoment = appendFiniteMoment(emptyMoments(), first);
  let record = ${
    sameLane
      ? 'appendFiniteMoment(leftMoment, second)'
      : 'mergeMoments(leftMoment, appendFiniteMoment(emptyMoments(), second))'
  };
  var records: array<u32, 8>;
  var keys: array<u32, 4>;
  let base = 0u;
  let recordsOffset = 0u;
  let keysOffset = 0u;
  // Publish from one local moment record per invocation.
  let column = 0u;
  ${writeRecord}
  ${publish.replace('statisticsOffset + column', `statisticsOffset + index`)}`
    });
    executeCommandNodesOnCPU([probe], memory);
    const published = memory.readFloat32(statistics);
    const statistic = GPU_COLUMN_PROFILE_STATISTIC;
    return Float32Array.from(
      pairs.flatMap((_, index) => {
        const base = index * GPU_COLUMN_PROFILE_STATISTIC_COUNT;
        return [
          statistic.mean,
          statistic.variance,
          statistic.sampleVariance,
          statistic.standardDeviation
        ].map(field => published[base + field]);
      })
    );
  } finally {
    device.destroy();
  }
}

it.each([false, true])('publishes extreme profile moments (same lane: %s)', sameLane => {
  const sampleMagnitude = 2 ** 63;
  const firstMagnitude = 3 * 2 ** 62;
  const secondMagnitude = 2 ** 127;
  const pairs = [
    [-sampleMagnitude, sampleMagnitude],
    [-firstMagnitude, firstMagnitude],
    [-secondMagnitude, secondMagnitude],
    [0, secondMagnitude],
    [secondMagnitude, secondMagnitude]
  ] as const;
  expect(Array.from(runProfileMomentPairs(pairs, sameLane))).toEqual([
    0,
    sampleMagnitude ** 2,
    2 * sampleMagnitude ** 2,
    sampleMagnitude,
    0,
    firstMagnitude ** 2,
    Infinity,
    firstMagnitude,
    0,
    Infinity,
    Infinity,
    secondMagnitude,
    secondMagnitude / 2,
    Infinity,
    Infinity,
    secondMagnitude / 2,
    secondMagnitude,
    0,
    0,
    0
  ]);
});

it.each([
  false,
  true
])('retains a normal standard deviation when variance underflows (same lane: %s)', sameLane => {
  const extent = 2 ** -80;
  expect([
    ...runProfileMomentPairs(
      [
        [-extent, extent],
        [0, extent],
        [extent, 0],
        [extent, extent]
      ],
      sameLane
    )
  ]).toEqual([
    0,
    0,
    0,
    extent,
    extent / 2,
    0,
    0,
    extent / 2,
    extent / 2,
    0,
    0,
    extent / 2,
    extent,
    0,
    0,
    0
  ]);
});

it.each([
  false,
  true
])('preserves the previous ordinary profile moment words (same lane: %s)', sameLane => {
  const pairs = Array.from(
    {length: 65},
    (_, index) =>
      [
        Math.fround(1e6 + (index - 32) * 0.77),
        Math.fround(1e6 + ((index % 11) - 5) * 11.13)
      ] as const
  ).concat(
    Array.from(
      {length: 65},
      (_, index) =>
        [Math.fround((index - 32) * 0.013), Math.fround(((index % 11) - 5) * 0.17)] as const
    )
  );
  const round = Math.fround;
  const previous = Float32Array.from(
    pairs.flatMap(([first, second]) => {
      const delta = round(second - first);
      const center = round(delta / 2);
      const squares = sameLane
        ? round(delta * round(delta - center))
        : round(round(delta * delta) * 0.5);
      const variance = round(squares / 2);
      return [round(first + center), variance, squares, Math.sqrt(variance)];
    })
  );
  expect(new Uint32Array(runProfileMomentPairs(pairs, sameLane).buffer)).toEqual(
    new Uint32Array(previous.buffer)
  );
});
