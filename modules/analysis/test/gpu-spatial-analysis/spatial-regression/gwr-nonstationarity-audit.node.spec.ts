// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {expect, it} from 'vitest';
import {createGWRAuditScene} from './gwr-mathematical-audit-fixtures';
import {GWR_NONSTATIONARITY_AUDIT_CASES} from './gwr-nonstationarity-audit-fixtures';
import {
  computeNonstationarityOnCPU,
  getNonstationarityAssignment
} from './geographically-weighted-regression-nonstationarity-oracle';
import {computeGeographicallyWeightedRegressionOnCPU} from './geographically-weighted-regression-oracle';
import {
  createTransientView,
  GPUCommandGraph,
  getViewBindingRange,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {GPUGeographicallyWeightedRegressionNonstationarityTest} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-geographically-weighted-regression-nonstationarity-test';
import {
  getWGSLKernelNodeRecord,
  registerWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {getGPUPermutationParameterValues} from '../../../src/gpu-spatial-analysis/permutation-inference/permutation-parameters';
import {GWR_NONSTATIONARITY_UNDEFINED_CASES} from './gwr-nonstationarity-audit-fixtures';
import {GWR_NONSTATIONARITY_PAIRED_CASE} from './gwr-nonstationarity-audit-fixtures';
import {collectClassParameters, renderClassParameters} from '../../analysis-core/doc-parameters';
import {readDocPage} from '../../analysis-core/doc-program';
import {createGWRReviewHarness} from './gwr-review-test-utils';

it('keeps the nonstationarity generated Parameters block synchronized with its source', () => {
  const entry = collectClassParameters().find(
    item => item.className === 'GPUGeographicallyWeightedRegressionNonstationarityTest'
  );
  expect(entry).toBeDefined();
  const page = readDocPage('gpu-spatial-analysis/operators-regression.md');
  const blocks = Array.from(
    page.matchAll(
      /\{\/\* parameters: GPUGeographicallyWeightedRegressionNonstationarityTest [^\n]+\n([\s\S]*?)\{\/\* \/parameters \*\/\}/g
    )
  );
  expect(blocks).toHaveLength(1);
  expect(blocks[0][1].trim()).toBe(renderClassParameters(entry!, 4).trim());
});

function createNonstationarityKernelFixture(
  rowCount: number,
  permutationCount: number,
  tileRowCount?: number,
  predictorCount = 1
) {
  const device = createNullWebGPUDevice();
  const harness = createGWRReviewHarness(device);
  let serial = 0;
  const transient = <Format extends 'float32' | 'float32x2'>(format: Format, length: number) =>
    createTransientView(harness.graph, `nonstationarity-kernel-${serial++}`, format, length);
  const coefficientCount = predictorCount + 1;
  const coefficients = transient('float32', rowCount * coefficientCount);
  const summary = transient('float32', 4);
  const distribution = transient('float32', (permutationCount + 1) * coefficientCount);
  const parameters = harness.port(
    'uint32',
    getGPUPermutationParameterValues({seed: 12345, permutationCount})
  );
  const table = transient('float32', coefficientCount * 6);
  const contributor = new GPUGeographicallyWeightedRegressionNonstationarityTest({
    positions: transient('float32x2', rowCount),
    predictors: transient('float32', rowCount * predictorCount),
    predictorCount,
    response: transient('float32', rowCount),
    coefficients,
    bandwidthParameters: transient('float32', 5),
    selectedBandwidth: transient('float32', 2),
    maximumBandwidthCount: 1,
    parameters,
    maximumPermutations: permutationCount,
    tileRowCount,
    indexGridSize: false,
    output: {
      table,
      summary,
      standardDeviations: distribution
    }
  });
  const nodes = contributor.getCommandNodes(harness.graph);
  const node = (suffix: string) =>
    nodes.find(command => command.id === `${contributor.id}-${suffix}`)!;
  return {device, harness, node, nodes, coefficients, table, summary, distribution};
}

function runFinishTable(
  spreads: readonly number[],
  coefficientCount: number,
  permutationCount: number
) {
  const rowCount = 8;
  const {device, harness, node, table, summary, distribution} = createNonstationarityKernelFixture(
    rowCount,
    permutationCount,
    undefined,
    coefficientCount - 1
  );
  try {
    const finish = node('finish');
    const {bindings} = harness.record(finish);
    const rows = bindings.find(binding => binding.name === 'rows')!.view;
    const rowData = new Float32Array(rows.length);
    rowData[rowData.length - 1] = rowCount;
    harness.set(rows, rowData);
    harness.set(
      bindings.find(binding => binding.name === 'fitCounts')!.view,
      new Float32Array(permutationCount + 1).fill(rowCount)
    );
    harness.set(distribution, spreads);
    harness.execute([finish]);
    return {table: Float32Array.from(harness.get(table)), summary: harness.get(summary)};
  } finally {
    harness.destroy();
    device.destroy();
  }
}

/** Float32 emulation of the bed78b077 finish table for a complete distribution. */
function getBaseFinishTable(spreads: readonly number[], coefficientCount: number): Float32Array {
  const round = Math.fround;
  const distribution = Float32Array.from(spreads);
  const permutationCount = distribution.length / coefficientCount - 1;
  const table = new Float32Array(coefficientCount * 6);
  for (let coefficient = 0; coefficient < coefficientCount; coefficient++) {
    const observed = distribution[coefficient];
    const anchor = distribution[coefficientCount + coefficient];
    let total = 0;
    let greater = 0;
    for (let run = 1; run <= permutationCount; run++) {
      const value = distribution[run * coefficientCount + coefficient];
      total = round(total + round(value - anchor));
      if (value >= observed) greater++;
    }
    const meanDeviation = round(total / permutationCount);
    const mean = round(anchor + meanDeviation);
    let squares = 0;
    for (let run = 1; run <= permutationCount; run++) {
      const value = distribution[run * coefficientCount + coefficient];
      const deviation = round(round(value - anchor) - meanDeviation);
      squares = round(squares + round(deviation * deviation));
    }
    const simulatedDeviation = round(Math.sqrt(round(squares / permutationCount)));
    table.set(
      [
        observed,
        (greater + 1) / (permutationCount + 1),
        greater,
        mean,
        simulatedDeviation,
        round(observed - mean) / simulatedDeviation
      ],
      coefficient * 6
    );
  }
  return table;
}

it('preserves the legacy finish output words on all four ordinary audit fixtures', () => {
  for (const fixture of GWR_NONSTATIONARITY_AUDIT_CASES) {
    const actual = runFinishTable(fixture.standardDeviations, 3, 5);
    const previousTable = getBaseFinishTable(fixture.standardDeviations, 3);
    expect(new Uint32Array(actual.table.buffer)).toEqual(new Uint32Array(previousTable.buffer));
    expect(actual.summary).toEqual(fixture.summary);
  }
});

it('keeps a finite z-score for an observation much larger than the simulated spread', () => {
  const {table} = runFinishTable([2 ** 35, 0, 0, 0, 2 ** -42, 0], 2, 2);
  expect(Array.from(table.subarray(3, 6))).toEqual([2 ** -43, 2 ** -43, 2 ** 78]);
});

// Release pass round 4: the finish moments and z-score are textually the bed78b077 arithmetic.
// Extreme-scale finish moments (FIX-GWR-FINISH-SCALE) are a post-alpha roadmap row.
it.each([
  1,
  2 ** 50,
  2 ** -45
])('preserves the base z-score word one float32 step above the mean at scale %s', scale => {
  const spreads = [1.75 + 2 ** -23, 4, 1, 1, 1].flatMap(spread => [spread * scale, 0]);
  const {table} = runFinishTable(spreads, 2, 4);
  expect(table[3]).toBe(Math.fround(1.75 * scale));
  expect(new Uint32Array(table.buffer)[5]).toBe(0x33c511a3);
  expect(new Uint32Array(table.buffer)).toEqual(
    new Uint32Array(getBaseFinishTable(spreads, 2).buffer)
  );
});

it.each([
  {rowCount: 32769, permutationCount: 1024, fitsPerDraw: 0, extraFits: 0, rounded: 33555456},
  {rowCount: 32769, permutationCount: 1024, fitsPerDraw: 0, extraFits: 2, rounded: 33555456},
  {rowCount: 32769, permutationCount: 1024, fitsPerDraw: 0, extraFits: 6, rounded: 33555448},
  {rowCount: 2 ** 20, permutationCount: 4097, fitsPerDraw: 1, extraFits: 0, rounded: 4296011776}
])('rounds failed refits once for $rowCount rows, $permutationCount draws and $extraFits extra fits', ({
  rowCount,
  permutationCount,
  fitsPerDraw,
  extraFits,
  rounded
}) => {
  const {device, harness, node, summary} = createNonstationarityKernelFixture(
    rowCount,
    permutationCount
  );
  try {
    const finish = node('finish');
    const {bindings} = harness.record(finish);
    const rows = bindings.find(binding => binding.name === 'rows')!.view;
    const rowData = new Float32Array(rows.length);
    rowData[rowData.length - 1] = rowCount;
    harness.set(rows, rowData);
    const fitCounts = new Float32Array(permutationCount + 1).fill(fitsPerDraw);
    fitCounts[0] = rowCount;
    fitCounts[permutationCount] += extraFits;
    harness.set(bindings.find(binding => binding.name === 'fitCounts')!.view, fitCounts);
    harness.execute([finish]);
    expect(harness.get(summary)).toEqual([permutationCount, rowCount, rowCount, rounded]);
  } finally {
    harness.destroy();
    device.destroy();
  }
});

function runObservedSpread(
  intercepts: readonly number[],
  tileRowCount: number,
  reassociate = false
) {
  const {device, harness, node, nodes, coefficients, distribution} =
    createNonstationarityKernelFixture(intercepts.length, 1, tileRowCount);
  try {
    harness.set(
      coefficients,
      intercepts.flatMap(value => [value, 0])
    );
    const observed = node('observed-tiles');
    harness.set(
      harness.record(observed).bindings.find(binding => binding.name === 'shifts')!.view,
      [intercepts[0], 0]
    );
    const groups = nodes.find(command => command.id.endsWith('-merge-partial-groups'));
    if (reassociate) {
      const record = getWGSLKernelNodeRecord(harness.graph, observed.id)!;
      registerWGSLKernelNodeRecord(harness.graph, {
        ...record,
        source: record.source.replace(/estimate \* (\w+) - shift \* \1/g, '(estimate - shift) * $1')
      });
    }
    harness.execute([
      observed,
      node('batch-reset'),
      ...(groups ? [groups] : []),
      node('batch-0-merge')
    ]);
    return new Float32Array(harness.get(distribution).slice(0, 2));
  } finally {
    harness.destroy();
    device.destroy();
  }
}

/** Feed the first audit permutation's independent fit into the emitted tiles and merge. */
function runMixedSpreads(observed: readonly number[], estimates: readonly number[]) {
  const rowCount = 8;
  const coefficientCount = 3;
  const rowStride = 6;
  const tileRowCount = 3;
  const {device, harness, node, coefficients, distribution} = createNonstationarityKernelFixture(
    rowCount,
    1,
    tileRowCount,
    coefficientCount - 1
  );
  try {
    harness.set(coefficients, observed);
    const anchor = node('anchor');
    harness.set(
      harness.record(anchor).bindings.find(binding => binding.name === 'anchorRow')!.view,
      [0]
    );
    const permuted = node('batch-0-permuted-tiles');
    const {source} = getGPUCommandNodeKernelSources([permuted])[0];
    // Bypass the cooperative shuffle and inject the oracle's coefficients. Both tile
    // accumulation bodies and their common merge run from the emitted shader.
    const executable = source
      .replace(/loadSwapOrNotRounds\(readSeedKey\(\),[^;]+;/, '')
      .replace(/workgroupBarrier\(\);/g, '')
      .replace(
        /fn fitPermuted\([\s\S]+?\n}/,
        `fn fitPermuted(
        location: u32, bandwidth: f32, count: u32, estimate: ptr<function, array<f32, 3>>
      ) -> bool {
        let fitted = array<f32, 24>(${estimates.map(Math.fround).join(', ')});
        for (var column = 0u; column < 3u; column++) {
          (*estimate)[column] = fitted[location * 3u + column];
        }
        return true;
      }`
      );
    expect(executable).toContain('let fitted = array<f32, 24>');
    const bindings = Array.from(
      source.matchAll(
        /@binding\((\d+)\) var<storage, (read|read_write)> (\w+): array<(f32|u32)>;/g
      ),
      ([, index, access, name, type]) => {
        const resource = permuted.resources![Number(index)];
        expect(resource).toHaveProperty('buffer');
        return {
          name,
          view: (resource as {buffer: GraphDataView}).buffer,
          access: access as 'read' | 'read_write',
          type: type as 'f32' | 'u32'
        };
      }
    );
    const record = getWGSLKernelNodeRecord(harness.graph, node('observed-tiles').id)!;
    registerWGSLKernelNodeRecord(harness.graph, {
      ...record,
      id: permuted.id,
      source: executable,
      workgroupSize: [64, 1, 1],
      workgroups: [2, 1, 1],
      constants: {},
      bindings
    });
    const rows = bindings.find(binding => binding.name === 'rows')!.view;
    const rowData = new Float32Array(rows.length);
    for (let row = 0; row < rowCount; row++) rowData[row * rowStride + 2] = 3;
    rowData[rowCount * rowStride] = rowCount;
    harness.set(rows, rowData);
    harness.execute([
      anchor,
      node('observed-tiles'),
      node('batch-reset'),
      permuted,
      node('batch-0-merge')
    ]);
    return Float32Array.from(harness.get(distribution));
  } finally {
    harness.destroy();
    device.destroy();
  }
}

function getLegacySpreadWord(estimates: readonly number[], column: number, anchor: number): number {
  // The bed78b077 permuted kernel accumulated shifted first and second moments
  // serially within each three-row tile and then serially across tiles.
  const round = Math.fround;
  let sum = 0;
  let squares = 0;
  for (let tile = 0; tile < 8; tile += 3) {
    let tileSum = 0;
    let tileSquares = 0;
    for (let row = tile; row < Math.min(tile + 3, 8); row++) {
      const deviation = round(round(estimates[row * 3 + column]) - round(anchor));
      tileSum = round(tileSum + deviation);
      tileSquares = round(tileSquares + round(deviation * deviation));
    }
    sum = round(sum + tileSum);
    squares = round(squares + tileSquares);
  }
  const mean = round(sum / 8);
  const spread = round(Math.sqrt(Math.max(round(round(squares / 8) - round(mean * mean)), 0)));
  return new Uint32Array(Float32Array.of(spread).buffer)[0];
}

it('keeps ordinary permuted spreads when the observed intercepts have opposite-sign extrema', () => {
  const fixture = GWR_NONSTATIONARITY_AUDIT_CASES[0];
  const scene = createGWRAuditScene(fixture.transformed);
  const assignment = getNonstationarityAssignment(8, 12345, 1);
  const {coefficients: estimates} = computeGeographicallyWeightedRegressionOnCPU({
    positions: scene.positions.slice(0, 16),
    predictors: Float32Array.from(
      assignment.flatMap(row => [scene.predictors[2 * row], scene.predictors[2 * row + 1]])
    ),
    response: Float32Array.from(assignment.map(row => scene.response[row])),
    predictorCount: 2,
    settings: {kernel: 'gaussian', bandwidths: [3]}
  });
  const ordinary = runMixedSpreads(fixture.coefficients, estimates);
  expect([...new Uint32Array(ordinary.buffer).slice(3)]).toEqual(
    [0, 1, 2].map(column => getLegacySpreadWord(estimates, column, fixture.coefficients[column]))
  );
  for (const exponent of [24, 127]) {
    const observed = Array<number>(24).fill(0);
    observed[0] = 2 ** exponent;
    observed[3] = -(2 ** exponent);
    const mixed = runMixedSpreads(observed, estimates);
    expect([...mixed.slice(0, 3)]).toEqual([2 ** (exponent - 1), 0, 0]);
    const ordinaryArithmeticWords = [
      getLegacySpreadWord(estimates, 0, estimates[0]),
      getLegacySpreadWord(estimates, 1, 0),
      getLegacySpreadWord(estimates, 2, 0)
    ];
    expect([...new Uint32Array(mixed.buffer).slice(3)]).toEqual(ordinaryArithmeticWords);
    for (let column = 0; column < 3; column++) {
      const expected = fixture.standardDeviations[column + 3];
      expect(Math.abs(mixed[column + 3] - expected), `permuted column ${column}`).toBeLessThan(
        expected * 1e-3
      );
    }
  }
});

it('keeps the observed standard deviation finite when its square exceeds float32', () => {
  expect(Array.from(runObservedSpread([0, 2 ** 65, -(2 ** 65), 0, 0, 0, 0, 0], 3))).toEqual([
    2 ** 64,
    0
  ]);
});

it('scales opposite-sign intercepts before their difference can overflow', () => {
  expect(Array.from(runObservedSpread([2 ** 127, -(2 ** 127), 0, 0, 0, 0, 0, 0], 3, true))).toEqual(
    [2 ** 126, 0]
  );
});

it('rescales a tiny spread before squaring', () => {
  expect(Array.from(runObservedSpread([0, 2 ** -80, -(2 ** -80), 0, 0, 0, 0, 0], 3))).toEqual([
    2 ** -81,
    0
  ]);
});

it.each([1, 3, 8])('merges normal and tiny square terms using tiles of %i rows', tileRows => {
  const normal = 2 ** -63;
  const tiny = 2 ** -64;
  const spread = runObservedSpread([0, normal, -normal, tiny, -tiny, 0, 0, 0], tileRows);
  expect(Array.from(spread)).toEqual([Math.fround(Math.sqrt(5) * 2 ** -65), 0]);
});

it('rounds up a representable subnormal spread', () => {
  const unit = 2 ** -149;
  expect(Array.from(runObservedSpread([0, unit, -unit, unit, -unit, 0, 0, 0], 3))).toEqual([
    unit,
    0
  ]);
});

it('publishes a finite spread at the float32 upper endpoint', () => {
  const maximum = 2 ** 128 - 2 ** 104;
  const intercepts = Array.from({length: 10}, (_, index) => (index % 2 === 0 ? maximum : -maximum));
  expect(Array.from(runObservedSpread(intercepts, 10))).toEqual([maximum, 0]);
});

it('preserves the original ordinary observed spread words', () => {
  const spreads = runObservedSpread([10.125, 0.75, -2.25, 7.125, 1, -8, 14.5, -3.25], 3);
  // Captured by executing the original emitted observed-tile and merge kernels on this input.
  expect(Array.from(new Uint32Array(spreads.buffer))).toEqual([0x40e0c683, 0]);
});

it('matches the population spread when only the last merge group is scaled', () => {
  const unit = 2 ** 51;
  const intercepts = Array<number>(4097).fill(NaN);
  intercepts[0] = 0;
  intercepts[1] = unit;
  intercepts[2] = -unit;
  intercepts[4096] = 2 * unit;
  // The four eligible coefficients are [0, 1, -1, 2] in units of 2^51.
  expect(Array.from(runObservedSpread(intercepts, 1))).toEqual([
    Math.fround(unit * Math.sqrt(1.25)),
    0
  ]);
});

it('withholds CPU inference when the observed pairs fit but both permuted designs are singular', () => {
  const fixture = GWR_NONSTATIONARITY_PAIRED_CASE;
  const actual = computeNonstationarityOnCPU(
    {
      positions: Float32Array.from(fixture.positions),
      predictors: Float32Array.from(fixture.predictors),
      response: Float32Array.from(fixture.response),
      predictorCount: 1
    },
    {kernel: 'bisquare', bandwidths: [1]},
    2,
    12345
  );
  for (let column = 0; column < 2; column++) {
    expect(Number.isFinite(actual.standardDeviations[0][column])).toBe(true);
    expect(
      Math.abs(actual.standardDeviations[0][column] - fixture.standardDeviations[column])
    ).toBeLessThan(1e-10);
  }
  expect(actual.standardDeviations.slice(1).flat().every(Number.isNaN)).toBe(true);
  expect(actual.pseudoPValues).toEqual([NaN, NaN]);
  expect(actual.exceedances).toEqual([NaN, NaN]);
});

it('withholds CPU-reference inference when constant predictors make every local system singular', () => {
  // Eight rows, design [1,1] has rank 1 < 2 at every bandwidth and under every relabelling.
  // All observed/permuted spreads are undefined, so no exceedance or p-value is defined.
  const scene = createGWRAuditScene();
  const actual = computeNonstationarityOnCPU(
    {
      positions: scene.positions.slice(0, 16),
      predictors: new Float32Array(8).fill(1),
      predictorCount: 1,
      response: scene.response.slice(0, 8)
    },
    {kernel: 'gaussian', bandwidths: [3]},
    2,
    12345
  );
  expect(actual.standardDeviations.flat().every(Number.isNaN)).toBe(true);
  expect(actual.pseudoPValues).toEqual([NaN, NaN]);
  expect(actual.exceedances).toEqual([NaN, NaN]);
});

it('rejects an invalid CPU-reference permutation count instead of returning a zero-draw p-value', () => {
  const scene = createGWRAuditScene();
  for (const permutations of [0, -1, 1.5, NaN])
    expect(() =>
      computeNonstationarityOnCPU(scene, {bandwidths: [3]}, permutations, 12345)
    ).toThrow(/computeNonstationarityOnCPU.*permutations/);
});

for (const fixture of GWR_NONSTATIONARITY_UNDEFINED_CASES) {
  it(`publishes independent complete-distribution inference in emitted WGSL: ${fixture.name}`, () => {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const memory = new Map<GraphBufferHandle, ArrayBuffer>();
    let serial = 0;
    const port = <Format extends 'float32' | 'float32x2' | 'uint32'>(
      format: Format,
      values: readonly number[]
    ) => {
      const view = createTransientView(
        graph,
        `finish-audit-${serial++}`,
        format,
        values.length / (format === 'float32x2' ? 2 : 1)
      );
      memory.set(
        view.buffer,
        (format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values)).buffer
      );
      return view;
    };
    const table = port('float32', Array(12).fill(-999));
    const summary = port('float32', Array(4).fill(-999));
    const distribution = port('float32', fixture.standardDeviations);
    const contributor = new GPUGeographicallyWeightedRegressionNonstationarityTest({
      positions: port('float32x2', Array(16).fill(0)),
      predictors: port('float32', Array(8).fill(0)),
      predictorCount: 1,
      response: port('float32', Array(8).fill(0)),
      coefficients: port('float32', Array(16).fill(0)),
      bandwidthParameters: port('float32', [0, 0, 1, 0, 3]),
      maximumBandwidthCount: 1,
      selectedBandwidth: port('float32', [0, 3]),
      parameters: port(
        'uint32',
        Array.from(getGPUPermutationParameterValues({seed: 12345, permutationCount: 2})).map(
          (value, index) =>
            index === 2 && 'permutationCount' in fixture ? fixture.permutationCount : value
        )
      ),
      maximumPermutations: 3,
      indexGridSize: false,
      output: {table, summary, standardDeviations: distribution}
    });
    const finish = contributor.getCommandNodes(graph).find(node => node.id.endsWith('-finish'))!;
    const record = getWGSLKernelNodeRecord(graph, finish.id)!;
    try {
      const bindings = Object.fromEntries(
        record.bindings.map((binding, index) => {
          if (!memory.has(binding.view.buffer))
            memory.set(binding.view.buffer, new ArrayBuffer(binding.view.buffer.byteLength));
          if (binding.name === 'fitCounts')
            new Float32Array(memory.get(binding.view.buffer)!).set(fixture.fitCounts);
          if (binding.name === 'rows') new Float32Array(memory.get(binding.view.buffer)!)[40] = 8;
          const range = getViewBindingRange(binding.view);
          return [
            index,
            new Uint8Array(memory.get(binding.view.buffer)!, range.offset, range.size)
          ];
        })
      );
      const source = record.source
        .replace(/^\s*_\s*=.*;$/gm, '')
        .replace(/@workgroup_size\((\d+)\)/, '@workgroup_size($1, 1, 1)');
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        'main',
        [...record.workgroups],
        {0: bindings},
        {constants: record.constants}
      );
      const maximumDifferences = {table: 0, summary: 0};
      for (const [name, view, expected] of [
        ['table', table, fixture.table],
        ['summary', summary, fixture.summary]
      ] as const) {
        const actual = new Float32Array(memory.get(view.buffer)!);
        for (let index = 0; index < expected.length; index++) {
          if (Number.isNaN(expected[index])) expect(actual[index], `${name}[${index}]`).toBeNaN();
          else {
            expect(Number.isFinite(actual[index]), `${name}[${index}]`).toBe(true);
            maximumDifferences[name] = Math.max(
              maximumDifferences[name],
              Math.abs(actual[index] - expected[index])
            );
            expect(Math.abs(actual[index] - expected[index]), `${name}[${index}]`).toBeLessThan(
              1e-6
            );
          }
        }
      }
      console.info(`Nonstationarity finish audit ${fixture.name}`, maximumDifferences);
    } finally {
      device.destroy();
    }
  });
}

for (const fixture of GWR_NONSTATIONARITY_AUDIT_CASES) {
  it(`matches independent conditional Monte Carlo fits: adaptive=${fixture.adaptive}, transformed=${fixture.transformed}`, () => {
    const scene = createGWRAuditScene(fixture.transformed);
    const actual = computeNonstationarityOnCPU(
      scene,
      {
        kernel: fixture.adaptive ? 'bisquare' : 'gaussian',
        bandwidthMode: fixture.adaptive ? 'adaptive' : 'fixed',
        bandwidths: [fixture.adaptive ? 8 : 3]
      },
      5,
      12345
    );
    const differences = {standardDeviations: 0, pseudoPValues: 0, exceedances: 0};
    for (const [index, value] of actual.standardDeviations.flat().entries()) {
      expect(Number.isFinite(value)).toBe(true);
      differences.standardDeviations = Math.max(
        differences.standardDeviations,
        Math.abs(value - fixture.standardDeviations[index])
      );
      expect(Math.abs(value - fixture.standardDeviations[index])).toBeLessThan(1e-10);
    }
    expect(actual.pseudoPValues).toEqual([fixture.table[1], fixture.table[7], fixture.table[13]]);
    expect(actual.exceedances).toEqual([fixture.table[2], fixture.table[8], fixture.table[14]]);
    console.info('Nonstationarity audit maximum absolute differences', differences);
  });
}
