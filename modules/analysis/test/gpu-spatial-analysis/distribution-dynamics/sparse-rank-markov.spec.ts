// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURankMarkov} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov';
import {
  GPUSparseRankMarkov,
  type GPUSparseRankMarkovOutput
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/sparse-rank-markov/index';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {AnalysisRig} from '../catchment-accessibility/rig';
import {
  expandRankMarkovCounts,
  getSparseRankMarkovOracle,
  makeDirectedRankPanel,
  makeInterpolatedRankPanel
} from './sparse-rank-markov-oracle';

const UNWRITTEN = 0x7f7f7f7f;

function makeOutput(
  rig: AnalysisRig,
  panelLength: number,
  stateCount: number,
  entryCapacity: number
) {
  const emptyEntries =
    entryCapacity === 0 ? createTransientView(rig.graph, 'empty-entries', 'uint32', 0) : undefined;
  return {
    ranks: rig.output('uint32', panelLength),
    rowOffsets: rig.output('uint32', stateCount + 1),
    columnIndices: emptyEntries ?? rig.output('uint32', entryCapacity),
    counts: emptyEntries ?? rig.output('uint32', entryCapacity),
    ignored: rig.output('uint32', 1),
    status: {
      count: rig.output('uint32', 1),
      requiredCount: rig.output('uint32', 1),
      overflow: rig.output('uint32', 1)
    }
  } satisfies GPUSparseRankMarkovOutput;
}

async function expectSparseResult(
  rig: AnalysisRig,
  output: ReturnType<typeof makeOutput>,
  expected: ReturnType<typeof getSparseRankMarkovOracle>
) {
  const [ranks, rowOffsets, count, requiredCount, overflow, ignored] = await Promise.all([
    rig.readUint(output.ranks),
    rig.readUint(output.rowOffsets),
    rig.readUint(output.status.count),
    rig.readUint(output.status.requiredCount),
    rig.readUint(output.status.overflow),
    rig.readUint(output.ignored)
  ]);
  expect(ranks).toEqual([...expected.dense.ranks]);
  expect(rowOffsets).toEqual(expected.rowOffsets);
  expect(count).toEqual([expected.status.count]);
  expect(requiredCount).toEqual([expected.status.requiredCount]);
  expect(overflow).toEqual([expected.status.overflow]);
  expect(ignored).toEqual([...expected.dense.ignored]);
  const columnIndices = output.columnIndices.length ? await rig.readUint(output.columnIndices) : [];
  const counts = output.counts.length ? await rig.readUint(output.counts) : [];
  expect(columnIndices.slice(0, count[0])).toEqual(expected.columnIndices);
  expect(counts.slice(0, count[0])).toEqual(expected.counts);
  expect(expandRankMarkovCounts(rowOffsets, columnIndices, counts)).toEqual(
    expected.status.overflow
      ? expandRankMarkovCounts(expected.rowOffsets, expected.columnIndices, expected.counts)
      : expected.dense.counts
  );
  return {
    columnIndices,
    counts,
    rowOffsets,
    status: {count: count[0], requiredCount: requiredCount[0], overflow: overflow[0]}
  };
}

for (const rankingMethod of ['pairwise', 'sorted'] as const) {
  it(`reconstructs dense counts from interpolated midranks using ${rankingMethod} ranking`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new AnalysisRig(device);
    try {
      const panel = makeInterpolatedRankPanel();
      const entryCapacity = 9;
      const expected = getSparseRankMarkovOracle(panel, entryCapacity);
      const output = makeOutput(rig, panel.values.length, panel.stateCount, entryCapacity);
      const mobility = rig.output('float32', panel.options.periodCount - 1);
      const values = rig.input(panel.values, 'float32');
      const mask = rig.input(panel.mask, 'uint32');
      const denseOutput = {
        ranks: rig.output('uint32', panel.values.length),
        counts: rig.output('uint32', panel.stateCount ** 2),
        stateSparsity: rig.output('uint32', 2),
        steadyStates: rig.output('float32', panel.stateCount),
        status: {converged: rig.output('uint32', 1)}
      };
      rig.run(
        new GPUSparseRankMarkov({
          ...panel.options,
          values,
          mask,
          rankingMethod,
          output: {...output, mobility}
        }),
        new GPURankMarkov({...panel.options, values, mask, rankingMethod, output: denseOutput})
      );
      const {columnIndices, counts} = await expectSparseResult(rig, output, expected);
      expect(columnIndices.slice(6)).toEqual([UNWRITTEN, UNWRITTEN, UNWRITTEN]);
      expect(counts.slice(6)).toEqual([UNWRITTEN, UNWRITTEN, UNWRITTEN]);
      // These mobility ratios use the original integer-ratio rounding helper.
      expect(await rig.readFloat(mobility)).toEqual([...expected.dense.mobility]);
      expect(await rig.readUint(denseOutput.ranks)).toEqual([...expected.dense.ranks]);
      expect(await rig.readUint(denseOutput.counts)).toEqual([...expected.dense.counts]);
      expect(await rig.readUint(denseOutput.stateSparsity)).toEqual([
        ...expected.dense.stateSparsity
      ]);
      expect(await rig.readUint(denseOutput.status.converged)).toEqual([0]);
      expect((await rig.readFloat(denseOutput.steadyStates)).every(Number.isNaN)).toBe(true);
    } finally {
      rig.destroy();
    }
  });
}

for (const {mode, entryCapacity, expectedColumns} of [
  {mode: 'geographic-rank', entryCapacity: 0, expectedColumns: []},
  {mode: 'geographic-rank', entryCapacity: 4, expectedColumns: [1, 2, 0]},
  {mode: 'full-rank', entryCapacity: 4, expectedColumns: [2, 0, 1]}
] as const) {
  it(`counts directed ${mode} pairs with entry capacity ${entryCapacity}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new AnalysisRig(device);
    try {
      const panel = makeDirectedRankPanel(mode);
      const output = makeOutput(rig, panel.values.length, panel.stateCount, entryCapacity);
      rig.run(
        new GPUSparseRankMarkov({
          ...panel.options,
          values: rig.input(panel.values, 'float32'),
          mask: rig.input(panel.mask, 'uint32'),
          output
        })
      );
      const {columnIndices, rowOffsets, status} = await expectSparseResult(
        rig,
        output,
        getSparseRankMarkovOracle(panel, entryCapacity)
      );
      expect(columnIndices.slice(0, expectedColumns.length)).toEqual(expectedColumns);
      if (entryCapacity === 0) {
        expect(rowOffsets).toEqual([0, 0, 0, 0, 0]);
        expect(status).toEqual({count: 0, requiredCount: 3, overflow: 1});
      }
    } finally {
      rig.destroy();
    }
  });
}

it('replays overflow, a single absorbing pair, and an empty panel while preserving entry tails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  const panel = makeInterpolatedRankPanel();
  const maskBuffer = device.createBuffer({
    data: panel.mask,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const entryCapacity = 4;
    const output = makeOutput(rig, panel.values.length, panel.stateCount, entryCapacity);
    const offsetWords = 3;
    const storage = rig.output('uint32', entryCapacity + offsetWords + 1);
    const offsetColumns = rig.graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: entryCapacity,
      byteOffset: offsetWords * Uint32Array.BYTES_PER_ELEMENT
    });
    rig.graph.add(
      new GPUSparseRankMarkov({
        ...panel.options,
        values: rig.input(panel.values, 'float32'),
        mask: importGraphBuffer(rig.graph, 'replay-mask', maskBuffer, 'uint32', panel.mask.length),
        output: {...output, columnIndices: offsetColumns}
      })
    );
    const compiled = rig.graph.compile();
    try {
      const emptyMask = new Uint32Array(panel.mask.length);
      const singleMask = Uint32Array.of(1, 0, 0, 0, 0);
      const storedColumns = Array<number>(entryCapacity).fill(UNWRITTEN);
      const storedCounts = Array<number>(entryCapacity).fill(UNWRITTEN);
      for (const mask of [panel.mask, singleMask, emptyMask, panel.mask]) {
        const expected = getSparseRankMarkovOracle({...panel, mask}, entryCapacity);
        maskBuffer.write(mask);
        submitGraph(device, compiled);
        expect(await rig.readUint(output.ranks)).toEqual([...expected.dense.ranks]);
        expect(await rig.readUint(output.rowOffsets)).toEqual(expected.rowOffsets);
        expect(await rig.readUint(output.status.count)).toEqual([expected.status.count]);
        expect(await rig.readUint(output.status.requiredCount)).toEqual([
          expected.status.requiredCount
        ]);
        expect(await rig.readUint(output.status.overflow)).toEqual([expected.status.overflow]);
        expect(await rig.readUint(output.ignored)).toEqual([...expected.dense.ignored]);
        storedColumns.splice(0, expected.status.count, ...expected.columnIndices);
        storedCounts.splice(0, expected.status.count, ...expected.counts);
        expect(await rig.readUint(storage)).toEqual([
          ...Array<number>(offsetWords).fill(UNWRITTEN),
          ...storedColumns,
          UNWRITTEN
        ]);
        expect(await rig.readUint(output.counts)).toEqual(storedCounts);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    maskBuffer.destroy();
    rig.destroy();
  }
});

it('aggregates runs that cross workgroups and excludes the final missing run', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    const periodCount = 260;
    const rowCount = 3;
    const values = Float32Array.from(
      {length: rowCount * periodCount},
      (_, index) => rowCount - (index % rowCount)
    );
    const output = makeOutput(rig, values.length, rowCount, 3);
    rig.run(
      new GPUSparseRankMarkov({
        values: rig.input(values, 'float32'),
        mask: rig.input(Uint32Array.of(1, 1, 0), 'uint32'),
        periodCount,
        output
      })
    );
    expect(await rig.readUint(output.rowOffsets)).toEqual([0, 1, 2, 2]);
    expect(await rig.readUint(output.columnIndices)).toEqual([0, 1, UNWRITTEN]);
    expect(await rig.readUint(output.counts)).toEqual([259, 259, UNWRITTEN]);
    expect(await rig.readUint(output.ignored)).toEqual([259]);
    expect(await rig.readUint(output.status.count)).toEqual([2]);
    expect(await rig.readUint(output.status.requiredCount)).toEqual([2]);
    expect(await rig.readUint(output.status.overflow)).toEqual([0]);
  } finally {
    rig.destroy();
  }
});

it('stores the highest doubled-rank pair in the unsigned key range without a square table', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    const rowCount = 32768;
    const stateCount = 2 * rowCount - 1;
    const values = Float32Array.from({length: 2 * rowCount}, (_, index) => 1 + (index % rowCount));
    const output = makeOutput(rig, values.length, stateCount, rowCount);
    rig.run(
      new GPUSparseRankMarkov({
        values: rig.input(values, 'float32'),
        periodCount: 2,
        tieOrder: 'average',
        output
      })
    );
    // Each doubled rank has one self-transition. Location order presents the keys largest first.
    // Every key is a multiple of 65536, so sorting only the low 16 bits preserves the wrong order.
    expect(await rig.readUint(output.rowOffsets)).toEqual(
      Array.from({length: stateCount + 1}, (_, state) => Math.ceil(state / 2))
    );
    expect(await rig.readUint(output.columnIndices)).toEqual(
      Array.from({length: rowCount}, (_, row) => 2 * row)
    );
    expect(await rig.readUint(output.counts)).toEqual(new Array(rowCount).fill(1));
    expect(await rig.readUint(output.status.count)).toEqual([rowCount]);
    expect(await rig.readUint(output.status.requiredCount)).toEqual([rowCount]);
    expect(await rig.readUint(output.status.overflow)).toEqual([0]);
    expect(await rig.readUint(output.ignored)).toEqual([0]);
  } finally {
    rig.destroy();
  }
});
