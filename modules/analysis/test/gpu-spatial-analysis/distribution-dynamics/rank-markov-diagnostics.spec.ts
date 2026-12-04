// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURankMarkov} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov';
import {createRankMarkovTiledDiagnosticNodes} from '../../../src/gpu-spatial-analysis/distribution-dynamics/rank-markov-diagnostics';
import {
  GPURankMarkovOperation,
  type RankMarkovOperationProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov-operation';
import {AnalysisRig} from '../catchment-accessibility/rig';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getRankDiagnosticsOracle,
  makeAveragePanel,
  makeOrdinalPanel,
  makePivotTilePanel
} from './rank-markov-diagnostics-oracle';

const STATIONARY_RELATIVE_TOLERANCE = 2e-6;

function expectSteadyStates(actual: ArrayLike<number>, expected: number[], exact: boolean = false) {
  expect(actual.length).toBe(expected.length);
  for (const [state, probability] of expected.entries()) {
    if (Number.isNaN(probability)) {
      expect(actual[state], `state ${state}`).toBeNaN();
    } else if (exact || probability === 0) {
      expect(actual[state], `state ${state}`).toBe(Math.fround(probability));
    } else {
      expect(Math.abs(actual[state] - probability) / probability, `state ${state}`).toBeLessThan(
        STATIONARY_RELATIVE_TOLERANCE
      );
    }
  }
}

async function checkOperation(
  panel: ReturnType<typeof makeOrdinalPanel>,
  options: Pick<RankMarkovOperationProps, 'tieOrder' | 'missingPanel' | 'rankingMethod'> = {}
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const expected = getRankDiagnosticsOracle(panel);
  const actual = await runOperationGraph(device, {
    inputs: {values: {format: 'float32', values: panel.values}},
    operations: [
      new GPURankMarkovOperation({
        values: 'values',
        rowCount: panel.rowCount,
        periodCount: panel.periodCount,
        ...options,
        output: {
          ranks: 'ranks',
          counts: 'counts',
          probabilities: 'probabilities',
          rowTotals: 'rowTotals',
          ignored: 'ignored',
          steadyStates: 'steadyStates',
          stateSparsity: 'stateSparsity',
          status: {converged: 'converged'}
        }
      })
    ],
    outputs: [
      'ranks',
      'counts',
      'probabilities',
      'rowTotals',
      'ignored',
      'steadyStates',
      'stateSparsity',
      'converged'
    ]
  });
  expect([...actual['ranks']]).toEqual([...panel.ranks]);
  expect([...actual['counts']]).toEqual([...expected.counts]);
  expect([...actual['rowTotals']]).toEqual([...expected.rowTotals]);
  expect([...actual['ignored']]).toEqual([expected.ignored]);
  let maximumProbabilityError = 0;
  for (const [index, probability] of expected.probabilities.entries()) {
    maximumProbabilityError = Math.max(
      maximumProbabilityError,
      Math.abs(actual['probabilities'][index] - probability)
    );
  }
  expect(maximumProbabilityError).toBeLessThan(2e-7);
  expect([...actual['stateSparsity']]).toEqual(expected.stateSparsity);
  expect([...actual['converged']]).toEqual([expected.converged]);
  expectSteadyStates(actual['steadyStates'], expected.steadyStates, panel.stateCount === 64);
}

for (const stateCount of [64, 65]) {
  it(`solves a directed rank cycle with ${stateCount} states`, async () => {
    await checkOperation(makeOrdinalPanel(stateCount, 'cycle'), {tieOrder: 'row-id'});
  });
}

it('uses state 256 in both reductions of the final pivot at 258 states', async () => {
  await checkOperation(makePivotTilePanel(), {tieOrder: 'row-id'});
});

for (const rankingMethod of ['pairwise', 'sorted'] as const) {
  it(`preserves doubled ties and interior interpolation on the ${rankingMethod} route`, async () => {
    await checkOperation(makeAveragePanel('interpolated'), {
      tieOrder: 'average',
      missingPanel: 'interpolate',
      rankingMethod
    });
  });
}

for (const kind of ['drains', 'entered-only'] as const) {
  it(`withholds steady states for the average-rank ${kind} fixture`, async () => {
    await checkOperation(makeAveragePanel(kind), {tieOrder: 'average'});
  });
}

it('routes a sparsity-only Rank Markov operation above 64 states', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const panel = makeOrdinalPanel(65, 'cycle');
  const result = await runOperationGraph(device, {
    inputs: {values: {format: 'float32', values: panel.values}},
    operations: [
      new GPURankMarkovOperation({
        values: 'values',
        rowCount: panel.rowCount,
        periodCount: panel.periodCount,
        output: {ranks: 'ranks', counts: 'counts', stateSparsity: 'stateSparsity'}
      })
    ],
    outputs: ['stateSparsity']
  });
  expect([...result['stateSparsity']]).toEqual([65, 0]);
});

it('replays sparsity alone across both sides of the five-transition threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stateCount = 257;
  const fourTransitions = getRankDiagnosticsOracle(makeOrdinalPanel(stateCount, 'cycle', 5));
  const fiveTransitions = getRankDiagnosticsOracle(makeOrdinalPanel(stateCount, 'cycle', 6));
  expect(fourTransitions.stateSparsity).toEqual([257, 0]);
  expect(fiveTransitions.stateSparsity).toEqual([0, 0]);
  const rig = new AnalysisRig(device);
  const countsBuffer = device.createBuffer({
    data: fourTransitions.counts,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    // Period count defines a Rank Markov graph. Feed both dense matrices into the same diagnostic
    // nodes to exercise overwrite on one compiled graph with the same bindings.
    const counts = importGraphBuffer(rig.graph, 'sparsity-counts', countsBuffer, 'uint32');
    const stateSparsity = rig.output('uint32', 2);
    rig.graph.add({
      getCommandNodes: graph =>
        createRankMarkovTiledDiagnosticNodes(graph, 'sparsity-replay', stateCount, {
          counts,
          stateSparsity
        })
    });
    const compiled = rig.graph.compile();
    try {
      for (const expected of [fourTransitions, fiveTransitions]) {
        countsBuffer.write(expected.counts);
        submitGraph(device, compiled);
        expect(await rig.readUint(stateSparsity)).toEqual(expected.stateSparsity);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    countsBuffer.destroy();
    rig.destroy();
  }
});

it('rewrites diagnostics on replay with offset destinations and preserves unused capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  const stateCount = 65;
  const firstPanel = makeOrdinalPanel(stateCount, 'cycle');
  const valuesBuffer = device.createBuffer({
    data: firstPanel.values,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const offset = 16;
    const tail = 2;
    const steadyStorage = rig.output('float32', offset + stateCount + tail);
    const sparsityStorage = rig.output('uint32', offset + 2 + tail);
    const convergedStorage = rig.output('uint32', offset + 1 + tail);
    const steadyStates = rig.graph.createDataView(steadyStorage.buffer, {
      format: 'float32',
      length: stateCount + tail,
      byteOffset: offset * 4
    });
    const stateSparsity = rig.graph.createDataView(sparsityStorage.buffer, {
      format: 'uint32',
      length: 2 + tail,
      byteOffset: offset * 4
    });
    const converged = rig.graph.createDataView(convergedStorage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: offset * 4
    });
    const counts = rig.output('uint32', stateCount ** 2);
    const ranks = rig.output('uint32', firstPanel.values.length);
    rig.graph.add(
      new GPURankMarkov({
        values: importGraphBuffer(
          rig.graph,
          'replay-values',
          valuesBuffer,
          'float32',
          ranks.length
        ),
        periodCount: firstPanel.periodCount,
        output: {ranks, counts, steadyStates, stateSparsity, status: {converged}}
      })
    );
    const compiled = rig.graph.compile();
    const floatSentinel = new Float32Array(Uint32Array.of(0x7f7f7f7f).buffer)[0];
    try {
      for (const kind of ['cycle', 'disconnected', 'missing', 'single', 'cycle'] as const) {
        const panel = makeOrdinalPanel(stateCount, kind);
        const oracle = getRankDiagnosticsOracle(panel);
        valuesBuffer.write(panel.values);
        submitGraph(device, compiled);
        expect(await rig.readUint(ranks)).toEqual([...panel.ranks]);
        expect(await rig.readUint(counts)).toEqual([...oracle.counts]);
        const steadyWords = await rig.readFloat(steadyStorage);
        expectSteadyStates(steadyWords.slice(offset, offset + stateCount), oracle.steadyStates);
        expect(steadyWords.slice(0, offset)).toEqual(new Array(offset).fill(floatSentinel));
        expect(steadyWords.slice(-tail)).toEqual(new Array(tail).fill(floatSentinel));
        expect(await rig.readUint(sparsityStorage)).toEqual([
          ...new Array(offset).fill(0x7f7f7f7f),
          ...oracle.stateSparsity,
          ...new Array(tail).fill(0x7f7f7f7f)
        ]);
        expect(await rig.readUint(convergedStorage)).toEqual([
          ...new Array(offset).fill(0x7f7f7f7f),
          oracle.converged,
          ...new Array(tail).fill(0x7f7f7f7f)
        ]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    valuesBuffer.destroy();
    rig.destroy();
  }
});
