// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getSplatCovarianceValues} from '../../../src/splat-analysis/operations/splat-covariance-wgsl';
import {
  GPUSplatBlockedTransportMorph,
  type GPUSplatTransportBlockDiagnostics
} from '../../../src/splat-analysis/transport-morph/blocked/gpu-splat-blocked-transport-morph';
import {GPUSplatTransportMorph} from '../../../src/splat-analysis/transport-morph/gpu-splat-transport-morph';
import {getGPUSplatTransportMorphParameterValues} from '../../../src/splat-analysis/transport-morph/splat-transport-morph-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  referenceBlockedMarginals,
  sumMass,
  tiledTransportScenes
} from './splat-blocked-transport-morph-reference';
import {
  makeDenseTransportOutput,
  makeTransportDiagnostics,
  makeTransportPairOutput,
  type TransportTestFormat
} from './splat-blocked-transport-morph-test-utils';
import {
  rectangularScenes,
  referenceMorph,
  splat,
  type ReferenceSplat
} from './splat-transport-morph-reference';

const OFFSET = 12;
const GUARD = 173;
const GUARD_FLOAT_WORD = new Uint32Array(new Float32Array([GUARD]).buffer)[0];
const TOLERANCE = 1e-5;
const EPSILON = 2.5;

function makeFixture(device: Device) {
  const fixture = makeSpatialFixture(device);
  const records = new Map<GraphDataView, {buffer: Buffer; words: number}>();
  function view<Format extends TransportTestFormat>(
    format: Format,
    length: number,
    values?: ArrayLike<number>
  ): GraphDataView<Format> {
    const width = format === 'float32x3' ? 3 : format === 'float32x4' ? 4 : 1;
    const words = width * length;
    const storageWords = Math.max(width, words + 1);
    const data =
      format === 'uint32' || format === 'unorm8x4'
        ? new Uint32Array(storageWords).fill(GUARD)
        : new Float32Array(storageWords).fill(GUARD);
    if (values) data.set(values);
    const storage = fixture.view('uint32', data, OFFSET);
    const result = fixture.graph.createDataView(storage.view.buffer, {
      format,
      length,
      byteOffset: OFFSET
    });
    records.set(result, {buffer: storage.buffer, words});
    return result;
  }
  async function read(input: GraphDataView, raw = false): Promise<number[]> {
    const {buffer, words} = records.get(input)!;
    const integers = input.format === 'uint32' || input.format === 'unorm8x4';
    const values =
      integers || raw ? await readIntegers(buffer, OFFSET) : await readFloats(buffer, OFFSET);
    expect(values[words]).toBe(raw && !integers ? GUARD_FLOAT_WORD : GUARD);
    return values.slice(0, words);
  }
  function write(input: GraphDataView, data: Float32Array | Uint32Array, startWord = 0) {
    records.get(input)!.buffer.write(data, OFFSET + 4 * startWord);
  }
  function uploadScene(rows: readonly ReferenceSplat[], packed = false) {
    const rowCount = rows.length;
    const colors = packed
      ? view(
          'unorm8x4',
          rowCount,
          rows.map(row =>
            row.color.reduce(
              (word, value, component) => word | (Math.round(value * 255) << (component * 8)),
              0
            )
          )
        )
      : view(
          'float32x4',
          rowCount,
          rows.flatMap(row => row.color)
        );
    return {
      positions: view(
        'float32x3',
        rowCount,
        rows.flatMap(row => row.position)
      ),
      scales: view(
        'float32x3',
        rowCount,
        rows.flatMap(row => row.scale)
      ),
      rotations: view(
        'float32x4',
        rowCount,
        rows.flatMap(row => row.rotation)
      ),
      opacities: view(
        'float32',
        rowCount,
        rows.map(row => row.opacity)
      ),
      colors,
      mask: view(
        'uint32',
        rowCount,
        rows.map(row => row.mask)
      )
    };
  }
  function blockedOutput(pairCount: number, sourceCount: number, blockCount: number) {
    return {
      ...makeTransportPairOutput(view, pairCount, sourceCount),
      blockDiagnostics: makeTransportDiagnostics(view, blockCount)
    };
  }
  return {...fixture, storageView: fixture.view, view, read, write, uploadScene, blockedOutput};
}

function expectNear(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `word ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `word ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function expectTileEdgePairs(
  expected: ReturnType<typeof referenceMorph>,
  actual: {mass: readonly number[]; scales: readonly number[]; rotations: readonly number[]},
  pairRows: readonly number[],
  matchedMass: number
) {
  for (const pairRow of pairRows) {
    const scale = actual.scales.slice(3 * pairRow, 3 * pairRow + 3) as [number, number, number];
    const rotation = actual.rotations.slice(4 * pairRow, 4 * pairRow + 4) as [
      number,
      number,
      number,
      number
    ];
    expectNear([actual.mass[pairRow]], [matchedMass * expected.mass[pairRow]], 2e-5);
    expectNear(
      getSplatCovarianceValues(scale, rotation),
      expected.pairs[pairRow]!.covariance,
      2e-6
    );
  }
}

it('matches dense blocks and CPU marginals across both tile axes with independently unmatched mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const {source, destination, blocks} = tiledTransportScenes();
    const sourceInput = fixture.uploadScene(source, true);
    const destinationInput = fixture.uploadScene(destination);
    const settings = getGPUSplatTransportMorphParameterValues({
      epsilon: EPSILON,
      tolerance: TOLERANCE
    });
    const parameters = fixture.view('float32', 3, settings);
    const output = fixture.blockedOutput(96, 12, 4);
    const reference = referenceBlockedMarginals(source, destination, blocks);
    fixture.graph.add(
      new GPUSplatBlockedTransportMorph({
        search: 'exhaustive',
        source: sourceInput,
        destination: destinationInput,
        blocks,
        parameters,
        output
      })
    );
    const denseOutputs = reference.slice(0, 2).map((block, index) => {
      const denseOutput = makeDenseTransportOutput(
        fixture.view,
        block.source.length,
        block.destination.length
      );
      fixture.graph.add(
        new GPUSplatTransportMorph({
          id: `blocked-comparison-dense-${index}`,
          search: 'exhaustive',
          source: fixture.uploadScene(block.source, true),
          destination: fixture.uploadScene(block.destination),
          parameters,
          output: denseOutput
        })
      );
      return denseOutput;
    });

    await fixture.run();
    const diagnostics = output.blockDiagnostics;
    const [
      mass,
      sourceRows,
      destinationRows,
      barycentricPositions,
      maximumMarginalError,
      opacities,
      scales,
      rotations
    ] = await Promise.all([
      fixture.read(output.transportMass),
      fixture.read(output.sourceRows),
      fixture.read(output.destinationRows),
      fixture.read(output.barycentricPositions),
      fixture.read(diagnostics.maximumMarginalError),
      fixture.read(output.opacities),
      fixture.read(output.scales),
      fixture.read(output.rotations)
    ]);
    let pairStart = 0;
    let sourceStart = 0;
    let destinationStart = 0;
    for (const [blockIndex, denseOutput] of denseOutputs.entries()) {
      const block = reference[blockIndex];
      const sourceCount = block.source.length;
      const destinationCount = block.destination.length;
      const pairCount = sourceCount * destinationCount;
      const actual = mass.slice(pairStart, pairStart + pairCount);
      const denseMass = await fixture.read(denseOutput.transportMass);
      const cpuPlan = referenceMorph(block.source, block.destination, 0.5, EPSILON, 64, TOLERANCE);
      expectNear(
        actual,
        denseMass.map(value => value * block.matchedMass),
        2e-6
      );
      expectNear(
        actual,
        cpuPlan.mass.map(value => value * block.matchedMass),
        2e-5
      );
      if (blockIndex === 0) {
        // The last tile contains source 8 paired with destinations 8 and 9. Anchor
        // the contrast so permuting those destination costs cannot pass the oracle.
        expect(cpuPlan.mass[88] - cpuPlan.mass[89]).toBeGreaterThan(1e-3);
        expect(cpuPlan.pairs[88]?.covariance[0]).toBeCloseTo(1.25 ** 2, 12);
        expect(cpuPlan.pairs[89]?.covariance[0]).toBeCloseTo(0.875 ** 2, 12);
        expectTileEdgePairs(
          cpuPlan,
          {mass, scales, rotations},
          [78, 79, 88, 89],
          block.matchedMass
        );
        const expectedMass = block.matchedMass * cpuPlan.mass[89];
        expectNear([opacities[89]], [(expectedMass * (6 + 3.5)) / 2], 1e-5);
      }
      const rowMass = block.source.map((_, row) =>
        sumMass(actual.slice(row * destinationCount, (row + 1) * destinationCount))
      );
      const columnMass = block.destination.map((_, column) =>
        sumMass(block.source.map((_, row) => actual[row * destinationCount + column]))
      );
      expectNear(rowMass, block.sourceMarginal, 2e-5);
      expectNear(columnMass, block.destinationMarginal, 2e-5);
      expectNear([sumMass(actual)], [block.matchedMass], 2e-6);
      expect(maximumMarginalError[blockIndex]).toBeLessThanOrEqual(TOLERANCE);
      expectNear(
        barycentricPositions.slice(sourceStart * 3, (sourceStart + sourceCount) * 3),
        await fixture.read(denseOutput.barycentricPositions),
        2e-5
      );
      expect(sourceRows.slice(pairStart, pairStart + pairCount)).toEqual(
        actual.map((_, index) => sourceStart + Math.floor(index / destinationCount))
      );
      expect(destinationRows.slice(pairStart, pairStart + pairCount)).toEqual(
        actual.map((_, index) => destinationStart + (index % destinationCount))
      );
      pairStart += pairCount;
      sourceStart += sourceCount;
      destinationStart += destinationCount;
    }
    expectNear(barycentricPositions.slice(-3), [NaN, NaN, NaN], 0);
    expect(maximumMarginalError.slice(2)).toEqual([0, 0]);
    for (const name of [
      'sourceMass',
      'destinationMass',
      'matchedMass',
      'sourceUnmatchedMass',
      'destinationUnmatchedMass'
    ] as const) {
      expectNear(
        await fixture.read(diagnostics[name]),
        reference.map(block => block[name]),
        2e-7
      );
    }
    for (const name of ['sourceUnmatchedMass', 'destinationUnmatchedMass'] as const) {
      expectNear([sumMass(mass) + sumMass(await fixture.read(diagnostics[name]))], [1], 3e-6);
    }
    expect(await fixture.read(diagnostics.converged)).toEqual([1, 1, 1, 1]);
    expect(await fixture.read(diagnostics.complete)).toEqual([1, 1, 1, 1]);
    expect(await fixture.read(diagnostics.iterationLimitReached)).toEqual([0, 0, 0, 0]);
    const sweeps = await fixture.read(diagnostics.iterationCount);
    expect(sweeps[0]).toBeGreaterThan(0);
    expect(sweeps[1]).toBeGreaterThan(1);
    expect(sweeps.slice(2)).toEqual([0, 0]);

    // Turn the last source tile row into ten unresolved pairs and unmask an invalid
    // destination-only row. Neither change may poison the other two-sided block.
    fixture.write(sourceInput.positions, new Float32Array([100, 0, 0]), 8 * 3);
    fixture.write(destinationInput.mask, new Uint32Array([1]), 14);
    await fixture.run();
    const replayMass = await fixture.read(output.transportMass);
    expect(replayMass.slice(0, 90)).toEqual(new Array(90).fill(0));
    expect(replayMass.slice(90)).toEqual(mass.slice(90));
    expect((await fixture.read(output.validity)).slice(0, 90)).toEqual(new Array(90).fill(0));
    expect((await fixture.read(output.sourceRows)).slice(0, 90)).toEqual(
      new Array(90).fill(0xffffffff)
    );
    expect((await fixture.read(output.barycentricPositions)).slice(0, 27).every(Number.isNaN)).toBe(
      true
    );
    expect(await fixture.read(diagnostics.invalidCount)).toEqual([0, 0, 0, 1]);
    expect(await fixture.read(diagnostics.unresolvedCount)).toEqual([10, 0, 0, 0]);
    expect(await fixture.read(diagnostics.complete)).toEqual([0, 1, 1, 0]);
    expect(await fixture.read(diagnostics.converged)).toEqual([0, 1, 1, 1]);
    expect((await fixture.read(diagnostics.maximumMarginalError))[0]).toBeNaN();
    expect((await fixture.read(diagnostics.sourceUnmatchedMass))[0]).toBe(0.75);
    expectNear([(await fixture.read(diagnostics.destinationUnmatchedMass))[0]], [5 / 7], 2e-7);
  } finally {
    fixture.destroy();
  }
});

it('publishes an independent zero-budget coupling and distinguishes concurrent convergence from budget exit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const rectangular = rectangularScenes();
    const source = fixture.uploadScene([splat([0, 0, 0]), ...rectangular.source]);
    const destination = fixture.uploadScene([splat([0, 0, 0]), ...rectangular.destination]);
    const blocks = [
      {sourceCount: 1, destinationCount: 1},
      {sourceCount: 2, destinationCount: 3}
    ];
    const parameters = fixture.view(
      'float32',
      3,
      getGPUSplatTransportMorphParameterValues({epsilon: EPSILON, tolerance: 1e-6})
    );
    const outputs = [0, 1].map(maximumIterations => {
      const output = fixture.blockedOutput(7, 3, 2);
      fixture.graph.add(
        new GPUSplatBlockedTransportMorph({
          id: `blocked-budget-${maximumIterations}`,
          search: 'exhaustive',
          source,
          destination,
          blocks,
          parameters,
          maximumIterations,
          output
        })
      );
      return output;
    });
    await fixture.run();
    const [initial, afterSweep] = outputs;
    // First block matches 1/4; second matches 2/3 and divides it across six pairs.
    expectNear(
      await fixture.read(initial.transportMass),
      [1 / 4, ...new Array(6).fill(1 / 9)],
      2e-7
    );
    expect(await fixture.read(initial.blockDiagnostics.iterationCount)).toEqual([0, 0]);
    expect(await fixture.read(initial.blockDiagnostics.converged)).toEqual([0, 0]);
    expect(await fixture.read(initial.blockDiagnostics.iterationLimitReached)).toEqual([1, 1]);
    const partialPlan = referenceMorph(
      rectangular.source,
      rectangular.destination,
      0.5,
      EPSILON,
      1,
      1e-6
    );
    expectNear(
      await fixture.read(afterSweep.transportMass),
      [1 / 4, ...partialPlan.mass.map(value => (value * 2) / 3)],
      2e-6
    );
    expect(await fixture.read(afterSweep.blockDiagnostics.iterationCount)).toEqual([1, 1]);
    expect(await fixture.read(afterSweep.blockDiagnostics.converged)).toEqual([1, 0]);
    expect(await fixture.read(afterSweep.blockDiagnostics.iterationLimitReached)).toEqual([0, 1]);
    expect(await fixture.read(afterSweep.blockDiagnostics.complete)).toEqual([1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves every dense output word for a single block, including masked replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const rows = rectangularScenes();
    const source = fixture.uploadScene(rows.source);
    const destination = fixture.uploadScene(rows.destination, true);
    const parameters = fixture.view(
      'float32',
      3,
      getGPUSplatTransportMorphParameterValues({t: 0.4, epsilon: EPSILON})
    );
    const output = fixture.blockedOutput(6, 2, 1);
    const dense = makeDenseTransportOutput(fixture.view, 2, 3);
    fixture.graph.add(
      new GPUSplatBlockedTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        parameters,
        blocks: [{sourceCount: 2, destinationCount: 3}],
        output
      })
    );
    fixture.graph.add(
      new GPUSplatTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        parameters,
        output: dense
      })
    );
    const {blockDiagnostics, ...pairOutput} = output;
    async function compareWords() {
      for (const name of Object.keys(pairOutput) as (keyof typeof pairOutput)[]) {
        expect(await fixture.read(pairOutput[name], true), name).toEqual(
          await fixture.read(dense[name], true)
        );
      }
      for (const name of Object.keys(dense.status) as (keyof typeof dense.status &
        keyof GPUSplatTransportBlockDiagnostics)[]) {
        expect(await fixture.read(blockDiagnostics[name], true), name).toEqual(
          await fixture.read(dense.status[name], true)
        );
      }
      expect(await fixture.read(blockDiagnostics.maximumMarginalError, true)).toEqual(
        await fixture.read(dense.maximumMarginalError, true)
      );
    }
    await fixture.run();
    await compareWords();
    expect(await fixture.read(blockDiagnostics.approximation)).toEqual([1]);
    fixture.write(source.mask, new Uint32Array([0, 0]));
    await fixture.run();
    await compareWords();
    expect(await fixture.read(blockDiagnostics.sourceUnmatchedMass)).toEqual([0]);
    expect(await fixture.read(blockDiagnostics.destinationUnmatchedMass)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('matches independent exact output words for a dyadic one-pair morph on both routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const source = fixture.uploadScene([
      splat([-2, 4, 0.5], {
        scale: [1, 2, 4],
        opacity: 0.25,
        color: [0.25, 0.5, 0.75, 1]
      })
    ]);
    const destination = fixture.uploadScene([
      splat([4, -2, 1.5], {
        scale: [3, 4, 6],
        opacity: 0.75,
        color: [0.75, 0, 0.25, 0.5]
      })
    ]);
    const parameters = fixture.view(
      'float32',
      3,
      getGPUSplatTransportMorphParameterValues({t: 0.5})
    );
    const dense = makeDenseTransportOutput(fixture.view, 1, 1);
    const blocked = fixture.blockedOutput(1, 1, 1);
    fixture.graph.add(
      new GPUSplatTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        parameters,
        maximumIterations: 1,
        output: dense
      })
    );
    fixture.graph.add(
      new GPUSplatBlockedTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        parameters,
        maximumIterations: 1,
        blocks: [{sourceCount: 1, destinationCount: 1}],
        output: blocked
      })
    );
    await fixture.run();

    // Uniform 1-by-1 marginals force unit coupling. Aligned covariances interpolate their
    // one-sigma lengths directly. The remaining attributes are exact dyadic midpoints.
    const pairWords = {
      positions: [0x3f800000, 0x3f800000, 0x3f800000], // [1, 1, 1]
      scales: [0x40000000, 0x40400000, 0x40a00000], // [2, 3, 5]
      rotations: [0x3f800000, 0, 0, 0],
      opacities: [0x3f000000], // 0.5
      colors: [0x3f000000, 0x3e800000, 0x3f000000, 0x3f400000], // [0.5, 0.25, 0.5, 0.75]
      transportMass: [0x3f800000],
      validity: [1],
      sourceRows: [0],
      destinationRows: [0],
      barycentricPositions: [0x40800000, 0xc0000000, 0x3fc00000] // [4, -2, 1.5]
    };
    const statusWords = {
      iterationCount: [1],
      converged: [1],
      iterationLimitReached: [0],
      invalidCount: [0],
      unresolvedCount: [0],
      complete: [1],
      approximation: [1]
    };
    for (const name of Object.keys(pairWords) as (keyof typeof pairWords)[]) {
      expect(await fixture.read(dense[name], true), `dense ${name}`).toEqual(pairWords[name]);
      expect(await fixture.read(blocked[name], true), `blocked ${name}`).toEqual(pairWords[name]);
    }
    for (const name of Object.keys(statusWords) as (keyof typeof statusWords)[]) {
      expect(await fixture.read(dense.status[name], true), `dense ${name}`).toEqual(
        statusWords[name]
      );
      expect(await fixture.read(blocked.blockDiagnostics[name], true), `blocked ${name}`).toEqual(
        statusWords[name]
      );
    }
    expect(await fixture.read(dense.maximumMarginalError, true)).toEqual([0]);
    expect(await fixture.read(blocked.blockDiagnostics.maximumMarginalError, true)).toEqual([0]);
    expect(await fixture.read(blocked.blockDiagnostics.matchedMass, true)).toEqual([0x3f800000]);
  } finally {
    fixture.destroy();
  }
});

it('reports a known empty coupling with no pair rows and clears its certificate on invalid settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const source = fixture.uploadScene([splat([0, 0, 0])]);
    const destination = fixture.uploadScene([splat([0, 0, 0])]);
    const blocks = [
      {sourceCount: 1, destinationCount: 0},
      {sourceCount: 0, destinationCount: 1}
    ];
    const parameters = fixture.view('float32', 3, getGPUSplatTransportMorphParameterValues());
    const backingWords = new Uint32Array(64).fill(GUARD);
    const colorStorage = fixture.storageView('uint32', backingWords);
    expect(colorStorage.buffer.byteLength).toBe(256);
    const colors = fixture.graph.createDataView(colorStorage.view.buffer, {
      format: 'float32x4',
      length: 0,
      byteOffset: 256
    });
    const output = {...fixture.blockedOutput(0, 1, 2), colors};
    const diagnostics = output.blockDiagnostics;
    fixture.graph.add(
      new GPUSplatBlockedTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        blocks,
        parameters,
        output
      })
    );

    await fixture.run();
    expect(await fixture.read(output.transportMass)).toEqual([]);
    expect(await readIntegers(colorStorage.buffer)).toEqual(Array.from(backingWords));
    expectNear(await fixture.read(output.barycentricPositions), [NaN, NaN, NaN], 0);
    expect(await fixture.read(diagnostics.matchedMass)).toEqual([0, 0]);
    expect(await fixture.read(diagnostics.sourceUnmatchedMass)).toEqual([1, 0]);
    expect(await fixture.read(diagnostics.destinationUnmatchedMass)).toEqual([0, 1]);
    expect(await fixture.read(diagnostics.converged)).toEqual([1, 1]);
    expect(await fixture.read(diagnostics.complete)).toEqual([1, 1]);

    fixture.write(parameters, new Float32Array([0]), 1);
    await fixture.run();
    expect(await fixture.read(diagnostics.converged)).toEqual([0, 0]);
    expect(await fixture.read(diagnostics.complete)).toEqual([0, 0]);
    expectNear(await fixture.read(diagnostics.maximumMarginalError), [NaN, NaN], 0);
    expect(await fixture.read(diagnostics.iterationLimitReached)).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('solves a tiled block beyond the dense row limit and preserves nonseparable tile-edge assignments', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const sourceCount = 65;
    const destinationCount = 9;
    const pairCount = sourceCount * destinationCount;
    const sourceRows = Array.from({length: sourceCount}, (_, row) =>
      splat([(row - 32) / 32, 0, 0])
    );
    const destinationRows = [
      ...Array.from({length: 7}, (_, row) => splat([(row - 3) / 8, row / 4, 0])),
      splat([1.5, 1.75, 0], {scale: [1.5, 0.75, 1.25]}),
      splat([-1.5, 2, 0], {scale: [0.75, 1.5, 2]})
    ];
    const source = fixture.uploadScene(sourceRows);
    const destination = fixture.uploadScene(destinationRows);
    const parameters = fixture.view(
      'float32',
      3,
      getGPUSplatTransportMorphParameterValues({epsilon: EPSILON})
    );
    const output = fixture.blockedOutput(pairCount, sourceCount, 1);
    fixture.graph.add(
      new GPUSplatBlockedTransportMorph({
        search: 'exhaustive',
        source,
        destination,
        parameters,
        blocks: [{sourceCount, destinationCount}],
        output
      })
    );
    await fixture.run();

    const cpuPlan = referenceMorph(sourceRows, destinationRows, 0.5, EPSILON, 64, TOLERANCE);
    const [mass, scales, rotations] = await Promise.all([
      fixture.read(output.transportMass),
      fixture.read(output.scales),
      fixture.read(output.rotations)
    ]);
    expect(cpuPlan.mass[583] - cpuPlan.mass[584]).toBeGreaterThan(1e-4);
    expectNear(mass, cpuPlan.mass, 2e-5);
    expectTileEdgePairs(cpuPlan, {mass, scales, rotations}, [574, 575, 583, 584], 1);
    expectNear([sumMass(mass)], [1], 3e-6);
    expectNear((await fixture.read(output.positions)).slice(-3), [-0.25, 1, 0], 2e-6);
    expectNear(
      (await fixture.read(output.barycentricPositions)).slice(-3),
      cpuPlan.barycentricPositions.slice(-3),
      2e-4
    );
    expect((await fixture.read(output.sourceRows)).at(-1)).toBe(64);
    expect((await fixture.read(output.destinationRows)).at(-1)).toBe(8);
    expect(await fixture.read(output.blockDiagnostics.matchedMass)).toEqual([1]);
    expect(await fixture.read(output.blockDiagnostics.complete)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
