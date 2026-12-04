// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUSegregationChange} from '../../../src/gpu-spatial-analysis/segregation-change/gpu-segregation-change';
import {createPersonAllocationNodes} from '../../../src/gpu-spatial-analysis/segregation-change/person-allocation-kernels';
import {getSegregationChangeNodes} from '../../../src/gpu-spatial-analysis/segregation-change/segregation-change-kernels';
import {getGPUSegregationLayout} from '../../../src/gpu-spatial-analysis/segregation/segregation-layout';
import {getGPUSegregationParameterValues} from '../../../src/gpu-spatial-analysis/segregation/segregation-parameters';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from '../recipes/recipe-harness';
import {
  BASELINE_POPULATION,
  computeBinaryDissimilarity,
  computeFirstGroupIsolation,
  computeLocalShares,
  enumerateAllocations,
  FINAL_POPULATION,
  replayPersonAllocation
} from './person-allocation-oracle';

// Seed 913, replicate addresses 0–23. Generated from the Philox4x32-10 round equations
// with exact BigInt products, the literal counter/key words, and labelled-person removal.
// This fixture is independent of the production Philox helper and scenario constants.
const SEED_913_ISOLATION_CHANGES = [
  0, 0.25, 0.25, -0.25, -0.5, 0.25, 0, -0.25, 0, -0.5, -0.25, -0.5, -0.25, 0.25, -0.25, -0.5, 0.25,
  -0.25, -0.25, -0.25, -0.25, -0.5, -0.25, 0.25
];

function createObservedOutputs(fixture: RecipeTestFixture, name: string, valueCount: number) {
  const indices = fixture.output(`${name}-indices`, 'float32', 4 * valueCount);
  const validity = fixture.output(`${name}-validity`, 'uint32', 4 * valueCount);
  const decomposition = fixture.output(`${name}-decomposition`, 'float32x4', valueCount);
  const complete = fixture.output(`${name}-complete`, 'uint32', 1);
  const approximation = fixture.output(`${name}-approximation`, 'uint32', 1);
  return {
    indices,
    validity,
    decomposition,
    complete,
    approximation,
    output: {
      indices: indices.view,
      validity: validity.view,
      decomposition: decomposition.view,
      status: {complete: complete.view, approximation: approximation.view}
    }
  };
}

function createAllocationOutputs(fixture: RecipeTestFixture, replicates: number) {
  const seed = fixture.output('used-seed', 'uint32', 1);
  const drawCount = fixture.output('draw-count', 'uint32', 1);
  const marginIssues = fixture.output('margin-issues', 'uint32', 2);
  const validity = fixture.output('allocation-validity', 'uint32', 2 * replicates);
  return {
    seed,
    drawCount,
    marginIssues,
    validity,
    output: {
      seed: seed.view,
      drawCount: drawCount.view,
      marginIssues: marginIssues.view,
      validity: validity.view
    }
  };
}

function createInferenceOutputs(
  fixture: RecipeTestFixture,
  valueCount: number,
  replicates: number
) {
  const distribution = fixture.output('distribution', 'float32', valueCount * replicates);
  const pValue = fixture.output('p-value', 'float32', valueCount);
  const validCount = fixture.output('valid-count', 'uint32', valueCount);
  const extremeCount = fixture.output('extreme-count', 'uint32', valueCount);
  const allocation = createAllocationOutputs(fixture, replicates);
  return {
    ...allocation,
    distribution,
    pValue,
    validCount,
    extremeCount,
    output: {
      distribution: distribution.view,
      pValue: pValue.view,
      validCount: validCount.view,
      extremeCount: extremeCount.view,
      personAllocation: allocation.output
    }
  };
}

it('matches labelled allocation draws and counts ties in the Monte Carlo tail', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'segregation-person-null');
  try {
    const seed = 913;
    const replicates = 24;
    const layout = getGPUSegregationLayout(2);
    const {stride: valueCount, dissimilarity, isolation} = layout;
    const observed = createObservedOutputs(fixture, 'person', valueCount);
    const original = createObservedOutputs(fixture, 'original', valueCount);
    const inference = createInferenceOutputs(fixture, valueCount, replicates);
    const populations = [BASELINE_POPULATION, [1.5, 1, 2, 1], [2, 1, 1, 1], FINAL_POPULATION].map(
      (population, index) =>
        fixture.input(`population-${index}`, Float32Array.from(population), 'float32', 4)
    );
    const props = {
      groupCount: 2,
      supportId: 'two-units',
      counterfactualMethod: 'supplied',
      populations: [populations[0], populations[1], populations[2], populations[3]] as const
    };
    fixture.graph.add(
      new GPUSegregationChange({
        ...props,
        id: 'person',
        randomization: {model: 'person-allocation', replicates, seed},
        output: {...observed.output, randomization: inference.output}
      })
    );
    fixture.graph.add(
      new GPUSegregationChange({...props, id: 'original', output: original.output})
    );
    fixture.run();

    const distribution = await fixture.readFloat32(inference.distribution, replicates * valueCount);
    expect(
      SEED_913_ISOLATION_CHANGES.map(
        (_, replicate) => distribution[replicate * valueCount + isolation]
      )
    ).toEqual(SEED_913_ISOLATION_CHANGES);
    const baselineAllocations = enumerateAllocations(BASELINE_POPULATION, 2);
    const finalAllocations = enumerateAllocations(FINAL_POPULATION, 2);
    const exactIsolation = baselineAllocations
      .map(computeFirstGroupIsolation)
      .flatMap(first => finalAllocations.map(last => computeFirstGroupIsolation(last) - first));
    const observedIsolation =
      computeFirstGroupIsolation(FINAL_POPULATION) -
      computeFirstGroupIsolation(BASELINE_POPULATION);
    expect(observedIsolation).toBe(0.25);
    expect(exactIsolation.filter(draw => Math.abs(draw) >= observedIsolation).length).toBe(128);
    let extreme = 0;
    for (let replicate = 0; replicate < replicates; replicate++) {
      const first = replayPersonAllocation(BASELINE_POPULATION, 2, seed, replicate, 0);
      const last = replayPersonAllocation(FINAL_POPULATION, 2, seed, replicate, 1);
      const start = replicate * valueCount;
      const isolationChange = computeFirstGroupIsolation(last) - computeFirstGroupIsolation(first);
      expect(exactIsolation).toContain(distribution[start + isolation]);
      expect(distribution[start + isolation]).toBe(isolationChange);
      expect(distribution[start + dissimilarity]).toBeCloseTo(
        computeBinaryDissimilarity(last) - computeBinaryDissimilarity(first),
        5
      );
      extreme += Number(Math.abs(isolationChange) >= observedIsolation);
    }
    expect((await fixture.readUint32(inference.validCount, valueCount))[isolation]).toBe(
      replicates
    );
    expect((await fixture.readUint32(inference.extremeCount, valueCount))[isolation]).toBe(extreme);
    expect((await fixture.readFloat32(inference.pValue, valueCount))[isolation]).toBeCloseTo(
      (1 + extreme) / (1 + replicates),
      6
    );
    expect(await fixture.readUint32(inference.seed, 1)).toEqual([seed]);
    expect(await fixture.readUint32(inference.drawCount, 1)).toEqual([replicates]);
    expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([0, 0]);
    expect(await fixture.readUint32(inference.validity, 2 * replicates)).toEqual(
      Array(2 * replicates).fill(1)
    );
    expect(await fixture.readUint32(observed.complete, 1)).toEqual([1]);
    expect(await fixture.readUint32(observed.approximation, 1)).toEqual([1]);
    for (const field of ['indices', 'validity', 'decomposition'] as const) {
      expect(await fixture.readUint32(observed[field], 4 * valueCount)).toEqual(
        await fixture.readUint32(original[field], 4 * valueCount)
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('feeds every labelled ticket path through the GPU allocator', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'person-null-exhaustive');
  try {
    const pairCount = 6 * 24;
    const tableLength = 4;
    const baseline = fixture.input(
      'baseline',
      Float32Array.from(BASELINE_POPULATION),
      'float32',
      tableLength
    );
    const final = fixture.input(
      'final',
      Float32Array.from(FINAL_POPULATION),
      'float32',
      tableLength
    );
    const seed = fixture.input('seed', Uint32Array.of(0), 'uint32', 1);
    const observed = createObservedOutputs(
      fixture,
      'unused-observed',
      getGPUSegregationLayout(2).stride
    );
    const change = new GPUSegregationChange({
      groupCount: 2,
      supportId: 'two-units',
      counterfactualMethod: 'supplied',
      populations: [baseline, baseline, final, final],
      output: observed.output
    });
    const allocation = createAllocationOutputs(fixture, pairCount);
    const firstTables = fixture.output('baseline-tables', 'float32', pairCount * tableLength);
    const lastTables = fixture.output('final-tables', 'float32', pairCount * tableLength);
    // Each mixed-radix digit gives one legal ticket. Pair indices 0–143 span the product
    // of the two path sets, whose radices are [3, 2, 1] and [4, 3, 2, 1].
    const ticketPaths = /* wgsl */ `
fn getPersonAllocationWord(seedWord: u32, endpoint: u32, slot: u32, replicate: u32, attempt: u32) -> u32 {
  let size = 3u + endpoint;
  var path = select(replicate / 24u, replicate % 24u, endpoint == 1u);
  for (var earlierSlot = 0u; earlierSlot < slot; earlierSlot++) {
    path /= size - earlierSlot;
  }
  let remaining = size - slot;
  return remaining + path % remaining;
}
`;
    const draws = createPersonAllocationNodes(
      fixture.graph,
      change,
      seed,
      pairCount,
      allocation.output,
      ticketPaths
    );
    fixture.graph.add({
      getCommandNodes: () => [
        draws.prepare,
        ...Array.from({length: pairCount}, (_, pair) => {
          const viewOptions = {
            format: 'float32' as const,
            byteOffset: pair * tableLength * Float32Array.BYTES_PER_ELEMENT,
            length: tableLength
          };
          return draws.createDraw(
            pair,
            fixture.graph.createDataView(firstTables.view.buffer, viewOptions),
            fixture.graph.createDataView(lastTables.view.buffer, viewOptions)
          );
        })
      ]
    });
    fixture.run();
    const [first, last, validity] = await Promise.all([
      fixture.readFloat32(firstTables, pairCount * tableLength),
      fixture.readFloat32(lastTables, pairCount * tableLength),
      fixture.readUint32(allocation.validity, 2 * pairCount)
    ]);
    expect(validity).toEqual(Array(2 * pairCount).fill(1));
    const frequencies = new Map<number, number>();
    for (let pair = 0; pair < pairCount; pair++) {
      const start = pair * tableLength;
      const firstTable = first.slice(start, start + tableLength);
      const lastTable = last.slice(start, start + tableLength);
      expect([firstTable[0] + firstTable[1], firstTable[2] + firstTable[3]]).toEqual([1, 2]);
      expect([firstTable[0] + firstTable[2], firstTable[1] + firstTable[3]]).toEqual([2, 1]);
      expect([lastTable[0] + lastTable[1], lastTable[2] + lastTable[3]]).toEqual([2, 2]);
      expect([lastTable[0] + lastTable[2], lastTable[1] + lastTable[3]]).toEqual([2, 2]);
      const difference =
        computeFirstGroupIsolation(lastTable) - computeFirstGroupIsolation(firstTable);
      frequencies.set(difference, (frequencies.get(difference) ?? 0) + 1);
    }
    expect(frequencies).toEqual(
      new Map([
        [-0.5, 32],
        [-0.25, 64],
        [0, 16],
        [0.25, 32]
      ])
    );
  } finally {
    fixture.destroy();
  }
});

it('refuses distinct wrappers around the same native input and report seed buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'person-null-alias');
  const seed = fixture.output('live-seed', 'uint32', 1);
  const alias = device.createBuffer({
    handle: seed.buffer.handle,
    byteLength: seed.buffer.byteLength,
    usage: seed.buffer.usage
  });
  try {
    const usedSeed = importGraphBuffer(fixture.graph, 'aliased-seed', alias, 'uint32', 1);
    expect(alias).not.toBe(seed.buffer);
    expect(alias.handle).toBe(seed.buffer.handle);
    expect(usedSeed.buffer).not.toBe(seed.view.buffer);
    const population = fixture.input(
      'population',
      Float32Array.from(BASELINE_POPULATION),
      'float32',
      4
    );
    const valueCount = getGPUSegregationLayout(2).stride;
    const observed = createObservedOutputs(fixture, 'person', valueCount);
    const inference = createInferenceOutputs(fixture, valueCount, 1);
    expect(
      () =>
        new GPUSegregationChange({
          id: 'person-null-alias',
          groupCount: 2,
          supportId: 'two-units',
          counterfactualMethod: 'supplied',
          populations: [population, population, population, population],
          randomization: {model: 'person-allocation', replicates: 1, seed: seed.view},
          output: {
            ...observed.output,
            randomization: {
              ...inference.output,
              personAllocation: {...inference.output.personAllocation, seed: usedSeed}
            }
          }
        })
    ).toThrow(
      'person-null-alias outputs must not share buffers with inputs: output.randomization.personAllocation.seed conflicts with randomization.seed'
    );
  } finally {
    alias.destroy();
    fixture.destroy();
  }
});

it('withholds failed draws with finite observed shares and checks count bits before float math', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'person-null-unusable');
  try {
    const valueCount = 4;
    const first = fixture.parameterBuffer('baseline', 'float32', valueCount);
    const firstView = first.importToGraph(fixture.graph);
    const last = fixture.input('final', Float32Array.of(0, 1, 2, 1), 'float32', valueCount);
    const seed = fixture.parameterBuffer('seed', 'uint32', 1);
    const observed = createObservedOutputs(fixture, 'person', valueCount);
    const inference = createInferenceOutputs(fixture, valueCount, 1);
    const change = new GPUSegregationChange({
      groupCount: 2,
      scope: 'localEnvironment',
      supportId: 'two-occupied-units',
      counterfactualMethod: 'supplied',
      populations: [firstView, firstView, last, last],
      randomization: {
        model: 'person-allocation',
        replicates: 1,
        seed: seed.importToGraph(fixture.graph)
      },
      output: {...observed.output, randomization: inference.output}
    });
    // Word 4 allocates the first of four people to the first unit. At the next slot the
    // pool has three people and the rejection threshold is one. All four zero words fail.
    const controlledWords = /* wgsl */ `
fn getPersonAllocationWord(seedWord: u32, endpoint: u32, slot: u32, replicate: u32, attempt: u32) -> u32 {
  if (endpoint == 0u && slot == 1u &&
      ((seedWord == 1u && attempt < 4u) || (seedWord == 2u && attempt < 3u))) {
    return 0u;
  }
  return 4u;
}
`;
    fixture.graph.add({
      getCommandNodes: () =>
        getSegregationChangeNodes(
          fixture.graph,
          change,
          getGPUSegregationParameterValues(change.props, change.id),
          controlledWords
        )
    });
    const expectUsable = async () => {
      expect(await fixture.readUint32(observed.complete, 1)).toEqual([1]);
      expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([0, 0]);
      expect(await fixture.readUint32(inference.validity, 2)).toEqual([1, 1]);
      expect(await fixture.readUint32(inference.validCount, valueCount)).toEqual([1, 1, 1, 1]);
    };
    const expectUnusable = async (baselineMarginIssue: number) => {
      expect(await fixture.readUint32(observed.complete, 1)).toEqual([0]);
      expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([baselineMarginIssue, 0]);
      expect(await fixture.readUint32(inference.validity, 2)).toEqual([0, 1]);
      expect(await fixture.readUint32(inference.validCount, valueCount)).toEqual([0, 0, 0, 0]);
      expect(await fixture.readUint32(inference.extremeCount, valueCount)).toEqual([0, 0, 0, 0]);
      expect(await fixture.readFloat32(inference.distribution, valueCount)).toEqual([
        NaN,
        NaN,
        NaN,
        NaN
      ]);
      expect(await fixture.readFloat32(inference.pValue, valueCount)).toEqual([NaN, NaN, NaN, NaN]);
    };
    const writeBaselineBits = (zeroOrSubnormal: number) => {
      first.buffer.write(Uint32Array.of(0x3f800000, zeroOrSubnormal, 0x3f800000, 0x40000000));
    };

    seed.write(Uint32Array.of(0));
    for (const zero of [0x00000000, 0x80000000]) {
      writeBaselineBits(zero);
      fixture.run();
      await expectUsable();
    }

    seed.write(Uint32Array.of(1));
    fixture.run();
    expect(await fixture.readUint32(observed.validity, 4 * valueCount)).toEqual(
      Array(4 * valueCount).fill(1)
    );
    await expectUnusable(0);

    seed.write(Uint32Array.of(2));
    fixture.run();
    await expectUsable(); // The fourth attempt is accepted when its word is usable.

    seed.write(Uint32Array.of(0));
    first.write(Float32Array.of(0.5, 0, 1, 2));
    fixture.run();
    expect(await fixture.readUint32(observed.validity, 4 * valueCount)).toEqual(
      Array(4 * valueCount).fill(1)
    );
    await expectUnusable(1);

    for (const subnormal of [0x00000001, 0x80000001]) {
      writeBaselineBits(subnormal);
      fixture.run();
      await expectUnusable(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('refreshes live margins, endpoint diagnosis and the used seed on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'person-null-replay');
  try {
    const groupCount = 3;
    const replicates = 3;
    const baseline = [1, 0, 0, 0, 0, 0, 0, 1, 1];
    const final = [1, 0, 1, 0, 0, 0, 1, 1, 0];
    const valueCount = baseline.length;
    const first = fixture.parameterBuffer('baseline', 'float32', valueCount);
    const last = fixture.parameterBuffer('final', 'float32', valueCount);
    const seed = fixture.parameterBuffer('seed', 'uint32', 1);
    const firstView = first.importToGraph(fixture.graph);
    const lastView = last.importToGraph(fixture.graph);
    const observed = createObservedOutputs(fixture, 'person', valueCount);
    const inference = createInferenceOutputs(fixture, valueCount, replicates);
    fixture.graph.add(
      new GPUSegregationChange({
        groupCount,
        scope: 'localEnvironment',
        supportId: 'three-units',
        counterfactualMethod: 'supplied',
        populations: [firstView, firstView, lastView, lastView],
        randomization: {
          model: 'person-allocation',
          replicates,
          seed: seed.importToGraph(fixture.graph)
        },
        output: {...observed.output, randomization: inference.output}
      })
    );
    const submit = (baselineCounts: number[], finalCounts: number[], seedWord: number) => {
      first.write(Float32Array.from(baselineCounts));
      last.write(Float32Array.from(finalCounts));
      seed.write(Uint32Array.of(seedWord));
      fixture.run();
    };

    // The middle unit is empty and produces undefined shares despite valid allocations.
    for (const seedWord of [0, 0xffffffff]) {
      submit(baseline, final, seedWord);
      const distribution = await fixture.readFloat32(
        inference.distribution,
        replicates * valueCount
      );
      const expected = Array.from({length: replicates}, (_, replicate) => {
        const firstDraw = replayPersonAllocation(baseline, groupCount, seedWord, replicate, 0);
        const lastDraw = replayPersonAllocation(final, groupCount, seedWord, replicate, 1);
        const firstShares = computeLocalShares(firstDraw, groupCount);
        return computeLocalShares(lastDraw, groupCount).map(
          (share, index) => share - firstShares[index]
        );
      }).flat();
      expect(distribution).toEqual(expected);
      expect(await fixture.readUint32(inference.seed, 1)).toEqual([seedWord]);
      expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([0, 0]);
      expect(await fixture.readUint32(inference.validity, 2 * replicates)).toEqual([
        1, 1, 1, 1, 1, 1
      ]);
      expect(await fixture.readUint32(inference.validCount, valueCount)).toEqual([
        3, 3, 3, 0, 0, 0, 3, 3, 3
      ]);
      expect((await fixture.readFloat32(inference.pValue, valueCount))[3]).toBeNaN();
    }

    // Fractional counts still have point estimates. The opposite endpoint may allocate normally.
    submit([0.5, ...baseline.slice(1)], final, 29);
    expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([1, 0]);
    expect(await fixture.readUint32(inference.validity, 2 * replicates)).toEqual([
      0, 1, 0, 1, 0, 1
    ]);
    expect((await fixture.readFloat32(observed.indices, 4 * valueCount))[0]).toBe(1);

    // Both over-limit cells are individually admissible. Only their final-period sum exceeds 1024.
    submit(baseline, [513, 512, ...final.slice(2)], 41);
    expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([0, 2]);
    expect(await fixture.readUint32(inference.validity, 2 * replicates)).toEqual([
      1, 0, 1, 0, 1, 0
    ]);
    expect(await fixture.readUint32(inference.seed, 1)).toEqual([41]);
    expect(await fixture.readUint32(inference.drawCount, 1)).toEqual([replicates]);
    expect(await fixture.readUint32(inference.validCount, valueCount)).toEqual(
      Array(valueCount).fill(0)
    );
    expect(await fixture.readUint32(inference.extremeCount, valueCount)).toEqual(
      Array(valueCount).fill(0)
    );
    expect(await fixture.readFloat32(inference.distribution, replicates * valueCount)).toEqual(
      Array(replicates * valueCount).fill(NaN)
    );
    expect(await fixture.readFloat32(inference.pValue, valueCount)).toEqual(
      Array(valueCount).fill(NaN)
    );
    expect(await fixture.readUint32(observed.complete, 1)).toEqual([0]);

    // The limit is inclusive. With one occupied group the populated unit ties in every draw.
    submit([1024, 0, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0, 0], 57);
    expect(await fixture.readUint32(inference.marginIssues, 2)).toEqual([0, 0]);
    expect(await fixture.readUint32(inference.validity, 2 * replicates)).toEqual([
      1, 1, 1, 1, 1, 1
    ]);
    expect((await fixture.readUint32(inference.extremeCount, valueCount))[0]).toBe(replicates);
    expect((await fixture.readFloat32(inference.pValue, valueCount))[0]).toBe(1);
  } finally {
    fixture.destroy();
  }
});
