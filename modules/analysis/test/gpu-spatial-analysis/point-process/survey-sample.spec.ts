// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {computeSpatialBalancedSampleOnCPU} from '../../../src/gpu-spatial-analysis/point-process/cpu-spatial-balanced-sample-operation';
import {GPUSpatialBalancedSample} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample';
import {GPUSpatialSampleLocalVariance} from '../../../src/gpu-spatial-analysis/point-process/survey-sample/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {createGeometryFixture, expectClose} from '../outline-geometry/geometry-fixture';
import {
  estimateSurveyVarianceOnCPU,
  getSurveyRolePhaseForTest,
  resolveSurveyPoolOnCPU
} from './survey-sample-reference';

const MISSING = 0xffffffff;
const BOUNDS = [0, 0, 1, 1] as const;

it('restores ascending hierarchy after a circular wrap and consumes only usable reserves', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = Float32Array.of(0, 0, 1, 1, 0, 0, 1, 0, 0, 1);
  const frameIds = Uint32Array.of(99, 12, 87, 23, 4);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: positions},
      ids: {format: 'uint32', values: frameIds},
      response: {format: 'uint32', values: new Uint32Array(5).fill(1)}
    },
    outputs: {
      ids: {format: 'uint32', length: 2},
      sourceRows: {format: 'uint32', length: 2},
      reserve: {format: 'uint32', length: 2},
      probabilities: {format: 'float32', length: 2},
      weights: {format: 'float32', length: 2},
      poolProbabilities: {format: 'float32', length: 2},
      poolWeights: {format: 'float32', length: 2},
      status: {format: 'uint32', length: 2}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialBalancedSample({
        positions: inputs['positions'] as never,
        frameIds: inputs['ids'] as never,
        allocations: [{stratumId: 0, sampleCount: 2}],
        bounds: BOUNDS,
        seed: 79,
        replacement: {oversampleCounts: [2], mask: inputs['response'] as never},
        output: {
          frameIds: outputs['ids'] as never,
          sourceRows: outputs['sourceRows'] as never,
          oversampleFrameIds: outputs['reserve'] as never,
          inclusionProbabilities: outputs['probabilities'] as never,
          designWeights: outputs['weights'] as never,
          poolInclusionProbabilities: outputs['poolProbabilities'] as never,
          poolDesignWeights: outputs['poolWeights'] as never,
          status: outputs['status'] as never
        }
      })
  });
  const createPipeline = vi.spyOn(device, 'createComputePipeline');
  const createPipelineAsync = vi.spyOn(device, 'createComputePipelineAsync');
  try {
    const pool = computeSpatialBalancedSampleOnCPU(
      {positions, frameIds},
      {
        seed: 79,
        allocations: [{stratumId: 0, sampleCount: 4}],
        bounds: BOUNDS
      }
    );
    // Seed 79 starts at rank 3. Pool draw order is ranks [3,4,0,1] in [1,0,2,3,4].
    expect([...pool.frameIds]).toEqual([23, 4, 12, 99]);
    const hierarchy = [1, 0, 3, 4];
    const phase = getSurveyRolePhaseForTest(0, 4, 79);
    const planned = resolveSurveyPoolOnCPU(hierarchy, 2, undefined, phase);
    const substitution = new Uint32Array(5).fill(1);
    substitution[planned.sourceRows[0]] = 0;
    substitution[planned.oversampleRows[0]] = 0;
    substitution[planned.oversampleRows[1]] = 2;
    await fixture.run();
    createPipeline.mockClear();
    createPipelineAsync.mockClear();
    for (const response of [
      Uint32Array.of(1, 1, 1, 1, 1),
      substitution,
      new Uint32Array(5),
      Uint32Array.of(1, 1, 1, 1, 1)
    ]) {
      fixture.writeInput('response', response);
      const expected = resolveSurveyPoolOnCPU(hierarchy, 2, response, phase);
      const baseResponded = planned.sourceRows.every(row => response[row] !== 0);
      const actual = await fixture.run();
      expect(actual['sourceRows']).toEqual(expected.sourceRows);
      expect(actual['ids']).toEqual(expected.sourceRows.map(row => frameIds[row] ?? MISSING));
      expect(actual['reserve']).toEqual(planned.oversampleRows.map(row => frameIds[row]));
      expect(actual['status']).toEqual(expected.status);
      for (const [slot, row] of expected.sourceRows.entries()) {
        expectClose(actual['probabilities'][slot], baseResponded ? 2 / 5 : NaN, 2e-6, 0);
        expectClose(actual['weights'][slot], baseResponded ? 5 / 2 : NaN, 2e-6, 0);
        expectClose(actual['poolProbabilities'][slot], row === MISSING ? NaN : 4 / 5, 2e-6, 0);
        expectClose(actual['poolWeights'][slot], row === MISSING ? NaN : 5 / 4, 2e-6, 0);
      }
    }
    fixture.writeInput('positions', Float32Array.of(NaN, ...positions.slice(1)));
    const invalid = await fixture.run();
    expect(invalid['status']).toEqual([0, 1]);
    expect(invalid['ids']).toEqual([MISSING, MISSING]);
    expect(invalid['sourceRows']).toEqual([MISSING, MISSING]);
    expect(invalid['reserve']).toEqual([MISSING, MISSING]);
    expect(invalid['probabilities']).toEqual([NaN, NaN]);
    expect(invalid['weights']).toEqual([NaN, NaN]);
    expect(createPipeline).not.toHaveBeenCalled();
    expect(createPipelineAsync).not.toHaveBeenCalled();
  } finally {
    createPipeline.mockRestore();
    createPipelineAsync.mockRestore();
    fixture.destroy();
  }
});

it('uses padded reverse traversal on a non-power-of-four pool with tied hierarchy keys', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frameIds = Uint32Array.of(98, 83, 61, 39, 23, 18, 7, 5);
  const positions = new Float32Array(16).fill(0.25);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: positions},
      ids: {format: 'uint32', values: frameIds}
    },
    outputs: {
      ids: {format: 'uint32', length: 3},
      reserve: {format: 'uint32', length: 3},
      probabilities: {format: 'float32', length: 3},
      weights: {format: 'float32', length: 3},
      status: {format: 'uint32', length: 2}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialBalancedSample({
        positions: inputs['positions'] as never,
        frameIds: inputs['ids'] as never,
        allocations: [{stratumId: 0, sampleCount: 3}],
        bounds: BOUNDS,
        seed: 79,
        replacement: {oversampleCounts: [3]},
        output: {
          frameIds: outputs['ids'] as never,
          oversampleFrameIds: outputs['reserve'] as never,
          inclusionProbabilities: outputs['probabilities'] as never,
          designWeights: outputs['weights'] as never,
          status: outputs['status'] as never
        }
      })
  });
  try {
    const pool = computeSpatialBalancedSampleOnCPU(
      {positions, frameIds},
      {
        seed: 79,
        allocations: [{stratumId: 0, sampleCount: 6}],
        bounds: BOUNDS
      }
    );
    // All hierarchy keys tie, so ascending hierarchy is ascending frame row, independent of ID.
    const hierarchy = [...pool.frameIds]
      .map(id => frameIds.indexOf(id))
      .sort((first, second) => first - second);
    const expected = resolveSurveyPoolOnCPU(
      hierarchy,
      3,
      undefined,
      getSurveyRolePhaseForTest(0, 6, 79)
    );
    const actual = await fixture.run();
    expect(actual['status']).toEqual([3, 0]);
    expect(actual['ids']).toEqual(expected.sourceRows.map(row => frameIds[row]));
    expect(actual['reserve']).toEqual(expected.oversampleRows.map(row => frameIds[row]));
    expect(actual['probabilities']).toEqual([0.375, 0.375, 0.375]);
    actual['weights'].forEach(weight => expectClose(weight, 8 / 3, 2e-6, 0));
  } finally {
    fixture.destroy();
  }
});

it('uses combined ticket totals and keeps an invalid oversampled stratum out of its neighbor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = new Float32Array(16).fill(0.5);
  const frameIds = Uint32Array.of(90, 80, 70, 60, 50, 40, 30, 20);
  const strata = Uint32Array.of(9, 4, 9, 4, 9, 4, 9, 4);
  const inclusionTickets = Uint32Array.of(1, 2, 2, 1, 2, 1, 1, 2);
  const baseAllocations = [
    {stratumId: 4, sampleCount: 1},
    {stratumId: 9, sampleCount: 2}
  ];
  const pool = computeSpatialBalancedSampleOnCPU(
    {positions, frameIds, strata, inclusionTickets},
    {
      seed: 79,
      bounds: BOUNDS,
      allocations: [
        {stratumId: 4, sampleCount: 2},
        {stratumId: 9, sampleCount: 3}
      ]
    }
  );
  expect([...pool.status]).toEqual([2, 0, 3, 0]);
  const poolRows = [...pool.frameIds].map(id => frameIds.indexOf(id));
  const firstPhase = getSurveyRolePhaseForTest(4, 2, 79);
  const first = resolveSurveyPoolOnCPU(poolRows.slice(0, 2), 1, undefined, firstPhase);
  const second = resolveSurveyPoolOnCPU(
    poolRows.slice(2),
    2,
    undefined,
    getSurveyRolePhaseForTest(9, 3, 79)
  );
  const response = new Uint32Array(8).fill(1);
  response[first.sourceRows[0]] = 0;
  const substituted = resolveSurveyPoolOnCPU(poolRows.slice(0, 2), 1, response, firstPhase);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: positions},
      ids: {format: 'uint32', values: frameIds},
      strata: {format: 'uint32', values: strata},
      tickets: {format: 'uint32', values: inclusionTickets},
      response: {format: 'uint32', values: response},
      replay: {format: 'uint32', values: Uint32Array.of(79, 0)}
    },
    outputs: {
      ids: {format: 'uint32', length: 3},
      reserve: {format: 'uint32', length: 2},
      probabilities: {format: 'float32', length: 3},
      weights: {format: 'float32', length: 3},
      status: {format: 'uint32', length: 4}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialBalancedSample({
        positions: inputs['positions'] as never,
        frameIds: inputs['ids'] as never,
        strata: inputs['strata'] as never,
        inclusionTickets: inputs['tickets'] as never,
        parameters: inputs['replay'] as never,
        bounds: BOUNDS,
        allocations: baseAllocations,
        replacement: {oversampleCounts: [1, 1], mask: inputs['response'] as never},
        output: {
          frameIds: outputs['ids'] as never,
          oversampleFrameIds: outputs['reserve'] as never,
          inclusionProbabilities: outputs['probabilities'] as never,
          designWeights: outputs['weights'] as never,
          status: outputs['status'] as never
        }
      })
  });
  try {
    const result = await fixture.run();
    const selected = [...substituted.sourceRows, ...second.sourceRows];
    expect(result['ids']).toEqual(selected.map(row => frameIds[row]));
    expect(result['reserve']).toEqual(
      [...substituted.oversampleRows, ...second.oversampleRows].map(row => frameIds[row])
    );
    expect(result['status']).toEqual([1, 0, 2, 0]);
    selected.forEach((row, slot) => {
      expectClose(
        result['probabilities'][slot],
        slot === 0 ? NaN : inclusionTickets[row] / 3,
        2e-6,
        0
      );
      expectClose(result['weights'][slot], slot === 0 ? NaN : 3 / inclusionTickets[row], 2e-6, 0);
    });

    const invalidTickets = inclusionTickets.slice();
    invalidTickets[0] = 2; // Stratum 9 now has 7 tickets, indivisible by its pool count 3.
    fixture.writeInput('tickets', invalidTickets);
    const invalid = await fixture.run();
    expect(invalid['status']).toEqual([1, 0, 0, 1]);
    expect(invalid['reserve']).toEqual([result['reserve'][0], MISSING]);
    expect(invalid['ids']).toEqual([result['ids'][0], MISSING, MISSING]);
    expect(invalid['probabilities']).toEqual([NaN, NaN, NaN]);
    expect(invalid['weights']).toEqual([NaN, NaN, NaN]);
    fixture.writeInput('tickets', inclusionTickets);
    expect(await fixture.run()).toEqual(result);

    // Keep six tickets and a step of two. Reject a zero mass and a mass that could
    // otherwise select the same site twice, even with a valid total in both cases.
    for (const invalidMasses of [
      [0, 2, 2, 2],
      [3, 1, 1, 1]
    ]) {
      const invalidMassTickets = inclusionTickets.slice();
      invalidMasses.forEach((mass, index) => {
        invalidMassTickets[2 * index] = mass;
      });
      fixture.writeInput('tickets', invalidMassTickets);
      expect(await fixture.run()).toEqual(invalid);
    }
    fixture.writeInput('tickets', inclusionTickets);
    expect(await fixture.run()).toEqual(result);

    const secondStratumShortfall = response.slice();
    secondStratumShortfall[second.sourceRows[0]] = 0;
    secondStratumShortfall[second.oversampleRows[0]] = 0;
    fixture.writeInput('response', secondStratumShortfall);
    const partial = await fixture.run();
    expect(partial['status']).toEqual([1, 0, 1, 3]);
    expect(partial['ids']).toEqual([result['ids'][0], frameIds[second.sourceRows[1]], MISSING]);
    expect(partial['reserve']).toEqual(result['reserve']);
  } finally {
    fixture.destroy();
  }
});

it('returns zero for a one-site census and signals insufficient noncensus data on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: Float32Array.of(0, 0)},
      values: {format: 'float32', values: Float32Array.of(5)},
      probabilities: {format: 'float32', values: Float32Array.of(1)}
    },
    outputs: {
      variance: {format: 'float32', length: 1},
      validity: {format: 'uint32', length: 1},
      invalidCount: {format: 'uint32', length: 1}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialSampleLocalVariance({
        positions: inputs['positions'] as never,
        values: inputs['values'] as never,
        inclusionProbabilities: inputs['probabilities'] as never,
        output: {
          variance: outputs['variance'] as never,
          validity: outputs['validity'] as never,
          status: {invalidCount: outputs['invalidCount'] as never}
        }
      })
  });
  try {
    expect(await fixture.run()).toEqual({variance: [0], validity: [1], invalidCount: [0]});
    fixture.writeInput('probabilities', Float32Array.of(0.5));
    expect(await fixture.run()).toEqual({variance: [NaN], validity: [0], invalidCount: [0]});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    positions: Float32Array.of(0, 0, 1, 0, 3, 0, 7, 0),
    values: Float32Array.of(0, 0, 0, 1),
    probabilities: new Float32Array(4).fill(0.5)
  },
  {
    positions: Float32Array.of(0, 0, 1, 0, 3, 0, 7, 0, 100, 0, 101, 0, 103, 0, 107, 0),
    values: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 2),
    probabilities: new Float32Array(8).fill(0.5)
  },
  {
    // The first component has constant, very large weighted responses. Only the second varies.
    positions: Float32Array.of(0, 0, 1, 0, 3, 0, 7, 0, 100, 0, 101, 0, 103, 0, 107, 0),
    values: Float32Array.of(1e35, 1e35, 1e35, 1e35, 0, 0, 0, 1),
    probabilities: new Float32Array(8).fill(0.5)
  },
  {
    positions: Float32Array.of(
      0,
      0,
      2 ** 124,
      0,
      3 * 2 ** 124,
      0,
      7 * 2 ** 124,
      0,
      8 * 2 ** 124,
      0
    ),
    values: Float32Array.of(-3, 0, 1, 7, 10),
    probabilities: Float32Array.of(0.25, 0.5, 0.25, 1, 0.5)
  }
])('matches the local-weight projection oracle on %j', async ({
  positions,
  values,
  probabilities
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: positions},
      values: {format: 'float32', values},
      probabilities: {format: 'float32', values: probabilities}
    },
    outputs: {
      variance: {format: 'float32', length: 1},
      validity: {format: 'uint32', length: 1},
      invalidCount: {format: 'uint32', length: 1}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialSampleLocalVariance({
        positions: inputs['positions'] as never,
        values: inputs['values'] as never,
        inclusionProbabilities: inputs['probabilities'] as never,
        output: {
          variance: outputs['variance'] as never,
          validity: outputs['validity'] as never,
          status: {invalidCount: outputs['invalidCount'] as never}
        }
      })
  });
  try {
    const expected = estimateSurveyVarianceOnCPU(positions, values, probabilities);
    expect(Number.isFinite(expected)).toBe(true);
    const actual = await fixture.run();
    expect(actual['validity']).toEqual([1]);
    expect(actual['invalidCount']).toEqual([0]);
    expectClose(actual['variance'][0], expected, 3e-5, 2e-6);

    const invalid = probabilities.slice();
    invalid[0] = 0;
    invalid[1] = 2;
    fixture.writeInput('probabilities', invalid);
    expect(await fixture.run()).toEqual({variance: [NaN], validity: [0], invalidCount: [2]});

    fixture.writeInput('probabilities', new Float32Array(values.length).fill(1));
    expect(await fixture.run()).toEqual({variance: [0], validity: [1], invalidCount: [0]});

    fixture.writeInput('probabilities', probabilities);
    expect(await fixture.run()).toEqual(actual);
    if (values.length === 4) {
      fixture.writeInput('values', Float32Array.of(0, 0, 0, 1e30));
      expect(await fixture.run()).toEqual({variance: [NaN], validity: [0], invalidCount: [0]});
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  4, 8
])('gives every one of %i tied rows the same base frequency over all phases', async rowCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = rowCount / 2;
  const positions = new Float32Array(2 * rowCount).fill(0.25);
  if (rowCount === 8) {
    // Distinct coordinates in the same quantized cell also share the hierarchy key.
    for (let row = 0; row < rowCount; row++) positions[2 * row] += row * 2 ** -23;
  }
  const frameIds = Uint32Array.from({length: rowCount}, (_, row) => 20 + row);
  const fixture = createGeometryFixture(device, {
    inputs: {
      positions: {format: 'float32x2', values: positions},
      ids: {format: 'uint32', values: frameIds},
      replay: {format: 'uint32', values: Uint32Array.of(0, 0)}
    },
    outputs: {
      ids: {format: 'uint32', length: sampleCount},
      sourceRows: {format: 'uint32', length: sampleCount},
      reserve: {format: 'uint32', length: sampleCount},
      probabilities: {format: 'float32', length: sampleCount},
      weights: {format: 'float32', length: sampleCount},
      poolProbabilities: {format: 'float32', length: sampleCount},
      poolWeights: {format: 'float32', length: sampleCount},
      status: {format: 'uint32', length: 2}
    },
    create: ({inputs, outputs}) =>
      new GPUSpatialBalancedSample({
        positions: inputs['positions'] as never,
        frameIds: inputs['ids'] as never,
        parameters: inputs['replay'] as never,
        allocations: [{stratumId: 0, sampleCount}],
        bounds: BOUNDS,
        replacement: {oversampleCounts: [sampleCount]},
        output: {
          frameIds: outputs['ids'] as never,
          sourceRows: outputs['sourceRows'] as never,
          oversampleFrameIds: outputs['reserve'] as never,
          inclusionProbabilities: outputs['probabilities'] as never,
          designWeights: outputs['weights'] as never,
          poolInclusionProbabilities: outputs['poolProbabilities'] as never,
          poolDesignWeights: outputs['poolWeights'] as never,
          status: outputs['status'] as never
        }
      })
  });
  try {
    const seedByPhase = new Map<number, number>();
    for (let seed = 0; seed < 512 && seedByPhase.size < rowCount; seed++) {
      seedByPhase.set(getSurveyRolePhaseForTest(0, rowCount, seed), seed);
    }
    expect(seedByPhase.size).toBe(rowCount);
    const frequencies = new Uint32Array(rowCount);
    const hierarchy = Array.from(frameIds.keys());
    for (const [phase, seed] of seedByPhase) {
      fixture.writeInput('replay', Uint32Array.of(seed, 0));
      const actual = await fixture.run();
      const expected = resolveSurveyPoolOnCPU(hierarchy, sampleCount, undefined, phase);
      expect(actual['sourceRows']).toEqual(expected.sourceRows);
      expect(actual['reserve']).toEqual(expected.oversampleRows.map(row => frameIds[row]));
      expect(actual['probabilities']).toEqual(new Array(sampleCount).fill(0.5));
      expect(actual['poolProbabilities']).toEqual(new Array(sampleCount).fill(1));
      expect(actual['poolWeights']).toEqual(new Array(sampleCount).fill(1));
      expect(actual['status']).toEqual([sampleCount, 0]);
      // y = 1 at every unit. Base weights must recover the entire population, even for a census pool.
      expect(actual['weights'].reduce((sum, weight) => sum + weight, 0)).toBe(rowCount);
      for (const row of actual['sourceRows']) frequencies[row]++;
    }
    expect([...frequencies]).toEqual(new Array(rowCount).fill(sampleCount));
  } finally {
    fixture.destroy();
  }
});
