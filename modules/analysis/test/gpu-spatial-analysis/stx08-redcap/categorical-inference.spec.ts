// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUCategoricalInferenceParameterValues,
  GPUColocationQuotientInference,
  GPULocalCategoryConfiguration
} from '../../../src/gpu-spatial-analysis/categorical-association/inference/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import type {CPUWeights} from '../catchment-accessibility/rig';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';
import {
  COLOCATION_CHANCE_ZERO_FIXTURE,
  COLOCATION_FIXTURE,
  COLOCATION_NEAR_TIE_FIXTURE,
  COLOCATION_NEAR_TIE_RANDOMIZATION,
  LICD_FIXTURE,
  RANDOMIZATION,
  referenceColocationInference,
  referenceLocalConfiguration
} from './categorical-inference-oracle';

function uploadInputs(
  rig: WeightsRig,
  fixture: {csr: CPUWeights; categories: number[]; categoryCount: number}
) {
  const {csr, categories, categoryCount} = fixture;
  return {
    weights: {
      offsets: rig.input(Uint32Array.from(csr.offsets), 'uint32', csr.offsets.length),
      // Tail capacity must never enter the neighborhood or the category universe.
      neighbors: rig.input(
        Uint32Array.from([...csr.neighbors, 0xffffffff]),
        'uint32',
        csr.neighbors.length + 1
      ),
      weights: rig.input(
        Float32Array.from([...csr.weights, 1024]),
        'float32',
        csr.weights.length + 1
      )
    },
    categories: rig.input(Uint32Array.from(categories), 'uint32', categories.length),
    categoryCount,
    permutationCount: RANDOMIZATION.permutationCount,
    parameters: rig.input(
      getGPUCategoricalInferenceParameterValues(RANDOMIZATION.seed, RANDOMIZATION.scenario),
      'uint32',
      2
    )
  };
}

function expectFloatRows(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) expect(actual[index], `index ${index}`).toBeNaN();
    else expect(actual[index], `index ${index}`).toBeCloseTo(value, 6);
  });
}

it('counts one-sided internal edges and tests the fixed local composition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const props = uploadInputs(rig, LICD_FIXTURE);
    const overflow = rig.input(Uint32Array.of(0), 'uint32', 1);
    const joinCounts = rig.output('uint32', 24);
    const joinPValues = rig.output('float32', 24);
    const chiSquare = rig.output('float32', 4);
    const pValues = rig.output('float32', 4);
    const validity = rig.output('uint32', 4);
    rig.graph.add(
      new GPULocalCategoryConfiguration({
        ...props,
        weights: {...props.weights, status: {candidateOverflow: overflow}},
        output: {
          joinCounts: joinCounts.view,
          joinPValues: joinPValues.view,
          chiSquare: chiSquare.view,
          pValues: pValues.view,
          validity: validity.view
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      const expected = referenceLocalConfiguration(
        LICD_FIXTURE.csr,
        LICD_FIXTURE.categories,
        LICD_FIXTURE.categoryCount,
        RANDOMIZATION
      );
      for (const loss of [0, 1, 0]) {
        rig.bufferOf(overflow).write(Uint32Array.of(loss));
        submitGraph(device, compiled, undefined);
        expect(await readUint32(joinCounts.buffer, 24)).toEqual(
          loss ? new Array(24).fill(0) : expected.flatMap(row => row.joins)
        );
        expect(await readUint32(validity.buffer, 4)).toEqual(
          loss ? new Array(4).fill(0) : expected.map(row => row.valid)
        );
        expectFloatRows(
          await readFloat32(joinPValues.buffer, 24),
          loss ? new Array(24).fill(NaN) : expected.flatMap(row => row.joinPValues)
        );
        expectFloatRows(
          await readFloat32(chiSquare.buffer, 4),
          loss ? new Array(4).fill(NaN) : expected.map(row => row.chiSquare)
        );
        expectFloatRows(
          await readFloat32(pValues.buffer, 4),
          loss ? new Array(4).fill(NaN) : expected.map(row => row.pValue)
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('uses distinct global and fixed-focal weighted nulls and drops undefined global draws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const props = uploadInputs(rig, COLOCATION_FIXTURE);
    const certificate = rig.input(Uint32Array.of(1), 'uint32', 1);
    const globalPValues = rig.output('float32', 9);
    const localPValues = rig.output('float32', 18);
    const validDraws = rig.output('uint32', 9);
    rig.graph.add(
      new GPUColocationQuotientInference({
        ...props,
        weights: {...props.weights, status: {complete: certificate}},
        output: {
          globalPValues: globalPValues.view,
          localPValues: localPValues.view,
          globalValidPermutationCounts: validDraws.view
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      for (const [complete, seed] of [
        [1, RANDOMIZATION.seed],
        [0, RANDOMIZATION.seed],
        [1, 442]
      ]) {
        rig.bufferOf(certificate).write(Uint32Array.of(complete));
        rig
          .bufferOf(props.parameters)
          .write(getGPUCategoricalInferenceParameterValues(seed, RANDOMIZATION.scenario));
        submitGraph(device, compiled, undefined);
        const expected = referenceColocationInference(
          COLOCATION_FIXTURE.csr,
          COLOCATION_FIXTURE.categories,
          COLOCATION_FIXTURE.categoryCount,
          {...RANDOMIZATION, seed}
        );
        expectFloatRows(
          await readFloat32(globalPValues.buffer, 9),
          complete ? expected.global : new Array(9).fill(NaN)
        );
        expectFloatRows(
          await readFloat32(localPValues.buffer, 18),
          complete ? expected.local : new Array(18).fill(NaN)
        );
        expect(await readUint32(validDraws.buffer, 9)).toEqual(
          complete ? expected.validPermutationCounts : new Array(9).fill(0)
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('keeps a one-step weighted separation in the global mean comparison', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const fixture = COLOCATION_NEAR_TIE_FIXTURE;
    const random = COLOCATION_NEAR_TIE_RANDOMIZATION;
    const globalPValues = rig.output('float32', 9);
    const validDraws = rig.output('uint32', 9);
    rig.run(
      new GPUColocationQuotientInference({
        ...uploadInputs(rig, fixture),
        permutationCount: random.permutationCount,
        output: {globalPValues: globalPValues.view, globalValidPermutationCounts: validDraws.view}
      })
    );
    const expected = referenceColocationInference(
      fixture.csr,
      fixture.categories,
      fixture.categoryCount,
      random
    );
    expect(await readUint32(validDraws.buffer, 9)).toEqual(expected.validPermutationCounts);
    const [, actual] = await readFloat32(globalPValues.buffer, 9);
    // B has one edge's weight per draw. A share summed over 15 C edges can round earlier,
    // inside the float32 neighborhood sum, so this fixture pins the A → B comparison.
    expect(actual).toBeCloseTo(expected.global[1], 6);
    expect(actual).toBeLessThan(1);
  } finally {
    rig.destroy();
  }
});

it('withholds the self-category test for a linked singleton focal mark', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const fixture = COLOCATION_CHANCE_ZERO_FIXTURE;
    const globalPValues = rig.output('float32', 4);
    const localPValues = rig.output('float32', 6);
    rig.run(
      new GPUColocationQuotientInference({
        ...uploadInputs(rig, fixture),
        output: {globalPValues: globalPValues.view, localPValues: localPValues.view}
      })
    );
    const expected = referenceColocationInference(
      fixture.csr,
      fixture.categories,
      fixture.categoryCount,
      RANDOMIZATION
    );
    const global = await readFloat32(globalPValues.buffer, 4);
    const local = await readFloat32(localPValues.buffer, 6);
    expectFloatRows(global, expected.global);
    expectFloatRows(local, expected.local);
    expect(global[2]).toBe(1);
    expect(global[3]).toBeNaN();
    expect(local[4]).toBe(1);
    expect(local[5]).toBeNaN();
  } finally {
    rig.destroy();
  }
});
