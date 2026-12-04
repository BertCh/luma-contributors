// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUEmergingHotSpotsParameterValues,
  GPU_EMERGING_HOT_SPOTS_CATEGORIES,
  GPU_EMERGING_HOT_SPOTS_NO_SLICE
} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/emerging-hot-spot-parameters';
import {GPUEmergingHotSpots} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/gpu-emerging-hot-spots';
import {expectNumericArrayClose} from '../../../src/testing/expect-numeric-array-close';
import {requireTestDevice} from '../../utils/require-test-device';
import {GraphRig} from '../areal-interpolation/areal-interpolation-harness';
import {getTwoSidedPValue} from '../spatial-autocorrelation/spatial-autocorrelation-oracle';
import {
  computeGiStarReference,
  createExcludedWeightFixture,
  createMixedValidityFixture,
  EXCLUSION_MODES,
  EXTREME_EXCLUDED_WEIGHT,
  SELF_WEIGHT,
  type GiStarFixture
} from './excluded-weight-scale-reference';

async function readOutputWords(
  device: Device,
  {values, mask, offsets, neighbors, weights, sliceCount, temporalWindow}: GiStarFixture
) {
  const rig = new GraphRig(device, 'excluded-weight-scale');
  const cellCount = offsets.length - 1;
  try {
    const outputs = {
      giZScores: rig.output('float32', values.length),
      pValues: rig.output('float32', values.length),
      adjustedPValues: rig.output('float32', values.length),
      globalStatistics: rig.output('float32', 4),
      includedCount: rig.output('uint32', 1),
      trendZ: rig.output('float32', cellCount),
      trendP: rig.output('float32', cellCount),
      trendS: rig.output('sint32', cellCount),
      category: rig.output('uint32', cellCount),
      hotSliceCount: rig.output('uint32', cellCount),
      coldSliceCount: rig.output('uint32', cellCount),
      lastValidSlice: rig.output('uint32', cellCount)
    };
    rig.run(
      new GPUEmergingHotSpots({
        values: rig.input(values, 'float32'),
        mask: mask ? rig.input(mask, 'uint32') : undefined,
        weights: {
          offsets: rig.input(offsets, 'uint32'),
          neighbors: rig.input(neighbors, 'uint32'),
          weights: rig.input(weights, 'float32'),
          status: {
            overflow: rig.input(Uint32Array.of(0), 'uint32'),
            candidateOverflow: rig.input(Uint32Array.of(0), 'uint32')
          }
        },
        selfWeight: SELF_WEIGHT,
        sliceCount,
        multipleTesting: 'none',
        parameters: rig.input(
          getGPUEmergingHotSpotsParameterValues({
            temporalWindow,
            multipleTesting: 'none',
            criticalZ: 1.5,
            minimumTrendSliceCount: 2
          }),
          'float32'
        ),
        output: {
          giZScores: outputs.giZScores.view,
          pValues: outputs.pValues.view,
          adjustedPValues: outputs.adjustedPValues.view,
          globalStatistics: outputs.globalStatistics.view,
          includedCount: outputs.includedCount.view,
          trendZ: outputs.trendZ.view,
          trendP: outputs.trendP.view,
          trendS: outputs.trendS.view,
          category: outputs.category.view,
          hotSliceCount: outputs.hotSliceCount.view,
          coldSliceCount: outputs.coldSliceCount.view,
          lastValidSlice: outputs.lastValidSlice.view
        }
      })
    );
    const outputWords: Record<string, number[]> = {};
    for (const [name, output] of Object.entries(outputs)) {
      // Reading every output as uint32 preserves signed zero and NaN payloads.
      outputWords[name] = await output.readUint32();
      expect(outputWords[name], `${name} still contains GraphRig's fill word`).not.toContain(
        0x7f7f7f7f
      );
    }
    return outputWords;
  } finally {
    rig.destroy();
  }
}

for (const exclusion of EXCLUSION_MODES) {
  it(`W5-22 keeps Gi* and all output words when a 2^80 neighbour is excluded by ${exclusion}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const clean = createExcludedWeightFixture(exclusion);
    const expected = computeGiStarReference(clean);
    const removed = await readOutputWords(device, clean);
    const ordinary = await readOutputWords(device, createExcludedWeightFixture(exclusion, 0.5));
    const extreme = await readOutputWords(
      device,
      createExcludedWeightFixture(exclusion, EXTREME_EXCLUDED_WEIGHT)
    );

    expect(ordinary).toEqual(removed);
    expect(extreme).toEqual(removed);
    expectNumericArrayClose(
      new Float32Array(Uint32Array.from(extreme['giZScores']).buffer),
      expected.scores,
      {absoluteTolerance: 2e-6, relativeTolerance: 2e-5, label: 'Gi* versus float64'}
    );
    expectNumericArrayClose(
      new Float32Array(Uint32Array.from(extreme['globalStatistics']).buffer),
      expected.globalStatistics,
      {absoluteTolerance: 2e-6, label: 'population moments versus float64'}
    );
    expect(extreme['includedCount']).toEqual([expected.includedCount]);
    expect(extreme['hotSliceCount'][0]).toBe(1);
    expect(extreme['category'][0]).toBe(GPU_EMERGING_HOT_SPOTS_CATEGORIES.NEW_HOT);
    expect(extreme['trendS'][0]).toBe(1);
    expect(extreme['lastValidSlice']).toEqual([1, 1, 1, GPU_EMERGING_HOT_SPOTS_NO_SLICE]);
  });
}

it('removing an edge used only in the first slice changes the trend and preserves final Gi* and raw p', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const retainedFixture = createMixedValidityFixture(true);
  const removedFixture = createMixedValidityFixture(false);
  const retained = await readOutputWords(device, retainedFixture);
  const removed = await readOutputWords(device, removedFixture);

  for (const [fixture, output] of [
    [retainedFixture, retained],
    [removedFixture, removed]
  ] as const) {
    expectNumericArrayClose(
      new Float32Array(Uint32Array.from(output['giZScores']).buffer),
      computeGiStarReference(fixture).scores,
      {absoluteTolerance: 2e-6, relativeTolerance: 2e-5, label: 'Gi* versus float64'}
    );
  }
  expect(retained['giZScores'][1]).toBe(removed['giZScores'][1]);
  expect(retained['pValues'][1]).toBe(removed['pValues'][1]);
  expectNumericArrayClose(
    new Float32Array(Uint32Array.of(retained['pValues'][1]).buffer),
    [getTwoSidedPValue(2 / Math.sqrt(26))],
    {absoluteTolerance: 2e-6, label: 'final focal raw p-value'}
  );
  expect(retained['trendS'][0] | 0).toBe(-1);
  expect(removed['trendS'][0] | 0).toBe(1);
});
