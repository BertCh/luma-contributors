// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/packed-readback';
import {
  ENSEMBLE_RELIABILITY_VERDICT,
  getGPUEnsembleReliabilityParameterValues,
  GPUEnsembleReliability
} from '../../../src/dataframe-analysis/ensemble-reliability';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeEnsembleReliabilityOracle,
  type EnsembleReliabilityFixture,
  getLocationShiftEnsembleReliabilityFixture,
  getReliabilityCellFixture,
  getSlopedEnsembleReliabilityFixture,
  getSmallEnsembleReliabilityFixture,
  getSpreadEdgeEnsembleReliabilityFixture,
  getSyntheticEnsembleReliabilityFixture,
  getTiedEnsembleReliabilityFixture,
  RELIABILITY_CANCELLATION_CASES
} from './ensemble-reliability-oracle';
import {createEnsembleReliabilityOutputViews} from './ensemble-reliability-test-utils';

async function compareOnGPU(
  device: Device,
  fixture: EnsembleReliabilityFixture,
  settingsSequence: readonly Uint32Array[],
  options: {
    maskSequence?: readonly (Uint32Array | undefined)[];
    shareDiagramBuffer?: boolean;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const targets = new Map<
    string,
    {buffer: Buffer; format: 'float32' | 'uint32'; byteOffset: number; length: number}
  >();
  const {memberCount, spreadBinCount, probabilityBinCount} = fixture;
  const cellCount = fixture.observations.length;
  const shape = {memberCount, cellCount, spreadBinCount, probabilityBinCount};
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const ensemble = input(fixture.ensemble);
    const observations = input(fixture.observations);
    const parameters = input(settingsSequence[0]);
    const mask = fixture.mask && input(fixture.mask);
    const diagramNames = [
      'spreadCellCount',
      'rootMeanSquareSpread',
      'rootMeanSquaredError',
      'probabilityCellCount',
      'meanProbability',
      'observedFrequency'
    ];
    // A column is at most 64 words. Give each one its own aligned binding range.
    const diagramStride = Math.max(256, device.limits.minStorageBufferOffsetAlignment);
    const diagramBuffer = options.shareDiagramBuffer
      ? createOutputBuffer(device, (diagramNames.length * diagramStride) / 4)
      : undefined;
    if (diagramBuffer) buffers.push(diagramBuffer);
    const diagramHandle =
      diagramBuffer &&
      graph.importBuffer(
        {id: 'diagram-columns', byteLength: diagramBuffer.byteLength, usage: diagramBuffer.usage},
        diagramBuffer
      );
    const output = createEnsembleReliabilityOutputViews(shape, (name, format, length) => {
      const diagramIndex = diagramNames.indexOf(name);
      if (diagramBuffer && diagramHandle && diagramIndex >= 0) {
        const byteOffset = diagramIndex * diagramStride;
        targets.set(name, {buffer: diagramBuffer, format, byteOffset, length});
        return graph.createDataView(diagramHandle, {format, length, byteOffset});
      }
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      targets.set(name, {buffer, format, byteOffset: 0, length});
      return importGraphBuffer(graph, name, buffer, format, length);
    });
    graph.add(
      new GPUEnsembleReliability({
        ...shape,
        ensemble: importGraphBuffer(
          graph,
          'ensemble',
          ensemble,
          'float32',
          fixture.ensemble.length
        ),
        observations: importGraphBuffer(graph, 'observations', observations, 'float32', cellCount),
        ...(mask && {mask: importGraphBuffer(graph, 'mask', mask, 'uint32', cellCount)}),
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'uint32', 4),
        output
      })
    );
    compiled = graph.compile();
    const submissions: Record<string, number[]>[] = [];
    for (const [submission, settings] of settingsSequence.entries()) {
      const activeMask = options.maskSequence?.[submission] ?? fixture.mask;
      if (mask && activeMask) mask.write(activeMask);
      parameters.write(settings);
      submitGraph(device, compiled);
      const expected = computeEnsembleReliabilityOracle({...fixture, mask: activeMask}, settings);
      const expectedByName = {
        validity: expected.validity,
        mean: expected.mean,
        standardDeviation: expected.standardDeviation,
        empiricalCRPS: expected.empiricalCRPS,
        gaussianCRPS: expected.gaussianCRPS,
        rankHistogram: expected.rankHistogram,
        spreadCellCount: expected.spreadSkill.cellCount,
        rootMeanSquareSpread: expected.spreadSkill.rootMeanSquareSpread,
        rootMeanSquaredError: expected.spreadSkill.rootMeanSquaredError,
        probabilityCellCount: expected.reliability.cellCount,
        meanProbability: expected.reliability.meanProbability,
        observedFrequency: expected.reliability.observedFrequency,
        chiSquareStatistic: expected.chiSquareStatistic,
        pValue: expected.pValue,
        validCount: [expected.status.validCount],
        invalidCount: [expected.status.invalidCount],
        complete: [expected.status.complete],
        approximation: [expected.status.approximation],
        verdict: [expected.status.verdict]
      };
      const results = Object.fromEntries(
        await Promise.all(
          Array.from(targets, async ([name, {buffer, format, byteOffset, length}]) => {
            const actual = Array.from(await readPackedBuffer(buffer, byteOffset, format, length));
            const expectedValues = expectedByName[name as keyof typeof expectedByName];
            expect(actual, name).toHaveLength(expectedValues.length);
            if (format === 'uint32') {
              expect(actual, name).toEqual(expectedValues);
            } else {
              for (let row = 0; row < expectedValues.length; row++) {
                const reference = expectedValues[row];
                if (Number.isNaN(reference)) {
                  expect(actual[row], `${name}[${row}]`).toBeNaN();
                } else {
                  expect(Number.isFinite(actual[row]), `${name}[${row}]`).toBe(true);
                  const errorScale =
                    name === 'rootMeanSquaredError' && reference > 0
                      ? reference
                      : Math.max(1, Math.abs(reference));
                  const tolerance = name === 'pValue' ? 2e-5 : 8e-6 * errorScale;
                  expect(Math.abs(actual[row] - reference), `${name}[${row}]`).toBeLessThanOrEqual(
                    tolerance
                  );
                }
              }
            }
            return [name, actual] as const;
          })
        )
      );
      submissions.push(results);
    }
    return submissions;
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('compares all diagnostics on tied, invalid and masked cells and rewrites results on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const first = getGPUEnsembleReliabilityParameterValues({
    threshold: 1,
    spreadBinWidth: 1,
    seed: 13
  });
  const changed = getGPUEnsembleReliabilityParameterValues({
    threshold: -1,
    spreadBinWidth: 2,
    seed: 271
  });
  const malformed = changed.slice();
  malformed[1] = 0;
  const fixture = getSmallEnsembleReliabilityFixture();
  const allMasked = new Uint32Array(fixture.observations.length);
  const [baseline, changedResult, invalid, repaired, masked, replay] = await compareOnGPU(
    device,
    fixture,
    [first, changed, malformed, first, first, first],
    {maskSequence: [undefined, undefined, undefined, undefined, allMasked]}
  );
  expect(changedResult['probabilityCellCount']).not.toEqual(baseline['probabilityCellCount']);
  expect(changedResult['spreadCellCount']).not.toEqual(baseline['spreadCellCount']);
  expect(invalid['verdict']).toEqual([ENSEMBLE_RELIABILITY_VERDICT.invalidParameters]);
  expect(invalid['rankHistogram']).toEqual([0, 0, 0]);
  expect(invalid['validity']).toEqual(new Array<number>(fixture.observations.length).fill(0));
  expect(repaired).toEqual(baseline);
  expect(masked['validCount']).toEqual([0]);
  expect(masked['invalidCount']).toEqual([0]);
  expect(masked['complete']).toEqual([1]);
  expect(masked['verdict']).toEqual([ENSEMBLE_RELIABILITY_VERDICT.insufficientData]);
  expect(replay).toEqual(baseline);
});

it.each([
  [1, ENSEMBLE_RELIABILITY_VERDICT.calibrated],
  [0.18, ENSEMBLE_RELIABILITY_VERDICT.underDispersed],
  [6, ENSEMBLE_RELIABILITY_VERDICT.overDispersed]
])('matches the float64 oracle for a normal ensemble with member scale %s', async (scale, verdict) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = getGPUEnsembleReliabilityParameterValues({
    threshold: 0.25,
    spreadBinWidth: 0.37
  });
  const [result, repeated] = await compareOnGPU(
    device,
    getSyntheticEnsembleReliabilityFixture(scale),
    [settings, settings]
  );
  expect(result['verdict']).toEqual([verdict]);
  expect(result).toEqual(repeated);
});

it('changes the verdict for rank tilt at two significances and handles singleton bins', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = [0.05, 0.01].map(significance =>
    getGPUEnsembleReliabilityParameterValues({threshold: 1, spreadBinWidth: 1, significance})
  );
  const [reject, accept] = await compareOnGPU(
    device,
    getSlopedEnsembleReliabilityFixture(),
    settings
  );
  expect(reject['verdict']).toEqual([ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration]);
  expect(accept['verdict']).toEqual([ENSEMBLE_RELIABILITY_VERDICT.calibrated]);
  expect(reject['rankHistogram']).toEqual([35, 25, 15]);
  expect(reject['pValue']).toEqual(accept['pValue']);
});

it('includes rank 128 and skips inactive lanes in the sparse rank test', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const memberCount = 128;
  const observations = Float32Array.of(-1, 0.5, 2);
  const ensemble = new Float32Array(memberCount * observations.length);
  ensemble.fill(1, (memberCount / 2) * observations.length);
  const [result] = await compareOnGPU(
    device,
    {ensemble, observations, memberCount, spreadBinCount: 1, probabilityBinCount: 1},
    [getGPUEnsembleReliabilityParameterValues({threshold: 0.5, spreadBinWidth: 1})]
  );
  const histogram = new Array<number>(memberCount + 1).fill(0);
  histogram[0] = histogram[memberCount / 2] = histogram[memberCount] = 1;
  expect(result['rankHistogram']).toEqual(histogram);
  expect(result['chiSquareStatistic'][0]).toBeCloseTo(126, 3);
  expect(result['pValue']).toEqual([NaN]);
  expect(result['validCount']).toEqual([3]);
});

it('replays the same tie-breaks for one seed and changes them for another', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = [868, 869, 868].map(seed =>
    getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1, seed})
  );
  const [first, changed, replay] = await compareOnGPU(
    device,
    getTiedEnsembleReliabilityFixture(),
    settings
  );
  expect(first['rankHistogram']).toEqual([324, 355, 345]);
  expect(changed['rankHistogram']).toEqual([307, 359, 358]);
  expect(replay).toEqual(first);
  expect(first['meanProbability']).toEqual([0]);
  expect(first['observedFrequency']).toEqual([0]);
});

it.each(
  RELIABILITY_CANCELLATION_CASES
)('retains the mean and residual for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [result] = await compareOnGPU(
    device,
    getReliabilityCellFixture(fixture.members, [fixture.observation]),
    [getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1})]
  );
  expect(result['validity']).toEqual([1]);
  if (fixture.mean === 0) expect(result['mean']).toEqual([0]);
  else expect(result['mean'][0] / fixture.mean).toBeCloseTo(1, 6);
  expect(result['rootMeanSquaredError'][0] / fixture.error).toBeCloseTo(1, 6);
});

it('matches RMS spread to RMSE for a mixed-spread bin and preserves a tiny normal residual', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = [getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1})];
  const [matched] = await compareOnGPU(
    device,
    getReliabilityCellFixture(
      [
        [0, -4],
        [0, 4]
      ],
      [0, 4]
    ),
    settings
  );
  expect(matched['rootMeanSquareSpread'][0]).toBeCloseTo(Math.sqrt(8), 6);
  expect(matched['rootMeanSquaredError'][0]).toBeCloseTo(Math.sqrt(8), 6);
  const [tiny] = await compareOnGPU(
    device,
    getReliabilityCellFixture([[0], [0]], [2 ** -80]),
    settings
  );
  expect(tiny['rootMeanSquaredError'][0] / 2 ** -80).toBeCloseTo(1, 6);
});

it('classifies the float32 values immediately below, at and above the same rounded spread edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [result] = await compareOnGPU(device, getSpreadEdgeEnsembleReliabilityFixture(), [
    getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1.1})
  ]);
  expect(result['spreadCellCount']).toEqual([0, 0, 1, 2]);
});

it('places both permutations of the same edge spread in the upper bin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getReliabilityCellFixture(
    [
      [0, 0],
      [0, 2],
      [2, 0],
      [2, 2]
    ],
    [1, 1],
    2
  );
  const [result] = await compareOnGPU(device, fixture, [
    getGPUEnsembleReliabilityParameterValues({threshold: 1, spreadBinWidth: 1})
  ]);
  expect(result['spreadCellCount']).toEqual([0, 2]);
  expect(result['standardDeviation']).toEqual([1, 1]);
});

it('publishes both diagrams into aligned subviews of one buffer on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...getReliabilityCellFixture(
      [
        [0, 0],
        [0, 2]
      ],
      [0, 1],
      2
    ),
    probabilityBinCount: 2
  };
  const [first, replay] = await compareOnGPU(
    device,
    fixture,
    [
      getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1}),
      getGPUEnsembleReliabilityParameterValues({threshold: 2, spreadBinWidth: 2})
    ],
    {shareDiagramBuffer: true}
  );
  expect(first['spreadCellCount']).toEqual([1, 1]);
  expect(first['probabilityCellCount']).toEqual([1, 1]);
  expect(replay['spreadCellCount']).toEqual([2, 0]);
  expect(replay['probabilityCellCount']).toEqual([2, 0]);
});

it('preserves a normal empirical CRPS when individual pair corrections are subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const memberCount = 128;
  // The second spike also loses precision when the pair products round to subnormals.
  const distances = [2 ** -112, 2 ** -112 * (1 + 0x390021 * 2 ** -23)];
  const ensemble = new Float32Array(memberCount * distances.length);
  ensemble.set(distances, (memberCount - 1) * distances.length);
  const [result, reseeded] = await compareOnGPU(
    device,
    {
      ensemble,
      observations: Float32Array.of(0, 0),
      memberCount,
      spreadBinCount: 1,
      probabilityBinCount: 1
    },
    [0, 13].map(seed =>
      getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1, seed})
    )
  );
  expect(result['empiricalCRPS'][0] / 2 ** -126).toBeCloseTo(1, 5);
  expect(result['empiricalCRPS'][1] / (distances[1] / memberCount ** 2)).toBeCloseTo(1, 4);
  expect(reseeded['empiricalCRPS']).toEqual(result['empiricalCRPS']);
});

it('distinguishes a negative subnormal threshold from either zero encoding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {...getReliabilityCellFixture([[0], [-0]], [0]), probabilityBinCount: 2};
  const [subnormal, negativeZero, positiveZero] = await compareOnGPU(
    device,
    fixture,
    [-(2 ** -149), -0, 0].map(threshold =>
      getGPUEnsembleReliabilityParameterValues({threshold, spreadBinWidth: 1})
    )
  );
  expect(subnormal['probabilityCellCount']).toEqual([0, 1]);
  expect(subnormal['meanProbability']).toEqual([NaN, 1]);
  expect(subnormal['observedFrequency']).toEqual([NaN, 1]);
  expect(negativeZero['probabilityCellCount']).toEqual([1, 0]);
  expect(negativeZero['meanProbability']).toEqual([0, NaN]);
  expect(negativeZero['observedFrequency']).toEqual([0, NaN]);
  expect(positiveZero).toEqual(negativeZero);
});

it('labels an equal-variance location shift as other miscalibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [result] = await compareOnGPU(device, getLocationShiftEnsembleReliabilityFixture(), [
    getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1})
  ]);
  expect(result['rankHistogram']).toEqual([75, 0, 0]);
  expect(result['chiSquareStatistic']).toEqual([150]);
  expect(result['verdict']).toEqual([ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration]);
});
