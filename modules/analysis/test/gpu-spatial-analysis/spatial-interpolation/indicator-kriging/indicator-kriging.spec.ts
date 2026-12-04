// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUIndicatorKriging} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/gpu-indicator-kriging';
import {GPUIndicatorKrigingOperation} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/gpu-indicator-kriging-operation';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {
  GSTAT_INDICATOR_CORRECTED,
  GSTAT_INDICATOR_FIXTURE,
  GSTAT_INDICATOR_RAW,
  INDICATOR_OVERSHOOT_CORRECTED,
  INDICATOR_OVERSHOOT_FIXTURE,
  INDICATOR_OVERSHOOT_RAW,
  INDICATOR_TWO_SAMPLE_FIXTURE
} from './indicator-kriging-fixtures';
import {
  projectIndicatorProbabilities,
  referenceIndicatorKriging,
  type IndicatorKrigingFixture
} from './indicator-kriging-reference';

for (const indexed of [false, true]) {
  it(`matches the synthetic gstat indicator fixture on the ${indexed ? 'grid' : 'scan'} route`, async () => {
    const fixture = GSTAT_INDICATOR_FIXTURE;
    // The known auto-route cutover is 4096 samples. Padding is masked and all views stay small.
    const padding = indexed ? 4097 - fixture.observations.length : 0;
    const deviceFixture = await createGPUFixture({
      ...fixture,
      positions: [...fixture.positions, ...Array(2 * padding).fill(0)],
      observations: [...fixture.observations, ...Array(padding).fill(0)],
      mask: [...fixture.mask!, ...Array(padding).fill(0)]
    });
    try {
      const actual = await deviceFixture.run();
      expectResult(actual, referenceIndicatorKriging(fixture));
      expectProbabilities(actual.rawProbabilities, GSTAT_INDICATOR_RAW);
      expectProbabilities(actual.values, GSTAT_INDICATOR_CORRECTED);
    } finally {
      deviceFixture.destroy();
    }
  });
}

it('uses the nearer second row when neighborCount is one', async () => {
  const fixture = {...INDICATOR_TWO_SAMPLE_FIXTURE, neighborCount: 1};
  const deviceFixture = await createGPUFixture(fixture);
  try {
    const actual = await deviceFixture.run();
    expectResult(actual, referenceIndicatorKriging(fixture));
    expectProbabilities(actual.rawProbabilities, [1]);
    expectProbabilities(actual.values, [1]);
  } finally {
    deviceFixture.destroy();
  }
});

it('merges twice in the projection when a new block violates two earlier blocks', async () => {
  const fixture = INDICATOR_OVERSHOOT_FIXTURE;
  const raw = [0.5, 0.75, 0];
  const deviceFixture = await createGPUFixture(fixture, raw);
  try {
    const actual = await deviceFixture.run();
    expectResult(actual, {
      rawProbabilities: raw,
      values: projectIndicatorProbabilities(fixture.thresholds, raw),
      validity: [1, 1, 1]
    });
    expectProbabilities(actual.values, [5 / 12, 5 / 12, 5 / 12]);
  } finally {
    deviceFixture.destroy();
  }
});

it('keeps negative and above-one raw estimates and clamps only after pooling', async () => {
  const fixture = INDICATOR_OVERSHOOT_FIXTURE;
  const deviceFixture = await createGPUFixture(fixture);
  try {
    const actual = await deviceFixture.run();
    expectResult(actual, referenceIndicatorKriging(fixture));
    expectProbabilities(actual.rawProbabilities, INDICATOR_OVERSHOOT_RAW);
    expectProbabilities(actual.values, INDICATOR_OVERSHOOT_CORRECTED);

    const complement = {...fixture, observations: [0, 2, 0]};
    deviceFixture.writeValues(complement.observations);
    const replay = await deviceFixture.run();
    expectResult(replay, referenceIndicatorKriging(complement));
    expectProbabilities(replay.rawProbabilities, [2 / 3, 235 / 224, 1]);
    expectProbabilities(replay.values, [2 / 3, 1, 1]);
  } finally {
    deviceFixture.destroy();
  }
});

it('preserves a float32 solve refusal in a tied lane and replays models, thresholds and masks', async () => {
  // For two samples, the first weight is 1/2 + (gamma(7/4) - gamma(1/4)) / (2 * gamma(2)).
  // At this range it is 7/8 to the reference tolerance, but the rounded covariance entries
  // are too close to one another for the local solver's relative pivot floor.
  const longRange = 1e8;
  const fixture: IndicatorKrigingFixture = {
    positions: [0, 0, 2, 0],
    observations: [0, 2],
    queries: [0.25, 0],
    mask: [1, 1],
    thresholds: [0, 1, 1, 1],
    covariance: [1, 0.2, longRange, 0.5].map(range => ({model: 'spherical', range, sill: 1})),
    neighborCount: 2
  };
  const deviceFixture = await createGPUFixture(fixture);
  try {
    const first = await deviceFixture.run();
    expectFloat32Refusal(first, fixture);
    expect(first.validity).toEqual([1, 1, 0, 1]);
    expectProbabilities(first.values, [505 / 768, 505 / 768, NaN, 505 / 768]);

    // With these models the first tied lane alone would violate order. The tie's full mean
    // is above the preceding prediction, so the preceding lane must not enter the pool.
    const modelsUpdated = {
      ...fixture,
      covariance: fixture.covariance.map((model, lane) => ({
        ...model,
        range: [0.5, 0.2, longRange, 1][lane]
      }))
    };
    deviceFixture.contributor.setThresholdModels(
      modelsUpdated.thresholds,
      modelsUpdated.covariance
    );
    const second = await deviceFixture.run();
    expectFloat32Refusal(second, modelsUpdated);
    expectProbabilities(second.values, [21 / 32, 337 / 512, NaN, 337 / 512]);

    const thresholdsUpdated = {...modelsUpdated, thresholds: [-1, 0, 0, 2]};
    deviceFixture.contributor.setThresholdModels(
      thresholdsUpdated.thresholds,
      thresholdsUpdated.covariance
    );
    expectFloat32Refusal(await deviceFixture.run(), thresholdsUpdated);

    const allMasked = {...thresholdsUpdated, mask: [0, 0]};
    deviceFixture.writeMask(allMasked.mask);
    const last = await deviceFixture.run();
    expectResult(last, referenceIndicatorKriging(allMasked));
    expect(last.validity).toEqual([0, 0, 0, 0]);
  } finally {
    deviceFixture.destroy();
  }
});

it('writes NaNs and zero validity for an empty sample view at its buffer end', async () => {
  const fixture: IndicatorKrigingFixture = {
    ...INDICATOR_OVERSHOOT_FIXTURE,
    positions: [],
    observations: [],
    mask: []
  };
  const deviceFixture = await createGPUFixture(fixture);
  try {
    expectResult(await deviceFixture.run(), referenceIndicatorKriging(fixture));
  } finally {
    deviceFixture.destroy();
  }
});

it('excludes subnormal observations and classifies zero, normal and rounded observations', async () => {
  const fixture = {
    ...INDICATOR_TWO_SAMPLE_FIXTURE,
    positions: [0, 0],
    queries: [0, 0],
    observations: [2 ** -149]
  };
  const deviceFixture = await createGPUFixture(fixture);
  try {
    expectResult(await deviceFixture.run(), {
      rawProbabilities: [NaN],
      values: [NaN],
      validity: [0]
    });
    deviceFixture.writeValues([-(2 ** -149)]);
    expectResult(await deviceFixture.run(), {
      rawProbabilities: [NaN],
      values: [NaN],
      validity: [0]
    });
    for (const value of [-0, -(2 ** -126), 2 ** -126]) {
      deviceFixture.writeValues([value]);
      expectResult(
        await deviceFixture.run(),
        referenceIndicatorKriging({...fixture, observations: [value]})
      );
    }
    const rounded = {...fixture, observations: [1 + 2 ** -25], thresholds: [1]};
    deviceFixture.writeValues(rounded.observations);
    deviceFixture.contributor.setThresholdModels(rounded.thresholds, rounded.covariance);
    const actual = await deviceFixture.run();
    expectResult(actual, referenceIndicatorKriging(rounded));
    expectProbabilities(actual.rawProbabilities, [1]);
  } finally {
    deviceFixture.destroy();
  }
});

it('reads the correct model slice across aligned parameter binding boundaries', async () => {
  const fixture: IndicatorKrigingFixture = {
    ...INDICATOR_OVERSHOOT_FIXTURE,
    thresholds: [...Array(14).fill(-1), 0],
    covariance: Array.from({length: 15}, (_, lane) => ({
      model: 'spherical',
      range: lane === 14 ? 0.2 : 2,
      sill: 1
    }))
  };
  const deviceFixture = await createGPUFixture(fixture);
  try {
    const actual = await deviceFixture.run();
    // The last model starts at byte 508 of the parameter table. The shorter range makes
    // the samples and query uncorrelated, giving the sole below-cutoff sample weight 1/3.
    const expected = [...Array(14).fill(0), 1 / 3];
    expect(actual.validity).toEqual(Array(15).fill(1));
    expectProbabilities(actual.rawProbabilities, expected);
    expectProbabilities(actual.values, expected);
  } finally {
    deviceFixture.destroy();
  }
});

it('publishes the same packed probabilities through the named operation form', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = INDICATOR_OVERSHOOT_FIXTURE;
  const operation = new GPUIndicatorKrigingOperation({
    positions: 'positions',
    observations: 'values',
    queries: 'queries',
    queryCount: 1,
    thresholds: fixture.thresholds,
    covariance: fixture.covariance,
    neighborCount: fixture.neighborCount,
    output: {rawProbabilities: 'raw', values: 'corrected', validity: 'validity'}
  });
  const result = await runOperationGraph(device, {
    inputs: {
      positions: {format: 'float32x2', values: new Float32Array(fixture.positions)},
      values: {format: 'float32', values: new Float32Array(fixture.observations)},
      queries: {format: 'float32x2', values: new Float32Array(fixture.queries)}
    },
    operations: [operation],
    outputs: ['raw', 'corrected', 'validity']
  });
  expectResult(
    {
      rawProbabilities: Array.from(result['raw']),
      values: Array.from(result['corrected']),
      validity: Array.from(result['validity'])
    },
    referenceIndicatorKriging(fixture)
  );
});

async function createGPUFixture(
  fixture: IndicatorKrigingFixture,
  projectionInput?: readonly number[]
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const prefixBytes = 4;
  const sentinel = 93;
  const outputLength = (fixture.queries.length / 2) * fixture.thresholds.length;
  const importPadded = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    buffer: Buffer,
    length: number,
    byteOffset = prefixBytes
  ) => {
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, name, buffer, format);
    return graph.createDataView(backing.buffer, {format, byteOffset, length});
  };
  const inputBuffer = (values: readonly number[], integer = false) => {
    const words = integer
      ? new Uint32Array(values.length + 4)
      : new Float32Array(values.length + 4);
    words.fill(sentinel);
    words.set(values, 1);
    return createInputBuffer(device, words);
  };
  const outputBuffer = (integer = false) => {
    const length = outputLength + 2;
    const buffer = createOutputBuffer(device, length);
    buffer.write(
      integer ? new Uint32Array(length).fill(sentinel) : new Float32Array(length).fill(sentinel)
    );
    return buffer;
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const destroy = () => {
    compiled?.destroy();
    buffers.forEach(buffer => buffer.destroy());
  };
  try {
    const positions = fixture.positions.length
      ? importPadded(
          'positions',
          'float32x2',
          inputBuffer(fixture.positions),
          fixture.observations.length
        )
      : importPadded(
          'positions',
          'float32x2',
          createInputBuffer(device, new Float32Array(2)),
          0,
          8
        );
    const valuesBuffer = inputBuffer(fixture.observations);
    const observations = importPadded(
      'values',
      'float32',
      valuesBuffer,
      fixture.observations.length
    );
    const maskBuffer = fixture.mask && inputBuffer(fixture.mask, true);
    const mask =
      maskBuffer && importPadded('mask', 'uint32', maskBuffer, fixture.observations.length);
    const queries = importPadded(
      'query-positions',
      'float32x2',
      inputBuffer(fixture.queries),
      fixture.queries.length / 2
    );
    const rawBuffer = outputBuffer();
    const correctedBuffer = outputBuffer();
    const validityBuffer = outputBuffer(true);
    const contributor = new GPUIndicatorKriging({
      positions,
      observations,
      mask,
      queries,
      thresholds: fixture.thresholds,
      covariance: fixture.covariance,
      neighborCount: fixture.neighborCount,
      output: {
        rawProbabilities: importPadded('raw', 'float32', rawBuffer, outputLength),
        values: importPadded('corrected', 'float32', correctedBuffer, outputLength),
        validity: importPadded('validity', 'uint32', validityBuffer, outputLength)
      }
    });
    if (projectionInput) {
      // Inject raw predictions, then run the contributor's own parameter upload and projection.
      rawBuffer.write(new Float32Array(projectionInput), prefixBytes);
      validityBuffer.write(new Uint32Array(outputLength).fill(1), prefixBytes);
      const projectionNodes = contributor
        .getCommandNodes(graph)
        .filter(
          node =>
            node.id === `${contributor.id}-upload-parameters` ||
            node.workload?.variant === 'project-cdf'
        );
      expect(projectionNodes).toHaveLength(2);
      graph.add(projectionNodes);
    } else {
      graph.add(contributor);
    }
    const executable = graph.compile();
    compiled = executable;
    return {
      contributor,
      async run() {
        submitGraph(device, executable);
        const raw = await readFloat32(rawBuffer);
        const corrected = await readFloat32(correctedBuffer);
        const flags = await readUint32(validityBuffer);
        for (const words of [raw, corrected, flags]) {
          expect(words[0]).toBe(sentinel);
          expect(words[outputLength + 1]).toBe(sentinel);
        }
        return {
          rawProbabilities: raw.slice(1, -1),
          values: corrected.slice(1, -1),
          validity: flags.slice(1, -1)
        };
      },
      writeValues(nextValues: readonly number[]) {
        valuesBuffer.write(new Float32Array(nextValues), prefixBytes);
      },
      writeMask(nextMask: readonly number[]) {
        if (!maskBuffer) throw new Error('indicator kriging test fixture needs a mask buffer');
        maskBuffer.write(new Uint32Array(nextMask), prefixBytes);
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function expectFloat32Refusal(
  actual: ReturnType<typeof referenceIndicatorKriging>,
  fixture: IndicatorKrigingFixture
): void {
  const reference = referenceIndicatorKriging(fixture);
  const longRangeLane = 2;
  expect(reference.validity[longRangeLane]).toBe(1);
  expect(reference.rawProbabilities[longRangeLane]).toBeCloseTo(7 / 8, 12);
  expect(actual.validity[longRangeLane]).toBe(0);
  const rawWithRefusal = reference.rawProbabilities.map((value, lane) =>
    lane === longRangeLane ? NaN : value
  );
  expectResult(actual, {
    rawProbabilities: rawWithRefusal,
    values: projectIndicatorProbabilities(fixture.thresholds, rawWithRefusal),
    validity: reference.validity.map((value, lane) => (lane === longRangeLane ? 0 : value))
  });
}

function expectResult(
  actual: ReturnType<typeof referenceIndicatorKriging>,
  expected: ReturnType<typeof referenceIndicatorKriging>
): void {
  expect(actual.validity).toEqual(expected.validity);
  expectProbabilities(actual.rawProbabilities, expected.rawProbabilities);
  expectProbabilities(actual.values, expected.values);
  for (const [index, probability] of actual.values.entries()) {
    if (actual.validity[index] !== 0) {
      expect(probability).toBeGreaterThanOrEqual(0);
      expect(probability).toBeLessThanOrEqual(1);
    }
  }
}

function expectProbabilities(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThan(3e-5);
    }
  });
}
