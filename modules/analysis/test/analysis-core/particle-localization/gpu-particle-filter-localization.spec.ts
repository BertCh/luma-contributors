// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import {
  getGPUParticleFilterLocalizationParameterValues,
  getGPUParticleFilterLocalizationRandomKeyValues,
  GPUParticleFilterLocalization,
  type GPUParticleFilterLocalizationObservation
} from '../../../src/analysis-core/ensemble-kalman/particle-localization/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeParticleLocalizationOracle,
  type ParticleOracleInput,
  type ParticleOracleObservation,
  type ParticlePose
} from './particle-localization-oracle';

const SENTINEL = 777;
const MISSING_ANCESTOR = 0xffffffff;
const POSE_TOLERANCE = 5e-5;
const WEIGHT_TOLERANCE = 2e-6;

type ParticleResult = {
  poses: number[];
  weights: number[];
  posteriorWeights: number[];
  ancestorIds: number[];
  validity: number[];
  estimate: number[];
  effectiveSampleSize: number;
  resampled: number;
  status: ReturnType<typeof computeParticleLocalizationOracle>['status'];
};

function rangeWords(
  observation: Extract<ParticleOracleObservation, {kind: 'range'}>
): Float32Array {
  // Write raw words so replay can exercise the GPU's malformed-range publication path.
  return Float32Array.of(
    observation.landmarkX,
    observation.landmarkY,
    observation.range,
    observation.standardDeviation
  );
}

type RunParticleFixture = (
  input: ParticleOracleInput,
  parameterWords?: Float32Array
) => Promise<ParticleResult>;
type RunChainedParticleFixture = (
  first: ParticleOracleInput,
  second: ParticleOracleInput
) => Promise<[ParticleResult, ParticleResult]>;

/** Binds every port at a nonzero word offset. Particle outputs have one extra live sentinel row. */
async function withParticleFixture(
  fixture: ParticleOracleInput,
  probe: (run: RunParticleFixture, runChained?: RunChainedParticleFixture) => Promise<void>,
  chained = false
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const components = format === 'float32x3' ? 3 : format === 'float32x4' ? 4 : 1;
    const buffer = createOutputBuffer(device, 1 + rows * components);
    buffers.push(buffer);
    const arrayType = format === 'uint32' ? Uint32Array : Float32Array;
    buffer.write(new arrayType(1 + rows * components).fill(SENTINEL));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, byteOffset: 4, length: rows});
    return {
      view,
      write: (values: ArrayLike<number>) => buffer.write(arrayType.from(values), 4),
      read: async (liveRows = rows) => {
        const values = format === 'uint32' ? await readUint32(buffer) : await readFloat32(buffer);
        expect(values[0]).toBe(SENTINEL);
        expect(values.slice(1 + liveRows * components)).toEqual(
          Array<number>((rows - liveRows) * components).fill(SENTINEL)
        );
        return values.slice(1, 1 + liveRows * components);
      }
    };
  };
  try {
    const particleCount = fixture.poses.length;
    const priorPoses = bind('prior-poses', 'float32x3', particleCount);
    const priorWeights = bind('prior-weights', 'float32', particleCount);
    const addStep = (
      id: string,
      poses: GraphDataView<'float32x3'>,
      weights: GraphDataView<'float32'>
    ) => {
      const bindPort = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
        name: string,
        format: Format,
        rows: number
      ) => bind(`${id}-${name}`, format, rows);
      const parameters = bindPort('parameters', 'float32', 7);
      const randomKey = bindPort('random-key', 'uint32', 3);
      const nextPoses = bindPort('next-poses', 'float32x3', particleCount + 1);
      const nextWeights = bindPort('next-weights', 'float32', particleCount + 1);
      const posteriorWeights = bindPort('posterior', 'float32', particleCount + 1);
      const ancestorIds = bindPort('ancestors', 'uint32', particleCount + 1);
      const validity = bindPort('validity', 'uint32', particleCount + 1);
      const estimate = bindPort('estimate', 'float32x3', 1);
      const effectiveSampleSize = bindPort('effective-sample-size', 'float32', 1);
      const resampled = bindPort('resampled', 'uint32', 1);
      const approximation = bindPort('approximation', 'uint32', 1);
      const complete = bindPort('complete', 'uint32', 1);
      const invalidCount = bindPort('invalid-count', 'uint32', 1);
      const unresolvedCount = bindPort('unresolved-count', 'uint32', 1);
      let observation: GPUParticleFilterLocalizationObservation;
      let writeObservation: (input: ParticleOracleObservation) => void;
      if (fixture.observation.kind === 'occupancy') {
        const map = fixture.observation;
        const cells = bindPort('occupancy', 'float32', map.values.length);
        const cellValidity = map.validity
          ? bindPort('occupancy-validity', 'uint32', map.values.length)
          : undefined;
        observation = {
          kind: 'occupancy',
          grid: map.grid,
          band: {
            id: 'occupancy',
            format: 'float32',
            storage: {kind: 'buffer', values: cells.view},
            noDataValue: map.noDataValue,
            validity: cellValidity?.view
          }
        };
        writeObservation = input => {
          if (input.kind !== 'occupancy') throw new Error('Expected an occupancy replay');
          cells.write(input.values);
          cellValidity?.write(input.validity ?? input.values.map(() => 1));
        };
      } else {
        const rangeObservation = bindPort('range-observation', 'float32x4', 1);
        observation = {kind: 'range', values: rangeObservation.view};
        writeObservation = input => {
          if (input.kind !== 'range') throw new Error('Expected a range replay');
          rangeObservation.write(rangeWords(input));
        };
      }
      graph.add(
        new GPUParticleFilterLocalization({
          id,
          particleCount,
          poses,
          weights,
          observation,
          parameters: parameters.view,
          randomKey: randomKey.view,
          output: {
            poses: nextPoses.view,
            weights: nextWeights.view,
            posteriorWeights: posteriorWeights.view,
            ancestorIds: ancestorIds.view,
            validity: validity.view,
            estimate: estimate.view,
            effectiveSampleSize: effectiveSampleSize.view,
            resampled: resampled.view,
            status: {
              approximation: approximation.view,
              complete: complete.view,
              invalidCount: invalidCount.view,
              unresolvedCount: unresolvedCount.view
            }
          }
        })
      );
      return {
        poses: nextPoses.view,
        weights: nextWeights.view,
        write: (input: ParticleOracleInput, parameterWords?: Float32Array) => {
          parameters.write(
            parameterWords ?? getGPUParticleFilterLocalizationParameterValues(input.parameters)
          );
          randomKey.write(getGPUParticleFilterLocalizationRandomKeyValues(input.randomKey));
          writeObservation(input.observation);
        },
        read: async (): Promise<ParticleResult> => {
          const [
            poseValues,
            nextWeightValues,
            posteriorValues,
            ancestorValues,
            validityValues,
            estimateValues,
            [effectiveSampleSizeValue],
            [resampledValue],
            [approximationValue],
            [completeValue],
            [invalidCountValue],
            [unresolvedCountValue]
          ] = await Promise.all([
            nextPoses.read(particleCount),
            nextWeights.read(particleCount),
            posteriorWeights.read(particleCount),
            ancestorIds.read(particleCount),
            validity.read(particleCount),
            estimate.read(),
            effectiveSampleSize.read(),
            resampled.read(),
            approximation.read(),
            complete.read(),
            invalidCount.read(),
            unresolvedCount.read()
          ]);
          return {
            poses: poseValues,
            weights: nextWeightValues,
            posteriorWeights: posteriorValues,
            ancestorIds: ancestorValues,
            validity: validityValues,
            estimate: estimateValues,
            effectiveSampleSize: effectiveSampleSizeValue,
            resampled: resampledValue,
            status: {
              approximation: approximationValue,
              complete: completeValue,
              invalidCount: invalidCountValue,
              unresolvedCount: unresolvedCountValue
            }
          };
        }
      };
    };

    const first = addStep('particle-localization-first', priorPoses.view, priorWeights.view);
    const prefix = <Format extends 'float32' | 'float32x3'>(view: GraphDataView<Format>) =>
      graph.createDataView(view.buffer, {
        format: view.format,
        byteOffset: view.byteOffset,
        length: particleCount
      });
    const second = chained
      ? addStep('particle-localization-second', prefix(first.poses), prefix(first.weights))
      : undefined;
    const writePrior = (input: ParticleOracleInput) => {
      priorPoses.write(input.poses.flat());
      priorWeights.write(input.weights);
    };
    const compiled = graph.compile();
    try {
      const run: RunParticleFixture = async (input, parameterWords) => {
        writePrior(input);
        first.write(input, parameterWords);
        submitGraph(device, compiled, undefined);
        return first.read();
      };
      const runChained: RunChainedParticleFixture | undefined = second
        ? async (firstInput, secondInput) => {
            writePrior(firstInput);
            first.write(firstInput);
            second.write(secondInput);
            submitGraph(device, compiled, undefined);
            return Promise.all([first.read(), second.read()]);
          }
        : undefined;
      await probe(run, runChained);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectFloat(actual: number, expected: number, tolerance: number): void {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  }
}

function expectPose(actual: readonly number[], expected: ParticlePose): void {
  expectFloat(actual[0], expected[0], POSE_TOLERANCE);
  expectFloat(actual[1], expected[1], POSE_TOLERANCE);
  if (Number.isNaN(expected[2])) {
    expect(actual[2]).toBeNaN();
  } else {
    const difference = actual[2] - expected[2];
    expectFloat(Math.atan2(Math.sin(difference), Math.cos(difference)), 0, POSE_TOLERANCE);
  }
}

function expectOracle(actual: ParticleResult, input: ParticleOracleInput): void {
  const expected = computeParticleLocalizationOracle(input);
  expect(actual.status).toEqual(expected.status);
  expect(actual.resampled).toBe(expected.resampled);
  expect(actual.ancestorIds).toEqual(expected.ancestorIds);
  expect(actual.validity).toEqual(expected.validity);
  expectFloat(actual.effectiveSampleSize, expected.effectiveSampleSize, 1e-4);
  expectPose(actual.estimate, expected.estimate);
  expected.poses.forEach((pose, row) => {
    expectPose(actual.poses.slice(3 * row, 3 * row + 3), pose);
    expectFloat(actual.weights[row], expected.weights[row], WEIGHT_TOLERANCE);
    expectFloat(actual.posteriorWeights[row], expected.posteriorWeights[row], WEIGHT_TOLERANCE);
  });
}

it('uses seeded body-frame motion and the rotated occupancy affine on every replay', async () => {
  const observation = {
    kind: 'occupancy',
    grid: {width: 4, height: 2, affine: [0, -2, 12, 2, 0, 20], pixelInterpretation: 'area'},
    values: [0, 0.75, 0, 0, 0, 0, 0.5, 1],
    validity: [1, 1, 1, 1, 1, 1, 1, 1],
    noDataValue: -9999
  } as const;
  const fixture: ParticleOracleInput = {
    poses: [
      [11, 21, 2.95],
      [11, 23, -2.9],
      [9, 25, 0.4],
      [9, 27, 1.1],
      [13, 25, 0]
    ],
    weights: [1, 2, 1, 1, 1],
    observation,
    parameters: {
      forward: 0.1,
      lateral: -0.08,
      headingDelta: 0.05,
      forwardStandardDeviation: 0.03,
      lateralStandardDeviation: 0.02,
      headingStandardDeviation: 0.025,
      resampleThreshold: 0.8
    },
    randomKey: {seed: 17, scenario: 2, step: 11}
  };
  await withParticleFixture(fixture, async run => {
    const initial = await run(fixture);
    expectOracle(initial, fixture);
    expect(initial.resampled).toBe(1);
    expectFloat(initial.effectiveSampleSize, 8 / 3, 1e-5);

    const noSupport = {...fixture, observation: {...observation, values: Array<number>(8).fill(1)}};
    const rejected = await run(noSupport);
    expectOracle(rejected, noSupport);
    expect(rejected.ancestorIds).toEqual(Array<number>(5).fill(MISSING_ANCESTOR));
    expect(rejected.status).toEqual({
      approximation: 0,
      complete: 0,
      invalidCount: 0,
      unresolvedCount: 5
    });

    const malformedCell = {
      ...fixture,
      observation: {
        ...observation,
        values: [0, -9999, 0, 0, 0, 0, 1.5, 0],
        validity: [1, 1, 1, 1, 1, 1, 1, 0]
      }
    };
    const partial = await run(malformedCell);
    expectOracle(partial, malformedCell);
    expect(partial.status).toEqual({
      approximation: 1,
      complete: 0,
      invalidCount: 1,
      unresolvedCount: 0
    });
    expect(partial.ancestorIds).toEqual([0, 0, 0, 0, 0]);

    expect(await run(fixture)).toEqual(initial);
    const advanced = {...fixture, randomKey: {...fixture.randomKey, step: 12}};
    const replayed = await run(advanced);
    expectOracle(replayed, advanced);
    expect(replayed.poses).not.toEqual(initial.poses);
  });
});

it('preserves prior odds in the Gaussian tail and publishes non-resampled and rejected states', async () => {
  const range = {
    kind: 'range',
    landmarkX: 0,
    landmarkY: 0,
    range: 10000,
    standardDeviation: 0.5
  } as const;
  const fixture: ParticleOracleInput = {
    poses: [
      [1, 0, 3.125],
      [0, 1, -3.125],
      [-1, 0, NaN],
      [0, -1, NaN]
    ],
    weights: [1, 3, 0, 0],
    observation: range,
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 23, scenario: 7, step: 1}
  };
  await withParticleFixture(fixture, async run => {
    const initial = await run(fixture);
    expectOracle(initial, fixture);
    expectFloat(initial.posteriorWeights[0], 0.25, WEIGHT_TOLERANCE);
    expectFloat(initial.posteriorWeights[1], 0.75, WEIGHT_TOLERANCE);
    expect(initial.ancestorIds).toEqual([0, 1, MISSING_ANCESTOR, MISSING_ANCESTOR]);
    expect(Math.abs(initial.estimate[2])).toBeGreaterThan(3);

    const shifted: ParticleOracleInput = {
      ...fixture,
      poses: [
        [1, 0, 3.125],
        [0, 2, -3.125],
        [-1, 0, NaN],
        [0, -1, NaN]
      ],
      observation: {...range, range: 1}
    };
    const falloff = await run(shifted);
    expectOracle(falloff, shifted);
    expectFloat(falloff.posteriorWeights[1], 3 / (Math.exp(2) + 3), WEIGHT_TOLERANCE);

    const invalidPrior = {...fixture, weights: [1, -1, 1, 0]};
    const partial = await run(invalidPrior);
    expectOracle(partial, invalidPrior);
    expect(partial.status.invalidCount).toBe(2);
    expect(partial.ancestorIds).toEqual([0, MISSING_ANCESTOR, MISSING_ANCESTOR, MISSING_ANCESTOR]);

    const rejected = {...fixture, observation: {...range, standardDeviation: 0}};
    const rejectedResult = await run(rejected);
    expectOracle(rejectedResult, rejected);
    expect(rejectedResult.status).toEqual({
      approximation: 0,
      complete: 0,
      invalidCount: 1,
      unresolvedCount: 4
    });
    const malformedMotion = {...fixture, parameters: {resampleThreshold: NaN}};
    expectOracle(
      await run(malformedMotion, Float32Array.of(0, 0, 0, 0, 0, 0, NaN)),
      malformedMotion
    );
    expect(await run(fixture)).toEqual(initial);
  });
});

it('keeps a representable tiny posterior alive across two GPU-linked non-resampling steps', async () => {
  const range = {
    kind: 'range',
    landmarkX: 0,
    landmarkY: 0,
    range: 0,
    standardDeviation: 1
  } as const;
  const fixture: ParticleOracleInput = {
    poses: [
      [0, 0, 0],
      [6, 0, 0]
    ],
    weights: [1, 1],
    observation: range,
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 0, step: 0}
  };
  await withParticleFixture(
    fixture,
    async (_run, runChained) => {
      const firstOracle = computeParticleLocalizationOracle(fixture);
      const next = {
        ...fixture,
        // These arrays specify the reference input. The second GPU node reads the first node's
        // output prefixes directly in the same graph and submission.
        poses: firstOracle.poses,
        weights: firstOracle.weights,
        observation: {...range, range: 6},
        randomKey: {seed: 0, step: 1}
      };
      const [first, second] = await runChained!(fixture, next);
      const expectedSmallWeight = Math.exp(-18) / (1 + Math.exp(-18));
      expectFloat(first.posteriorWeights[1], expectedSmallWeight, 1e-12);
      expectFloat(first.weights[1], expectedSmallWeight, 1e-12);
      expectFloat(first.estimate[0], 6 * expectedSmallWeight, 1e-11);
      expect(first.ancestorIds).toEqual([0, 1]);
      expect(first.validity).toEqual([1, 1]);
      expectPose(first.poses.slice(3, 6), [6, 0, 0]);
      expectOracle(first, fixture);
      expectOracle(second, next);
      expect(second.ancestorIds).toEqual([0, 1]);
      expectFloat(second.posteriorWeights[0], 0.5, WEIGHT_TOLERANCE);
      expectFloat(second.posteriorWeights[1], 0.5, WEIGHT_TOLERANCE);
      expectFloat(second.effectiveSampleSize, 2, 1e-5);
    },
    true
  );
});

it('distinguishes nearby predicted distances in a common Gaussian tail', async () => {
  const distanceDifference = 2 ** -12;
  const fixture: ParticleOracleInput = {
    poses: [
      [1, 0, 0],
      [1 + distanceDifference, 0, 0]
    ],
    weights: [1, 1],
    observation: {kind: 'range', landmarkX: 0, landmarkY: 0, range: 10000, standardDeviation: 1},
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 0}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    const logOdds = 9999 * distanceDifference - 0.5 * distanceDifference ** 2;
    expectOracle(actual, fixture);
    expectFloat(actual.posteriorWeights[1], 1 / (1 + Math.exp(-logOdds)), WEIGHT_TOLERANCE);
    expect(actual.posteriorWeights[1]).toBeGreaterThan(0.9);
  });
});

it('preserves a sub-ulp landmark offset that changes the resampling decision', async () => {
  const fixture: ParticleOracleInput = {
    poses: [
      [0, 0, 0],
      [1 / 32, 0, 0]
    ],
    weights: [1, 1],
    observation: {
      kind: 'range',
      landmarkX: 1_000_000,
      landmarkY: 0,
      range: 1_000_000,
      standardDeviation: 1 / 64
    },
    parameters: {resampleThreshold: 0.75},
    randomKey: {seed: 0}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    const oracle = computeParticleLocalizationOracle(fixture);
    // The exact residual magnitudes are zero and two standard deviations.
    const odds = Math.exp(-2);
    expectFloat(actual.posteriorWeights[0], 1 / (1 + odds), WEIGHT_TOLERANCE);
    expectFloat(actual.posteriorWeights[1], odds / (1 + odds), WEIGHT_TOLERANCE);
    expectFloat(actual.effectiveSampleSize, (1 + odds) ** 2 / (1 + odds ** 2), 1e-4);
    expect(actual.resampled).toBe(1);
    actual.posteriorWeights.forEach((weight, row) => {
      expectFloat(weight, oracle.posteriorWeights[row], WEIGHT_TOLERANCE);
    });
    expectFloat(actual.effectiveSampleSize, oracle.effectiveSampleSize, 1e-4);
    expect(actual.resampled).toBe(oracle.resampled);
  });
});

it('keeps the low raster origin when a narrow cell has a large world coordinate', async () => {
  const fixture: ParticleOracleInput = {
    poses: [[1000000.0625, 0.5, 0]],
    weights: [1],
    observation: {
      kind: 'occupancy',
      grid: {
        width: 5,
        height: 1,
        affine: [1 / 64, 0, 1000000.0234375, 0, 1, 0],
        pixelInterpretation: 'area'
      },
      values: [1, 1, 0, 1, 1]
    },
    randomKey: {seed: 0}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    expectOracle(actual, fixture);
    expect(actual.posteriorWeights).toEqual([1]);
    expect(actual.status.complete).toBe(1);
  });
});

it('scores the propagated cells and publishes the stored heading after a turn across pi', async () => {
  const fixture: ParticleOracleInput = {
    poses: [
      [0.25, 0.5, 0],
      [1.25, 0.5, 0]
    ],
    weights: [1, 1],
    observation: {
      kind: 'occupancy',
      grid: {width: 3, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      values: [1, 0, 1]
    },
    parameters: {forward: 1, headingDelta: 3.5, resampleThreshold: 0},
    randomKey: {seed: 0}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    expectOracle(actual, fixture);
    expect(actual.posteriorWeights).toEqual([1, 0]);
    expect(actual.ancestorIds).toEqual([0, MISSING_ANCESTOR]);
    expectFloat(actual.poses[0], 1.25, POSE_TOLERANCE);
    expectFloat(actual.poses[2], 3.5 - 2 * Math.PI, POSE_TOLERANCE);
  });
});

it('assigns point pixels at half-cell boundaries and suppresses an ambiguous circular mean', async () => {
  const fixture: ParticleOracleInput = {
    poses: [
      [-0.5, 0, 0],
      [0.5, 0, Math.PI],
      [1.499, 0, Math.PI],
      [1.5, 0, 0]
    ],
    weights: [1, 1, 1, 1],
    observation: {
      kind: 'occupancy',
      grid: {width: 2, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      values: [0, 0.5]
    },
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 0}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    expectOracle(actual, fixture);
    expect(actual.ancestorIds).toEqual([0, 1, 2, MISSING_ANCESTOR]);
    expectPose(actual.estimate, [0.24975, 0, NaN]);
    expect(actual.status.complete).toBe(1);
  });
});

it('crosses two scan block boundaries and skips repeated zero-mass prefixes', async () => {
  const particleCount = 513;
  const poses: ParticlePose[] = Array.from({length: particleCount}, () => [NaN, NaN, NaN]);
  const weights = Array<number>(particleCount).fill(0);
  poses[255] = [2, 0, 0];
  poses[256] = [0, 2, 0.625];
  poses[512] = [-2, 0, -0.625];
  weights[255] = weights[256] = weights[512] = 1;
  const fixture: ParticleOracleInput = {
    poses,
    weights,
    observation: {kind: 'range', landmarkX: 0, landmarkY: 0, range: 2, standardDeviation: 1},
    randomKey: {seed: 31, scenario: 4, step: 9}
  };
  await withParticleFixture(fixture, async run => {
    const actual = await run(fixture);
    expectOracle(actual, fixture);
    expect(actual.ancestorIds).toEqual([
      ...Array<number>(171).fill(255),
      ...Array<number>(171).fill(256),
      ...Array<number>(171).fill(512)
    ]);
    expectFloat(actual.effectiveSampleSize, 3, 1e-5);
    expectPose(actual.estimate, [0, 2 / 3, 0]);
  });
});

it('moves both fractional ancestor boundaries together when the seeded offset changes', async () => {
  const seed = 11;
  const scenario = 5;
  const offsets = Array.from({length: 64}, (_, step) => ({
    step,
    uniform: getCounterRandomSample({seed, scenario, step, cell: 0, draw: 3}).uniform
  }));
  const earlier = offsets.find(({uniform}) => uniform < 0.25);
  const later = offsets.find(({uniform}) => uniform > 0.75);
  expect(earlier).toBeDefined();
  expect(later).toBeDefined();
  const fixture: ParticleOracleInput = {
    poses: [
      [1, 0, 0],
      [0, 1, 0],
      [-1, 0, 0],
      [0, -1, 0]
    ],
    weights: [3, 1, 3, 1],
    observation: {kind: 'range', landmarkX: 0, landmarkY: 0, range: 1, standardDeviation: 1},
    parameters: {resampleThreshold: 1},
    randomKey: {seed, scenario, step: earlier!.step}
  };
  await withParticleFixture(fixture, async run => {
    const first = await run(fixture);
    expectOracle(first, fixture);
    expect(first.ancestorIds).toEqual([0, 0, 2, 2]);
    const next = {...fixture, randomKey: {seed, scenario, step: later!.step}};
    const second = await run(next);
    expectOracle(second, next);
    expect(second.ancestorIds).toEqual([0, 1, 2, 3]);
    expectPose(second.estimate, [0, 0, 0]);
  });
});
