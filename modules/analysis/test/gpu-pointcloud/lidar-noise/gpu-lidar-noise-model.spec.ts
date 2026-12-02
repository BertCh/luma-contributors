// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPULidarNoiseParameterValues,
  GPU_LIDAR_NOISE_PARAMETER_LENGTH,
  GPULidarNoiseModel,
  type GPULidarNoiseSettings
} from '../../../src/pointcloud-analysis/lidar-noise';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  computeLidarNoiseReference,
  getResidualStatistics,
  makeLidarCalibratedSphereFixture,
  makeLidarDropoutFixture,
  makeLidarEdgeFixture,
  makeLidarPairedDropoutFixture,
  makeLidarPlaneFixture,
  makeLidarSinglePulse,
  makeLidarSphereFixture,
  OS1_SPHERE_CALIBRATION,
  type CleanLidarFixture
} from './lidar-noise-reference';

async function makeModelFixture(
  input: CleanLidarFixture,
  settings: GPULidarNoiseSettings,
  capacity: number,
  withInputStatus = false
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  // Nonzero byte offsets exercise scalar component addressing on both packed xyz columns.
  const pulseIds = fixture.view('uint32', input.pulseIds, 4);
  const directions = fixture.view('float32x3', input.directions, 4);
  const ranges = fixture.view('float32', input.ranges, 4);
  const attributes = fixture.view('float32x3', input.attributes, 4);
  const mask = input.mask && fixture.view('uint32', input.mask, 4);
  const floatRows = (length: number) => fixture.view('float32', new Float32Array(length), 4);
  const unsignedRows = () => fixture.view('uint32', new Uint32Array(capacity), 4);
  const positions = fixture.view('float32x3', new Float32Array(3 * capacity), 4);
  const outputRanges = floatRows(capacity);
  const intensities = floatRows(capacity);
  const ids = unsignedRows();
  const sourcePulseRows = unsignedRows();
  const returnNumbers = unsignedRows();
  const scalar = (initial = 0xffffffff) => fixture.view('uint32', Uint32Array.of(initial), 4);
  const status = {
    count: scalar(),
    requiredCount: scalar(),
    overflow: scalar(),
    candidateOverflow: scalar(),
    complete: scalar(),
    approximation: scalar(),
    inputIncomplete: scalar()
  };
  const inputStatus = withInputStatus
    ? {
        overflow: scalar(0),
        candidateOverflow: scalar(0),
        unresolvedCount: scalar(0),
        complete: scalar(1)
      }
    : undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'lidar-calibration',
    format: 'uint32',
    length: GPU_LIDAR_NOISE_PARAMETER_LENGTH,
    values: getGPULidarNoiseParameterValues(settings)
  });
  try {
    fixture.graph.add(
      new GPULidarNoiseModel({
        pulseIds: pulseIds.view,
        directions: directions.view,
        ranges: ranges.view,
        sampleAttributes: attributes.view,
        mask: mask?.view,
        parameters: parameters.importToGraph(fixture.graph),
        subRayCount: input.subRayCount,
        maximumReturns: input.maximumReturns,
        inputStatus: inputStatus && {
          overflow: inputStatus.overflow.view,
          candidateOverflow: inputStatus.candidateOverflow.view,
          unresolvedCount: inputStatus.unresolvedCount.view,
          complete: inputStatus.complete.view
        },
        output: {
          ids: ids.view,
          positions: positions.view,
          ranges: outputRanges.view,
          intensities: intensities.view,
          sourcePulseRows: sourcePulseRows.view,
          returnNumbers: returnNumbers.view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            candidateOverflow: status.candidateOverflow.view,
            complete: status.complete.view,
            approximation: status.approximation.view,
            inputIncomplete: status.inputIncomplete.view
          }
        }
      })
    );
  } catch (error) {
    fixture.destroy();
    parameters.destroy();
    throw error;
  }

  return {
    run: fixture.run,
    destroy: () => {
      fixture.destroy();
      parameters.destroy();
    },
    writeSettings: (next: GPULidarNoiseSettings) =>
      parameters.write(getGPULidarNoiseParameterValues(next)),
    writeInputStatus: (field: keyof NonNullable<typeof inputStatus>, value: number) => {
      if (!inputStatus) throw new Error('fixture did not allocate upstream status views');
      inputStatus[field].buffer.write(Uint32Array.of(value), 4);
    },
    writePulses: (next: CleanLidarFixture) => {
      pulseIds.buffer.write(next.pulseIds, 4);
      directions.buffer.write(next.directions, 4);
      ranges.buffer.write(next.ranges, 4);
      attributes.buffer.write(next.attributes, 4);
      if (mask && next.mask) mask.buffer.write(next.mask, 4);
    },
    read: async () => {
      const [count] = await readIntegers(status.count.buffer, 4);
      expect(count).toBeLessThanOrEqual(capacity);
      const [
        [requiredCount],
        [overflow],
        [candidateOverflow],
        [complete],
        [approximation],
        [inputIncomplete],
        pointIds,
        pointSourceRows,
        pointReturnNumbers,
        pointPositions,
        pointRanges,
        pointIntensities
      ] = await Promise.all([
        readIntegers(status.requiredCount.buffer, 4),
        readIntegers(status.overflow.buffer, 4),
        readIntegers(status.candidateOverflow.buffer, 4),
        readIntegers(status.complete.buffer, 4),
        readIntegers(status.approximation.buffer, 4),
        readIntegers(status.inputIncomplete.buffer, 4),
        readIntegers(ids.buffer, 4),
        readIntegers(sourcePulseRows.buffer, 4),
        readIntegers(returnNumbers.buffer, 4),
        readFloats(positions.buffer, 4),
        readFloats(outputRanges.buffer, 4),
        readFloats(intensities.buffer, 4)
      ]);
      return {
        status: {
          count,
          requiredCount,
          overflow,
          candidateOverflow,
          complete,
          approximation,
          inputIncomplete
        },
        ids: pointIds.slice(0, count),
        sourcePulseRows: pointSourceRows.slice(0, count),
        returnNumbers: pointReturnNumbers.slice(0, count),
        positions: pointPositions.slice(0, 3 * count),
        ranges: pointRanges.slice(0, count),
        intensities: pointIntensities.slice(0, count)
      };
    }
  };
}

type LidarFixture = Awaited<ReturnType<typeof makeModelFixture>>;
type LidarSnapshot = Awaited<ReturnType<LidarFixture['read']>>;

function expectColumnClose(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: (row: number) => number,
  column: string
) {
  expect(actual.length, column).toBe(expected.length);
  let maximumErrorRatio = 0;
  for (const [row, value] of actual.entries()) {
    maximumErrorRatio = Math.max(
      maximumErrorRatio,
      Math.abs(value - expected[row]) / tolerance(row)
    );
  }
  expect(Number.isFinite(maximumErrorRatio), column).toBe(true);
  expect(maximumErrorRatio, column).toBeLessThanOrEqual(1);
}

function expectReference(
  actual: LidarSnapshot,
  reference: ReturnType<typeof computeLidarNoiseReference>,
  candidateOverflow = 0,
  incompleteInput = false
) {
  const {returns, requiredCount} = reference;
  const overflow = requiredCount > returns.length ? 1 : 0;
  expect(actual.status).toEqual({
    count: returns.length,
    requiredCount,
    overflow,
    candidateOverflow,
    complete: overflow || candidateOverflow || incompleteInput ? 0 : 1,
    approximation: 1,
    inputIncomplete: Number(incompleteInput)
  });
  expect(actual.ids).toEqual(returns.map(result => result.id));
  expect(actual.sourcePulseRows).toEqual(returns.map(result => result.sourcePulseRow));
  expect(actual.returnNumbers).toEqual(returns.map(result => result.returnNumber));
  // The open-unit Philox radius is below 5.77. WGSL cosine error is at most 2^-11
  // on the folded domain. Allow 0.003 * sigma plus float32 error at the result's scale.
  const geometryTolerance = (echo: (typeof returns)[number], magnitude: number) =>
    0.003 * echo.noiseStandardDeviation + 0.000002 * Math.max(echo.range, magnitude, 1);
  expectColumnClose(
    actual.ranges,
    returns.map(result => result.range),
    row => geometryTolerance(returns[row], 0),
    'range'
  );
  expectColumnClose(
    actual.positions,
    returns.flatMap(result => result.position),
    row => {
      const echo = returns[Math.floor(row / 3)];
      return geometryTolerance(echo, Math.abs(echo.position[row % 3]));
    },
    'xyz'
  );
  expectColumnClose(
    actual.intensities,
    returns.map(result => result.intensity),
    row => 1e-37 + 0.000006 * returns[row].intensity,
    'intensity'
  );
}

it('resolves mixed surfaces, preserves pulse order and replays aperture and upstream status', async () => {
  const input = makeLidarEdgeFixture();
  const settings = {
    beamHalfAngleRadians: 0.02,
    rangeResolution: 0.3,
    intensityScale: 10,
    scannerOrigin: [1, -2, 3] as const
  };
  const capacity = 3;
  const fixture = await makeModelFixture(input, settings, capacity, true);
  try {
    await fixture.run();
    const mixed = await fixture.read();
    expectReference(mixed, computeLidarNoiseReference(input, settings, capacity));
    expect(mixed.ranges).toEqual([10.125, 10.5, 30]);
    expect(mixed.returnNumbers).toEqual([1, 2, 1]);
    fixture.writeInputStatus('overflow', 1);
    fixture.writeInputStatus('unresolvedCount', 1);
    await fixture.run();
    expectReference(
      await fixture.read(),
      computeLidarNoiseReference(input, settings, capacity),
      1,
      true
    );
    fixture.writeInputStatus('overflow', 0);
    fixture.writeInputStatus('unresolvedCount', 0);

    const narrow = {...settings, beamHalfAngleRadians: 0.01};
    fixture.writeSettings(narrow);
    const narrowReference = computeLidarNoiseReference(input, narrow, capacity);
    await fixture.run();
    expectReference(await fixture.read(), narrowReference);
    for (const field of ['candidateOverflow', 'overflow', 'unresolvedCount', 'complete'] as const) {
      fixture.writeInputStatus(field, field === 'complete' ? 0 : 1);
      await fixture.run();
      const capacityLoss = field === 'candidateOverflow' || field === 'overflow';
      expectReference(await fixture.read(), narrowReference, Number(capacityLoss), !capacityLoss);
      fixture.writeInputStatus(field, field === 'complete' ? 1 : 0);
    }
    await fixture.run();
    expectReference(await fixture.read(), narrowReference);
  } finally {
    fixture.destroy();
  }
});

it('matches the CPU noise oracle and the two plane residual standard deviations', async () => {
  const pulsesPerRange = 8192;
  const input = makeLidarPlaneFixture(pulsesPerRange);
  const settings = {seed: 0xface1234, rangeSigmaIntercept: 0.02, rangeSigmaSlope: 0.002};
  const fixture = await makeModelFixture(input, settings, input.pulseIds.length);
  try {
    await fixture.run();
    const result = await fixture.read();
    expectReference(result, computeLidarNoiseReference(input, settings));
    for (const [group, cleanRange] of [25, 125].entries()) {
      const residuals = result.ranges
        .slice(group * pulsesPerRange, (group + 1) * pulsesPerRange)
        .map(range => range - cleanRange);
      const {average, standardDeviation} = getResidualStatistics(residuals);
      const sigma = 0.02 + 0.002 * cleanRange;
      expect(Math.abs(average)).toBeLessThan(0.04 * sigma);
      expect(Math.abs(standardDeviation - sigma)).toBeLessThan(0.035 * sigma);
    }
  } finally {
    fixture.destroy();
  }
});

it('matches the CPU retained pulse identities and the analytic incidence and reflectance rates', async () => {
  const pulsesPerGroup = 4096;
  const input = makeLidarDropoutFixture(pulsesPerGroup);
  const settings = {seed: 12, incidenceDropout: 0.8, reflectanceDropout: 0.4};
  const fixture = await makeModelFixture(input, settings, input.pulseIds.length);
  try {
    await fixture.run();
    const result = await fixture.read();
    expectReference(result, computeLidarNoiseReference(input, settings));
    const retained = [0, 0, 0, 0];
    for (const row of result.sourcePulseRows) retained[Math.floor(row / pulsesPerGroup)]++;
    expect(retained[0]).toBe(pulsesPerGroup);
    for (const [group, survival] of [1, 0.4, 0.7, 0.28].entries()) {
      expect(Math.abs(retained[group] / pulsesPerGroup - survival)).toBeLessThan(0.04);
    }
  } finally {
    fixture.destroy();
  }
});

it('replays identical seeded points and keeps draws with pulse identity after reordering', async () => {
  const input: CleanLidarFixture = {
    pulseIds: Uint32Array.of(13, 0xfffffffe, 5),
    directions: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1),
    ranges: Float32Array.of(8, 10, 14, 12, 20, 23, 21, 25, 28),
    attributes: Float32Array.of(
      0,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0,
      0,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0,
      0,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0
    ),
    subRayCount: 3,
    maximumReturns: 2
  };
  const settings = {seed: 0xb00b1234, rangeSigmaIntercept: 0.2, incidenceDropout: 1};
  const fixture = await makeModelFixture(input, settings, 6);
  try {
    await fixture.run();
    const original = await fixture.read();
    expectReference(original, computeLidarNoiseReference(input, settings));
    expect(original.returnNumbers).toEqual([1, 2, 1, 2, 1, 2]);
    await fixture.run();
    expect(await fixture.read()).toEqual(original);

    const changedSeed = {...settings, seed: (settings.seed ^ 1) >>> 0};
    fixture.writeSettings(changedSeed);
    await fixture.run();
    const changed = await fixture.read();
    expectReference(changed, computeLidarNoiseReference(input, changedSeed));
    expect(changed.ranges).not.toEqual(original.ranges);

    fixture.writeSettings(settings);
    const order = [2, 0, 1];
    const permuteRows = (column: Float32Array, components: number) =>
      Float32Array.from(
        order.flatMap(row => Array.from(column.subarray(row * components, (row + 1) * components)))
      );
    const permuted: CleanLidarFixture = {
      ...input,
      pulseIds: Uint32Array.from(order, row => input.pulseIds[row]),
      directions: permuteRows(input.directions, 3),
      ranges: permuteRows(input.ranges, 3),
      attributes: permuteRows(input.attributes, 9)
    };
    fixture.writePulses(permuted);
    await fixture.run();
    const reordered = await fixture.read();
    expectReference(reordered, computeLidarNoiseReference(permuted, settings));
    expect(reordered.ranges).toEqual(
      order.flatMap(row => original.ranges.slice(row * 2, row * 2 + 2))
    );
    expect(reordered.positions).toEqual(
      order.flatMap(row => original.positions.slice(row * 6, row * 6 + 6))
    );
  } finally {
    fixture.destroy();
  }
});

it('uses the analytic sphere intersections and handles zero-capacity and empty outputs', async () => {
  const sphere = makeLidarSphereFixture();
  const empty = {
    ...sphere,
    pulseIds: new Uint32Array(),
    directions: new Float32Array(),
    ranges: new Float32Array(),
    attributes: new Float32Array()
  };
  for (const [input, capacity] of [
    [sphere, 2],
    [sphere, 0],
    [empty, 0]
  ] as const) {
    const fixture = await makeModelFixture(input, {}, capacity);
    try {
      await fixture.run();
      expectReference(await fixture.read(), computeLidarNoiseReference(input, {}, capacity));
    } finally {
      fixture.destroy();
    }
  }
});

it('separates a rounded-above range gap and merges an exactly equal gap', async () => {
  const input = makeLidarSinglePulse([1 - 2 ** -24, 3]);
  const settings = {rangeResolution: 2};
  const fixture = await makeModelFixture(input, settings, 2);
  try {
    await fixture.run();
    const split = await fixture.read();
    expectReference(split, computeLidarNoiseReference(input, settings));
    expect(split.status.requiredCount).toBe(2);
    expect(split.ranges).toEqual([1 - 2 ** -24, 3]);

    const exact = makeLidarSinglePulse([1, 3]);
    fixture.writePulses(exact);
    await fixture.run();
    const merged = await fixture.read();
    expectReference(merged, computeLidarNoiseReference(exact, settings));
    expect(merged.status.requiredCount).toBe(1);
    expect(merged.ranges).toEqual([2]);
  } finally {
    fixture.destroy();
  }
});

it('preserves the exact noiseless range for one and 32 identical hits', async () => {
  const range = 4_194_305.5;
  for (const subRayCount of [1, 32]) {
    const input = makeLidarSinglePulse(Array.from({length: subRayCount}, () => range));
    const fixture = await makeModelFixture(input, {}, 2);
    try {
      await fixture.run();
      const result = await fixture.read();
      expectReference(result, computeLidarNoiseReference(input, {}));
      expect(result.ranges).toEqual([range]);
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps detectable echoes when the packed gain is subnormal', async () => {
  const settings = {intensityScale: 2 ** -130};
  const fixture = await makeModelFixture(makeLidarSinglePulse([2 ** -10]), settings, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status.count).toBe(1);
    expect(result.intensities).toEqual([2 ** -110]);

    fixture.writePulses(makeLidarSinglePulse([2 ** -13]));
    fixture.writeSettings({intensityScale: 2 ** -149});
    await fixture.run();
    const smallestGain = await fixture.read();
    expect(smallestGain.status.count).toBe(1);
    expect(smallestGain.intensities).toEqual([2 ** -123]);
  } finally {
    fixture.destroy();
  }
});

it('uses the full Philox word at rare-echo dropout thresholds', async () => {
  // Seed zero, pulse 1598142 and group zero produce dropout word 86.
  const input = makeLidarSinglePulse([1], 1598142);
  input.attributes.set([2 ** -15, 2 ** -15, 0]);
  const settings = {seed: 0, incidenceDropout: 1, reflectanceDropout: 1};
  const fixture = await makeModelFixture(input, settings, 1);
  try {
    await fixture.run();
    expectReference(await fixture.read(), {returns: [], requiredCount: 0});

    input.attributes[1] = 86 * 2 ** -17;
    fixture.writePulses(input);
    await fixture.run();
    expectReference(await fixture.read(), {returns: [], requiredCount: 0});

    input.attributes[1] = 87 * 2 ** -17;
    fixture.writePulses(input);
    await fixture.run();
    const retained = await fixture.read();
    expect(retained.status.requiredCount).toBe(1);
    expect(retained.ids).toEqual([1598142]);
  } finally {
    fixture.destroy();
  }
});

it('drops the zero-signal footprint and retains the positively paired group', async () => {
  const input = makeLidarPairedDropoutFixture();
  const settings = {incidenceDropout: 1, reflectanceDropout: 1};
  const fixture = await makeModelFixture(input, settings, 2);
  try {
    await fixture.run();
    const result = await fixture.read();
    expectReference(result, computeLidarNoiseReference(input, settings));
    expect(result.status.requiredCount).toBe(1);
    expect(result.ids).toEqual([0]);
    fixture.writeSettings({});
    await fixture.run();
    expect((await fixture.read()).ids).toEqual([0]);
    fixture.writeSettings({intensityScale: 0});
    await fixture.run();
    expectReference(await fixture.read(), {returns: [], requiredCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('matches datasheet-anchored residuals and analytic survival on repeated sphere observations', async () => {
  const pulsesPerGroup = 8192;
  const {input, cohorts} = makeLidarCalibratedSphereFixture(pulsesPerGroup);
  const fixture = await makeModelFixture(input, OS1_SPHERE_CALIBRATION, input.pulseIds.length);
  try {
    await fixture.run();
    const result = await fixture.read();
    expectReference(result, computeLidarNoiseReference(input, OS1_SPHERE_CALIBRATION));
    for (const [group, {range, sigma, survival}] of cohorts.entries()) {
      const residuals = result.ranges
        .filter((_, row) => Math.floor(result.sourcePulseRows[row] / pulsesPerGroup) === group)
        .map(measuredRange => measuredRange - range);
      const {average, standardDeviation} = getResidualStatistics(residuals);
      expect(Math.abs(residuals.length / pulsesPerGroup - survival)).toBeLessThan(0.025);
      expect(Math.abs(average)).toBeLessThan(0.05 * sigma);
      expect(Math.abs(standardDeviation - sigma)).toBeLessThan(0.05 * sigma);
    }
  } finally {
    fixture.destroy();
  }
});

it('rescales a large direction and clears previously valid counts on invalid replay', async () => {
  const input = makeLidarSinglePulse([10], 7);
  const fixture = await makeModelFixture(input, {}, 1);
  try {
    await fixture.run();
    const original = await fixture.read();
    expectReference(original, computeLidarNoiseReference(input, {}));
    fixture.writePulses({...input, directions: Float32Array.of(2 ** 127, 0, 0)});
    await fixture.run();
    const scaled = await fixture.read();
    expectReference(scaled, computeLidarNoiseReference(input, {}));
    expectColumnClose(scaled.positions, original.positions, () => 0.00002, 'axis rescale');

    for (const invalid of [
      {...input, pulseIds: Uint32Array.of(0xffffffff)},
      {...input, directions: new Float32Array(3)}
    ]) {
      fixture.writePulses(invalid);
      await fixture.run();
      expectReference(await fixture.read(), {returns: [], requiredCount: 0});

      fixture.writePulses(input);
      await fixture.run();
      expect(await fixture.read()).toEqual(original);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves a weak but normal float32 intensity at long range', async () => {
  const input = makeLidarSinglePulse([1e7]);
  input.attributes[1] = 1e-32;
  const settings = {intensityScale: 1e12};
  const fixture = await makeModelFixture(input, settings, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expectReference(result, computeLidarNoiseReference(input, settings));
    expect(result.intensities[0]).toBeGreaterThan(0);
    expect(Math.abs(result.intensities[0] / 1e-34 - 1)).toBeLessThan(0.00001);
  } finally {
    fixture.destroy();
  }
});
