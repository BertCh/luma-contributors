// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatToPointCloud,
  getGPUSplatToPointCloudParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  PHILOX_PURPOSES
} from '../../src/analysis-core/kernels/philox-random';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {makeSampleStatus, SAMPLE_STATUS_FIELDS} from './gpu-splat-to-point-cloud-test-utils';

import truncatedOracles from './gpu-splat-to-point-cloud-oracle.json';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

function makePackedRGBA<Format extends 'float32x4' | 'unorm8x4'>(
  device: Device,
  fixture: SpatialFixture,
  buffers: Buffer[],
  id: string,
  format: Format,
  values: Float32Array | Uint32Array,
  byteOffset = 16
) {
  const bytes = new Uint8Array(byteOffset + Math.max(values.byteLength, 4));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), byteOffset);
  const buffer = device.createBuffer({
    data: bytes,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  buffers.push(buffer);
  const handle = fixture.graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  const length = format === 'float32x4' ? values.length / 4 : values.length;
  return {
    buffer,
    byteOffset,
    view: fixture.graph.createDataView(handle, {format, byteOffset, length})
  };
}

function makeStatus(fixture: SpatialFixture) {
  const buffers: Buffer[] = [];
  const views = makeSampleStatus(() => {
    const scalar = fixture.view('uint32', new Uint32Array([0xffffffff]));
    buffers.push(scalar.buffer);
    return scalar.view;
  });
  return {
    views,
    poison: () => buffers.forEach(buffer => buffer.write(new Uint32Array([0xffffffff]))),
    read: async () =>
      Object.fromEntries(
        await Promise.all(
          SAMPLE_STATUS_FIELDS.map(async (field, index) => [
            field,
            (await readIntegers(buffers[index]))[0]
          ])
        )
      )
  };
}

function makePoints(fixture: SpatialFixture, capacity: number) {
  return {
    positions: fixture.view('float32x3', new Float32Array(capacity * 3).fill(NaN)),
    sourceRows: fixture.view('uint32', new Uint32Array(capacity).fill(0xdeadbeef)),
    validity: fixture.view('uint32', new Uint32Array(capacity).fill(0xdeadbeef))
  };
}

function makeIdentityScene(
  device: Device,
  fixture: SpatialFixture,
  buffers: Buffer[],
  centres: readonly number[],
  scale: number
) {
  const rowCount = centres.length / 3;
  return {
    positions: fixture.view('float32x3', Float32Array.from(centres)).view,
    scales: fixture.view('float32x3', new Float32Array(centres.length).fill(scale)).view,
    rotations: makePackedRGBA(
      device,
      fixture,
      buffers,
      'identity-rotations',
      'float32x4',
      Float32Array.from({length: 4 * rowCount}, (_, word) => Number(word % 4 === 0))
    ).view,
    opacities: fixture.view('float32', new Float32Array(rowCount).fill(1)).view
  };
}

function expectFiniteNear(actual: number, expected: number, tolerance: number, label: string) {
  expect(Number.isFinite(actual), `${label}: expected finite; received ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: ${actual} vs ${expected} ± ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}

function statusValues(
  count: number,
  requiredCount: number,
  overflow = 0,
  invalidCount = 0,
  approximation = 0
) {
  return {
    count,
    requiredCount,
    overflow,
    invalidCount,
    approximation,
    complete: Number(!overflow && !approximation)
  };
}

// Independent radial moments of N(0, I) conditional on radius <= sigma. If
// I_k = integral_0^sigma r^k exp(-r² / 2) dr, integration by parts gives
// I_k = (k - 1) I_(k-2) - sigma^(k-1) exp(-sigma² / 2).
function getTruncatedMoments(sigma: number) {
  const intervals = 1024;
  const step = sigma / intervals;
  const tail = Math.exp(-(sigma ** 2) / 2);
  let integralSecond = sigma ** 2 * tail;
  for (let index = 1; index < intervals; index++) {
    const radius = index * step;
    integralSecond += (index % 2 ? 4 : 2) * radius ** 2 * Math.exp(-(radius ** 2) / 2);
  }
  integralSecond *= step / 3;
  const integralFourth = 3 * integralSecond - sigma ** 3 * tail;
  const integralSixth = 5 * integralFourth - sigma ** 5 * tail;
  return {
    varianceFactor: integralFourth / (3 * integralSecond),
    fourthMomentFactor: integralSixth / (15 * integralSecond)
  };
}

it.each(truncatedOracles)('matches covariance and support at sigma $maximumSigma', async oracle => {
  const sigma = oracle.maximumSigma;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const extraBuffers: Buffer[] = [];
  try {
    const sampleCount = 4096;
    const centre = [0.25, -0.5, 1];
    const positions = fixture.view('float32x3', Float32Array.from(centre));
    const scales = fixture.view('float32x3', new Float32Array([3, 1, 2]));
    const rotations = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'rotations',
      'float32x4',
      new Float32Array([2 * Math.cos(Math.PI / 8), 0, 0, 2 * Math.sin(Math.PI / 8)])
    );
    const opacities = fixture.view('float32', new Float32Array([0.75]));
    const samples = makePoints(fixture, sampleCount);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          opacities: opacities.view
        },
        seed: 0xfedcba98,
        maximumSigma: sigma,
        samplesPerSplat: sampleCount,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    expect(await status.read(), 'sampling must fill all 4096 points without fallback').toEqual(
      statusValues(sampleCount, sampleCount)
    );
    expect(await readIntegers(samples.validity.buffer)).toEqual(new Array(sampleCount).fill(1));
    expect(await readIntegers(samples.sourceRows.buffer)).toEqual(new Array(sampleCount).fill(0));
    const points = await readFloats(samples.positions.buffer);
    const mean = [0, 0, 0];
    const secondMoments = new Array<number>(9).fill(0);
    for (let index = 0; index < sampleCount; index++) {
      const offsets = centre.map((coordinate, axis) => points[index * 3 + axis] - coordinate);
      const [east, north, up] = offsets;
      const localMajor = ((east + north) * Math.SQRT1_2) / 3;
      const localMinor = (north - east) * Math.SQRT1_2;
      const localVertical = up / 2;
      const mahalanobisDistance = Math.hypot(localMajor, localMinor, localVertical);
      if (!Number.isFinite(mahalanobisDistance) || mahalanobisDistance > sigma + 4e-6) {
        throw new Error(
          `sample ${index} at [${offsets}] has distance ${mahalanobisDistance}, cutoff ${sigma} + 4e-6`
        );
      }
      for (let first = 0; first < 3; first++) {
        mean[first] += offsets[first] / sampleCount;
        for (let second = 0; second < 3; second++) {
          secondMoments[3 * first + second] += (offsets[first] * offsets[second]) / sampleCount;
        }
      }
    }
    // A 45° rotation of diag(9, 1, 4) gives Cxy = (9 - 1) / 2 = 4.
    // Ignoring the quaternion gives Cxy = 0. Using scales in place of variances
    // gives Cxy = 1. Omitting radial truncation gives a diagonal that's too large.
    const untruncated = [5, 4, 0, 4, 5, 0, 0, 0, 4];
    const {varianceFactor, fourthMomentFactor} = getTruncatedMoments(sigma);
    expectFiniteNear(varianceFactor, oracle.varianceFactor, 1e-10, 'variance shrinkage formula');
    expectFiniteNear(fourthMomentFactor, oracle.fourthMomentFactor, 1e-10, 'fourth moment formula');
    for (let first = 0; first < 3; first++) {
      const firstVariance = untruncated[3 * first + first];
      expectFiniteNear(
        mean[first],
        0,
        4 * Math.sqrt((varianceFactor * firstVariance) / sampleCount),
        `centred mean ${first}`
      );
      for (let second = 0; second < 3; second++) {
        const covariance = untruncated[3 * first + second];
        const secondVariance = untruncated[3 * second + second];
        const expected = covariance * varianceFactor;
        // Spherical fourth moments give E[X_i² X_j²] = E[r⁴] / 15 *
        // (C_ii C_jj + 2 C_ij²). Use five standard errors of the known-centre
        // covariance estimate plus 2e-5 for finite precision.
        const productVariance =
          fourthMomentFactor * (firstVariance * secondVariance + 2 * covariance ** 2) -
          expected ** 2;
        const tolerance = 5 * Math.sqrt(productVariance / sampleCount) + 2e-5;
        expectFiniteNear(
          secondMoments[3 * first + second],
          oracle.covariance[3 * first + second],
          tolerance,
          `covariance (${first}, ${second}) at sigma ${sigma}`
        );
      }
    }
  } finally {
    fixture.destroy();
    extraBuffers.forEach(buffer => buffer.destroy());
  }
});

function getHostCubeDraw(row: number, sampleIndex: number, seed: number): number[] {
  for (let attempt = 0; attempt < 128; attempt++) {
    const words = getPhilox4x32(
      [row, sampleIndex, attempt, 0],
      [seed, PHILOX_PURPOSES.splatToPointCloud.id]
    );
    const [east, north, up, acceptance] = words.map(getPhiloxOpenUnitFloat);
    const point = [2 * east - 1, 2 * north - 1, 2 * up - 1];
    const squaredRadius = point.reduce((sum, value) => sum + value ** 2, 0);
    // This host oracle uses radius one. All cube coordinates are exactly representable;
    // exponential rounding affects the outcome only if the uniform is on the boundary.
    if (squaredRadius <= 1 && acceptance <= Math.exp(-0.5 * squaredRadius)) return point;
  }
  throw new Error(
    `host sampler exhausted proposals for row ${row}, sample ${sampleIndex}, seed ${seed}`
  );
}

it('flags a stored point that rounds outside the Mahalanobis support', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const centre = [3000, 3000, 3000];
    const scale = Math.fround(0.001);
    const seed = 214;
    const proposal = getHostCubeDraw(0, 0, seed);
    expect(Math.hypot(...proposal), 'the local Philox proposal is inside radius one').toBeLessThan(
      1
    );
    const rounded = proposal.map((offset, axis) =>
      Math.fround(centre[axis] + Math.fround(scale * offset))
    );
    expect(rounded).toEqual([3000.0009765625, 2999.999755859375, 2999.99951171875]);
    expect(
      Math.hypot(...rounded.map((point, axis) => (point - centre[axis]) / scale)),
      'accepting the local proposal without checking the stored point would break support'
    ).toBeGreaterThan(1.1);

    const scene = makeIdentityScene(device, fixture, buffers, centre, scale);
    const samples = makePoints(fixture, 1);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene,
        samplesPerSplat: 1,
        maximumSigma: 1,
        seed,
        includeCenters: false,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    const points = await readFloats(samples.positions.buffer);
    const radius = Math.hypot(...points.map((point, axis) => (point - centre[axis]) / scale));
    expectFiniteNear(radius, 0, 4e-6, 'stored Mahalanobis radius after centre fallback');
    expect(points, 'rounded-outside proposal must fall back to the exact centre').toEqual(centre);
    expect(await readIntegers(samples.validity.buffer)).toEqual([1]);
    expect(await status.read()).toEqual(statusValues(1, 1, 0, 0, 1));
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it('replays seed 13 and responds to seed 14 on the default Box–Muller route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const scene = makeIdentityScene(device, fixture, buffers, [0, 0, 0], 1);
    const parameters = fixture.view('uint32', getGPUSplatToPointCloudParameterValues({seed: 13}));
    const samples = makePoints(fixture, 1);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene,
        parameters: parameters.view,
        samplesPerSplat: 1,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    let firstBits: number[] = [];
    for (const [run, seed] of [13, 13, 14].entries()) {
      parameters.buffer.write(getGPUSplatToPointCloudParameterValues({seed}));
      await fixture.run();
      const actual = await readFloats(samples.positions.buffer);
      const bits = await readIntegers(samples.positions.buffer);
      const [firstRadiusUniform, firstAngleUniform, secondRadiusUniform, secondAngleUniform] =
        getPhilox4x32([0, 0, 0, 0], [seed, PHILOX_PURPOSES.splatToPointCloud.id]).map(
          getPhiloxOpenUnitFloat
        );
      const firstRadius = Math.sqrt(-2 * Math.log(firstRadiusUniform));
      const firstAngle = 2 * Math.PI * firstAngleUniform;
      const expected = [
        firstRadius * Math.cos(firstAngle),
        firstRadius * Math.sin(firstAngle),
        Math.sqrt(-2 * Math.log(secondRadiusUniform)) * Math.cos(2 * Math.PI * secondAngleUniform)
      ];
      expect(Math.hypot(...expected), `seed ${seed} first proposal must be accepted`).toBeLessThan(
        3
      );
      for (const [axis, coordinate] of actual.entries()) {
        expectFiniteNear(coordinate, expected[axis], 4e-6, `seed ${seed}, axis ${axis}`);
      }
      if (run === 0) firstBits = bits;
      if (run === 1) expect(bits, 'seed 13 must replay exactly').toEqual(firstBits);
      if (run === 2)
        expect(bits, 'seed 14 must change the default-path draw').not.toEqual(firstBits);
      expect(await status.read()).toEqual(statusValues(1, 1));
    }
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it('replays the Philox counter by row and sample, bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const extraBuffers: Buffer[] = [];
  try {
    const seed = 0xe13c55a5;
    const slots = 8;
    const positions = fixture.view('float32x3', new Float32Array(6));
    const scales = fixture.view('float32x3', new Float32Array(6).fill(1));
    const rotations = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'rotations',
      'float32x4',
      new Float32Array([1, 0, 0, 0, 1, 0, 0, 0])
    );
    const opacities = fixture.view('float32', new Float32Array([1, 1]));
    const mask = fixture.view('uint32', new Uint32Array([1, 1]));
    const parameters = fixture.view(
      'uint32',
      getGPUSplatToPointCloudParameterValues({seed, maximumSigma: 1})
    );
    const samples = makePoints(fixture, slots);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          opacities: opacities.view,
          mask: mask.view
        },
        parameters: parameters.view,
        samplesPerSplat: 4,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    const expected = new Float32Array(
      Array.from({length: slots}, (_, index) =>
        getHostCubeDraw(Math.floor(index / 4), index % 4, seed)
      ).flat()
    );
    const expectedBits = [...new Uint32Array(expected.buffer)];
    const bits = await readIntegers(samples.positions.buffer);
    expect(bits, 'identity transform keeps every host-generated float32 coordinate bit').toEqual(
      expectedBits
    );
    expect(await status.read()).toEqual(statusValues(slots, slots));
    status.poison();
    await fixture.run();
    expect(
      await readIntegers(samples.positions.buffer),
      'same seed and graph must replay identically'
    ).toEqual(bits);
    expect(await status.read()).toEqual(statusValues(slots, slots));
    mask.buffer.write(new Uint32Array([0, 1]));
    await fixture.run();
    expect(
      (await readIntegers(samples.positions.buffer)).slice(12),
      'masking row zero leaves row one stream intact'
    ).toEqual(bits.slice(12));
    expect(await status.read()).toEqual(statusValues(4, 4));
    parameters.buffer.write(
      getGPUSplatToPointCloudParameterValues({seed: seed + 1, maximumSigma: 1})
    );
    status.poison();
    await fixture.run();
    const changed = await readIntegers(samples.positions.buffer);
    const positionsAfterReplay = await readFloats(samples.positions.buffer);
    expect(
      positionsAfterReplay.slice(0, 12),
      'masked row must rewrite its fixed slots to NaN'
    ).toEqual(new Array(12).fill(NaN));
    expect(changed.slice(12), 'different uint32 seed must change the draw').not.toEqual(
      bits.slice(12)
    );
    expect(await status.read()).toEqual(statusValues(4, 4));
  } finally {
    fixture.destroy();
    extraBuffers.forEach(buffer => buffer.destroy());
  }
});

it.each([
  false,
  true
])('keeps centres, weights and colors in row order (compact=%s)', async compact => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const extraBuffers: Buffer[] = [];
  try {
    const rowCount = 5;
    const capacity = compact ? 3 : rowCount * 2;
    const centres = [2, 3, 4, 9, 8, 7, 8, 7, 6, 3, 4, 5, 12, 13, 14];
    const positions = fixture.view('float32x3', Float32Array.from(centres));
    const scales = fixture.view(
      'float32x3',
      new Float32Array([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])
    );
    const rotations = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'rotations',
      'float32x4',
      Float32Array.from(Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat())
    );
    const opacities = fixture.view('float32', new Float32Array([0.5, 0.75, 0.875, 0.125, 1]));
    const mask = fixture.view('uint32', new Uint32Array([1, 0, 1, 1, 7]));
    const colorFormat = compact ? 'float32x4' : 'unorm8x4';
    const rawColors = compact
      ? new Uint32Array(Float32Array.from({length: rowCount * 4}, (_, index) => index / 32).buffer)
      : new Uint32Array([0x80104020, 0x11223344, 0x42424242, 0x0abcdef0, 0xffeeddcc]);
    const wordsPerColor = compact ? 4 : 1;
    const rowColors = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'input-colors',
      colorFormat,
      rawColors
    );
    const pointColors = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'output-colors',
      colorFormat,
      new Uint32Array(capacity * wordsPerColor).fill(0xdeadbeef)
    );
    const parameters = fixture.view(
      'uint32',
      getGPUSplatToPointCloudParameterValues({seed: 89, maximumSigma: 1, minimumOpacity: 0.25})
    );
    const samples = makePoints(fixture, capacity);
    const weights = fixture.view('float32', new Float32Array(capacity).fill(NaN));
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          opacities: opacities.view,
          colors: rowColors.view,
          mask: mask.view
        },
        parameters: parameters.view,
        samplesPerSplat: 2,
        includeCenters: true,
        compact,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views,
          weights: weights.view,
          colors: pointColors.view
        }
      })
    );
    await fixture.run();
    const pointRows = compact ? [0, 0, 4] : [0, 0, -1, -1, -1, -1, -1, -1, 4, 4];
    expect(await readIntegers(samples.validity.buffer)).toEqual(
      pointRows.map(row => Number(row >= 0))
    );
    expect(await readIntegers(samples.sourceRows.buffer)).toEqual(
      pointRows.map(row => (row >= 0 ? row : 0xffffffff))
    );
    expect(await readFloats(weights.buffer)).toEqual(
      pointRows.map(row => (row === 0 ? 0.25 : row === 4 ? 0.5 : 0))
    );
    expect(await readIntegers(pointColors.buffer, pointColors.byteOffset)).toEqual(
      pointRows.flatMap(row =>
        row >= 0
          ? [...rawColors.slice(row * wordsPerColor, (row + 1) * wordsPerColor)]
          : new Array(wordsPerColor).fill(0)
      )
    );
    const points = await readFloats(samples.positions.buffer);
    expect(points.slice(0, 3), 'the first sample is the exact centre of row zero').toEqual(
      centres.slice(0, 3)
    );
    const lastCentreIndex = compact ? 6 : 24;
    expect(
      points.slice(lastCentreIndex, lastCentreIndex + 3),
      'row four follows row zero stably'
    ).toEqual(centres.slice(12, 15));
    if (!compact)
      expect(points.slice(6, 24), 'masked, invalid and below-threshold holes').toEqual(
        new Array(18).fill(NaN)
      );
    expect(await status.read()).toEqual(statusValues(compact ? 3 : 4, 4, Number(compact), 1));

    const firstSlot = compact ? 0 : 8;
    parameters.buffer.write(
      getGPUSplatToPointCloudParameterValues({seed: 89, maximumSigma: 1, minimumOpacity: 0.75})
    );
    status.poison();
    await fixture.run();
    const relocated = await readFloats(samples.positions.buffer);
    const expectedDraw = getHostCubeDraw(4, 1, 89).map((offset, axis) =>
      Math.fround(centres[12 + axis] + offset)
    );
    expect(
      relocated.slice(3 * (firstSlot + 1), 3 * (firstSlot + 2)),
      'the row-four random point keeps its scene-row counter after other points are removed'
    ).toEqual(expectedDraw);
    expect(await status.read()).toEqual(statusValues(2, 2, 0, 1));

    parameters.buffer.write(
      getGPUSplatToPointCloudParameterValues({seed: 89, maximumSigma: 0, minimumOpacity: 0.75})
    );
    status.poison();
    await fixture.run();
    const replayed = await readFloats(samples.positions.buffer);
    expect(
      replayed.slice(3 * firstSlot, 3 * (firstSlot + 2)),
      'zero sigma keeps both row-four samples at centre'
    ).toEqual([...centres.slice(12, 15), ...centres.slice(12, 15)]);
    expect(
      await readIntegers(samples.validity.buffer),
      'validity must clear the stale row or compact tail'
    ).toEqual(
      Array.from({length: capacity}, (_, index) =>
        Number(index === firstSlot || index === firstSlot + 1)
      )
    );
    expect(
      await status.read(),
      'overflow and completeness must be recomputed after threshold changes'
    ).toEqual(statusValues(2, 2, 0, 1));

    mask.buffer.write(new Uint32Array(rowCount));
    status.poison();
    await fixture.run();
    expect(
      await readIntegers(samples.validity.buffer),
      'an all-masked replay clears every validity slot'
    ).toEqual(new Array(capacity).fill(0));
    expect(await status.read()).toEqual(statusValues(0, 0));
  } finally {
    fixture.destroy();
    extraBuffers.forEach(buffer => buffer.destroy());
  }
});

it('marks a nonfinite draw fallback and clears approximation on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const extraBuffers: Buffer[] = [];
  try {
    const largest = Math.fround(3.4028234663852886e38);
    const positions = fixture.view('float32x3', new Float32Array([largest, 0, 0]));
    const scales = fixture.view('float32x3', new Float32Array([largest, 1, 1]));
    const rotations = makePackedRGBA(
      device,
      fixture,
      extraBuffers,
      'rotations',
      'float32x4',
      new Float32Array([1, 0, 0, 0])
    );
    const opacities = fixture.view('float32', new Float32Array([1]));
    const parameters = fixture.view(
      'uint32',
      getGPUSplatToPointCloudParameterValues({seed: 71, maximumSigma: 1})
    );
    const samplesPerSplat = 32;
    const samples = makePoints(fixture, samplesPerSplat);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          opacities: opacities.view
        },
        parameters: parameters.view,
        samplesPerSplat,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    const overflowing = Array.from({length: samplesPerSplat}, (_, index) => index).filter(
      index => getHostCubeDraw(0, index, 71)[0] > 1e-4
    );
    expect(overflowing.length, 'test seed must have draws above the finite range').toBeGreaterThan(
      0
    );
    await fixture.run();
    const points = await readFloats(samples.positions.buffer);
    for (const index of overflowing) {
      expect(
        points.slice(index * 3, index * 3 + 3),
        `overflowing sample ${index} must contain the centre`
      ).toEqual([largest, 0, 0]);
    }
    expect(points.every(Number.isFinite), 'no point may contain Inf or NaN').toBe(true);
    expect(await status.read()).toEqual(statusValues(samplesPerSplat, samplesPerSplat, 0, 0, 1));
    parameters.buffer.write(getGPUSplatToPointCloudParameterValues({seed: 71, maximumSigma: 0}));
    status.poison();
    await fixture.run();
    expect(await status.read()).toEqual(statusValues(samplesPerSplat, samplesPerSplat));
  } finally {
    fixture.destroy();
    extraBuffers.forEach(buffer => buffer.destroy());
  }
});

it('accepts aligned compact count and validity subviews of one physical buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const scene = makeIdentityScene(device, fixture, buffers, [1, 2, 3], 1);
    const samples = makePoints(fixture, 1);
    const status = makeStatus(fixture);
    const shared = fixture.view('uint32', new Uint32Array(65).fill(0xdeadbeef));
    const count = fixture.graph.createDataView(shared.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 0
    });
    const validity = fixture.graph.createDataView(shared.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene,
        compact: true,
        samplesPerSplat: 1,
        includeCenters: true,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity,
          status: {...status.views, count}
        }
      })
    );
    const gpuDevice = device.handle as GPUDevice;
    gpuDevice.pushErrorScope('validation');
    try {
      await fixture.run();
      await gpuDevice.queue.onSubmittedWorkDone();
    } finally {
      const error = await gpuDevice.popErrorScope();
      expect(error, error?.message).toBeNull();
    }
    const words = await readIntegers(shared.buffer);
    expect([words[0], words[64]], 'count at byte 0 and validity at byte 256').toEqual([1, 1]);
    expect(words.slice(1, 64), 'alignment gap must be preserved').toEqual(
      new Array(63).fill(0xdeadbeef)
    );
    expect(await readFloats(samples.positions.buffer)).toEqual([1, 2, 3]);
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it('clears every payload in the inactive compact tail on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const scene = makeIdentityScene(device, fixture, buffers, [1, 2, 3, 4, 5, 6], 1);
    const mask = fixture.view('uint32', new Uint32Array([1, 1]));
    const colors = makePackedRGBA(
      device,
      fixture,
      buffers,
      'replay-row-colors',
      'unorm8x4',
      new Uint32Array([0x80104020, 0xffeeddcc])
    );
    const pointColors = makePackedRGBA(
      device,
      fixture,
      buffers,
      'replay-point-colors',
      'unorm8x4',
      new Uint32Array(2).fill(0xdeadbeef)
    );
    const samples = makePoints(fixture, 2);
    const weights = fixture.view('float32', new Float32Array(2).fill(NaN));
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {...scene, mask: mask.view, colors: colors.view},
        compact: true,
        samplesPerSplat: 1,
        includeCenters: true,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          colors: pointColors.view,
          weights: weights.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    expect(await readFloats(samples.positions.buffer)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(await readIntegers(samples.sourceRows.buffer)).toEqual([0, 1]);
    expect(await readFloats(weights.buffer)).toEqual([1, 1]);
    expect(await readIntegers(pointColors.buffer, pointColors.byteOffset)).toEqual([
      0x80104020, 0xffeeddcc
    ]);
    expect(await status.read()).toEqual(statusValues(2, 2));

    mask.buffer.write(new Uint32Array([1, 0]));
    await fixture.run();
    expect(await readFloats(samples.positions.buffer)).toEqual([1, 2, 3, NaN, NaN, NaN]);
    expect(await readIntegers(samples.sourceRows.buffer)).toEqual([0, 0xffffffff]);
    expect(await readIntegers(samples.validity.buffer)).toEqual([1, 0]);
    expect(await readFloats(weights.buffer)).toEqual([1, 0]);
    expect(await readIntegers(pointColors.buffer, pointColors.byteOffset)).toEqual([0x80104020, 0]);
    expect(await status.read()).toEqual(statusValues(1, 1));
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it.each([
  false,
  true
])('hands holes and a genuine origin to Neighborhoods (compact=%s)', async compact => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const scene = makeIdentityScene(device, fixture, buffers, [0.25, 0, 0, 0, 0, 0], 1);
    const mask = fixture.view('uint32', Uint32Array.of(1, 0));
    const opacities = fixture.view('float32', Float32Array.of(1, 0));
    const samples = makePoints(fixture, 2);
    samples.positions.buffer.write(new Float32Array(6).fill(99));
    const status = makeStatus(fixture);
    const {count, requiredCount, overflow, invalidCount, approximation} = status.views;
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {...scene, mask: mask.view, opacities: opacities.view},
        compact,
        samplesPerSplat: 1,
        includeCenters: true,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: {count, requiredCount, overflow, invalidCount, approximation}
        }
      })
    );
    const counts = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const indices = fixture.view('uint32', Uint32Array.of(0));
    const squaredDistances = fixture.view('float32', Float32Array.of(NaN));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: samples.positions.view,
        queryRows: fixture.view('uint32', Uint32Array.of(0)).view,
        radius: 0.5,
        capacity: 1,
        output: {
          counts: counts.view,
          indices: indices.view,
          squaredDistances: squaredDistances.view
        }
      })
    );

    for (const keepOrigin of [0, 1, 0]) {
      mask.buffer.write(Uint32Array.of(1, keepOrigin));
      await fixture.run();
      expect(await readIntegers(counts.buffer)).toEqual([keepOrigin]);
      expect(await readIntegers(indices.buffer)).toEqual([keepOrigin ? 1 : 0xffffffff]);
      expect(await readFloats(samples.positions.buffer)).toEqual(
        keepOrigin ? [0.25, 0, 0, 0, 0, 0] : [0.25, 0, 0, NaN, NaN, NaN]
      );
      expect(await readIntegers(samples.validity.buffer)).toEqual([1, keepOrigin]);
      expect(await status.read()).toEqual({
        ...statusValues(1 + keepOrigin, 1 + keepOrigin),
        complete: 0xffffffff
      });
      if (keepOrigin) expect(await readFloats(squaredDistances.buffer)).toEqual([0.0625]);
    }
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it.each([
  {
    rotation: [1, 5, 5, 7],
    zeroDiagonalAxis: 2,
    matrix: [-0.48, 0.36, 0.8, 0.64, -0.48, 0.6, 0.6, 0.8, 0]
  },
  {
    rotation: [1, 7, 5, 5],
    zeroDiagonalAxis: 0,
    matrix: [0, 0.6, 0.8, 0.8, -0.48, 0.36, 0.6, 0.64, -0.48]
  }
])('preserves the zero diagonal of rotation $rotation with thin scales', async ({
  rotation,
  zeroDiagonalAxis,
  matrix
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffers: Buffer[] = [];
  try {
    const seed = 14;
    const scales = [0, 1, 2].map(axis => (axis === zeroDiagonalAxis ? 2 : 2 ** -14));
    const scene = {
      positions: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
      scales: fixture.view('float32x3', Float32Array.from(scales)).view,
      rotations: makePackedRGBA(
        device,
        fixture,
        buffers,
        'thin-rotation',
        'float32x4',
        Float32Array.from(rotation)
      ).view,
      opacities: fixture.view('float32', Float32Array.of(1)).view
    };
    const samples = makePoints(fixture, 1);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene,
        seed,
        maximumSigma: 1,
        samplesPerSplat: 1,
        output: {
          positions: samples.positions.view,
          sourceRows: samples.sourceRows.view,
          validity: samples.validity.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    const draw = getHostCubeDraw(0, 0, seed);
    const point = await readFloats(samples.positions.buffer);
    for (const axis of [0, 1, 2]) {
      const expected = draw.reduce(
        (sum, component, column) => sum + matrix[3 * axis + column] * scales[column] * component,
        0
      );
      // Integer quaternion squares sum to 100. On the zero-diagonal axis only the
      // 2^-14 terms contribute, so their float32 error is below 1e-10. A residual
      // diagonal of one float32 epsilon times the broad axis is larger than that.
      expectFiniteNear(
        point[axis],
        expected,
        axis === zeroDiagonalAxis ? 1e-10 : 3e-7,
        `rotated point axis ${axis}`
      );
    }
    expect(await status.read()).toEqual(statusValues(1, 1));
  } finally {
    fixture.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});
