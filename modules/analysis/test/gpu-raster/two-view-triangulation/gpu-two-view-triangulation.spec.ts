// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTwoViewTriangulation,
  GPUTwoViewTriangulationOperation,
  getGPUTwoViewTriangulationParameterValues,
  type GPUTwoViewTriangulationProps
} from '../../../src/raster-analysis/multiview-depth/two-view-triangulation/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  makeDltCameraPair,
  makeForwardDltCameraPair,
  triangulateDltReference
} from './two-view-dlt-reference';
import {
  makeHorizontalCamera,
  makeTriangulationFixture,
  missingReference,
  projectWorldPoint,
  triangulateReference,
  type ReferenceCamera
} from './two-view-triangulation-reference';

const COMPONENT_COUNTS = {
  float32: 1,
  float32x2: 2,
  float32x4: 4,
  uint32: 1,
  uint32x2: 2,
  uint32x4: 4
};

function makeHarness(
  device: Device,
  cameraCount: number,
  pairCount: number,
  matchCount: number,
  capacity: number,
  method?: GPUTwoViewTriangulationProps['method'],
  maximumIterations?: number
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function port<Format extends keyof typeof COMPONENT_COUNTS>(
    format: Format,
    length: number,
    prefix = 0
  ) {
    const words = Math.max(length, 1) * COMPONENT_COUNTS[format];
    const buffer = createOutputBuffer(device, prefix + words);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {
        id: `triangulation-test-${buffers.length}`,
        byteLength: buffer.byteLength,
        usage: buffer.usage
      },
      buffer
    );
    return {
      view: graph.createDataView(handle, {format, length, byteOffset: 4 * prefix}),
      write: (values: Float32Array | Uint32Array) => buffer.write(values, 4 * prefix),
      readFloats: async () => (await readFloat32(buffer)).slice(prefix),
      readWords: async () => (await readUint32(buffer)).slice(prefix)
    };
  }

  const input = {
    intrinsics: port('float32', cameraCount * 9, 3),
    extrinsics: port('float32', cameraCount * 12, 2),
    pairs: port('uint32x4', pairCount, 1),
    mask: port('uint32', pairCount),
    observations: port('float32x4', matchCount, 3),
    featureIds: port('uint32x2', matchCount, 1),
    parameters: port('float32', 2, 1)
  };
  const output = {
    points: port('float32x4', matchCount, 1),
    depths: port('float32x2', matchCount),
    parallax: port('float32', matchCount),
    reprojectionResiduals: port('float32x2', matchCount),
    validity: port('uint32', matchCount, 2),
    pairRow: port('uint32', 1),
    cameraRows: port('uint32x2', 1),
    intrinsics: port('float32', 18, 2),
    extrinsics: port('float32', 24, 1),
    ids: port('uint32', capacity, 4),
    seedPoints: port('float32x4', capacity),
    sourceFeatureIds: port('uint32x2', capacity),
    count: port('uint32', 1),
    requiredCount: port('uint32', 1),
    overflow: port('uint32', 1),
    complete: port('uint32', 1),
    converged: port('uint32', 1),
    iterationLimitReached: port('uint32', 1, 1)
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    input,
    output,
    submit() {
      if (!compiled) {
        graph.add(
          new GPUTwoViewTriangulation({
            cameraCount,
            pairCount,
            matchCount,
            capacity,
            method,
            maximumIterations,
            intrinsics: input.intrinsics.view,
            extrinsics: input.extrinsics.view,
            pairs: input.pairs.view,
            mask: input.mask.view,
            observations: input.observations.view,
            featureIds: input.featureIds.view,
            parameters: input.parameters.view,
            output: {
              points: output.points.view,
              depths: output.depths.view,
              parallax: output.parallax.view,
              reprojectionResiduals: output.reprojectionResiduals.view,
              validity: output.validity.view,
              cameraPair: {
                pairRow: output.pairRow.view,
                cameraRows: output.cameraRows.view,
                intrinsics: output.intrinsics.view,
                extrinsics: output.extrinsics.view
              },
              seed: {
                ids: output.ids.view,
                points: output.seedPoints.view,
                sourceFeatureIds: output.sourceFeatureIds.view,
                status: {
                  count: output.count.view,
                  requiredCount: output.requiredCount.view,
                  overflow: output.overflow.view,
                  complete: output.complete.view,
                  converged: output.converged.view,
                  iterationLimitReached: output.iterationLimitReached.view
                }
              }
            }
          })
        );
        compiled = graph.compile();
      }
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function writeSinglePair(
  input: ReturnType<typeof makeHarness>['input'],
  cameras: readonly ReferenceCamera[],
  pixels: readonly number[]
) {
  input.intrinsics.write(new Float32Array(cameras.flatMap(camera => camera.intrinsics)));
  input.extrinsics.write(new Float32Array(cameras.flatMap(camera => camera.extrinsics)));
  input.pairs.write(new Uint32Array([0, 1, 0, 1]));
  input.mask.write(new Uint32Array([1]));
  input.observations.write(new Float32Array(pixels));
  input.featureIds.write(new Uint32Array([17, 29]));
  input.parameters.write(getGPUTwoViewTriangulationParameterValues({minimumParallax: 0}));
}

function expectNear(actual: number[], expected: number[], absolute: number, relative = 0) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, reference] of expected.entries()) {
    const value = actual[index];
    if (Number.isNaN(reference)) {
      expect(value, `word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `word ${index}`).toBe(true);
      expect(
        Math.abs(value - reference),
        `word ${index}, expected ${reference}`
      ).toBeLessThanOrEqual(absolute + relative * Math.abs(reference));
    }
  }
}

function cameraWords(source: Float32Array, length: number, left: number, right: number) {
  const words = new Uint32Array(source.buffer, source.byteOffset, source.length);
  return [
    ...words.subarray(left * length, (left + 1) * length),
    ...words.subarray(right * length, (right + 1) * length)
  ];
}

it('matches a float64 QR oracle and initializes from the first accepted pair on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTriangulationFixture();
  const harness = makeHarness(device, 3, 3, 11, 1);
  const {input, output} = harness;
  const thresholds = getGPUTwoViewTriangulationParameterValues({
    minimumParallax: 0.05,
    maximumReprojectionResidual: 0.75
  });

  async function checkDiagnostics(left: number, right: number, first: number, end: number) {
    const expected = Array.from({length: 11}, (_, row) => {
      if (row < first || row >= end) return missingReference();
      const start = row * 4;
      const pixels = fixture.observations;
      return triangulateReference(
        fixture.cameras[left],
        fixture.cameras[right],
        [pixels[start], pixels[start + 1]],
        [pixels[start + 2], pixels[start + 3]]
      );
    });
    expectNear(
      await output.points.readFloats(),
      expected.flatMap(row => row.point),
      2e-4,
      2e-4
    );
    expectNear(
      await output.depths.readFloats(),
      expected.flatMap(row => row.depths),
      2e-4,
      2e-4
    );
    expectNear(
      await output.parallax.readFloats(),
      expected.map(row => row.parallax),
      2e-5
    );
    expectNear(
      await output.reprojectionResiduals.readFloats(),
      expected.flatMap(row => row.reprojectionResiduals),
      3e-4,
      1e-4
    );
  }

  async function checkStatus(count: number, required: number, overflow: number, complete: number) {
    expect(await output.count.readWords()).toEqual([count]);
    expect(await output.requiredCount.readWords()).toEqual([required]);
    expect(await output.overflow.readWords()).toEqual([overflow]);
    expect(await output.complete.readWords()).toEqual([complete]);
  }

  async function checkCameras(pair: number, left: number, right: number) {
    expect(await output.pairRow.readWords()).toEqual([pair]);
    expect(await output.cameraRows.readWords()).toEqual([left, right]);
    expect(await output.intrinsics.readWords()).toEqual(
      cameraWords(fixture.intrinsics, 9, left, right)
    );
    expect(await output.extrinsics.readWords()).toEqual(
      cameraWords(fixture.extrinsics, 12, left, right)
    );
  }

  try {
    input.intrinsics.write(fixture.intrinsics);
    input.extrinsics.write(fixture.extrinsics);
    input.observations.write(fixture.observations);
    input.featureIds.write(fixture.featureIds);
    input.pairs.write(fixture.pairs);
    input.mask.write(new Uint32Array([0, 7, 1]));
    input.parameters.write(thresholds);
    harness.submit();

    await checkCameras(1, 1, 0);
    await checkDiagnostics(1, 0, 1, 9);
    expect(await output.validity.readWords()).toEqual([0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    await checkStatus(1, 2, 1, 0);
    expect(await output.ids.readWords()).toEqual([1]);
    expect(await output.sourceFeatureIds.readWords()).toEqual([0xf1234567, 731]);
    expectNear(await output.seedPoints.readFloats(), [0.5, 0.25, 4, 0], 2e-5);

    // The same graph can accept noisy and low-angle rays after updating both thresholds.
    input.parameters.write(
      getGPUTwoViewTriangulationParameterValues({
        minimumParallax: 0,
        maximumReprojectionResidual: 1000
      })
    );
    harness.submit();
    expect(await output.validity.readWords()).toEqual([0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0]);
    await checkStatus(1, 4, 1, 0);

    // Change the acceptance priority. The final row is in front of only the right camera.
    input.parameters.write(thresholds);
    input.mask.write(new Uint32Array([0, 0, 1]));
    harness.submit();
    await checkCameras(2, 2, 0);
    await checkDiagnostics(2, 0, 9, 11);
    expect(await output.validity.readWords()).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
    await checkStatus(1, 1, 0, 1);
    expect(await output.ids.readWords()).toEqual([9]);
    expect(await output.sourceFeatureIds.readWords()).toEqual([18, 1001]);
    expectNear(await output.seedPoints.readFloats(), [1, 0.25, 3, 0], 2e-5);

    // The selected camera record keeps its bit pattern even when its calibration is unusable.
    const rawIntrinsics = new Uint32Array(fixture.intrinsics.slice().buffer);
    rawIntrinsics[18] = 0x7fc12345;
    input.intrinsics.write(rawIntrinsics);
    harness.submit();
    expect(await output.pairRow.readWords()).toEqual([2]);
    expect((await output.intrinsics.readWords())[0]).toBe(0x7fc12345);
    await checkStatus(0, 0, 0, 0);
    await checkDiagnostics(2, 0, 0, 0);

    // A bad span in the first accepted descriptor cannot select a later pair or read past the table.
    const malformed = fixture.pairs.slice();
    malformed[7] = 0xffffffff;
    input.intrinsics.write(fixture.intrinsics);
    input.pairs.write(malformed);
    input.mask.write(new Uint32Array([0, 1, 1]));
    harness.submit();
    expect(await output.pairRow.readWords()).toEqual([1]);
    expect(await output.cameraRows.readWords()).toEqual([0xffffffff, 0xffffffff]);
    await checkStatus(0, 0, 0, 0);

    input.mask.write(new Uint32Array(3));
    harness.submit();
    expect(await output.pairRow.readWords()).toEqual([0xffffffff]);
    expect(await output.cameraRows.readWords()).toEqual([0xffffffff, 0xffffffff]);
    expect(await output.extrinsics.readWords()).toEqual(new Array(24).fill(0x7fc00000));
    expect(await output.validity.readWords()).toEqual(new Array(11).fill(0));
    await checkStatus(0, 0, 0, 0);
    await checkDiagnostics(0, 1, 0, 0);
  } finally {
    harness.destroy();
  }
});

it.each([0, 2])('selects and scans across workgroups with seed capacity %s', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTriangulationFixture();
  const harness = makeHarness(device, 3, 260, 260, capacity);
  const {input, output} = harness;
  try {
    const pairs = new Uint32Array(260 * 4);
    pairs.set([1, 0, 0, 260, 2, 0, 0, 0], 255 * 4);
    const mask = new Uint32Array(260);
    mask[255] = 1;
    mask[256] = 1;
    const observations = new Float32Array(260 * 4).fill(NaN);
    const featureIds = new Uint32Array(260 * 2).fill(0xffffffff);
    const matches = [
      {row: 1, point: [0.5, 0.25, 4], ids: [0xf1234567, 731]},
      {row: 258, point: [0.25, -0.5, 2], ids: [121, 242]},
      {row: 259, point: [1, 0.5, 3], ids: [581, 199]}
    ] as const;
    for (const {row, point, ids} of matches) {
      const leftPixel = projectWorldPoint(fixture.cameras[1], point);
      const rightPixel = projectWorldPoint(fixture.cameras[0], point);
      observations.set([...leftPixel, ...rightPixel], row * 4);
      featureIds.set(ids, row * 2);
    }
    input.pairs.write(pairs);
    input.mask.write(mask);
    input.observations.write(observations);
    input.featureIds.write(featureIds);
    input.intrinsics.write(fixture.intrinsics);
    input.extrinsics.write(fixture.extrinsics);
    input.parameters.write(getGPUTwoViewTriangulationParameterValues());
    harness.submit();
    expect(await output.pairRow.readWords()).toEqual([255]);
    expect(await output.requiredCount.readWords()).toEqual([3]);
    expect(await output.count.readWords()).toEqual([capacity]);
    expect(await output.overflow.readWords()).toEqual([1]);
    expect(await output.complete.readWords()).toEqual([0]);
    if (capacity > 0) {
      expect(await output.ids.readWords()).toEqual([1, 258]);
      expect(await output.sourceFeatureIds.readWords()).toEqual([0xf1234567, 731, 121, 242]);
      expectNear(await output.seedPoints.readFloats(), [0.5, 0.25, 4, 0, 0.25, -0.5, 2, 0], 2e-5);
    }
  } finally {
    harness.destroy();
  }
});

it('publishes an empty complete seed for a calibrated accepted pair with no matches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTriangulationFixture();
  const harness = makeHarness(device, 3, 1, 0, 0);
  const {input, output} = harness;
  function prefillStatus() {
    output.count.write(new Uint32Array([101]));
    output.requiredCount.write(new Uint32Array([102]));
    output.overflow.write(new Uint32Array([103]));
    output.complete.write(new Uint32Array([104]));
  }

  async function expectEmptyStatus(complete: number) {
    expect(await output.count.readWords()).toEqual([0]);
    expect(await output.requiredCount.readWords()).toEqual([0]);
    expect(await output.overflow.readWords()).toEqual([0]);
    expect(await output.complete.readWords()).toEqual([complete]);
  }

  try {
    input.intrinsics.write(fixture.intrinsics);
    input.extrinsics.write(fixture.extrinsics);
    input.pairs.write(new Uint32Array([1, 0, 0, 0]));
    input.mask.write(new Uint32Array([1]));
    input.parameters.write(getGPUTwoViewTriangulationParameterValues());
    prefillStatus();
    harness.submit();
    expect(await output.cameraRows.readWords()).toEqual([1, 0]);
    await expectEmptyStatus(1);

    input.parameters.write(new Float32Array([NaN, 1]));
    prefillStatus();
    harness.submit();
    await expectEmptyStatus(0);
  } finally {
    harness.destroy();
  }
});

it('matches Float64 normalized DLT and compacts eligible seeds in original order on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cameras = makeDltCameraPair();
  const observe = (point: readonly [number, number, number]) => [
    ...projectWorldPoint(cameras[0], point),
    ...projectWorldPoint(cameras[1], point)
  ];
  const observations = new Float32Array([
    ...observe([0.25, 0.125, 2]), // Outside the selected range.
    ...observe([0.25, 0.125, 2]), // Exact intersection.
    ...observe([0.5, 0.25, -2]), // Behind both cameras.
    17,
    20,
    18,
    -4, // Noisy; homogeneous and inhomogeneous fits give different depths.
    ...observe([0.75, -0.25, 4]), // Eligible but beyond the seed capacity.
    ...observe([0.5, 0.125, 4]), // Missing left feature ID.
    ...observe([0, 0, 2 ** 18]), // Nonzero angle, but homogeneous scale is too small.
    NaN,
    0,
    0,
    0
  ]);
  const featureIds = new Uint32Array([
    101, 102, 0xf1234567, 12, 21, 22, 31, 0xf1122334, 41, 42, 0xffffffff, 52, 61, 62, 71, 72
  ]);
  const intrinsics = new Float32Array(cameras.flatMap(camera => camera.intrinsics));
  const extrinsics = new Float32Array(cameras.flatMap(camera => camera.extrinsics));
  const harness = makeHarness(device, 2, 3, 8, 2, 'dlt');
  const {input, output} = harness;
  try {
    input.intrinsics.write(intrinsics);
    input.extrinsics.write(extrinsics);
    input.pairs.write(new Uint32Array([1, 0, 0, 1, 0, 1, 1, 7, 1, 0, 0, 1]));
    input.mask.write(new Uint32Array([0, 7, 1]));
    input.observations.write(observations);
    input.featureIds.write(featureIds);
    input.parameters.write(
      getGPUTwoViewTriangulationParameterValues({
        minimumParallax: 0,
        maximumReprojectionResidual: 10
      })
    );
    harness.submit();

    const stored = await output.points.readFloats();
    const depths = await output.depths.readFloats();
    const parallax = await output.parallax.readFloats();
    const residuals = await output.reprojectionResiduals.readFloats();
    for (let row = 0; row < 8; row++) {
      const coordinates = stored.slice(4 * row, 4 * (row + 1));
      const rowDepths = depths.slice(2 * row, 2 * (row + 1));
      const rowResiduals = residuals.slice(2 * row, 2 * (row + 1));
      if (row === 0 || row >= 6) {
        const missing = missingReference();
        expectNear(coordinates, missing.point, 0);
        expectNear(rowDepths, missing.depths, 0);
        expectNear(rowResiduals, missing.reprojectionResiduals, 0);
        if (row === 6) {
          expectNear([parallax[row]], [Math.atan(2 ** -18)], 1e-7);
        } else {
          expect(parallax[row]).toBeNaN();
        }
        continue;
      }
      const start = row * 4;
      const leftPixel = [observations[start], observations[start + 1]] as const;
      const rightPixel = [observations[start + 2], observations[start + 3]] as const;
      const reference = triangulateDltReference(cameras, leftPixel, rightPixel);
      expectNear(coordinates, [...reference.point, 0], 3e-5);
      const midpoint = triangulateReference(...cameras, leftPixel, rightPixel);
      expectNear([parallax[row]], [midpoint.parallax], 2e-6);
      const storedPoint = [coordinates[0], coordinates[1], coordinates[2]] as const;
      // Both rotations leave Z unchanged. Reproject the XYZ read from the GPU with the two Ks.
      expectNear(rowDepths, [storedPoint[2], storedPoint[2]], 1e-6);
      expectNear(
        rowResiduals,
        [leftPixel, rightPixel].map((pixel, side) => {
          const projected = projectWorldPoint(cameras[side], storedPoint);
          return Math.hypot(projected[0] - pixel[0], projected[1] - pixel[1]);
        }),
        1e-4
      );
    }

    expect(await output.pairRow.readWords()).toEqual([1]);
    expect(await output.cameraRows.readWords()).toEqual([0, 1]);
    expect(await output.intrinsics.readWords()).toEqual(cameraWords(intrinsics, 9, 0, 1));
    expect(await output.extrinsics.readWords()).toEqual(cameraWords(extrinsics, 12, 0, 1));
    expect(await output.validity.readWords()).toEqual([0, 1, 0, 1, 1, 0, 0, 0]);
    expect(await output.ids.readWords()).toEqual([1, 3]);
    expect(await output.sourceFeatureIds.readWords()).toEqual([0xf1234567, 12, 31, 0xf1122334]);
    expect(await output.seedPoints.readFloats()).toEqual([
      ...stored.slice(4, 8),
      ...stored.slice(12, 16)
    ]);
    expect(await output.requiredCount.readWords()).toEqual([3]);
    expect(await output.count.readWords()).toEqual([2]);
    expect(await output.overflow.readWords()).toEqual([1]);
    expect(await output.complete.readWords()).toEqual([0]);

    input.parameters.write(getGPUTwoViewTriangulationParameterValues({minimumParallax: 0}));
    harness.submit();
    expect(await output.validity.readWords()).toEqual([0, 1, 0, 0, 1, 0, 0, 0]);
    expect(await output.ids.readWords()).toEqual([1, 4]);
    expect(await output.requiredCount.readWords()).toEqual([2]);
    expect(await output.count.readWords()).toEqual([2]);
    expect(await output.overflow.readWords()).toEqual([0]);
    expect(await output.complete.readWords()).toEqual([1]);
    expect(await output.converged.readWords()).toEqual([1]);
    expect(await output.iterationLimitReached.readWords()).toEqual([0]);

    input.mask.write(new Uint32Array([0, 0, 0]));
    harness.submit();
    expect(await output.pairRow.readWords()).toEqual([0xffffffff]);
    expect(await output.validity.readWords()).toEqual(new Array(8).fill(0));
    expectNear((await output.points.readFloats()).slice(4, 8), missingReference().point, 0);
    expect(await output.requiredCount.readWords()).toEqual([0]);
    expect(await output.count.readWords()).toEqual([0]);
    expect(await output.overflow.readWords()).toEqual([0]);
    expect(await output.complete.readWords()).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('refuses weak DLT conditioning with a finite homogeneous scale and nonzero parallax', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cameras = makeForwardDltCameraPair();
  const point = [2 ** -12, 0, 2] as const;
  const leftPixel = projectWorldPoint(cameras[0], point);
  const rightPixel = projectWorldPoint(cameras[1], point);
  const midpoint = triangulateReference(...cameras, leftPixel, rightPixel);
  const harness = makeHarness(device, 2, 1, 1, 1, 'dlt');
  const {input, output} = harness;
  try {
    input.intrinsics.write(new Float32Array(cameras.flatMap(camera => camera.intrinsics)));
    input.extrinsics.write(new Float32Array(cameras.flatMap(camera => camera.extrinsics)));
    input.pairs.write(new Uint32Array([0, 1, 0, 1]));
    input.mask.write(new Uint32Array([1]));
    input.observations.write(new Float32Array([...leftPixel, ...rightPixel]));
    input.featureIds.write(new Uint32Array([1, 2]));
    input.parameters.write(getGPUTwoViewTriangulationParameterValues({minimumParallax: 0}));
    harness.submit();
    const missing = missingReference();
    expectNear(await output.parallax.readFloats(), [midpoint.parallax], 1e-7);
    expectNear(await output.points.readFloats(), missing.point, 0);
    expectNear(await output.depths.readFloats(), missing.depths, 0);
    expectNear(await output.reprojectionResiduals.readFloats(), missing.reprojectionResiduals, 0);
    expect(await output.validity.readWords()).toEqual([0]);
    expect(await output.count.readWords()).toEqual([0]);
    expect(await output.requiredCount.readWords()).toEqual([0]);
    expect(await output.overflow.readWords()).toEqual([0]);
    expect(await output.complete.readWords()).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('admits the same near-limit DLT seed in axis-aligned and rotated world frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depth = 80000;
  const rotation = Math.SQRT1_2;
  const rectified = [makeHorizontalCamera(0, 1), makeHorizontalCamera(1, 1)];
  const rotated = rectified.map(camera => ({
    ...camera,
    extrinsics: [rotation, rotation, 0, camera.extrinsics[3], -rotation, rotation, 0, 0, 0, 0, 1, 0]
  }));
  const pixels = [0.5 / depth, 0, -0.5 / depth, 0];
  const angle = 2 * Math.atan(0.5 / depth);
  const harness = makeHarness(device, 2, 1, 1, 1, 'dlt');
  const {input, output} = harness;
  try {
    for (const {cameras, expected} of [
      {cameras: rectified, expected: [0.5, 0, depth, 0]},
      {cameras: rotated, expected: [0.5 * rotation, 0.5 * rotation, depth, 0]}
    ]) {
      writeSinglePair(input, cameras, pixels);
      harness.submit();
      const point = await output.points.readFloats();
      expectNear(point, expected, 1e-4, 3e-4);
      expectNear(await output.parallax.readFloats(), [angle], 1e-8);
      expect(await output.validity.readWords()).toEqual([1]);
      expect(await output.count.readWords()).toEqual([1]);
      expect(await output.complete.readWords()).toEqual([1]);
      expect(await output.seedPoints.readFloats()).toEqual(point);
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  {name: 'default midpoint', method: undefined, admitted: 0},
  {name: 'DLT', method: 'dlt' as const, admitted: 1}
])('handles a baseline lost to world-coordinate rounding with $name', async ({
  method,
  admitted
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rotation = Math.SQRT1_2;
  const intrinsics = makeHorizontalCamera(0, 1).intrinsics;
  const baseline = 2 ** -10;
  const cameras = [0, -baseline].map(rowTranslation => ({
    intrinsics,
    extrinsics: [rotation, -rotation, 0, -65536, rotation, rotation, 0, rowTranslation, 0, 0, 1, 0]
  }));
  const harness = makeHarness(device, 2, 1, 1, 1, method);
  const {input, output} = harness;
  try {
    writeSinglePair(input, cameras, [0, 0.5, 0, -0.5]);
    // Published world XY rounds at this offset. Check parallax and depth independently of XY.
    input.parameters.write(
      getGPUTwoViewTriangulationParameterValues({
        minimumParallax: 0,
        maximumReprojectionResidual: 32
      })
    );
    harness.submit();
    const missing = missingReference();
    expectNear(
      await output.parallax.readFloats(),
      [admitted ? 2 * Math.atan(0.5) : missing.parallax],
      1e-6
    );
    expectNear(
      await output.depths.readFloats(),
      admitted ? [baseline, baseline] : missing.depths,
      1e-7
    );
    if (!admitted) expectNear(await output.points.readFloats(), missing.point, 0);
    expect(await output.pairRow.readWords()).toEqual([0]);
    expect(await output.cameraRows.readWords()).toEqual([0, 1]);
    expect(await output.validity.readWords()).toEqual([admitted]);
    expect(await output.count.readWords()).toEqual([admitted]);
    expect(await output.requiredCount.readWords()).toEqual([admitted]);
    expect(await output.complete.readWords()).toEqual([admitted]);
  } finally {
    harness.destroy();
  }
});

it('uses the measured small DLT parallax for seed admission on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depth = 8192;
  const angle = Math.atan(1 / depth);
  const cameras = [makeHorizontalCamera(0, 1), makeHorizontalCamera(1, 1)];
  const harness = makeHarness(device, 2, 1, 1, 1, 'dlt');
  const {input, output} = harness;
  try {
    writeSinglePair(input, cameras, [0, 0, -1 / depth, 0]);
    for (const direction of [-1, 1]) {
      const minimumParallax = angle * (1 + direction / 128);
      input.parameters.write(getGPUTwoViewTriangulationParameterValues({minimumParallax}));
      harness.submit();
      expectNear(await output.parallax.readFloats(), [angle], 1e-8);
      expectNear(await output.points.readFloats(), [0, 0, depth, 0], 1e-4, 3e-4);
      const accepted = Number(direction < 0);
      expect(await output.validity.readWords()).toEqual([accepted]);
      expect(await output.count.readWords()).toEqual([accepted]);
      expect(await output.complete.readWords()).toEqual([1]);
    }
  } finally {
    harness.destroy();
  }
});

it('publishes usable diagnostics and clears seed completeness at the DLT sweep limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rotation = Math.SQRT1_2;
  const intrinsics = makeHorizontalCamera(0, 1).intrinsics;
  const cameras = [
    {intrinsics, extrinsics: [rotation, 0, -rotation, 0, 0, 1, 0, 0, rotation, 0, rotation, 0]},
    {
      intrinsics,
      extrinsics: [rotation, 0, rotation, -rotation, 0, 1, 0, 0, -rotation, 0, rotation, rotation]
    }
  ];
  const harness = makeHarness(device, 2, 1, 1, 1, 'dlt', 0);
  const {input, output} = harness;
  try {
    // The Gram matrix is off-diagonal and W has the smallest diagonal entry. At zero sweeps,
    // the shared solver returns the W axis as its first eigenvector, the rig midpoint in XYZ.
    writeSinglePair(input, cameras, [0.75, 0, -1, 0]);
    harness.submit();
    expectNear(await output.points.readFloats(), [0.5, 0, 0, 0], 1e-6);
    expectNear(await output.depths.readFloats(), [0.5 * rotation, 0.5 * rotation], 1e-6);
    expectNear(await output.reprojectionResiduals.readFloats(), [0.25, 0], 1e-6);
    expect(await output.validity.readWords()).toEqual([0]);
    expect(await output.count.readWords()).toEqual([0]);
    expect(await output.requiredCount.readWords()).toEqual([0]);
    expect(await output.overflow.readWords()).toEqual([0]);
    expect(await output.complete.readWords()).toEqual([0]);
    expect(await output.converged.readWords()).toEqual([0]);
    expect(await output.iterationLimitReached.readWords()).toEqual([1]);

    input.mask.write(new Uint32Array([0]));
    harness.submit();
    expectNear(await output.points.readFloats(), missingReference().point, 0);
    expect(await output.iterationLimitReached.readWords()).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {name: 'default midpoint', method: undefined},
  {name: 'DLT', method: 'dlt' as const}
])('keeps the camera words and applies the translation bound only to DLT with $name', async ({
  method
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device, 2, 1, 1, 1, method);
  const {input, output} = harness;
  try {
    // Both of these rigid rigs have a one-unit Y baseline and finite, well-separated bearings.
    for (const magnitude of [2 ** 120, 2 ** 121]) {
      const left = makeHorizontalCamera(-magnitude, 1);
      const right = {...left, extrinsics: [1, 0, 0, magnitude, 0, 1, 0, -1, 0, 0, 1, 0]};
      writeSinglePair(input, [left, right], [0, 0.5, 0, -0.5]);
      harness.submit();
      const admitted = Number(method === undefined || magnitude === 2 ** 120);
      expect(await output.complete.readWords()).toEqual([admitted]);
      expect(await output.validity.readWords()).toEqual([admitted]);
      expect(await output.cameraRows.readWords()).toEqual([0, 1]);
      if (!admitted) expectNear(await output.points.readFloats(), missingReference().point, 0);
    }

    const extreme = [makeHorizontalCamera(-(2 ** 127), 1), makeHorizontalCamera(2 ** 127, 1)];
    writeSinglePair(input, extreme, [1, 0, -1, 0]);
    harness.submit();
    expect(await output.complete.readWords()).toEqual([0]);
    expect(await output.validity.readWords()).toEqual([0]);
    expect(await output.iterationLimitReached.readWords()).toEqual([0]);
    expect(await output.extrinsics.readWords()).toEqual(
      cameraWords(new Float32Array(extreme.flatMap(camera => camera.extrinsics)), 12, 0, 1)
    );
  } finally {
    harness.destroy();
  }
});

const noisyDltCameras = makeDltCameraPair(8);
const noisyDltPoint = [4, 0, Math.sqrt(65) - 1] as const;
const rotatedRigOrigin = 2 ** 20;
it.each([
  {
    name: 'a translated rig whose published X loses subpixel information',
    method: undefined,
    cameras: [makeHorizontalCamera(65536, 2048), makeHorizontalCamera(65537, 2048)],
    pixels: [4, 0, -2044, 0],
    point: [65536, 0, 1, 0],
    depths: [1, 1],
    residuals: [4, 4],
    valid: 0
  },
  {
    name: 'a camera within tolerance with a slightly scaled rotation',
    method: undefined,
    cameras: [makeHorizontalCamera(63, 1000), makeHorizontalCamera(64, 1000, 1 + 1 / 4096)],
    pixels: [0, 0, -250, 0],
    point: [63, 0, 4, 0],
    depths: [4, 4 * (1 + 1 / 4096)],
    residuals: [0, 0],
    valid: 1
  },
  {
    name: 'DLT on a translated rig whose published X loses subpixel information',
    method: 'dlt' as const,
    cameras: [makeHorizontalCamera(65536, 2048), makeHorizontalCamera(65537, 2048)],
    pixels: [4, 0, -2044, 0],
    point: [65536, 0, 1, 0],
    depths: [1, 1],
    residuals: [4, 4],
    valid: 0
  },
  {
    name: 'DLT on a translated rig with a half turn between the cameras',
    method: 'dlt' as const,
    cameras: [
      makeHorizontalCamera(rotatedRigOrigin, 1),
      {
        intrinsics: makeHorizontalCamera(0, 1).intrinsics,
        extrinsics: [-1, 0, 0, rotatedRigOrigin + 0.125, 0, -1, 0, 0, 0, 0, 1, 0]
      }
    ],
    // The center difference is 0.125, exactly one float32 step at the rig origin.
    pixels: [0, 0, 0.125, 0],
    point: [rotatedRigOrigin, 0, 1, 0],
    depths: [1, 1],
    residuals: [0, 0],
    valid: 1
  },
  {
    name: 'DLT with positive depth in only the left camera',
    method: 'dlt' as const,
    cameras: [
      makeHorizontalCamera(0, 16),
      {
        intrinsics: makeHorizontalCamera(0, 16).intrinsics,
        extrinsics: [-1, 0, 0, 1, 0, 1, 0, 0, 0, 0, -1, 1]
      }
    ],
    pixels: [2, 1, -12, -2],
    point: [0.25, 0.125, 2, 0],
    depths: [2, -1],
    residuals: [0, 0],
    valid: 0
  },
  {
    name: 'the analytic noisy DLT case with an eight-unit baseline',
    method: 'dlt' as const,
    cameras: noisyDltCameras,
    pixels: [17, 20, 18, -4],
    point: [...noisyDltPoint, 0],
    depths: [noisyDltPoint[2], noisyDltPoint[2]],
    residuals: noisyDltCameras.map((camera, side) => {
      const pixel = projectWorldPoint(camera, noisyDltPoint);
      return side === 0
        ? Math.hypot(pixel[0] - 17, pixel[1] - 20)
        : Math.hypot(pixel[0] - 18, pixel[1] + 4);
    }),
    valid: 0
  }
])('reprojects published XYZ through the named graph for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUTwoViewTriangulationOperation({
    method: fixture.method,
    cameraCount: 2,
    pairCount: 1,
    matchCount: 1,
    capacity: 1,
    intrinsics: 'cameraIntrinsics',
    extrinsics: 'cameraExtrinsics',
    pairs: 'pairDescriptors',
    mask: 'acceptedPairs',
    observations: 'pairPixels',
    featureIds: 'pairFeatureIds',
    parameters: 'thresholds',
    output: {
      points: 'worldPoints',
      depths: 'depths',
      parallax: 'parallax',
      reprojectionResiduals: 'pixelResiduals',
      validity: 'validity',
      cameraPair: {
        pairRow: 'selectedPair',
        cameraRows: 'selectedCameraRows',
        intrinsics: 'selectedIntrinsics',
        extrinsics: 'selectedExtrinsics'
      },
      seed: {
        ids: 'seedIds',
        points: 'seedPoints',
        sourceFeatureIds: 'seedFeatureIds',
        status: {
          count: 'count',
          requiredCount: 'requiredCount',
          overflow: 'overflow',
          complete: 'complete',
          converged: 'converged',
          iterationLimitReached: 'iterationLimitReached'
        }
      }
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      cameraIntrinsics: {
        format: 'float32',
        values: new Float32Array(fixture.cameras.flatMap(camera => camera.intrinsics))
      },
      cameraExtrinsics: {
        format: 'float32',
        values: new Float32Array(fixture.cameras.flatMap(camera => camera.extrinsics))
      },
      pairDescriptors: {format: 'uint32x4', values: new Uint32Array([0, 1, 0, 1])},
      acceptedPairs: {format: 'uint32', values: new Uint32Array([1])},
      pairPixels: {format: 'float32x4', values: new Float32Array(fixture.pixels)},
      pairFeatureIds: {format: 'uint32x2', values: new Uint32Array([741, 173])},
      thresholds: {format: 'float32', values: getGPUTwoViewTriangulationParameterValues()}
    },
    operations: [operation],
    outputs: [
      'worldPoints',
      'depths',
      'pixelResiduals',
      'validity',
      'count',
      'requiredCount',
      'complete',
      'converged',
      'iterationLimitReached'
    ]
  });
  const actualPoint = Array.from(result['worldPoints']);
  expectNear(actualPoint, fixture.point, 1e-4);
  expectNear(Array.from(result['depths']), fixture.depths, 1e-4);
  const [worldX, worldY, worldZ] = actualPoint;
  const reprojected = fixture.cameras.map((camera, side) => {
    const [column, row] = projectWorldPoint(camera, [worldX, worldY, worldZ]);
    return Math.hypot(column - fixture.pixels[2 * side], row - fixture.pixels[2 * side + 1]);
  });
  expectNear(reprojected, fixture.residuals, 0.01);
  expectNear(Array.from(result['pixelResiduals']), reprojected, 0.01);
  expect(Array.from(result['validity'])).toEqual([fixture.valid]);
  expect(Array.from(result['count'])).toEqual([fixture.valid]);
  expect(Array.from(result['requiredCount'])).toEqual([fixture.valid]);
  expect(Array.from(result['complete'])).toEqual([1]);
  expect(Array.from(result['converged'])).toEqual([Number(fixture.method === 'dlt')]);
  expect(Array.from(result['iterationLimitReached'])).toEqual([0]);
});

it('rejects calibration and observations outside the supported pixel bounds on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device, 2, 1, 1, 1);
  const {input, output} = harness;
  const left = makeHorizontalCamera(0, 2048);
  const right = makeHorizontalCamera(1, 2048);
  const extremeIntrinsics = new Float32Array([...left.intrinsics, ...right.intrinsics]);
  extremeIntrinsics[0] = 2 ** 127;
  extremeIntrinsics[2] = -(2 ** 127);
  try {
    input.extrinsics.write(new Float32Array([...left.extrinsics, ...right.extrinsics]));
    input.pairs.write(new Uint32Array([0, 1, 0, 1]));
    input.mask.write(new Uint32Array([1]));
    input.featureIds.write(new Uint32Array([1, 2]));
    input.parameters.write(getGPUTwoViewTriangulationParameterValues());
    input.intrinsics.write(extremeIntrinsics);
    input.observations.write(new Float32Array([2 ** 127, 0, 0, 0]));
    harness.submit();
    expect(await output.complete.readWords()).toEqual([0]);
    expect(await output.validity.readWords()).toEqual([0]);

    input.intrinsics.write(new Float32Array([...left.intrinsics, ...right.intrinsics]));
    input.observations.write(new Float32Array([2 ** 25, 0, 0, 0]));
    harness.submit();
    expect(await output.complete.readWords()).toEqual([1]);
    expect(await output.validity.readWords()).toEqual([0]);
    expect((await output.parallax.readFloats())[0]).toBeNaN();
    expect(await output.requiredCount.readWords()).toEqual([0]);
  } finally {
    harness.destroy();
  }
});
