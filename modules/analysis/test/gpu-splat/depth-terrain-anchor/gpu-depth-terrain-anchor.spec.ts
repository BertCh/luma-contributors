// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUDepthTerrainAnchor,
  GPU_DEPTH_TERRAIN_PIXEL_CLASS,
  getGPUDepthTerrainAnchorParameterValues
} from '../../../src/splat-analysis/depth-terrain-anchor/index';
import {
  GPUTerrainCameraRangeImage,
  getGPUTerrainCameraRangeImageParameterValues
} from '../../../src/gpu-terrain/camera-range-image/index';
import {
  getSplatCovarianceValues,
  getSplatRotationMatrixValues
} from '../../../src/splat-analysis/operations/splat-covariance-wgsl';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {insideTerrain} from '../../gpu-terrain/camera-range-image/camera-range-image-scenes';
import type {CameraRangeImageScene} from '../../gpu-terrain/camera-range-image/camera-range-image-oracle';
import {
  computeDepthTerrainAnchorReference,
  makeAnchorReviewInput,
  makeCloseKnotFixture,
  makeDepthTerrainAnchorFixture,
  type AnchorReferenceInput
} from './depth-terrain-anchor-reference';

const CLASS = GPU_DEPTH_TERRAIN_PIXEL_CLASS;
const BUFFER_OFFSET = 12;
const GUARD = 91;
// The fit compares against exact order statistics. Across these domains the DEM midpoint error
// is below 0.009 log units. Subsequent correction can add a comparable error to range and sigma.
const LOG_TOLERANCE = 0.009;
const RELATIVE_RANGE_TOLERANCE = 0.02;
const CORRECTION_TOLERANCE = 0.012;
const AXIS_TOLERANCE = 2e-5;

type Fixture = ReturnType<typeof makeSpatialFixture>;
type OutputFormat = 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32';

function makePort<Format extends OutputFormat>(fixture: Fixture, format: Format, length: number) {
  const count =
    format === 'float32x2'
      ? length * 2
      : format === 'float32x3'
        ? length * 3
        : format === 'float32x4'
          ? length * 4
          : length;
  const allocated =
    format === 'uint32'
      ? fixture.view('uint32', new Uint32Array(count + 1).fill(GUARD), BUFFER_OFFSET)
      : fixture.view('float32', new Float32Array(count + 1).fill(GUARD), BUFFER_OFFSET);
  const view = fixture.graph.createDataView(allocated.view.buffer, {
    format,
    length,
    byteOffset: BUFFER_OFFSET
  });
  return {
    view,
    async read() {
      const words = await (format === 'uint32'
        ? readIntegers(allocated.buffer, BUFFER_OFFSET)
        : readFloats(allocated.buffer, BUFFER_OFFSET));
      expect(words[count], `${format} trailing guard`).toBe(GUARD);
      return words.slice(0, count);
    }
  };
}

function addAnchor(
  fixture: Fixture,
  input: AnchorReferenceInput,
  terrainProduct?: {range: GraphDataView<'float32'>; complete: GraphDataView<'uint32'>}
) {
  const {width, height, stride, binCount, correctionRadius} = input;
  const pixels = width * height;
  const splats = Math.floor(width / stride) * Math.floor(height / stride);
  const curve = makePort(fixture, 'float32x2', binCount);
  const range = makePort(fixture, 'float32', pixels);
  const correction = makePort(fixture, 'float32', pixels);
  const validity = makePort(fixture, 'uint32', pixels);
  const pixelClasses = makePort(fixture, 'uint32', pixels);
  const positions = makePort(fixture, 'float32x3', splats);
  const scales = makePort(fixture, 'float32x3', splats);
  const rotations = makePort(fixture, 'float32x4', splats);
  const opacities = makePort(fixture, 'float32', splats);
  const colors = makePort(fixture, 'float32x4', splats);
  const semanticIds = makePort(fixture, 'uint32', splats);
  const mask = makePort(fixture, 'uint32', splats);
  const complete = makePort(fixture, 'uint32', 1);
  const approximation = makePort(fixture, 'uint32', 1);
  const parameters = fixture.view(
    'float32',
    getGPUDepthTerrainAnchorParameterValues(input.settings),
    BUFFER_OFFSET
  );
  const terrain = fixture.view('float32', input.terrainRange, BUFFER_OFFSET);
  const terrainValidity =
    input.terrainValidity && fixture.view('uint32', input.terrainValidity, BUFFER_OFFSET);
  const normals = input.normals && fixture.view('float32x3', input.normals, BUFFER_OFFSET);
  const modelComplete = fixture.view(
    'uint32',
    Uint32Array.of(Number(input.modelComplete !== false)),
    BUFFER_OFFSET
  );
  const terrainComplete = fixture.view(
    'uint32',
    Uint32Array.of(Number(input.terrainComplete !== false)),
    BUFFER_OFFSET
  );
  fixture.graph.add(
    new GPUDepthTerrainAnchor({
      device: fixture.graph.device,
      width,
      height,
      stride,
      binCount,
      correctionRadius,
      parameters: parameters.view,
      predictedDepth: fixture.view('float32', input.predictedDepth, BUFFER_OFFSET).view,
      modelValidity: fixture.view('uint32', input.modelValidity, BUFFER_OFFSET).view,
      terrainRange: terrainProduct?.range ?? terrain.view,
      terrainValidity: terrainValidity?.view,
      skyMask: input.skyMask && fixture.view('uint32', input.skyMask, BUFFER_OFFSET).view,
      objectMask: input.objectMask && fixture.view('uint32', input.objectMask, BUFFER_OFFSET).view,
      normals: normals?.view,
      colors: input.colors && fixture.view('uint32', input.colors, BUFFER_OFFSET).view,
      modelComplete: modelComplete.view,
      terrainComplete: terrainProduct?.complete ?? terrainComplete.view,
      output: {
        curve: curve.view,
        range: range.view,
        correction: correction.view,
        validity: validity.view,
        pixelClasses: pixelClasses.view,
        splats: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          opacities: opacities.view,
          colors: colors.view,
          semanticIds: semanticIds.view,
          mask: mask.view
        },
        status: {complete: complete.view, approximation: approximation.view}
      }
    })
  );
  return {
    parameters,
    terrain,
    terrainValidity,
    normals,
    modelComplete,
    terrainComplete,
    curve,
    range,
    correction,
    validity,
    pixelClasses,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    semanticIds,
    mask,
    complete,
    approximation
  };
}

function expectNear(actual: number, expected: number, tolerance: number, label: string) {
  if (Number.isNaN(expected)) {
    expect(Number.isNaN(actual), label).toBe(true);
  } else {
    expect(Number.isFinite(actual), label).toBe(true);
    expect(Math.abs(actual - expected), label).toBeLessThanOrEqual(tolerance);
  }
}

async function expectMatches(
  ports: ReturnType<typeof addAnchor>,
  input: AnchorReferenceInput,
  label: string
) {
  const expected = computeDepthTerrainAnchorReference(input);
  const [
    curve,
    range,
    correction,
    validity,
    pixelClasses,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    semanticIds,
    mask,
    complete,
    approximation
  ] = await Promise.all([
    ports.curve.read(),
    ports.range.read(),
    ports.correction.read(),
    ports.validity.read(),
    ports.pixelClasses.read(),
    ports.positions.read(),
    ports.scales.read(),
    ports.rotations.read(),
    ports.opacities.read(),
    ports.colors.read(),
    ports.semanticIds.read(),
    ports.mask.read(),
    ports.complete.read(),
    ports.approximation.read()
  ]);
  expect(complete, label).toEqual([expected.complete]);
  expect(approximation, label).toEqual([expected.approximation]);
  expect(pixelClasses, label).toEqual(expected.pixelClasses);
  expect(validity, label).toEqual(expected.validity);
  expect(mask, label).toEqual(expected.splats.map(splat => Number(splat !== null)));
  expect(semanticIds, label).toEqual(
    expected.splats.map(splat => (splat ? CLASS.Object : 0xffffffff))
  );
  curve.forEach((value, index) =>
    expectNear(value, expected.curve[index], LOG_TOLERANCE, `${label}, curve word ${index}`)
  );
  range.forEach((value, index) =>
    expectNear(
      value,
      expected.range[index],
      RELATIVE_RANGE_TOLERANCE * expected.range[index],
      `${label}, range ${index}`
    )
  );
  correction.forEach((value, index) =>
    expectNear(
      value,
      expected.correction[index],
      CORRECTION_TOLERANCE,
      `${label}, correction ${index}`
    )
  );

  for (const [row, splat] of expected.splats.entries()) {
    const quaternion = rotations.slice(4 * row, 4 * row + 4) as [number, number, number, number];
    const rgba = colors.slice(4 * row, 4 * row + 4);
    const position = positions.slice(3 * row, 3 * row + 3);
    const scale = scales.slice(3 * row, 3 * row + 3);
    const sample = `${label}, splat ${row}`;
    if (!splat) {
      expect(quaternion, sample).toEqual([1, 0, 0, 0]);
      expect(rgba, sample).toEqual([0, 0, 0, 0]);
      expect(position, sample).toEqual([0, 0, 0]);
      expect(scale, sample).toEqual([0, 0, 0]);
      expect(opacities[row], sample).toBe(0);
      continue;
    }
    expectNear(Math.hypot(...quaternion), 1, AXIS_TOLERANCE, `${sample}, unit quaternion`);
    const matrix = getSplatRotationMatrixValues(quaternion);
    for (let axis = 0; axis < 3; axis++) {
      const delta = splat.position[axis] - input.settings.eye[axis];
      expectNear(
        position[axis],
        splat.position[axis],
        1e-4 + RELATIVE_RANGE_TOLERANCE * Math.abs(delta),
        `${sample}, position ${axis}`
      );
      expectNear(
        scale[axis],
        splat.scales[axis],
        RELATIVE_RANGE_TOLERANCE * splat.scales[axis],
        `${sample}, scale ${axis}`
      );
      for (let component = 0; component < 3; component++) {
        expectNear(
          matrix[3 * component + axis],
          splat.axes[axis][component],
          AXIS_TOLERANCE,
          `${sample}, axis ${axis}, component ${component}`
        );
      }
    }
    rgba.forEach((value, channel) =>
      expectNear(value, splat.color[channel], 1e-6, `${sample}, RGBA ${channel}`)
    );
    expectNear(opacities[row], splat.opacity, 1e-6, `${sample}, opacity`);
  }
}

it('fits a power law, corrects the full image and matches Rigi split and ENU lift on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeDepthTerrainAnchorFixture();
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    await expectMatches(ports, input, 'power law with a foreground outlier');
    const initialRange = await ports.range.read();
    const initialClasses = await ports.pixelClasses.read();
    expect(initialClasses[input.width + 3]).toBe(CLASS.Object);
    expect(initialRange[input.width + 3]).toBeLessThan(18);
    expect((await ports.correction.read())[input.width + 3]).toBeGreaterThan(1.01);

    const guarded = {...input, settings: {...input.settings, edgeRatio: 1.5}};
    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues(guarded.settings),
      BUFFER_OFFSET
    );
    await fixture.run();
    await expectMatches(ports, guarded, 'depth edge rejection');

    const noSupport = {...guarded, settings: {...guarded.settings, minimumCorrectionWeight: 1}};
    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues(noSupport.settings),
      BUFFER_OFFSET
    );
    await fixture.run();
    await expectMatches(ports, noSupport, 'residual support threshold');

    const noFit = {...input, settings: {...input.settings, minimumTerrainRange: 140}};
    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues(noFit.settings),
      BUFFER_OFFSET
    );
    await fixture.run();
    await expectMatches(ports, noFit, 'DEM-only fallback');

    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues(input.settings),
      BUFFER_OFFSET
    );
    ports.terrainComplete.buffer.write(Uint32Array.of(0), BUFFER_OFFSET);
    await fixture.run();
    await expectMatches(ports, {...input, terrainComplete: false}, 'incomplete ray casting');

    ports.terrainComplete.buffer.write(Uint32Array.of(1), BUFFER_OFFSET);
    const malformedParameters = getGPUDepthTerrainAnchorParameterValues(input.settings);
    malformedParameters[0] = NaN;
    ports.parameters.buffer.write(malformedParameters, BUFFER_OFFSET);
    await fixture.run();
    await expectMatches(ports, {...input, modelComplete: false}, 'malformed packed camera');
  } finally {
    fixture.destroy();
  }
});

it('uses one knot as a constant ratio, then clamps contradictory medians across sparse bins', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const defaults = makeDepthTerrainAnchorFixture();
  const input: AnchorReferenceInput = {
    ...defaults,
    width: 5,
    height: 1,
    stride: 1,
    correctionRadius: 0,
    settings: {
      ...defaults.settings,
      minimumBinSamples: 1,
      intrinsics: [1, 0, 0.5, 0, 1, 0.5, 0, 0, 1]
    },
    predictedDepth: Float32Array.of(2, 2 / Math.SQRT2, 4 / Math.sqrt(5), 16 / Math.sqrt(10), NaN),
    modelValidity: Uint32Array.of(1, 1, 1, 1, 0),
    terrainRange: Float32Array.of(10, 10, Infinity, Infinity, Infinity),
    skyMask: undefined,
    objectMask: undefined,
    normals: undefined,
    colors: undefined
  };
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    await expectMatches(ports, input, 'single-knot extrapolation');
    expectNear((await ports.range.read())[2], 20, 0.2, 'constant-ratio tail');
    expect((await ports.pixelClasses.read())[4]).toBe(CLASS.Sky);

    const nonMonotone = {...input, terrainRange: Float32Array.of(10, 10, 70, 30, Infinity)};
    ports.terrain.buffer.write(nonMonotone.terrainRange, BUFFER_OFFSET);
    await fixture.run();
    await expectMatches(ports, nonMonotone, 'monotone prefix after replay');
    const curve = await ports.curve.read();
    const fittedTerrain = curve.filter((value, index) => index % 2 === 1 && Number.isFinite(value));
    expect(fittedTerrain).toHaveLength(3);
    expect(fittedTerrain[2]).toBe(fittedTerrain[1]);

    ports.modelComplete.buffer.write(Uint32Array.of(0), BUFFER_OFFSET);
    await fixture.run();
    await expectMatches(
      ports,
      {...nonMonotone, modelComplete: false},
      'incomplete monocular geometry'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves a two-meter foreground object and clears its knot and splat when the live threshold rises', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    6,
    1,
    [100, 2, 30, 100, 100, 100],
    [800, 10, 10, 800, 800, 800]
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    const initial = await ports.range.read();
    expectNear(initial[1], 2, 2e-5, 'untapered metric range below 15 m');
    expectNear(initial[2], 30 * 8 ** (Math.log(2) / Math.log(100 / 15)), 0.4, 'partial near taper');
    expect((await ports.pixelClasses.read())[1]).toBe(CLASS.Object);
    expect(await ports.mask.read()).toEqual([0, 1, 0, 0, 0, 0]);
    expect(await ports.complete.read()).toEqual([1]);
    expect((await ports.curve.read()).filter(Number.isFinite)).toHaveLength(2);

    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues({
        ...input.settings,
        minimumBinSamples: 5
      }),
      BUFFER_OFFSET
    );
    await fixture.run();
    expect((await ports.curve.read()).every(Number.isNaN)).toBe(true);
    expect(await ports.complete.read()).toEqual([0]);
    expect(await ports.approximation.read()).toEqual([0]);
    expect(await ports.mask.read()).toEqual([0, 0, 0, 0, 0, 0]);
    expect((await ports.range.read())[1]).toBe(10);
    expect((await ports.pixelClasses.read())[1]).toBe(CLASS.Terrain);
  } finally {
    fixture.destroy();
  }
});

it('recovers a clustered cubic range curve with quantile bins across pixel workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const count = 64 * 64;
  const binCount = 32;
  const rayAtRank = (rank: number) => 10 + rank / (count - 1);
  // This permutation spreads each bin's samples across radix and histogram workgroups.
  const rays = Array.from({length: count}, (_, pixel) => rayAtRank((509 * pixel) % count));
  const input = makeAnchorReviewInput(
    64,
    64,
    rays,
    rays.map(ray => 20 * (ray / 10) ** 3),
    {binCount}
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    const knots = await ports.curve.read();
    expect(await ports.complete.read()).toEqual([1]);
    // Linear empirical cuts have ceil((4096 - 1) * j / 32) = 128 * j for each interior j.
    // The cubic is increasing, so the same two central ranks give both independent medians.
    for (let bin = 0; bin < binCount; bin++) {
      const first = Math.log(rayAtRank(bin * 128 + 63));
      const second = Math.log(rayAtRank(bin * 128 + 64));
      const expectedLogRay = (first + second) / 2;
      const expectedLogRange = Math.log(20) + 3 * (expectedLogRay - Math.log(10));
      expectNear(knots[2 * bin], expectedLogRay, 1.6e-5, `quantile bin ${bin}, model median`);
      expectNear(knots[2 * bin + 1], expectedLogRange, 0.0105, `quantile bin ${bin}, DEM median`);
    }
    expect(Math.exp(knots[63] - knots[1])).toBeGreaterThan(1.29);
  } finally {
    fixture.destroy();
  }
});

it('uses both terrain residual patches by default and supports opt-in residual rejection on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    16,
    8,
    new Array<number>(128).fill(60),
    Array.from({length: 128}, (_, pixel) => (pixel % 16 < 8 ? 70 : 130)),
    {correctionRadius: 2}
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    const corrected = await ports.range.read();
    expectNear(corrected[51], 70, 2e-4, 'interior of the near patch');
    expectNear(corrected[60], 130, 2e-4, 'interior of the far patch');
    const correction = await ports.correction.read();
    expect(correction[51]).toBeLessThan(0.8);
    expect(correction[60]).toBeGreaterThan(1.3);

    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues({
        ...input.settings,
        maximumCorrectionLogResidual: Math.log(1.25)
      }),
      BUFFER_OFFSET
    );
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    const rejected = await ports.range.read();
    expectNear(rejected[51], Math.sqrt(70 * 130), 1.1, 'near patch with residual rejection');
    expectNear(rejected[60], Math.sqrt(70 * 130), 1.1, 'far patch with residual rejection');
    expect((await ports.correction.read()).every(value => value === 1)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('interpolates between close knots at the original foreground ray', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeCloseKnotFixture();
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    const [left, near, right, far] = await ports.curve.read();
    expect([left, right]).toEqual([0, 1 / 65536]);
    const fraction = (Math.log(input.predictedDepth[8]) - left) / (right - left);
    const interpolated = Math.exp(near + (far - near) * fraction);
    expect(await ports.complete.read()).toEqual([1]);
    expectNear((await ports.range.read())[8], interpolated, 2, 'foreground range');
    expect((await ports.pixelClasses.read())[8]).toBe(CLASS.Object);
    expect((await ports.mask.read())[8]).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('preserves the exact DEM word at radius zero with no foreground gap or margin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    4,
    1,
    [60, 60, 60, 60],
    [70, 70, 70, 70],
    {binCount: 1},
    {objectMargin: 0, minimumObjectGap: 0}
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect(await ports.range.read()).toEqual([70, 70, 70, 70]);
    expect(await ports.pixelClasses.read()).toEqual(new Array<number>(4).fill(CLASS.Terrain));
    expect(await ports.mask.read()).toEqual([0, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('requires every Gaussian tap at weight one and accepts full support below rounded unit mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const width = 46;
  const height = 21;
  const input = makeAnchorReviewInput(
    width,
    height,
    new Array<number>(width * height).fill(60),
    Array.from({length: width * height}, (_, pixel) => (pixel % width < 23 ? 70 : 130)),
    {binCount: 1, correctionRadius: 9},
    {correctionSigma: 2 ** 30, minimumCorrectionWeight: 1}
  );
  const nearPixel = 10 * width + 10;
  const farPixel = 10 * width + 35;
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    const range = await ports.range.read();
    expectNear(range[nearPixel], 70, 2e-3, 'fully supported near patch');
    expectNear(range[farPixel], 130, 2e-3, 'fully supported far patch');
    expect((await ports.correction.read())[0]).toBe(1);

    // Remove one seed strictly inside the near footprint, leaving the far footprint intact.
    input.terrainRange[nearPixel + 1] = NaN;
    ports.terrain.buffer.write(input.terrainRange, BUFFER_OFFSET);
    await fixture.run();
    expect((await ports.correction.read())[nearPixel]).toBe(1);
    expectNear((await ports.range.read())[farPixel], 130, 2e-3, 'far patch after replay');
  } finally {
    fixture.destroy();
  }
});

it('ignores finite DEM no-data in the fit and preserves model depth for a silhouette', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(5, 1, [30, 30, 30, 30, 30], [500, 500, 500, 500, 500], {
    binCount: 1
  });
  input.terrainValidity = new Uint32Array(5);
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([0]);
    expect(await ports.validity.read()).toEqual([0, 0, 0, 0, 0]);

    ports.terrain.buffer.write(Float32Array.of(70, 70, 70, 70, 500), BUFFER_OFFSET);
    ports.terrainValidity!.buffer.write(Uint32Array.of(1, 1, 1, 1, 0), BUFFER_OFFSET);
    ports.parameters.buffer.write(
      getGPUDepthTerrainAnchorParameterValues({...input.settings, objectMargin: 1}),
      BUFFER_OFFSET
    );
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect(await ports.pixelClasses.read()).toEqual([
      CLASS.Terrain,
      CLASS.Terrain,
      CLASS.Terrain,
      CLASS.Terrain,
      CLASS.Object
    ]);
    expect(await ports.validity.read()).toEqual([1, 1, 1, 1, 1]);
    expect(await ports.mask.read()).toEqual([0, 0, 0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('includes the metric DEM endpoint and excludes the adjacent outside float32 word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(4, 1, [20, 20, 20, 20], [3000, 3000, 3000, 3000], {
    binCount: 1
  });
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect(await ports.range.read()).toEqual([3000, 3000, 3000, 3000]);

    const outside = 3000.000244140625;
    ports.terrain.buffer.write(new Float32Array(4).fill(outside), BUFFER_OFFSET);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([0]);
    expect(await ports.range.read()).toEqual(new Array<number>(4).fill(outside));
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 1
])('keeps a metric range when the factor underflows at radius %i', async correctionRadius => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const small = 2 ** -100;
  const large = 2 ** 100;
  const input = makeAnchorReviewInput(
    7,
    1,
    [10, 10, 10, 10, 10, 10, 10],
    [large, large, large, NaN, NaN, small, NaN],
    {binCount: 1, correctionRadius},
    {minimumTerrainRange: 2 ** -110, maximumTerrainRange: 2 ** 110, objectMargin: 1}
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect((await ports.validity.read())[5]).toBe(1);
    const range = (await ports.range.read())[5];
    if (correctionRadius === 0) expect(range).toBe(small);
    else expectNear(range / small, 1, 5e-5, 'log-domain reconstruction');
    expect((await ports.pixelClasses.read())[5]).toBe(CLASS.Terrain);
    expect((await ports.correction.read())[5]).toBeNaN();
  } finally {
    fixture.destroy();
  }
});

it('keeps a four-meter silhouette when the unscaled right ray overflows float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    5,
    1,
    [4, 4, 4, 4, 4],
    [4, 4, 4, 4, Infinity],
    {binCount: 1},
    {
      intrinsics: [2 ** -126, 0, 0.5, 0, 1, 0.5, 0, 0, 1],
      eye: [0, 0, 0],
      minimumTerrainRange: 1,
      maximumTerrainRange: 16,
      sigmaFraction: 2
    }
  );
  try {
    expect(input.predictedDepth[4]).toBe(2 ** -126);
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect((await ports.pixelClasses.read())[4]).toBe(CLASS.Object);
    expect((await ports.validity.read())[4]).toBe(1);
    expect((await ports.mask.read())[4]).toBe(1);
    expectNear((await ports.range.read())[4], 4, 0.04, 'steep silhouette range');
    const positions = await ports.positions.read();
    expectNear(positions[12], 4, 0.04, 'steep silhouette east');
    expectNear(positions[13] / 2 ** -126, 1, 0.01, 'steep silhouette north');
  } finally {
    fixture.destroy();
  }
});

it('lifts the same anisotropic covariance for unit and large finite normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    5,
    1,
    [40, 40, 40, 40, 40],
    [70, 70, NaN, 70, 70],
    {binCount: 1},
    {intrinsics: [128, 0, 2.5, 0, 128, 0.5, 0, 0, 1]}
  );
  input.normals = new Float32Array(15);
  input.normals[8] = 1;
  try {
    const ports = addAnchor(fixture, input);
    const readCovariance = async () => {
      expect((await ports.mask.read())[2]).toBe(1);
      const [first, second, third] = (await ports.scales.read()).slice(6, 9);
      expect(third).toBeLessThan(second);
      const [scalar, x, y, z] = (await ports.rotations.read()).slice(8, 12);
      return getSplatCovarianceValues([first, second, third], [scalar, x, y, z]);
    };
    await fixture.run();
    const covariance = await readCovariance();
    input.normals[8] = 2 ** 70;
    ports.normals!.buffer.write(input.normals, BUFFER_OFFSET);
    await fixture.run();
    expect(await readCovariance()).toEqual(covariance);
  } finally {
    fixture.destroy();
  }
});

function addTerrainCamera(fixture: Fixture, scene: CameraRangeImageScene) {
  const {settings, grid, values, imageWidth, imageHeight, stride = 1} = scene;
  const pixels = Math.floor(imageWidth / stride) * Math.floor(imageHeight / stride);
  const range = makePort(fixture, 'float32', pixels);
  const complete = makePort(fixture, 'uint32', 1);
  const sky = makePort(fixture, 'uint32', pixels);
  const hitEast = makePort(fixture, 'float32', pixels);
  const hitNorth = makePort(fixture, 'float32', pixels);
  const hitUp = makePort(fixture, 'float32', pixels);
  fixture.graph.add(
    new GPUTerrainCameraRangeImage(fixture.graph, {
      grid,
      imageWidth,
      imageHeight,
      stride,
      elevation: {
        id: 'camera-elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: fixture.view('float32', values).view}
      },
      parameters: fixture.view(
        'float32',
        getGPUTerrainCameraRangeImageParameterValues(settings, grid)
      ).view,
      output: {
        range: range.view,
        zDepth: makePort(fixture, 'float32', pixels).view,
        hitEast: hitEast.view,
        hitNorth: hitNorth.view,
        hitUp: hitUp.view,
        sky: sky.view,
        status: {
          complete: complete.view,
          converged: makePort(fixture, 'uint32', 1).view,
          iterationCount: makePort(fixture, 'uint32', 1).view,
          iterationLimitReached: makePort(fixture, 'uint32', 1).view,
          unresolvedCount: makePort(fixture, 'uint32', 1).view
        }
      }
    })
  );
  return {range, sky, complete, hitEast, hitNorth, hitUp};
}

it('accepts the certified zero-range hit directly from the inside-terrain camera producer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {range, sky, complete} = addTerrainCamera(fixture, insideTerrain);
    const input = makeAnchorReviewInput(1, 1, [NaN], [NaN], {}, insideTerrain.settings);
    input.terrainValidity = Uint32Array.of(1);
    const ports = addAnchor(fixture, input, {range: range.view, complete: complete.view});
    await fixture.run();
    expect(await complete.read()).toEqual([1]);
    expect(await sky.read()).toEqual([0]);
    expect(await range.read()).toEqual([0]);
    expect(await ports.pixelClasses.read()).toEqual([CLASS.Far]);
    expect(await ports.range.read()).toEqual([0]);
    expect(await ports.validity.read()).toEqual([1]);
    expect(await ports.mask.read()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('lifts on the same off-axis ray as the stride-two terrain producer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene: CameraRangeImageScene = {
    ...insideTerrain,
    imageWidth: 7,
    imageHeight: 5,
    stride: 2,
    settings: {
      ...insideTerrain.settings,
      intrinsics: [10, 2, 3.5, 0, 10, 2.5, 0, 0, 1],
      eye: [4, 4, 10]
    }
  };
  const input = makeAnchorReviewInput(
    3,
    2,
    [10, 10, 10, 10, 10, 10],
    new Array<number>(6).fill(NaN),
    {binCount: 1},
    {
      ...scene.settings,
      intrinsics: [5, 1, 1.5, 0, 5, 1, 0, 0, 1],
      minimumTerrainRange: 2,
      maximumTerrainRange: 30
    }
  );
  input.predictedDepth.fill(10); // Camera z-depth of the flat DEM at every sampled ray.
  input.objectMask = Uint32Array.of(0, 0, 0, 0, 0, 1);
  try {
    const terrain = addTerrainCamera(fixture, scene);
    const ports = addAnchor(fixture, input, {
      range: terrain.range.view,
      complete: terrain.complete.view
    });
    await fixture.run();
    const pixel = 5; // Producer samples (5.5, 3.5), giving (right/down) = (0.18, 0.1).
    const hitEast = (await terrain.hitEast.read())[pixel];
    const hitNorth = (await terrain.hitNorth.read())[pixel];
    const hitUp = (await terrain.hitUp.read())[pixel];
    expectNear(hitEast, 1.8, 1e-4, 'producer east of eye');
    expectNear(hitNorth, -1, 1e-4, 'producer north of eye');
    expectNear(hitUp, -10, 1e-4, 'producer elevation relative to eye');
    expect(await ports.complete.read()).toEqual([1]);
    expect((await ports.mask.read())[pixel]).toBe(1);
    const positions = await ports.positions.read();
    const ratio = (await ports.range.read())[pixel] / (await terrain.range.read())[pixel];
    [hitEast, hitNorth, hitUp].forEach((hit, axis) => {
      const eye = scene.settings.eye[axis];
      expectNear(positions[3 * pixel + axis], eye + ratio * hit, 1e-4, `lift axis ${axis}`);
    });
  } finally {
    fixture.destroy();
  }
});

it('runs 65 bins, radius 65 and stride 17 with an exact multi-tile color mean', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const width = 32;
  const pixelCount = width * width;
  const input = makeAnchorReviewInput(
    width,
    width,
    new Array<number>(pixelCount).fill(10),
    new Array<number>(pixelCount).fill(20),
    {binCount: 65, correctionRadius: 65, stride: 17}
  );
  const center = 8 * width + 8;
  input.objectMask = new Uint32Array(pixelCount);
  input.objectMask[center] = 1;
  input.colors = Uint32Array.from(
    {length: pixelCount},
    (_, pixel) => (pixel % width) | (Math.floor(pixel / width) << 8) | (77 << 16)
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect(await ports.mask.read()).toEqual([1]);
    expectNear((await ports.range.read())[center], 20, 2e-4, 'corrected block center');
    const colors = await ports.colors.read();
    [8 / 255, 8 / 255, 77 / 255, 1].forEach((value, channel) =>
      expectNear(colors[channel], value, 1e-6, `multi-tile color channel ${channel}`)
    );
  } finally {
    fixture.destroy();
  }
});

it('retains a representable sigma when the unscaled fraction times stride would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const input = makeAnchorReviewInput(
    2,
    2,
    [1, 1, 1, 1],
    [1, 1, 1, Infinity],
    {stride: 2, correctionRadius: 1},
    {
      minimumTerrainRange: 0.5,
      maximumTerrainRange: 4,
      minimumBinSamples: 3,
      sigmaFraction: 2 ** 127
    }
  );
  try {
    const ports = addAnchor(fixture, input);
    await fixture.run();
    expect(await ports.complete.read()).toEqual([1]);
    expect(await ports.mask.read()).toEqual([1]);
    expectNear((await ports.range.read())[3], 1, 2e-5, 'optical center range');
    for (const axis of await ports.scales.read()) {
      expectNear(axis / 2 ** 121, 1, 2e-5, 'finite scaled sigma');
    }
  } finally {
    fixture.destroy();
  }
});
