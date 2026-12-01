// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatChangeDetection,
  GPUSplatDepthVariance,
  GPUSplatFrame,
  GPUSplatToDSM,
  getGPUSplatCameraParameterValues,
  getGPUSplatChangeDetectionParameterValues,
  getGPUSplatDepthVarianceParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPU_SPLAT_CHANGE_CLASS_NO_DATA,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
  GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_ALPHA,
  type GPUSplatCamera,
  type GPUSplatOrthographicCamera,
  type GPUSplatDepthVarianceSettings
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import closeDepthOracle from './gpu-splat-depth-variance-oracle.json';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceComposite,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  packSplatTestScene,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TWO_SHEETS_SCENE
} from './reference/splat-test-scenes';

const BITS = GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY;
const ABSOLUTE_TOLERANCE = 2e-5;
const TIGHT_VARIANCE_TOLERANCE = 2e-8;
const CLOSE_DEPTH_RELATIVE_TOLERANCE = 0.005;

type Fixture = ReturnType<typeof makeSpatialFixture>;

function addFrame(
  fixture: Fixture,
  scene: SplatReferenceScene,
  camera: GPUSplatCamera,
  width: number,
  height: number,
  tileSize: number,
  pairCapacity: number,
  lowPassVariance?: number,
  id?: string
) {
  const packed = packSplatTestScene(scene);
  const rowCount = packed.opacities.length;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const positions = fixture.view('float32x3', packed.positions);
  const scales = fixture.view('float32x3', packed.scales);
  const opacities = fixture.view('float32', packed.opacities);
  const rotationWords = fixture.view('float32', packed.rotations);
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
  const gpuScene = {
    positions: positions.view,
    scales: scales.view,
    rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: opacities.view
  };
  const frame = new GPUSplatFrame({
    id,
    scene: gpuScene,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    width,
    height,
    tileSize,
    lowPassVariance,
    output: {
      records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
        .view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(pairCapacity)).view,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame, gpuScene, positions, scales, opacities, rotationWords, cameraParameters};
}

function makeOutputs(fixture: Fixture, pixelCount: number) {
  const floats = () => fixture.view('float32', new Float32Array(pixelCount).fill(Number.NaN));
  const integers = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(0xffffffff));
  const variance = floats();
  const standardDeviation = floats();
  const interval = floats();
  const layerCount = integers(pixelCount);
  const ambiguity = integers(pixelCount);
  const validity = integers(pixelCount);
  const ambiguousCount = integers(1);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  return {
    variance,
    standardDeviation,
    interval,
    layerCount,
    ambiguity,
    validity,
    ambiguousCount,
    candidateOverflow,
    output: {
      variance: variance.view,
      standardDeviation: standardDeviation.view,
      interval: interval.view,
      layerCount: layerCount.view,
      ambiguity: ambiguity.view,
      validity: validity.view,
      status: {ambiguousCount: ambiguousCount.view, candidateOverflow: candidateOverflow.view}
    }
  };
}

async function readOutputs(outputs: ReturnType<typeof makeOutputs>) {
  const [
    variance,
    standardDeviation,
    interval,
    layerCount,
    ambiguity,
    validity,
    ambiguousCount,
    overflow
  ] = await Promise.all([
    readFloats(outputs.variance.buffer),
    readFloats(outputs.standardDeviation.buffer),
    readFloats(outputs.interval.buffer),
    readIntegers(outputs.layerCount.buffer),
    readIntegers(outputs.ambiguity.buffer),
    readIntegers(outputs.validity.buffer),
    readIntegers(outputs.ambiguousCount.buffer),
    readIntegers(outputs.candidateOverflow.buffer, 4)
  ]);
  return {
    variance,
    standardDeviation,
    interval,
    layerCount,
    ambiguity,
    validity,
    ambiguousCount,
    overflow
  };
}

function expectFloat(
  actual: number,
  expected: number,
  context: string,
  tolerance = ABSOLUTE_TOLERANCE
) {
  const details = `${context}: actual ${actual}, expected ${expected}, tolerance ${tolerance}`;
  expect(Number.isFinite(actual), details).toBe(true);
  expect(Math.abs(actual - expected), details).toBeLessThanOrEqual(tolerance);
}

function getExpectedPixel(composite: SplatReferenceComposite, packedSettings: Float32Array) {
  const [
    ,
    minimumOpacity,
    layerGap,
    layerMinimumWeight,
    floaterMaximumWeight,
    surfaceMinimumWeight,
    maximumStandardDeviation,
    maximumRelativeStandardDeviation
  ] = packedSettings;
  const {contributions, opacity} = composite;
  const positive = contributions.filter(row => row.weight > 0);
  const weight = positive.reduce((sum, row) => sum + row.weight, 0);
  const mean = weight ? positive.reduce((sum, row) => sum + row.weight * row.depth, 0) / weight : 0;
  const variance = weight
    ? positive.reduce((sum, row) => sum + row.weight * (row.depth - mean) ** 2, 0) / weight
    : 0;
  let accumulatedOpacity = 0;
  let lowerDepth: number | undefined;
  let interval = 0;
  for (const row of positive) {
    accumulatedOpacity += row.weight;
    if (lowerDepth === undefined && accumulatedOpacity >= 0.16 * opacity) lowerDepth = row.depth;
    if (lowerDepth !== undefined && accumulatedOpacity >= 0.84 * opacity) {
      interval = row.depth - lowerDepth;
      break;
    }
  }

  const layerWeights: number[] = [];
  let previousLayerDepth: number | undefined;
  for (const row of contributions.filter(row => row.weight >= layerMinimumWeight)) {
    if (previousLayerDepth === undefined || Math.abs(row.depth - previousLayerDepth) > layerGap) {
      layerWeights.push(0);
    }
    layerWeights[layerWeights.length - 1] += row.weight;
    previousLayerDepth = row.depth;
  }
  const cutoff =
    minimumOpacity === Math.fround(GPU_SPLAT_MAXIMUM_ALPHA)
      ? GPU_SPLAT_MAXIMUM_ALPHA
      : minimumOpacity;
  const validity = Number(weight > 0 && cutoff < 1 && opacity >= cutoff);
  const standardDeviation = Math.sqrt(variance);
  let ambiguity = validity ? 0 : BITS.LOW_OPACITY;
  if (layerWeights.length >= 2 && layerWeights[0] < floaterMaximumWeight * weight) {
    ambiguity |= BITS.FLOATER;
  }
  if (layerWeights.filter(layerWeight => layerWeight > surfaceMinimumWeight * weight).length >= 2) {
    ambiguity |= BITS.MULTIPLE_SURFACES;
  }
  if (
    weight > 0 &&
    (standardDeviation > maximumStandardDeviation ||
      standardDeviation > maximumRelativeStandardDeviation * Math.abs(mean))
  ) {
    ambiguity |= BITS.HIGH_DISPERSION;
  }
  return {
    variance: validity ? variance : 0,
    standardDeviation: validity ? standardDeviation : 0,
    interval: validity ? interval : 0,
    layerCount: validity ? layerWeights.length : 0,
    ambiguity,
    validity
  };
}

async function expectReferenceImage(
  outputs: ReturnType<typeof makeOutputs>,
  scene: SplatReferenceScene,
  camera: GPUSplatCamera,
  settings: GPUSplatDepthVarianceSettings,
  width: number,
  height: number,
  tileSize: number,
  label: string
) {
  const packedSettings = getGPUSplatDepthVarianceParameterValues(settings);
  const reference = computeSplatFrameOnCPU(scene, camera, {width, height, tileSize});
  const expected = compositeSplatImageOnCPU(reference, {minimumAlpha: packedSettings[0]}).map(
    composite => getExpectedPixel(composite, packedSettings)
  );
  const actual = await readOutputs(outputs);
  for (const [pixel, result] of expected.entries()) {
    for (const field of ['variance', 'standardDeviation', 'interval'] as const) {
      expectFloat(actual[field][pixel], result[field], `${label} pixel ${pixel} ${field}`);
    }
    for (const field of ['layerCount', 'ambiguity', 'validity'] as const) {
      expect(
        actual[field][pixel],
        `${label} pixel ${pixel} ${field}: ${actual[field][pixel]} versus ${result[field]}`
      ).toBe(result[field]);
    }
  }
  expect(actual.ambiguousCount, `${label} ambiguity count, flags ${actual.ambiguity}`).toEqual([
    expected.filter(result => (result.ambiguity & ~BITS.LOW_OPACITY) !== 0).length
  ]);
  expect(actual.overflow, `${label} candidateOverflow`).toEqual([0]);
  return actual;
}

const ORTHOGRAPHIC_CAMERA: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0,
  far: 2000
};

function makeSheets(depths: readonly number[], opacities: readonly number[]): SplatReferenceScene {
  return {
    positions: new Float32Array(depths.flatMap(depth => [0, 0, depth])),
    scales: new Float32Array(depths.flatMap(() => [0.25, 0.25, 0.125])),
    rotations: new Float32Array(depths.flatMap(() => [1, 0, 0, 0])),
    opacities: new Float32Array(opacities)
  };
}

it('matches float64 on two sheets and recomputes layers, thresholds and flags on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 3;
    const height = 3;
    const tileSize = 2;
    const camera = {
      ...SPLAT_TEST_PERSPECTIVE_CAMERA,
      principalPoint: [1.5, 1.5] as const,
      focalLength: [3, 3] as const
    };
    const scene = SPLAT_TEST_TWO_SHEETS_SCENE;
    const {frame} = addFrame(fixture, scene, camera, width, height, tileSize, 8);
    const outputs = makeOutputs(fixture, width * height);
    const settings = fixture.view('float32', getGPUSplatDepthVarianceParameterValues(), 12);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: settings.view,
        output: outputs.output
      })
    );

    await fixture.run();
    const initial = await expectReferenceImage(
      outputs,
      scene,
      camera,
      {},
      width,
      height,
      tileSize,
      'default'
    );
    // Raw opacity weights would use 0.9 for the back sheet, whose blending weight is 0.6 * 0.9 = 0.54.
    // Fractions 0.4255 and 0.5745 both exceed 0.2. Only the latter exceeds 0.5.
    const mean = (0.4 * 2 + 0.54 * 5) / 0.94;
    const expectedVariance = (0.4 * (2 - mean) ** 2 + 0.54 * (5 - mean) ** 2) / 0.94;
    const center = 4;
    expectFloat(initial.variance[center], expectedVariance, 'blend-weighted center variance');
    expectFloat(
      initial.standardDeviation[center],
      Math.sqrt(expectedVariance),
      'center standard deviation'
    );
    expectFloat(initial.interval[center], 3, 'center opacity interval');
    expect(initial.layerCount[center], 'gap of 3 exceeds default layer gap').toBe(2);
    expect(initial.ambiguity[center], 'two layers above the default weight threshold').toBe(
      BITS.MULTIPLE_SURFACES
    );

    for (const [thresholds, expectedLayers, expectedFlags] of [
      [{layerGap: 3}, 1, 0],
      [{layerGap: 4}, 1, 0],
      [{layerGap: 2, surfaceMinimumWeight: 0.5}, 2, 0],
      [{layerGap: 2, layerMinimumWeight: 0.5}, 1, 0],
      [{layerGap: 4, maximumStandardDeviation: 1}, 1, BITS.HIGH_DISPERSION],
      [{layerGap: 4, maximumRelativeStandardDeviation: 0.3}, 1, BITS.HIGH_DISPERSION],
      [{layerGap: 4, minimumOpacity: 1}, 0, BITS.LOW_OPACITY],
      [
        {minimumOpacity: 1, maximumStandardDeviation: 0},
        0,
        BITS.LOW_OPACITY | BITS.MULTIPLE_SURFACES | BITS.HIGH_DISPERSION
      ],
      [{minimumAlpha: 1}, 0, BITS.LOW_OPACITY]
    ] as const) {
      const label = JSON.stringify(thresholds);
      settings.buffer.write(getGPUSplatDepthVarianceParameterValues(thresholds), 12);
      await fixture.run();
      const actual = await expectReferenceImage(
        outputs,
        scene,
        camera,
        thresholds,
        width,
        height,
        tileSize,
        label
      );
      expect(actual.layerCount[center], label).toBe(expectedLayers);
      expect(actual.ambiguity[center], label).toBe(expectedFlags);
    }
  } finally {
    fixture.destroy();
  }
});

it('resolves one sheet, a floater, relative quantiles and close depths at a large offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const oneSheet = makeSheets([2, 5, 11], [0.8, 0, 0]);
    const {frame, positions, opacities} = addFrame(
      fixture,
      oneSheet,
      ORTHOGRAPHIC_CAMERA,
      1,
      1,
      1,
      3
    );
    const outputs = makeOutputs(fixture, 1);
    fixture.graph.add(new GPUSplatDepthVariance({frame: frame.port, output: outputs.output}));
    await fixture.run();
    const single = await expectReferenceImage(
      outputs,
      oneSheet,
      ORTHOGRAPHIC_CAMERA,
      {},
      1,
      1,
      1,
      'one sheet'
    );
    expect(single, 'one sheet has no dispersion or ambiguity').toEqual({
      variance: [0],
      standardDeviation: [0],
      interval: [0],
      layerCount: [1],
      ambiguity: [0],
      validity: [1],
      ambiguousCount: [0],
      overflow: [0]
    });

    const floater = makeSheets([2, 5, 11], [0.05, 1, 0]);
    opacities.buffer.write(new Float32Array(floater.opacities));
    await fixture.run();
    const faint = await expectReferenceImage(
      outputs,
      floater,
      ORTHOGRAPHIC_CAMERA,
      {},
      1,
      1,
      1,
      'floater'
    );
    // The front contributes 0.05 / (0.05 + 0.95 * 0.99) < 0.1 and < 0.2.
    expect(faint.ambiguity, 'thin front, only one strong layer').toEqual([BITS.FLOATER]);
    expect(faint.layerCount, 'the faint front still crosses the per-row weight cutoff').toEqual([
      2
    ]);

    const threeSheets = makeSheets([2, 5, 11], [0.12, 0.45, 0.6]);
    opacities.buffer.write(new Float32Array(threeSheets.opacities));
    await fixture.run();
    const quantiles = await expectReferenceImage(
      outputs,
      threeSheets,
      ORTHOGRAPHIC_CAMERA,
      {},
      1,
      1,
      1,
      'three sheets'
    );
    // Cumulative opacities 0.12, 0.516, 0.8064 bracket 0.129024 and 0.677376.
    // Fixed 16% and 84% of fully opaque would never reach the upper threshold.
    expectFloat(quantiles.interval[0], 11 - 5, 'd16 at 5 and d84 at 11');

    const mergedLayer = makeSheets([2, 2.125, 5], [0.125, 0.125, 0.75]);
    positions.buffer.write(new Float32Array(mergedLayer.positions));
    opacities.buffer.write(new Float32Array(mergedLayer.opacities));
    await fixture.run();
    const merged = await expectReferenceImage(
      outputs,
      mergedLayer,
      ORTHOGRAPHIC_CAMERA,
      {},
      1,
      1,
      1,
      'two weak rows form a strong layer'
    );
    // The front weights 0.125 and 0.109375 each fall below 0.2 * 0.80859375 = 0.16171875.
    // Their sum 0.234375 clears it, as does the back weight 0.57421875.
    expect(merged.layerCount, 'the two front rows are within the 0.25 layer gap').toEqual([2]);
    expect(merged.ambiguity, 'both layer sums exceed the threshold').toEqual([
      BITS.MULTIPLE_SURFACES
    ]);
    expect(merged.ambiguousCount, 'the multiple-surfaces bit contributes one pixel').toEqual([1]);

    const close = makeSheets(closeDepthOracle.depths, closeDepthOracle.opacities);
    positions.buffer.write(new Float32Array(close.positions));
    opacities.buffer.write(new Float32Array(close.opacities));
    await fixture.run();
    const precise = await expectReferenceImage(
      outputs,
      close,
      ORTHOGRAPHIC_CAMERA,
      {},
      1,
      1,
      1,
      'close depths'
    );
    // A naive sum(w * d^2) / W - mean^2 loses this ~2.4e-5 variance when subtracting values near 1e6.
    const expectedVariance = (0.4 * 0.54 * 0.01 ** 2) / 0.94 ** 2;
    expectFloat(
      precise.variance[0],
      expectedVariance,
      '0.5% relative variance at depth 1000',
      expectedVariance * CLOSE_DEPTH_RELATIVE_TOLERANCE
    );
    expectFloat(
      precise.variance[0],
      closeDepthOracle.variance,
      'variance using float32 record depths',
      TIGHT_VARIANCE_TOLERANCE
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves small opacity prefixes and includes a zero-weight row at a zero layer cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = ORTHOGRAPHIC_CAMERA;
    const borderline = makeSheets([2, 5], [0.02, 0.10714277]);
    const {frame, opacities} = addFrame(fixture, borderline, camera, 1, 1, 1, 2);
    const outputs = makeOutputs(fixture, 1);
    const parameters = fixture.view('float32', getGPUSplatDepthVarianceParameterValues());
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: parameters.view,
        output: outputs.output
      })
    );
    await fixture.run();
    const nearThreshold = await expectReferenceImage(
      outputs,
      borderline,
      camera,
      {},
      1,
      1,
      1,
      '16% crossing near the front opacity'
    );
    // 1 - T rounds the first prefix to 0.019999981, below the actual 16% target near 0.019999986.
    expectFloat(nearThreshold.interval[0], 3, 'the 0.02 front alpha crosses 16%');

    const roundedTie = makeSheets([2, 5], [11 / 1024, 0.057008884847164154]);
    opacities.buffer.write(new Float32Array(roundedTie.opacities));
    await fixture.run();
    // The exact 16% target is 0.010742187554715201, above the first weight 11/1024.
    // A single float32 target rounds down to a tie and selects depth 2 incorrectly.
    expect(await readFloats(outputs.interval.buffer)).toEqual([0]);

    const tiny = makeSheets([2, 5], [2 ** -27, 2 ** -27]);
    const tinySettings = {minimumAlpha: 0, minimumOpacity: 0};
    opacities.buffer.write(new Float32Array(tiny.opacities));
    parameters.buffer.write(getGPUSplatDepthVarianceParameterValues(tinySettings));
    await fixture.run();
    const tinyPrefixes = await expectReferenceImage(
      outputs,
      tiny,
      camera,
      tinySettings,
      1,
      1,
      1,
      'two opacities below float32 transmittance spacing'
    );
    expectFloat(
      tinyPrefixes.interval[0],
      3,
      'equal tiny weights cross 16% and 84% at different depths'
    );

    const zeroFront = makeSheets([2, 5], [0, 0.8]);
    const zeroSettings = {minimumAlpha: 0, layerMinimumWeight: 0};
    opacities.buffer.write(new Float32Array(zeroFront.opacities));
    parameters.buffer.write(getGPUSplatDepthVarianceParameterValues(zeroSettings));
    await fixture.run();
    const zeroWeight = await expectReferenceImage(
      outputs,
      zeroFront,
      camera,
      zeroSettings,
      1,
      1,
      1,
      'zero-weight front layer'
    );
    expect(
      zeroWeight.layerCount,
      'the accepted zero-weight row counts at an inclusive zero threshold'
    ).toEqual([2]);
    expect(zeroWeight.ambiguity, 'the first layer holds zero of the total weight').toEqual([
      BITS.FLOATER
    ]);
    expect(zeroWeight.ambiguousCount, 'the floater bit contributes one pixel').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('compares validity before rounding the shared walk opacity and requires positive weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, opacities} = addFrame(
      fixture,
      makeSheets([2, 5], [0.75, 0.75 - 2 ** -24]),
      ORTHOGRAPHIC_CAMERA,
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    const parameters = fixture.view(
      'float32',
      getGPUSplatDepthVarianceParameterValues({minimumOpacity: 0.9375})
    );
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: parameters.view,
        output: output.output
      })
    );
    for (const [alphas, minimumOpacity, valid, expectedInterval] of [
      [[0.75, 0.75 - 2 ** -24], 0.9375, 0, 0],
      [[0.75, 0.75], 0.9375, 1, 3],
      [[0.6, 0.6], 0.8400000333786011, 0, 0],
      [[0, 0], 0, 0, 0],
      [[0, 0.75], 0, 1, 0]
    ] as const) {
      opacities.buffer.write(Float32Array.from(alphas));
      parameters.buffer.write(
        getGPUSplatDepthVarianceParameterValues({minimumAlpha: 0, minimumOpacity})
      );
      await fixture.run();
      const actual = await readOutputs(output);
      const label = `alphas ${alphas}, threshold ${minimumOpacity}`;
      expect(actual.validity, label).toEqual([valid]);
      expect(actual.ambiguity[0] & BITS.LOW_OPACITY, label).toBe(valid ? 0 : BITS.LOW_OPACITY);
      expect(actual.interval, label).toEqual([expectedInterval]);
      if (!valid) {
        expect(actual.layerCount, label).toEqual([0]);
        expect(actual.variance, label).toEqual([0]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('matches the float64 oracle at the packed opacity cap and at unreachable one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSheets([2], [1]);
    const camera = ORTHOGRAPHIC_CAMERA;
    const {frame} = addFrame(fixture, scene, camera, 1, 1, 1, 1);
    const outputs = makeOutputs(fixture, 1);
    const parameters = fixture.view('float32', getGPUSplatDepthVarianceParameterValues());
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: parameters.view,
        output: outputs.output
      })
    );
    for (const [minimumOpacity, expectedValidity] of [
      [Math.fround(0.99), 1],
      [1, 0]
    ]) {
      const settings = {minimumOpacity};
      parameters.buffer.write(getGPUSplatDepthVarianceParameterValues(settings));
      await fixture.run();
      const actual = await expectReferenceImage(
        outputs,
        scene,
        camera,
        settings,
        1,
        1,
        1,
        `opacity cutoff ${minimumOpacity}`
      );
      expect(actual.validity).toEqual([expectedValidity]);
    }
  } finally {
    fixture.destroy();
  }
});

it('compares both weight words at an inclusive layer cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSheets([2, 5], [0.3, 0.4]);
    const camera = ORTHOGRAPHIC_CAMERA;
    const {frame, opacities} = addFrame(fixture, scene, camera, 1, 1, 1, 2);
    const outputs = makeOutputs(fixture, 1);
    const parameters = fixture.view(
      'float32',
      getGPUSplatDepthVarianceParameterValues({
        layerMinimumWeight: 0.28
      })
    );
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: parameters.view,
        output: outputs.output
      })
    );
    await fixture.run();
    // (1 - float32(.3)) * float32(.4) is below float32(.28), though its high word ties.
    const below = await expectReferenceImage(
      outputs,
      scene,
      camera,
      {layerMinimumWeight: 0.28},
      1,
      1,
      1,
      'weight below tied high word'
    );
    expect(below.layerCount).toEqual([1]);
    expect(below.ambiguity).toEqual([0]);

    opacities.buffer.write(Float32Array.of(0.5, 0.5));
    parameters.buffer.write(getGPUSplatDepthVarianceParameterValues({layerMinimumWeight: 0.25}));
    await fixture.run();
    const tie = await readOutputs(outputs);
    expect(tie.layerCount).toEqual([2]);
    expect(tie.ambiguity).toEqual([BITS.MULTIPLE_SURFACES]);
  } finally {
    fixture.destroy();
  }
});

it('uses the floor decision of the precise walk, including a low-word crossing at the cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, opacities} = addFrame(
      fixture,
      makeSheets([2, 2, 2, 2], [1, 1, 2 ** -26, 0.5]),
      ORTHOGRAPHIC_CAMERA,
      1,
      1,
      1,
      4
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        maximumTileSplats: 3,
        minimumAlpha: 0,
        output: output.output
      })
    );
    for (const [thirdAlpha, flags, ambiguousCount] of [
      [2 ** -26, 0, 0],
      [0, BITS.TRUNCATED, 1]
    ]) {
      opacities.buffer.write(Float32Array.of(1, 1, thirdAlpha, 0.5));
      await fixture.run();
      const actual = await readOutputs(output);
      expect(actual.ambiguity, `third alpha ${thirdAlpha}`).toEqual([flags]);
      expect(actual.ambiguousCount, `third alpha ${thirdAlpha}`).toEqual([ambiguousCount]);
      expect(actual.overflow).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the magnitude of signed orthographic mean depth, including at zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {...ORTHOGRAPHIC_CAMERA, near: -3, far: 1};
    const {frame, positions, opacities, cameraParameters} = addFrame(
      fixture,
      makeSheets([-2, 0], [0.8, 0]),
      camera,
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(new GPUSplatDepthVariance({frame: frame.port, output: output.output}));
    for (const [depth, alpha, far] of [
      [-2, 0.8, 1],
      [-2, 1, 1],
      [2, 0.8, 3]
    ]) {
      positions.buffer.write(Float32Array.of(0, 0, depth, 0, 0, 0));
      opacities.buffer.write(Float32Array.of(alpha, 0));
      cameraParameters.buffer.write(getGPUSplatCameraParameterValues({...camera, far}));
      await fixture.run();
      const actual = await readOutputs(output);
      expect(actual.validity, `depth ${depth}, alpha ${alpha}`).toEqual([1]);
      expect(actual.standardDeviation).toEqual([0]);
      expect(actual.variance).toEqual([0]);
      expect(actual.ambiguity).toEqual([0]);
      expect(actual.ambiguousCount).toEqual([0]);
    }
    // Weights 0.25 and 0.375 give mean zero exactly at depths -3/32 and 2/32.
    positions.buffer.write(Float32Array.of(0, 0, -3 / 32, 0, 0, 2 / 32));
    opacities.buffer.write(Float32Array.of(0.25, 0.5));
    await fixture.run();
    const zeroMean = await readOutputs(output);
    expectFloat(zeroMean.standardDeviation[0], Math.sqrt(6) / 32, 'zero mean');
    expect(zeroMean.ambiguity).toEqual([BITS.HIGH_DISPERSION]);
    expect(zeroMean.ambiguousCount).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('reports tile overflow without counting a pixel that reached the transmittance floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = ORTHOGRAPHIC_CAMERA;
    const opaque = makeSheets([2, 2, 2, 2, 2], [1, 1, 1, 1, 1]);
    const {frame} = addFrame(fixture, opaque, camera, 1, 1, 1, 5);
    const outputs = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({frame: frame.port, maximumTileSplats: 4, output: outputs.output})
    );
    await fixture.run();
    const actual = await readOutputs(outputs);
    // Three capped alphas give T = 0.01^3 = 1e-6. The fourth slot is never needed.
    expect(actual.ambiguity, 'the pixel finished before it reached the cap').toEqual([0]);
    expect(actual.ambiguousCount, 'completed pixels are excluded from the ambiguity count').toEqual(
      [0]
    );
    expect(actual.overflow, 'the tile still lists five rows for a cap of four').toEqual([1]);
    expect(actual.validity, 'the completed walk reaches valid opacity').toEqual([1]);
    expect(actual.layerCount, 'the opaque sheets have a single common depth').toEqual([1]);
    expectFloat(actual.interval[0], 0, 'the opaque sheets have the same depth');
  } finally {
    fixture.destroy();
  }
});

it('distinguishes frame and tile overflow and clears both statuses and invalid raster cells on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSheets([2, 3, 5], [0.7, 0.65, 0.8]);
    const camera = ORTHOGRAPHIC_CAMERA;
    const {frame, cameraParameters} = addFrame(fixture, scene, camera, 1, 1, 1, 2);
    const outputs = makeOutputs(fixture, 1);
    const frameLoss = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        layerGap: 10,
        maximumTileSplats: 1,
        output: outputs.output
      })
    );
    const {variance, validity, status} = frameLoss.output;
    fixture.graph.add(
      new GPUSplatDepthVariance({
        id: 'variance-frame-loss',
        frame: frame.port,
        layerGap: 10,
        maximumStandardDeviation: 0,
        maximumTileSplats: 2,
        output: {variance, validity, status}
      })
    );

    for (const [
      near,
      expectedFrameLoss,
      expectedTileLoss,
      expectedFlags,
      expectedValidity,
      expectedDispersionCount
    ] of [
      [0, 1, 1, BITS.TRUNCATED, 1, 1],
      [2.5, 0, 1, BITS.TRUNCATED, 1, 1],
      [4, 0, 0, 0, 1, 0],
      [6, 0, 0, BITS.LOW_OPACITY, 0, 0]
    ]) {
      const label = `near plane ${near}`;
      cameraParameters.buffer.write(getGPUSplatCameraParameterValues({...camera, near}));
      await fixture.run();
      const actual = await readOutputs(outputs);
      expect(actual.overflow, `${label}: frame and tile loss`).toEqual([expectedTileLoss]);
      expect(
        await readIntegers(frameLoss.candidateOverflow.buffer, 4),
        `${label}: frame loss only`
      ).toEqual([expectedFrameLoss]);
      expect(actual.ambiguity, `${label}: the pixel flags tile loss only`).toEqual([expectedFlags]);
      expect(actual.validity, `${label}: valid opacity`).toEqual([expectedValidity]);
      expect(actual.ambiguousCount, `${label}: counts TRUNCATED and excludes LOW_OPACITY`).toEqual([
        Number(expectedFlags === BITS.TRUNCATED)
      ]);
      expect(
        await readIntegers(frameLoss.ambiguousCount.buffer),
        `${label}: status without ambiguity raster`
      ).toEqual([expectedDispersionCount]);
      expectFloat(actual.interval[0], 0, `${label}: at most one contributing depth within the cap`);
      if (expectedValidity === 0) {
        expect(actual.variance, `${label}: variance fill`).toEqual([0]);
        expect(actual.standardDeviation, `${label}: dispersion fill`).toEqual([0]);
        expect(actual.layerCount, `${label}: layer count fill`).toEqual([0]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('pairs tilted ray-maximum variance with the real DSM and change-detection stages', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1},
      {topElevation: 10, bottomElevation: 0}
    );
    const floats = () => fixture.view('float32', new Float32Array(1));
    const integers = () => fixture.view('uint32', new Uint32Array(1));
    const addEpoch = (id: string, elevation: number) => {
      const {frame, gpuScene, positions, scales} = addFrame(
        fixture,
        {
          positions: [0, 0.5, elevation, 0, 0.5, elevation],
          scales: [1, 1, 0.5, 1, 1, 0.5],
          rotations: [2, 0, -1, 0, 2, 0, 1, 0],
          opacities: [0.9, 0.9]
        },
        camera,
        1,
        1,
        1,
        2,
        0,
        `${id}-frame`
      );
      const addSurface = (maximumTileSplats: number) => {
        const surface = floats();
        const validity = integers();
        const heightRange = floats();
        const overflow = integers();
        const status = {validCount: integers().view, candidateOverflow: overflow.view};
        fixture.graph.add(
          new GPUSplatToDSM({
            id: `${id}-dsm-${maximumTileSplats}`,
            frame: frame.port,
            scene: gpuScene,
            splatDepth: 'ray-maximum',
            maximumTileSplats,
            output: {
              elevations: surface.view,
              validity: validity.view,
              heightRange: heightRange.view,
              status
            }
          })
        );
        return {
          surface,
          validity,
          heightRange,
          overflow,
          ports: {
            surface: surface.view,
            validity: validity.view,
            surfaceStatus: status,
            splatDepth: 'ray-maximum' as const
          }
        };
      };
      const rasters = makeOutputs(fixture, 1);
      const variance = new GPUSplatDepthVariance({
        id: `${id}-variance`,
        frame: frame.port,
        scene: gpuScene,
        splatDepth: 'ray-maximum',
        maximumTileSplats: 2,
        output: rasters.output
      });
      fixture.graph.add(variance);
      const dsm = addSurface(2);
      return {rasters, positions, scales, dsm, addSurface, varianceRaster: variance.port};
    };
    const before = addEpoch('before', 5);
    const after = addEpoch('after', 5.125);
    const capped = before.addSurface(1);
    const addComparison = (id: string, beforeSurface: typeof before.dsm) => {
      const difference = floats();
      const levelOfDetection = floats();
      const changeClass = integers();
      const validity = integers();
      const overflow = integers();
      fixture.graph.add(
        new GPUSplatChangeDetection({
          id,
          width: 1,
          height: 1,
          surfaceKind: 'elevation',
          before: {...beforeSurface.ports, varianceRaster: before.varianceRaster},
          after: {...after.dsm.ports, varianceRaster: after.varianceRaster},
          parameters: fixture.view('float32', getGPUSplatChangeDetectionParameterValues()).view,
          output: {
            difference: difference.view,
            levelOfDetection: levelOfDetection.view,
            changeClass: changeClass.view,
            significance: floats().view,
            validity: validity.view,
            status: {
              changedCount: integers().view,
              nonfinitePixelCount: integers().view,
              gainCount: integers().view,
              lossCount: integers().view,
              candidateOverflow: overflow.view
            }
          }
        })
      );
      return {difference, levelOfDetection, changeClass, validity, overflow};
    };
    const {difference, levelOfDetection, changeClass, validity, overflow} = addComparison(
      'complete-dsm-change',
      before.dsm
    );
    const cappedChange = addComparison('capped-dsm-change', capped);
    await fixture.run();

    // sin(theta)=4/5, cos(theta)=3/5. Projected variance x is 13/25.
    // Pzx/Pzz has magnitude 9/13, so the two ray peaks at x=.5 are 9/13 apart.
    const alpha = 0.9 * Math.exp(-25 / 104);
    const backWeight = (1 - alpha) * alpha;
    const expectedVariance = (alpha * backWeight * (9 / 13) ** 2) / (alpha + backWeight) ** 2;
    const ordinary = await Promise.all([before, after].map(({rasters}) => readOutputs(rasters)));
    for (const actual of ordinary) {
      expectFloat(actual.variance[0], expectedVariance, 'variance of distinct ray peaks');
      expectFloat(
        actual.standardDeviation[0],
        Math.sqrt(expectedVariance),
        'ray standard deviation'
      );
      expectFloat(Math.abs(actual.interval[0]), 9 / 13, 'ray interval magnitude');
      expect(actual.validity).toEqual([1]);
    }
    expectFloat((await readFloats(difference.buffer))[0], 0.125, 'change in DSM elevation');
    expectFloat(
      (await readFloats(levelOfDetection.buffer))[0],
      getGPUSplatChangeDetectionParameterValues()[0] * Math.sqrt(2 * expectedVariance),
      'detection level from both matched ray-maximum variances'
    );
    expect(await readIntegers(changeClass.buffer)).toEqual([GPU_SPLAT_CHANGE_CLASS_UNCHANGED]);
    expect(await readIntegers(capped.overflow.buffer)).toEqual([1]);
    expect(ordinary[0].overflow).toEqual([0]);
    expect(await readIntegers(cappedChange.overflow.buffer)).toEqual([1]);

    // Culling only the before back sheet clears independent DSM loss on replay.
    before.positions.buffer.write(Float32Array.of(0, 0.5, 5, 0, 0.5, -5));
    await fixture.run();
    expect(await readIntegers(capped.overflow.buffer)).toEqual([0]);
    expect(await readIntegers(cappedChange.overflow.buffer)).toEqual([0]);
    before.positions.buffer.write(Float32Array.of(0, 0.5, 5, 0, 0.5, 5));

    // DSM resolves the thin ray peaks with scaled slopes. Variance's sampler
    // cannot resolve this metric. Check one missing band first, then both.
    const thinScales = Float32Array.of(1, 1, 2 ** -70, 1, 1, 2 ** -70);
    after.scales.buffer.write(thinScales);
    for (const expectedBeforeValidity of [1, 0]) {
      if (!expectedBeforeValidity) before.scales.buffer.write(thinScales);
      await fixture.run();
      for (const [epoch, expectedValidity] of [
        [before, expectedBeforeValidity],
        [after, 0]
      ] as const) {
        expect(await readIntegers(epoch.dsm.validity.buffer)).toEqual([1]);
        const current = await readOutputs(epoch.rasters);
        expect(current.validity).toEqual([expectedValidity]);
        expect(current.overflow).toEqual([0]);
        if (!expectedValidity) {
          expectFloat(
            (await readFloats(epoch.dsm.heightRange.buffer))[0],
            4 / 3,
            'thin DSM spread'
          );
          expect(current.ambiguity[0] & BITS.NUMERICAL_FAILURE).toBe(BITS.NUMERICAL_FAILURE);
          expect(current.variance).toEqual([0]);
        }
      }
      expect(await readIntegers(changeClass.buffer)).toEqual([GPU_SPLAT_CHANGE_CLASS_NO_DATA]);
      expect(await readIntegers(validity.buffer)).toEqual([0]);
      expect(await readFloats(levelOfDetection.buffer)).toEqual([0]);
      expect(await readIntegers(overflow.buffer)).toEqual([0]);
      const [earlier, later] = await Promise.all(
        [before, after].map(async epoch => (await readFloats(epoch.dsm.surface.buffer))[0])
      );
      expectFloat(
        (await readFloats(difference.buffer))[0],
        later - earlier,
        'retained DSM difference'
      );
      if (!expectedBeforeValidity)
        expectFloat(later - earlier, 0.125, 'change with two thin epochs');
    }
    for (const epoch of [before, after]) {
      epoch.scales.buffer.write(Float32Array.of(1, 1, 0.5, 1, 1, 0.5));
    }
    await fixture.run();
    expect(await Promise.all([before, after].map(({rasters}) => readOutputs(rasters)))).toEqual(
      ordinary
    );
    expect(await readIntegers(changeClass.buffer)).toEqual([GPU_SPLAT_CHANGE_CLASS_UNCHANGED]);
  } finally {
    fixture.destroy();
  }
});

it('groups consecutive visits when opposed 45-degree slopes reorder the sampled depths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {westEdge: 0.5, northEdge: 1, cellSize: 1, width: 1, height: 1},
      {topElevation: 10, bottomElevation: 0}
    );
    const positive = [Math.cos(Math.PI / 8), 0, Math.sin(Math.PI / 8), 0];
    const negative = [Math.cos(Math.PI / 8), 0, -Math.sin(Math.PI / 8), 0];
    const {frame, gpuScene, rotationWords, opacities} = addFrame(
      fixture,
      {
        positions: [0, 0.5, 5, 0, 0.5, 5, 0, 0.5, 5],
        scales: [2, 1, 1, 2, 1, 1, 2, 1, 1],
        rotations: [...positive, ...negative, ...negative],
        opacities: [0.9, 0.9, 0]
      },
      camera,
      1,
      1,
      1,
      3,
      0
    );
    const ray = makeOutputs(fixture, 1);
    const center = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        scene: gpuScene,
        splatDepth: 'ray-maximum',
        output: ray.output
      })
    );
    fixture.graph.add(
      new GPUSplatDepthVariance({
        id: 'center-variance',
        frame: frame.port,
        output: center.output
      })
    );
    // Projected x variance is (4 + 1) / 2. The ray slopes have magnitude (1 - 1/4)/(1 + 1/4).
    const alpha = 0.9 * Math.exp(-0.2);
    const backWeight = (1 - alpha) * alpha;
    for (const [rotations, interval] of [
      [[...positive, ...negative], -1.2],
      [[...negative, ...positive], 1.2]
    ] as const) {
      rotationWords.buffer.write(Float32Array.from([...rotations, ...negative]));
      await fixture.run();
      const actual = await readOutputs(ray);
      expectFloat(
        actual.variance[0],
        (alpha * backWeight * 1.2 ** 2) / (alpha + backWeight) ** 2,
        'variance from both opposed slopes'
      );
      expectFloat(actual.interval[0], interval, 'signed interval follows frame order');
      expect(actual.layerCount).toEqual([2]);
      expect(actual.ambiguity).toEqual([BITS.MULTIPLE_SURFACES]);
      expect((await readOutputs(center)).variance).toEqual([0]);
    }
    // Centre ties follow row order. The third weight (1-alpha)^2*alpha is above 1/255.
    opacities.buffer.write(Float32Array.of(0.9, 0.9, 0.9));
    for (const [rotations, sampledDepths, expectedLayers] of [
      [[...negative, ...positive, ...negative], [4.4, 5.6, 4.4], 3],
      [[...negative, ...negative, ...positive], [4.4, 4.4, 5.6], 2]
    ] as const) {
      rotationWords.buffer.write(Float32Array.from(rotations));
      await fixture.run();
      const actual = await readOutputs(ray);
      expect(actual.validity).toEqual([1]);
      expect(actual.layerCount, `consecutive eligible samples ${sampledDepths}`).toEqual([
        expectedLayers
      ]);
    }
  } finally {
    fixture.destroy();
  }
});

it('pins the orthographic large-offset displacement limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatOrthographicCamera = {
      ...ORTHOGRAPHIC_CAMERA,
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 4096, 0, 0, 1],
      principalPoint: [-4095.5, 0.5],
      far: 20
    };
    const {frame, gpuScene} = addFrame(
      fixture,
      {
        positions: [0, 0, 6, 2 ** -13, 0, 10],
        scales: [1, 1, 1, 1 / 1024, 1, 100],
        rotations: [1, 0, 0, 0, 1, 0, 1 / 1024, 0],
        opacities: [0.4, 0.9]
      },
      camera,
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        scene: gpuScene,
        splatDepth: 'ray-maximum',
        output: output.output
      })
    );
    await fixture.run();
    const actual = await readOutputs(output);
    expect(actual.validity).toEqual([1]);
    expect(actual.overflow).toEqual([0]);
    // The float32 sum rounds 4096 + 2^-13 to 4096, so the sampler uses peak z = 10.
    expectFloat(actual.interval[0], 10 - 6, 'interval at the rounded thin peak');
  } finally {
    fixture.destroy();
  }
});

it('keeps the oblique ray peak when transformed offsets round to equal words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const tilt = 2 ** -25;
    const camera: GPUSplatOrthographicCamera = {
      ...ORTHOGRAPHIC_CAMERA,
      viewMatrix: [1, 0, tilt, 0, 0, 1, 0, 0, -tilt, 0, 1, 0, 1, 0, 1, 1],
      principalPoint: [-0.5, 0.5],
      far: 4
    };
    const {frame, gpuScene} = addFrame(
      fixture,
      {
        positions: [-0.75 * tilt, 0, -0.75, -tilt, 0, 1],
        scales: [1, 1, 1, tilt, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [0.4, 1]
      },
      camera,
      1,
      1,
      1,
      2,
      0.3
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        scene: gpuScene,
        splatDepth: 'ray-maximum',
        output: output.output
      })
    );
    await fixture.run();
    const actual = await readOutputs(output);
    expect(actual.validity).toEqual([1]);
    expect(actual.overflow).toEqual([0]);
    // The front centre lies on the ray at z = 0.25 and crosses 16%. The reviewed
    // thin row crosses 84% at z = 1. The reverted recovery falsely selected z = 0.5.
    expectFloat(actual.interval[0], 1 - 0.25, 'interval includes the oblique thin peak');
  } finally {
    fixture.destroy();
  }
});

it('uses signed perspective range when pairing variance with a range surface', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatCamera = {
      kind: 'perspective',
      viewMatrix: ORTHOGRAPHIC_CAMERA.viewMatrix,
      focalLength: [1, 1],
      principalPoint: [-0.5, 0.5],
      near: 0.5,
      far: 10
    };
    const {frame} = addFrame(
      fixture,
      {
        ...makeSheets([2, 5], [0.4, 0.9]),
        positions: [2, 0, 2, 5, 0, 5]
      },
      camera,
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        depthKind: 'range',
        output: output.output
      })
    );
    await fixture.run();
    const actual = await readOutputs(output);
    // The pixel ray is [1,0,1]. Every sample's range is sqrt(2) times its camera z.
    expectFloat(actual.variance[0], (2 * 0.4 * 0.54 * 9) / 0.94 ** 2, 'range variance');
    expectFloat(actual.interval[0], 3 * Math.SQRT2, 'range interval');
  } finally {
    fixture.destroy();
  }
});

it('publishes a separate numerical-failure bit when finite depths have unrepresentable variance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSheets([0, 2 ** 66], [0.5, 0.5]);
    const {frame, positions} = addFrame(
      fixture,
      scene,
      {...ORTHOGRAPHIC_CAMERA, far: 2 ** 67},
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(new GPUSplatDepthVariance({frame: frame.port, output: output.output}));
    await fixture.run();
    const failed = await readOutputs(output);
    expect(failed.validity).toEqual([0]);
    expect(failed.variance).toEqual([0]);
    expect(failed.interval).toEqual([0]);
    expect(failed.ambiguity[0] & BITS.NUMERICAL_FAILURE).toBe(BITS.NUMERICAL_FAILURE);
    expect(failed.ambiguousCount).toEqual([1]);
    expect(failed.overflow).toEqual([0]);
    positions.buffer.write(Float32Array.of(0, 0, 0, 0, 0, 1));
    await fixture.run();
    const recovered = await readOutputs(output);
    expect(recovered.validity).toEqual([1]);
    expect(recovered.ambiguity[0] & BITS.NUMERICAL_FAILURE).toBe(0);
    expectFloat(recovered.variance[0], 2 / 9, 'finite replay');
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    quaternion: [1, 5, 5, 7],
    scales: [1, 1, 2 ** -14],
    positions: [0.125, 0, 2, 0, 0, 5],
    camera: ORTHOGRAPHIC_CAMERA
  },
  {
    quaternion: [1, 7, 5, 5],
    scales: [2 ** -14, 1, 1],
    positions: [2, 0.125, 0, 5, 0, 0],
    camera: {...ORTHOGRAPHIC_CAMERA, viewMatrix: [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]}
  }
])('matches the frame for the thin-axis rotation $quaternion', async ({
  quaternion,
  scales,
  positions,
  camera
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, gpuScene} = addFrame(
      fixture,
      {
        positions,
        scales: [...scales, 1, 1, 1],
        rotations: [...quaternion, 1, 0, 0, 0],
        opacities: [0.5, 0.5]
      },
      camera,
      1,
      1,
      1,
      2
    );
    const output = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        scene: gpuScene,
        splatDepth: 'ray-maximum',
        output: output.output
      })
    );
    await fixture.run();
    const actual = await readOutputs(output);
    // The thin axis is perpendicular to the ray, and the other two scales are equal.
    // The first Gaussian must peak at z=2 and the centred second one at z=5.
    expectFloat(actual.interval[0], 3, 'thin-axis rotation interval', 2e-6);
    expect(actual.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
