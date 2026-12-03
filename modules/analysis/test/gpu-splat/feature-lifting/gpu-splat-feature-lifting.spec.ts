// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatFeatureLifting,
  getGPUSplatFeatureLiftingParameterValues,
  type GPUSplatFeatureLiftingOutput
} from '../../../src/splat-analysis/feature-lifting/index';
import {GPUSplatFrame} from '../../../src/splat-analysis/operations/gpu-splat-frame';
import {
  getGPUSplatCameraParameterValues,
  type GPUSplatOrthographicCamera
} from '../../../src/splat-analysis/operations/splat-camera';
import {getSplatTileLayout} from '../../../src/splat-analysis/operations/splat-frame-port';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from '../../../src/splat-analysis/operations/splat-limits';
import type {GPUSplatScene} from '../../../src/splat-analysis/operations/splat-scene';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {compositeSplatImageOnCPU, computeSplatFrameOnCPU} from '../reference/splat-reference';
import {packSplatTestScene} from '../reference/splat-test-scenes';
import {
  compositeCappedImageOnCPU,
  computeSplatFeatureLiftingReference
} from './splat-feature-lifting-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type ReferenceResult = ReturnType<typeof computeSplatFeatureLiftingReference>;

const FORWARD_CAMERA: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  principalPoint: [0.5, 0.5],
  pixelSize: [1, 1],
  near: 0.25,
  far: 10
};
const REVERSE_CAMERA: GPUSplatOrthographicCamera = {
  ...FORWARD_CAMERA,
  viewMatrix: [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 5, 1]
};
const ROW_COUNT = 3;
const MINIMUM_ALPHA = 0.01;
// Fixed absolute tolerance for the float32 projection, fixed-point decode and score publication.
const TOLERANCE = 3e-6;

function makeScene(
  fixture: Fixture,
  opacities: readonly number[] = [0.75, 0.5, 0.9],
  scale: readonly [number, number, number] = [1, 1, 1]
) {
  const packed = packSplatTestScene({
    positions: opacities.flatMap((_, row) => [0, 0, row + 1]),
    scales: opacities.flatMap(() => scale),
    rotations: opacities.flatMap(() => [1, 0, 0, 0]),
    opacities,
    mask: opacities.map((_, row) => Number(row !== 2))
  });
  const rotations = fixture.view('float32', packed.rotations, 12);
  const scene: GPUSplatScene = {
    positions: fixture.view('float32x3', packed.positions).view,
    scales: fixture.view('float32x3', packed.scales).view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: packed.opacities.length,
      byteOffset: 12
    }),
    opacities: fixture.view('float32', packed.opacities).view,
    mask: packed.mask ? fixture.view('uint32', packed.mask).view : undefined
  };
  return {scene, packed};
}

function addFrame(
  fixture: Fixture,
  id: string,
  scene: ReturnType<typeof makeScene>,
  camera: GPUSplatOrthographicCamera,
  width: number,
  height: number,
  {tileSize = 2, minimumAlpha = MINIMUM_ALPHA} = {}
) {
  const options = {width, height, tileSize, lowPassVariance: 0};
  const {tileCount} = getSplatTileLayout(width, height, options.tileSize);
  const rowCount = scene.packed.opacities.length;
  const pairCapacity = rowCount * tileCount;
  const frame = new GPUSplatFrame({
    ...options,
    id,
    scene: scene.scene,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    output: {
      records: fixture.view(
        'float32',
        new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
        16
      ).view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1), 8).view,
      sceneRows: fixture.view('uint32', new Uint32Array(pairCapacity), 4).view,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  const reference = computeSplatFrameOnCPU(scene.packed, camera, {...options, pairCapacity});
  expect(reference.overflow).toBe(0);
  return {
    frame: frame.port,
    reference,
    pixels: compositeSplatImageOnCPU(reference, {minimumAlpha: Math.fround(minimumAlpha)})
  };
}

function makeOutput(fixture: Fixture, rowCount = ROW_COUNT) {
  const weightSum = fixture.view('float32', new Float32Array(rowCount).fill(-1), 8);
  const scores = fixture.view('float32', new Float32Array(rowCount).fill(-2), 12);
  const labels = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 4);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 12);
  const status = {
    candidateOverflow: fixture.view('uint32', Uint32Array.of(42), 4),
    precisionCullCount: fixture.view('uint32', Uint32Array.of(42), 8),
    inputIncomplete: fixture.view('uint32', Uint32Array.of(42), 12),
    complete: fixture.view('uint32', Uint32Array.of(42), 16)
  };
  const output = {
    weightSum: weightSum.view,
    scores: scores.view,
    labels: labels.view,
    validity: validity.view,
    status: {
      candidateOverflow: status.candidateOverflow.view,
      precisionCullCount: status.precisionCullCount.view,
      inputIncomplete: status.inputIncomplete.view,
      complete: status.complete.view
    }
  } satisfies GPUSplatFeatureLiftingOutput;
  async function check(
    expected: ReferenceResult,
    expectedStatus: readonly [number, number, number, number],
    weightTolerance = TOLERANCE
  ) {
    const [actualWeights, actualScores, actualLabels, actualValidity, ...actualStatus] =
      await Promise.all([
        readFloats(weightSum.buffer, 8),
        readFloats(scores.buffer, 12),
        readIntegers(labels.buffer, 4),
        readIntegers(validity.buffer, 12),
        readIntegers(status.candidateOverflow.buffer, 4),
        readIntegers(status.precisionCullCount.buffer, 8),
        readIntegers(status.inputIncomplete.buffer, 12),
        readIntegers(status.complete.buffer, 16)
      ]);
    expectFloats(actualWeights, expected.weightSum, weightTolerance);
    expectFloats(actualScores, expected.scores);
    expect(actualLabels).toEqual(expected.labels);
    expect(actualValidity).toEqual(expected.validity);
    expect(actualStatus.flat()).toEqual(expectedStatus);
    return actualWeights;
  }
  return {output, check};
}

function expectFloats(actual: number[], expected: number[], tolerance = TOLERANCE): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `element ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index} is finite`).toBe(true);
      expect(Math.abs(actual[index] - value), `element ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('lifts signed pixel embeddings across reversed cameras, excluding masked and invalid pixels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene(fixture);
    const front = addFrame(fixture, 'front-frame', scene, FORWARD_CAMERA, 1, 1);
    const back = addFrame(
      fixture,
      'back-frame',
      scene,
      {...REVERSE_CAMERA, principalPoint: [0.5, 1.5]},
      2,
      2
    );
    const firstValues = Float32Array.of(2, -2);
    // The bottom-left pixel is at the splat centre. The top-left is marked valid but has NaN.
    const secondValues = Float32Array.of(100, NaN, 10, 20, -1, 2, 30, 40);
    const secondValidity = Uint32Array.of(1, 0, 1, 0);
    const secondComplete = fixture.view('uint32', Uint32Array.of(1), 8);
    const queryValues = Float32Array.of(1, 0);
    const query = fixture.view('float32', queryValues, 4);
    const {output, check} = makeOutput(fixture);
    const mean = fixture.view('float32', new Float32Array(2 * ROW_COUNT).fill(42), 16);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'feature',
        featureCount: 2,
        query: query.view,
        views: [
          {frame: front.frame, values: fixture.view('float32', firstValues, 12).view},
          {
            frame: back.frame,
            values: fixture.view('float32', secondValues, 8).view,
            validity: fixture.view('uint32', secondValidity, 4).view,
            status: {complete: secondComplete.view}
          }
        ],
        minimumAlpha: MINIMUM_ALPHA,
        minimumSimilarity: 0,
        output: {...output, mean: mean.view}
      })
    );
    const reference = (complete: number, query: Float32Array) =>
      computeSplatFeatureLiftingReference(
        ROW_COUNT,
        [
          {pixels: front.pixels, values: firstValues},
          {pixels: back.pixels, values: secondValues, validity: secondValidity, complete}
        ],
        {mode: 'feature', query, minimumSimilarity: 0}
      );

    await fixture.run();
    const expected = reference(1, queryValues);
    // Hand check for opposite depth order at exact pixel centres.
    expectFloats(expected.weightSum, [1.125, 0.625, 0]);
    expectFloats(expected.mean, [1, -2 / 3, -0.4, 1.2, NaN, NaN]);
    expect(expected.labels).toEqual([1, 0, 0xffffffff]);
    await check(expected, [0, 0, 0, 1]);
    expectFloats(await readFloats(mean.buffer, 16), expected.mean);

    secondComplete.buffer.write(Uint32Array.of(0), 8);
    await fixture.run();
    const incomplete = reference(0, queryValues);
    expect(incomplete.labels).toEqual([1, 1, 0xffffffff]);
    await check(incomplete, [0, 0, 1, 0]);
    expectFloats(await readFloats(mean.buffer, 16), incomplete.mean);

    secondComplete.buffer.write(Uint32Array.of(1), 8);
    const zeroQuery = Float32Array.of(0, 0);
    query.buffer.write(zeroQuery, 4);
    await fixture.run();
    const undefinedCosine = reference(1, zeroQuery);
    await check(undefinedCosine, [0, 0, 0, 0]);
    expectFloats(await readFloats(mean.buffer, 16), undefinedCosine.mean);

    query.buffer.write(queryValues, 4);
    await fixture.run(2);
    await check(expected, [0, 0, 0, 1]);
    expectFloats(await readFloats(mean.buffer, 16), expected.mean);
  } finally {
    fixture.destroy();
  }
});

it('classifies weighted mask votes and separates tile capacity loss from projection culls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene(fixture);
    const front = addFrame(fixture, 'front-mask-frame', scene, FORWARD_CAMERA, 1, 1);
    const back = addFrame(fixture, 'back-mask-frame', scene, REVERSE_CAMERA, 1, 1);
    const logits = Float32Array.of(0);
    const binaryMask = Uint32Array.of(2);
    const precision = fixture.view('uint32', Uint32Array.of(0), 4);
    const views = [
      {frame: front.frame, values: fixture.view('float32', logits).view},
      {
        frame: {...back.frame, status: {...back.frame.status, precisionCullCount: precision.view}},
        values: fixture.view('uint32', binaryMask).view
      }
    ];
    const parameters = fixture.view(
      'float32',
      getGPUSplatFeatureLiftingParameterValues({minimumAlpha: MINIMUM_ALPHA, minimumMaskVote: 0.5}),
      12
    );
    const full = makeOutput(fixture);
    const limited = makeOutput(fixture);
    const encodedCutoffs = makeOutput(fixture);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        id: 'full-votes',
        mode: 'mask',
        views,
        parameters: parameters.view,
        output: full.output
      })
    );
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        id: 'limited-votes',
        mode: 'mask',
        views,
        maximumTileSplats: 1,
        parameters: parameters.view,
        output: limited.output
      })
    );
    const equalWeightLogits = [Float32Array.of(0.5), Float32Array.of(1)];
    const repeatedFrame = {
      ...front.frame,
      status: {...front.frame.status, precisionCullCount: precision.view}
    };
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        id: 'encoded-mask-cutoffs',
        mode: 'mask',
        views: equalWeightLogits.map(values => ({
          frame: repeatedFrame,
          values: fixture.view('float32', values).view
        })),
        minimumAlpha: MINIMUM_ALPHA,
        minimumMaskVote: 0.50000001,
        maskLogitThreshold: 0.49999999,
        output: encodedCutoffs.output
      })
    );

    const reference = (maximumTileSplats: number, minimumMaskVote: number) =>
      computeSplatFeatureLiftingReference(
        ROW_COUNT,
        [front, back].map(({reference}, index) => ({
          pixels: compositeCappedImageOnCPU(reference, maximumTileSplats, MINIMUM_ALPHA),
          values: index === 0 ? logits : binaryMask
        })),
        {mode: 'mask', logitThreshold: 0, minimumMaskVote}
      );

    await fixture.run();
    const weighted = reference(2, 0.5);
    expectFloats(weighted.scores, [1 / 3, 0.8, NaN]);
    await full.check(weighted, [0, 0, 0, 1]);
    const capped = reference(1, 0.5);
    expectFloats(capped.weightSum, [0.75, 0.5, 0]);
    await limited.check(capped, [1, 0, 0, 0]);
    const encodedVote = computeSplatFeatureLiftingReference(
      ROW_COUNT,
      equalWeightLogits.map(values => ({pixels: front.pixels, values})),
      {mode: 'mask', logitThreshold: 0.49999999, minimumMaskVote: 0.50000001}
    );
    expect(encodedVote.scores).toEqual([0.5, 0.5, NaN]);
    expect(encodedVote.labels).toEqual([1, 1, 0xffffffff]);
    await encodedCutoffs.check(encodedVote, [0, 0, 0, 1]);

    // Supply a projection-cull diagnostic and an inclusive vote cutoff on replay.
    precision.buffer.write(Uint32Array.of(1), 4);
    parameters.buffer.write(
      getGPUSplatFeatureLiftingParameterValues({minimumAlpha: MINIMUM_ALPHA, minimumMaskVote: 0}),
      12
    );
    await fixture.run();
    await full.check(reference(2, 0), [0, 1, 0, 0]);
    const tied = reference(1, 0);
    expect(tied.labels).toEqual([1, 1, 0xffffffff]);
    await limited.check(tied, [1, 1, 0, 0]);
    await encodedCutoffs.check(encodedVote, [0, 2, 0, 0]);

    parameters.buffer.write(Float32Array.of(-1, 0.5, 0, 0), 12);
    await fixture.run();
    await full.check(
      {
        weightSum: [0, 0, 0],
        scores: [NaN, NaN, NaN],
        labels: [0xffffffff, 0xffffffff, 0xffffffff],
        validity: [0, 0, 0],
        mean: []
      },
      [0, 1, 0, 0]
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves small cosine terms in both norms and in a signed dot product', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const featureCount = 1024;
    const scene = makeScene(fixture, [0.5]);
    const {frame} = addFrame(fixture, 'wide-frame', scene, FORWARD_CAMERA, 1, 1);
    const basis = new Float32Array(featureCount);
    basis[0] = 1;
    const nearBasis = new Float32Array(featureCount).fill(2 ** -12);
    nearBasis[0] = 1;
    const values = fixture.view('float32', basis);
    const query = fixture.view('float32', nearBasis);
    const mean = fixture.view('float32', new Float32Array(featureCount));
    const parameters = fixture.view(
      'float32',
      getGPUSplatFeatureLiftingParameterValues({minimumSimilarity: 0.99999})
    );
    const {output, check} = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'feature',
        featureCount,
        query: query.view,
        views: [{frame, values: values.view}],
        parameters: parameters.view,
        output: {...output, mean: mean.view}
      })
    );

    const expected = {
      weightSum: [0.5],
      mean: Array.from(basis),
      scores: [1 / Math.sqrt(1 + 1023 * 2 ** -24)],
      labels: [0],
      validity: [1]
    };
    await fixture.run();
    await check(expected, [0, 0, 0, 1]);
    expectFloats(await readFloats(mean.buffer), expected.mean);

    // Swapping the two vectors exercises the lifted mean's norm with the same closed form.
    values.buffer.write(nearBasis);
    query.buffer.write(basis);
    await fixture.run();
    await check(expected, [0, 0, 0, 1]);
    expectFloats(await readFloats(mean.buffer), Array.from(nearBasis));

    // Endpoint products +1 and -1 cancel. The 1,022 intervening products must survive.
    const positiveEnds = nearBasis.slice();
    positiveEnds[featureCount - 1] = 1;
    const oppositeEnds = positiveEnds.slice();
    oppositeEnds[featureCount - 1] = -1;
    const middleProducts = 1022 * 2 ** -24;
    values.buffer.write(oppositeEnds);
    query.buffer.write(positiveEnds);
    parameters.buffer.write(getGPUSplatFeatureLiftingParameterValues({minimumSimilarity: 1e-5}));
    await fixture.run();
    await check(
      {
        ...expected,
        scores: [middleProducts / (2 + middleProducts)],
        labels: [1]
      },
      [0, 0, 0, 1]
    );
    expectFloats(await readFloats(mean.buffer), Array.from(oppositeEnds));
  } finally {
    fixture.destroy();
  }
});

it('spends the tile cap on the front candidate even when its alpha is too small', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene(fixture, [0.005, 0.5]);
    const {frame, reference} = addFrame(fixture, 'faint-front-frame', scene, FORWARD_CAMERA, 1, 1);
    const values = Uint32Array.of(1);
    const image = {frame, values: fixture.view('uint32', values).view};
    const full = makeOutput(fixture, 2);
    const limited = makeOutput(fixture, 2);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        id: 'faint-front-full',
        mode: 'mask',
        views: [image],
        minimumAlpha: MINIMUM_ALPHA,
        output: full.output
      })
    );
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        id: 'faint-front-limited',
        mode: 'mask',
        views: [image],
        minimumAlpha: MINIMUM_ALPHA,
        maximumTileSplats: 1,
        output: limited.output
      })
    );
    const expected = (maximumTileSplats: number) =>
      computeSplatFeatureLiftingReference(
        2,
        [{pixels: compositeCappedImageOnCPU(reference, maximumTileSplats, MINIMUM_ALPHA), values}],
        {mode: 'mask', logitThreshold: 0, minimumMaskVote: 0.5}
      );
    expect(Array.from(reference.sceneRows.subarray(0, reference.count))).toEqual([0, 1]);
    expect(expected(2).weightSum).toEqual([0, 0.5]);
    expect(expected(1).weightSum).toEqual([0, 0]);
    await fixture.run();
    await full.check(expected(2), [0, 0, 0, 1]);
    await limited.check(expected(1), [1, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves signed updates from 1,024 pixels in several workgroups on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene(fixture, [0.5], [16, 16, 1]);
    const camera: GPUSplatOrthographicCamera = {...FORWARD_CAMERA, principalPoint: [16, 16]};
    const {frame, pixels} = addFrame(fixture, 'scatter-frame', scene, camera, 32, 32, {
      tileSize: 16
    });
    const pattern = [2, -4, -1, 1, 3, -2, -0.5, 1];
    const values = Float32Array.from(
      {length: 32 * 32 * 2},
      (_, index) => pattern[index % pattern.length]
    );
    const query = Float32Array.of(1, -1);
    const mean = fixture.view('float32', new Float32Array(2), 8);
    const {output, check} = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'feature',
        views: [{frame, values: fixture.view('float32', values, 4).view}],
        featureCount: 2,
        query: fixture.view('float32', query).view,
        minimumAlpha: MINIMUM_ALPHA,
        output: {...output, mean: mean.view}
      })
    );

    expect(pixels.filter(pixel => pixel.contributions.length === 1)).toHaveLength(1024);
    const expected = computeSplatFeatureLiftingReference(1, [{pixels, values}], {
      mode: 'feature',
      query,
      minimumSimilarity: 0.5
    });
    // The summed float32 exponential error grows with the 1,024 weights. Even the smallest
    // visit contributes more than 0.19, well beyond this weight tolerance.
    const weightTolerance = 5e-4;
    await fixture.run();
    const firstWeights = await check(expected, [0, 0, 0, 1], weightTolerance);
    const firstMean = await readFloats(mean.buffer, 8);
    expectFloats(firstMean, expected.mean);
    for (let repetition = 0; repetition < 3; repetition++) {
      await fixture.run();
      expect(await check(expected, [0, 0, 0, 1], weightTolerance)).toEqual(firstWeights);
      expect(await readFloats(mean.buffer, 8)).toEqual(firstMean);
    }
  } finally {
    fixture.destroy();
  }
});

it('reports weight-preserving feature underflow and clears the flag on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const weight = 2 ** -80;
    const scene = makeScene(fixture, [weight]);
    const {frame, pixels} = addFrame(fixture, 'tiny-weight-frame', scene, FORWARD_CAMERA, 1, 1, {
      minimumAlpha: 0
    });
    const values = fixture.view('float32', Float32Array.of(1));
    const mean = fixture.view('float32', Float32Array.of(NaN));
    const query = Float32Array.of(1);
    const approximation = fixture.view('uint32', Uint32Array.of(42), 4);
    const {output, check} = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'feature',
        featureCount: 1,
        views: [{frame, values: values.view}],
        query: fixture.view('float32', query).view,
        minimumAlpha: 0,
        output: {
          ...output,
          mean: mean.view,
          status: {...output.status, approximation: approximation.view}
        }
      })
    );
    const exact = computeSplatFeatureLiftingReference(1, [{pixels, values: Float32Array.of(1)}], {
      mode: 'feature',
      query,
      minimumSimilarity: 0.5
    });
    expect(exact.weightSum).toEqual([weight]);
    expect(exact.mean).toEqual([1]);
    expect(exact.labels).toEqual([1]);

    const reported = {...exact, mean: [0], scores: [NaN], labels: [0xffffffff], validity: [0]};
    await fixture.run();
    await check(reported, [0, 0, 0, 0], 0);
    expect(await readFloats(mean.buffer)).toEqual([0]);
    expect(await readIntegers(approximation.buffer, 4)).toEqual([1]);

    values.buffer.write(Float32Array.of(0));
    await fixture.run();
    await check(reported, [0, 0, 0, 1], 0);
    expect(await readIntegers(approximation.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
