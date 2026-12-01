// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatContribution,
  GPUSplatCoverage,
  GPUSplatFrame,
  getGPUSplatCameraParameterValues,
  getGPUSplatContributionParameterValues,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatCamera,
  type GPUSplatContributionSettings,
  type GPUSplatOrthographicCamera,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {
  getSplatCompositeNodes,
  prepareSplatComposite
} from '../../src/splat-analysis/operations/splat-composite-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import isotropicOracle from './gpu-splat-contribution-oracle.json';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceFrameOptions,
  type SplatReferenceScene
} from './reference/splat-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type SceneRow = {
  position: readonly [number, number, number];
  sigma?: number;
  opacity: number;
  mask?: number;
};
type FrameOptions = SplatReferenceFrameOptions & {tileSize: number; pairCapacity: number};

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const REVERSED_CAMERA = [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 5, 1];

function makeScene(rows: SceneRow[]) {
  return packSplatTestScene({
    positions: rows.flatMap(row => row.position),
    scales: rows.flatMap(row => [row.sigma ?? 1, row.sigma ?? 1, row.sigma ?? 1]),
    rotations: rows.flatMap(() => [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity),
    mask: rows.map(row => row.mask ?? 1)
  });
}

function uploadScene(fixture: Fixture, packed: ReturnType<typeof makeScene>): GPUSplatScene {
  const rotationWords = fixture.view(
    'float32',
    packed.rotations.length ? packed.rotations : new Float32Array(4),
    12
  );
  return {
    positions: fixture.view('float32x3', packed.positions, 4).view,
    scales: fixture.view('float32x3', packed.scales, 8).view,
    rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: packed.opacities.length,
      byteOffset: 12
    }),
    opacities: fixture.view('float32', packed.opacities, 4).view,
    mask: packed.mask ? fixture.view('uint32', packed.mask, 4).view : undefined
  };
}

function getCamera(width: number, height: number): GPUSplatOrthographicCamera {
  return {
    kind: 'orthographic',
    viewMatrix: IDENTITY,
    principalPoint: [width / 2, height / 2],
    pixelSize: [1, 1],
    near: 0.25,
    far: 20
  };
}

function addFrame(
  fixture: Fixture,
  id: string,
  scene: GPUSplatScene,
  camera: GPUSplatCamera,
  options: FrameOptions
) {
  const {width, height, tileSize, pairCapacity} = options;
  const rowCount = scene.positions.length;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
  const pairStorage = fixture.view(
    'uint32',
    new Uint32Array(Math.max(1, pairCapacity)),
    pairCapacity ? 4 : 0
  );
  const sceneRows = pairCapacity
    ? pairStorage.view
    : fixture.graph.createDataView(pairStorage.view.buffer, {
        format: 'uint32',
        length: 0,
        byteOffset: 4
      });
  const frame = new GPUSplatFrame({
    ...options,
    id,
    scene,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    output: {
      records: fixture.view(
        'float32',
        new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
        16
      ).view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1), 8).view,
      sceneRows,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1), 4).view,
        invalidCount: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  return {
    port: frame.port,
    updateCamera: (nextCamera: GPUSplatCamera) =>
      cameraParameters.buffer.write(getGPUSplatCameraParameterValues(nextCamera))
  };
}

function makeOutput(fixture: Fixture, rowCount: number) {
  const weights = fixture.view('float32', new Float32Array(rowCount).fill(Number.NaN), 8);
  const maximumWeights = fixture.view('float32', new Float32Array(rowCount).fill(Number.NaN), 4);
  const pixelCounts = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 12);
  const maskColumn = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 4);
  const keptCount = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 8);
  return {
    output: {
      weights: weights.view,
      pixelCounts: pixelCounts.view,
      maximumWeights: maximumWeights.view,
      mask: maskColumn.view,
      status: {keptCount: keptCount.view, candidateOverflow: candidateOverflow.view}
    },
    async read() {
      const [sums, counts, maxima, mask, kept, loss] = await Promise.all([
        readFloats(weights.buffer, 8),
        readIntegers(pixelCounts.buffer, 12),
        readFloats(maximumWeights.buffer, 4),
        readIntegers(maskColumn.buffer, 4),
        readIntegers(keptCount.buffer, 4),
        readIntegers(candidateOverflow.buffer, 8)
      ]);
      return {
        weights: sums.slice(0, rowCount),
        pixelCounts: counts.slice(0, rowCount),
        maximumWeights: maxima.slice(0, rowCount),
        mask: mask.slice(0, rowCount),
        keptCount: kept[0],
        candidateOverflow: loss[0]
      };
    }
  };
}

function getReference(
  scene: SplatReferenceScene,
  frames: readonly {camera: GPUSplatCamera; options: FrameOptions}[],
  minimumAlpha: number
) {
  const weights = new Float64Array(scene.opacities.length);
  const pixelCounts = new Uint32Array(scene.opacities.length);
  const maximumWeights = new Float64Array(scene.opacities.length);
  let pixels = 0;
  for (const {camera, options} of frames) {
    const frame = computeSplatFrameOnCPU(scene, camera, options);
    expect(frame.overflow).toBe(0);
    pixels += frame.width * frame.height;
    for (const pixel of compositeSplatImageOnCPU(frame, {minimumAlpha})) {
      for (const {row, weight} of pixel.contributions) {
        weights[row] += weight;
        pixelCounts[row]++;
        maximumWeights[row] = Math.max(maximumWeights[row], weight);
      }
    }
  }
  return {weights, pixelCounts, maximumWeights, pixels};
}

function expectClose(actual: number, expected: number, tolerance: number, label: string) {
  expect(Number.isFinite(actual), `${label}: received ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: received ${actual}, expected ${expected}, absolute tolerance ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}

function expectReference(
  actual: Awaited<ReturnType<ReturnType<typeof makeOutput>['read']>>,
  expected: ReturnType<typeof getReference>,
  label: string
) {
  // The accumulator unit is 2^(h - 95) when the maximum term is 0.99, where h is
  // the bit length of the total pixels. Each term rounds by at most half a unit.
  const headroom = expected.pixels.toString(2).length;
  const halfUnit = 2 ** (headroom - 96);
  // These reference scenes allow about eight unit roundoffs at weight one for the float32
  // conic evaluation, exponential and short transparency product compared with float64.
  // The centred dyadic tests below use exact equality and skip this allowance.
  const walkTolerance = 5e-7;
  for (let row = 0; row < expected.weights.length; row++) {
    const terms = expected.pixelCounts[row];
    expect(actual.pixelCounts[row], `${label}, row ${row} visits`).toBe(terms);
    // The final nearest-float32 decode allows 2^-24 relative after summing all terms.
    const sum = expected.weights[row];
    const weightTolerance = terms * (halfUnit + walkTolerance) + sum * 2 ** -24;
    expectClose(actual.weights[row], sum, weightTolerance, `${label}, row ${row} sum`);
    expectClose(
      actual.maximumWeights[row],
      expected.maximumWeights[row],
      walkTolerance,
      `${label}, row ${row} maximum`
    );
  }
}

it('integrates the pixel alpha of a single broad isotropic splat', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {width, height, minimumAlpha, sigma, amplitude} = isotropicOracle;
    const camera = getCamera(width, height);
    const options = {
      width,
      height,
      tileSize: 8,
      pairCapacity: 81,
      supportSigma: 7,
      lowPassVariance: 0
    };
    const packed = makeScene([{position: [0, 0, 2], sigma, opacity: amplitude}]);
    const scene = uploadScene(fixture, packed);
    const frame = addFrame(fixture, 'isotropic-frame', scene, camera, options);
    const results = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatContribution({frame: frame.port, scene, minimumAlpha, output: results.output})
    );
    await fixture.run();
    const actual = await results.read();
    const reference = getReference(packed, [{camera, options}], minimumAlpha);
    expectReference(actual, reference, 'one splat');
    expectClose(actual.weights[0], isotropicOracle.weights, 2e-4, 'direct NumPy pixel sum');
    expect(actual.pixelCounts).toEqual([isotropicOracle.pixelCounts]);
    expectClose(actual.maximumWeights[0], amplitude, 1e-7, 'centre amplitude');
    // The outer tail removed by the alpha cutoff is about 2*pi*sigma^2*minimumAlpha;
    // 4e-4 also allows for lattice discretization and final float32 rounding. A row
    // maximum substituted for the pixel sum would give 0.75 instead of about 118.
    expectClose(
      actual.weights[0],
      isotropicOracle.continuousIntegral,
      4e-4,
      '2*pi*amplitude*sigma^2'
    );
    expect(actual.mask).toEqual([1]);
    expect(actual.keptCount).toBe(1);
    expect(actual.candidateOverflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('accumulates overlapping splats across different views and replays bit-identically', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const firstOptions = {width: 13, height: 11, tileSize: 4, pairCapacity: 32, lowPassVariance: 0};
    const secondOptions = {...firstOptions, width: 9};
    const firstCamera = getCamera(firstOptions.width, firstOptions.height);
    const secondCamera = {
      ...getCamera(secondOptions.width, secondOptions.height),
      viewMatrix: REVERSED_CAMERA
    };
    const packed = makeScene([
      {position: [-1.6, 0, 1], sigma: 1.4, opacity: 0.7},
      {position: [1.6, 0.25, 3], sigma: 1.9, opacity: 0.8}
    ]);
    const scene = uploadScene(fixture, packed);
    const first = addFrame(fixture, 'first-view', scene, firstCamera, firstOptions);
    const second = addFrame(fixture, 'second-view', scene, secondCamera, secondOptions);
    const results = makeOutput(fixture, 2);
    const settings = {minimumAlpha: 0.013, minimumWeight: 1, minimumMaximumWeight: 0.5};
    const parameters = fixture.view('float32', getGPUSplatContributionParameterValues(settings));
    fixture.graph.add(
      new GPUSplatContribution({
        frame: first.port,
        additionalFrames: [second.port],
        accumulate: true,
        scene,
        parameters: parameters.view,
        output: results.output
      })
    );
    await fixture.run();
    const actual = await results.read();
    const views = [
      {camera: firstCamera, options: firstOptions},
      {camera: secondCamera, options: secondOptions}
    ];
    const reference = getReference(packed, views, settings.minimumAlpha);
    expectReference(actual, reference, 'two opposite views');
    expect(actual.mask).toEqual([1, 1]);
    expect(actual.keptCount).toBe(2);
    expect(actual.candidateOverflow).toBe(0);

    await fixture.run();
    expect(await results.read(), 'identical replay, including fixed-point publication').toEqual(
      actual
    );

    const newSettings: GPUSplatContributionSettings = {
      ...settings,
      minimumAlpha: 0.5,
      minimumWeight: 100
    };
    parameters.buffer.write(getGPUSplatContributionParameterValues(newSettings));
    await fixture.run();
    const updated = await results.read();
    expectReference(updated, getReference(packed, views, 0.5), 'replayed packed thresholds');
    expect(updated.mask).toEqual([0, 0]);
    expect(updated.keptCount).toBe(0);
    expect(updated.candidateOverflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('prunes an occluded row, then keeps it when the same graph reverses the camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 8, lowPassVariance: 0};
    const camera = getCamera(1, 1);
    const packed = makeScene([
      {position: [0, 0, 1], opacity: 1},
      {position: [0, 0, 2], opacity: 0.5},
      {position: [0, 0, 3], opacity: 1},
      {position: [0, 0, 4], opacity: 0.7},
      {position: [0, 0, 0.1], opacity: 0.8}, // valid, behind the near clip plane
      {position: [0, 0, 2], opacity: 0.9, mask: 0},
      {position: [0, 0, 2], opacity: 1.5}
    ]);
    const scene = uploadScene(fixture, packed);
    const frame = addFrame(fixture, 'occlusion-frame', scene, camera, options);
    const results = makeOutput(fixture, packed.opacities.length);
    const settings = {minimumAlpha: 0.01, minimumWeight: 0.1, minimumMaximumWeight: 0.1};
    const parameters = fixture.view('float32', getGPUSplatContributionParameterValues(settings));
    fixture.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene,
        parameters: parameters.view,
        output: results.output
      })
    );
    await fixture.run();
    const hidden = await results.read();
    expectReference(
      hidden,
      getReference(packed, [{camera, options}], settings.minimumAlpha),
      'behind the sheets'
    );
    // Two capped 0.99 visits and a 0.5 spacer leave T = 5e-5 before the target.
    // Ignoring occlusion or stopping only when T is zero would count the target pixel.
    expect(hidden.pixelCounts).toEqual([1, 1, 1, 0, 0, 0, 0]);
    expectClose(hidden.maximumWeights[0], 0.99, 1e-7, 'front sheet capped at its centre');
    expect(hidden.mask).toEqual([1, 0, 0, 0, 0, 0, 0]);
    expect(hidden.keptCount).toBe(1);
    expect(hidden.candidateOverflow).toBe(0);

    const reversed = {...camera, viewMatrix: REVERSED_CAMERA};
    frame.updateCamera(reversed);
    await fixture.run();
    const visible = await results.read();
    expectReference(
      visible,
      getReference(packed, [{camera: reversed, options}], settings.minimumAlpha),
      'in front of the sheets'
    );
    expect(visible.pixelCounts[3]).toBe(1);
    expectClose(visible.maximumWeights[3], 0.7, 1e-7, 'target now in front');
    expect(visible.mask).toEqual([0, 0, 1, 1, 0, 0, 0]);
    expect(visible.keptCount).toBe(2);
    expect(visible.candidateOverflow).toBe(0);

    // Zero inclusive thresholds retain valid rows without visits, but still exclude masked and invalid rows.
    frame.updateCamera(camera);
    parameters.buffer.write(
      getGPUSplatContributionParameterValues({
        ...settings,
        minimumWeight: 0,
        minimumMaximumWeight: 0
      })
    );
    await fixture.run();
    const zero = await results.read();
    expect(zero.pixelCounts).toEqual(hidden.pixelCounts);
    expect(zero.mask).toEqual([1, 1, 1, 1, 1, 0, 0]);
    expect(zero.keptCount).toBe(5);
  } finally {
    fixture.destroy();
  }
});

it('preserves loss from either frame and reports a tile cap independently of frame pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 4, lowPassVariance: 0};
    const camera = getCamera(1, 1);
    const packed = makeScene([
      {position: [0, 0, 1], opacity: 0.5},
      {position: [0, 0, 2], opacity: 0.7}
    ]);
    const scene = uploadScene(fixture, packed);
    const clipped = addFrame(fixture, 'pair-loss', scene, camera, {...options, pairCapacity: 1});
    const full = addFrame(fixture, 'all-pairs', scene, camera, options);
    const batch = makeOutput(fixture, 2);
    const reversedBatch = makeOutput(fixture, 2);
    const capped = makeOutput(fixture, 2);
    fixture.graph.add(
      new GPUSplatContribution({
        id: 'batch',
        frame: clipped.port,
        additionalFrames: [full.port],
        accumulate: true,
        scene,
        minimumWeight: 1,
        maximumTileSplats: 4,
        output: batch.output
      })
    );
    fixture.graph.add(
      new GPUSplatContribution({
        id: 'reversed-batch',
        frame: full.port,
        additionalFrames: [clipped.port],
        accumulate: true,
        scene,
        minimumWeight: 1,
        maximumTileSplats: 4,
        output: reversedBatch.output
      })
    );
    fixture.graph.add(
      new GPUSplatContribution({
        id: 'tile-cap',
        frame: full.port,
        scene,
        maximumTileSplats: 1,
        output: capped.output
      })
    );
    const retained = addFrame(
      fixture,
      'retained',
      {...scene, mask: capped.output.mask},
      camera,
      options
    );
    const opacity = fixture.view('float32', new Float32Array([Number.NaN]));
    const coverageLoss = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: retained.port,
        output: {opacity: opacity.view, status: {candidateOverflow: coverageLoss.view}}
      })
    );
    await fixture.run();
    const batchLoss = await batch.read();
    const tileLoss = await capped.read();
    expect(
      batchLoss.candidateOverflow,
      'first frame pair overflow survives the complete second frame'
    ).toBe(1);
    expect(batchLoss.mask).toEqual([1, 1]);
    expect(batchLoss.keptCount).toBe(2);
    expect(await reversedBatch.read(), 'pair loss in only the final frame').toEqual(batchLoss);
    expect(tileLoss.candidateOverflow, 'tile cap with enough frame pair slots').toBe(1);
    expect(tileLoss.pixelCounts).toEqual([1, 0]);
    expect(tileLoss.mask).toEqual([1, 1]);
    expect(tileLoss.keptCount).toBe(2);
    // The capped contribution misses the back row, but the downstream frame keeps it:
    // 0.5 + (1 - 0.5) * 0.7 = 0.85 at the common centre pixel.
    expectClose((await readFloats(opacity.buffer))[0], 0.85, 2 ** -24, 'retained coverage');
    expect(await readIntegers(coverageLoss.buffer)).toEqual([0]);

    clipped.updateCamera({...camera, near: 3});
    full.updateCamera({...camera, near: 3});
    await fixture.run();
    for (const read of [batch.read, reversedBatch.read, capped.read]) {
      expect(await read(), 'fully culled replay clears output and status').toEqual({
        weights: [0, 0],
        pixelCounts: [0, 0],
        maximumWeights: [0, 0],
        mask: [0, 0],
        keptCount: 0,
        candidateOverflow: 0
      });
    }
    expect(await readFloats(opacity.buffer)).toEqual([0]);
    expect(await readIntegers(coverageLoss.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {label: 'at the inclusive alpha cutoff', opacity: 2 ** -22, minimumAlpha: 2 ** -22},
  {label: 'below a half accumulator unit', opacity: 2 ** -96, minimumAlpha: 0},
  {label: 'in the tiny-alpha transparency case', opacity: 2 ** -104, minimumAlpha: 0},
  {label: 'rounded up by the accumulator', opacity: 3 * 2 ** -96, minimumAlpha: 0}
])('publishes the exact weight of a centred single visit $label', async ({
  opacity,
  minimumAlpha
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1, lowPassVariance: 0};
    const camera = getCamera(1, 1);
    const packed = makeScene([{position: [0, 0, 2], opacity}]);
    const scene = uploadScene(fixture, packed);
    const frame = addFrame(fixture, 'exact-single-visit', scene, camera, options);
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene,
        minimumAlpha,
        minimumWeight: opacity,
        minimumMaximumWeight: 0,
        output: result.output
      })
    );
    const reference = getReference(packed, [{camera, options}], minimumAlpha);
    expect(reference.weights[0]).toBe(opacity);
    await fixture.run();
    // Q = 0 and T = 1 at the sole sample. Losing a tiny visit or decoding the rounded
    // fixed-point term instead of the exact maximum would change the expected sum.
    expect(await result.read()).toEqual({
      weights: [opacity],
      pixelCounts: [1],
      maximumWeights: [opacity],
      mask: [1],
      keptCount: 1,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes the decimal capped weight after a foreground visit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 2, lowPassVariance: 0};
    const camera = getCamera(1, 1);
    const packed = makeScene([
      {position: [0, 0, 1], opacity: 0.125},
      {position: [0, 0, 2], opacity: 1}
    ]);
    const scene = uploadScene(fixture, packed);
    const frame = addFrame(fixture, 'decimal-cap', scene, camera, options);
    const result = makeOutput(fixture, 2);
    fixture.graph.add(new GPUSplatContribution({frame: frame.port, scene, output: result.output}));
    const probes = [false, true].map(includePreciseCompositing => {
      const probe = fixture.view('float32', new Float32Array(4).fill(Number.NaN));
      const rearVisit = fixture.graph.createDataView(probe.view.buffer, {
        format: 'float32x4',
        length: 1
      });
      const plan = prepareSplatComposite({
        id: `decimal-cap-probe-${includePreciseCompositing ? 'precise' : 'scalar'}`,
        frame: frame.port,
        includePreciseCompositing,
        outputs: {rearVisit},
        candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view,
        visit: `
if (row == 1u) {
  writeRearVisit(index, vec4f(weight, remainingTransparency,
    ${includePreciseCompositing ? 'visitWeight.y' : 'rawAlpha'}));
}`,
        finish: ''
      });
      for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
      return probe.buffer;
    });
    await fixture.run();

    // Rounding the cap before applying the remaining transparency would round the rear
    // weight up by one float32 step (0x3f5dc290 instead of 0x3f5dc28f).
    const visitWeights = [0.125, Math.fround(0.875 * 0.99)];
    const [scalar, precise] = await Promise.all(probes.map(buffer => readFloats(buffer)));
    expect(scalar[0], `scalar rear visit [${scalar}]`).toBe(visitWeights[1]);
    expect(precise[0], `precise rear visit [${precise}]`).toBe(visitWeights[1]);
    expect(await result.read()).toEqual({
      weights: visitWeights,
      pixelCounts: [1, 1],
      maximumWeights: visitWeights,
      mask: [1, 1],
      keptCount: 2,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('applies the independent maximum threshold and keeps an exact boundary on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1, lowPassVariance: 0};
    const scene = uploadScene(fixture, makeScene([{position: [0, 0, 2], opacity: 0.5}]));
    const frame = addFrame(fixture, 'maximum-cutoff', scene, getCamera(1, 1), options);
    const result = makeOutput(fixture, 1);
    const settings = {minimumWeight: 0.5, minimumMaximumWeight: 0.75};
    const parameters = fixture.view('float32', getGPUSplatContributionParameterValues(settings));
    fixture.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene,
        parameters: parameters.view,
        output: result.output
      })
    );
    const values = {weights: [0.5], pixelCounts: [1], maximumWeights: [0.5], candidateOverflow: 0};
    await fixture.run();
    expect(
      await result.read(),
      'the sum alone passes at 0.5, but the maximum fails at 0.75'
    ).toEqual({
      ...values,
      mask: [0],
      keptCount: 0
    });
    parameters.buffer.write(
      getGPUSplatContributionParameterValues({...settings, minimumMaximumWeight: 0.5})
    );
    await fixture.run();
    expect(await result.read(), 'both thresholds pass inclusively at 0.5').toEqual({
      ...values,
      mask: [1],
      keptCount: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('uses unordered alpha weights for coincident splats in a slice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 2, lowPassVariance: 0};
    const camera = {...getCamera(1, 1), kind: 'slice'} as const;
    const packed = makeScene([
      {position: [0, 0, 0], opacity: 0.5},
      {position: [0, 0, 0], opacity: 0.5}
    ]);
    const scene = uploadScene(fixture, packed);
    const frame = addFrame(fixture, 'unordered-slice', scene, camera, options);
    const result = makeOutput(fixture, 2);
    fixture.graph.add(new GPUSplatContribution({frame: frame.port, scene, output: result.output}));
    const reference = getReference(packed, [{camera, options}], 1 / 255);
    expect(Array.from(reference.weights)).toEqual([0.5, 0.5]);
    await fixture.run();
    // An ordered walk would multiply the second weight by the first complement, 0.5.
    expect(await result.read()).toEqual({
      weights: [0.5, 0.5],
      pixelCounts: [1, 1],
      maximumWeights: [0.5, 0.5],
      mask: [1, 1],
      keptCount: 2,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('uploads distinct literal weight cutoffs without changing centred visit scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getCamera(1, 1);
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 2, lowPassVariance: 0.3};
    const scene = uploadScene(
      fixture,
      packSplatTestScene({
        positions: [0, 0, 1, 0, 0, 2],
        scales: [2 ** -14, 1, 1, 2 ** -14, 1, 1],
        rotations: [1, 5, 5, 7, 1, 7, 5, 5],
        opacities: [0.1875, 0.1875]
      })
    );
    const frame = addFrame(fixture, 'literal-cutoffs-frame', scene, camera, options);
    const low = makeOutput(fixture, 2);
    const high = makeOutput(fixture, 2);
    for (const [id, minimumWeight, result] of [
      ['low-cutoff', 0.125, low],
      ['high-cutoff', 0.25, high]
    ] as const) {
      fixture.graph.add(
        new GPUSplatContribution({
          id,
          frame: frame.port,
          scene,
          minimumWeight,
          output: result.output
        })
      );
    }
    const visitWeights = [0.1875, 0.8125 * 0.1875];
    const scores = {
      weights: visitWeights,
      pixelCounts: [1, 1],
      maximumWeights: visitWeights,
      candidateOverflow: 0
    };
    await fixture.run(2);
    expect(await low.read()).toEqual({...scores, mask: [1, 1], keptCount: 2});
    expect(await high.read()).toEqual({...scores, mask: [0, 0], keptCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('accepts a zero-capacity pair view at the end of storage and keeps the undecided row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 0, lowPassVariance: 0};
    const camera = getCamera(1, 1);
    const scene = uploadScene(fixture, makeScene([{position: [0, 0, 2], opacity: 0.5}]));
    const frame = addFrame(fixture, 'no-pair-capacity', scene, camera, options);
    expect(frame.port.sceneRows.byteOffset).toBe(4);
    expect(frame.port.sceneRows.length).toBe(0);
    expect(frame.port.sceneRows.buffer.byteLength).toBe(4);
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene,
        output: result.output
      })
    );
    const values = {weights: [0], pixelCounts: [0], maximumWeights: [0]};
    await fixture.run();
    expect(await result.read(), 'one required pair and zero pair capacity').toEqual({
      ...values,
      mask: [1],
      keptCount: 1,
      candidateOverflow: 1
    });
    frame.updateCamera({...camera, near: 3});
    await fixture.run();
    expect(await result.read(), 'the replay requires no pairs').toEqual({
      ...values,
      mask: [0],
      keptCount: 0,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});
