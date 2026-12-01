// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatElevationProfile,
  GPUSplatFrame,
  GPUSplatRaycast,
  GPUSplatRayGrid,
  GPUSplatToDSM,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_ELEVATION_PROFILE_STATUS,
  getGPUSplatCameraParameterValues,
  getGPUSplatDepthParameterValues,
  getGPUSplatElevationProfileParameterValues,
  getGPUSplatRayGridParameterValues,
  getGPUSplatToDSMParameterValues,
  getSplatLookAtCamera,
  getSplatNadirCamera,
  getSplatTileLayout,
  type GPUSplatDepthOutput,
  type GPUSplatDepthSettings,
  type GPUSplatOrthographicCamera
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import rayOracle from './gpu-splat-depth-oracle.json';
import {selectSplatRayDepthResponses} from './reference/splat-ray-reference-boundaries';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  getSplatRayOnCPU,
  type SplatReferenceComposite,
  type SplatReferenceContribution,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  packSplatTestScene,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TWO_SHEETS_SCENE
} from './reference/splat-test-scenes';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Camera = Parameters<typeof getGPUSplatCameraParameterValues>[0];
const PRODUCTS = ['expected', 'median', 'firstSurface', 'maximumWeight'] as const;
type Product = (typeof PRODUCTS)[number];
const DEPTH_TOLERANCE = 2e-5;
const RAY_DEPTH_TOLERANCE = 8e-5;

function uploadScene(fixture: Fixture, reference: SplatReferenceScene) {
  const packed = packSplatTestScene(reference);
  const positionUpload = fixture.view('float32x3', packed.positions, 4);
  const scaleUpload = fixture.view('float32x3', packed.scales, 8);
  const rotationUpload = fixture.view('float32', packed.rotations, 16);
  const opacityUpload = fixture.view('float32', packed.opacities);
  return {
    positionUpload,
    scaleUpload,
    rotationUpload,
    opacityUpload,
    scene: {
      positions: positionUpload.view,
      scales: scaleUpload.view,
      rotations: fixture.graph.createDataView(rotationUpload.view.buffer, {
        format: 'float32x4',
        length: packed.opacities.length,
        byteOffset: 16
      }),
      opacities: opacityUpload.view,
      mask: packed.mask && fixture.view('uint32', packed.mask).view
    }
  };
}

function addFrame(
  fixture: Fixture,
  scene: ReturnType<typeof uploadScene>['scene'],
  camera: Camera,
  width: number,
  height: number,
  id = 'gpu-splat-frame',
  capacity?: number,
  settings: {tileSize?: number; lowPassVariance?: number; supportSigma?: number} = {}
) {
  const {tileSize = 2, ...projection} = settings;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = scene.positions.length;
  const cameraUpload = fixture.view('float32', getGPUSplatCameraParameterValues(camera), 4);
  const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const frame = new GPUSplatFrame({
    ...projection,
    id,
    scene,
    width,
    height,
    tileSize,
    cameraKind: camera.kind,
    cameraParameters: cameraUpload.view,
    output: {
      records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
        .view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(capacity ?? tileCount * rowCount)).view,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: overflow.view,
        invalidCount: invalidCount.view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame: frame.port, cameraUpload, overflow};
}

function allocateOutputs(
  fixture: Fixture,
  pixelCount: number,
  products: readonly [Product, ...Product[]] = PRODUCTS
) {
  const outputRasters = products.map(name => ({
    name,
    depth: fixture.view('float32', new Float32Array(pixelCount).fill(NaN), 12),
    validity: fixture.view('uint32', new Uint32Array(pixelCount).fill(0xffffffff), 4)
  }));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]), 8);
  // Every entry in the nonempty product list contributes one raster.
  const output = {
    ...Object.fromEntries(
      outputRasters.map(({name, depth, validity}) => [
        name,
        {depth: depth.view, validity: validity.view}
      ])
    ),
    status: {candidateOverflow: candidateOverflow.view, invalidCount: invalidCount.view}
  } as GPUSplatDepthOutput;
  return {output, outputRasters, candidateOverflow, invalidCount};
}

async function readOutputs(outputs: ReturnType<typeof allocateOutputs>) {
  return Object.fromEntries(
    await Promise.all(
      outputs.outputRasters.map(async ({name, depth, validity}) => [
        name,
        {
          depth: await readFloats(depth.buffer, 12),
          validity: await readIntegers(validity.buffer, 4)
        }
      ])
    )
  ) as Partial<Record<Product, {depth: number[]; validity: number[]}>>;
}

function referenceDepths(
  composite: SplatReferenceComposite,
  settings: GPUSplatDepthSettings,
  sampleDepth: (contribution: SplatReferenceContribution) => number
): Record<Product, number | undefined> {
  const [, minimumOpacity, firstSurfaceOpacity] = getGPUSplatDepthParameterValues(settings);
  const selected = selectSplatRayDepthResponses(
    composite.contributions,
    minimumOpacity,
    firstSurfaceOpacity
  );
  if (!selected) {
    return {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    };
  }
  const positive = composite.contributions.filter(contribution => contribution.weight > 0);
  const weightTotal = positive.reduce((sum, item) => sum + item.weight, 0);
  const depthTotal = positive.reduce((sum, item) => sum + item.weight * sampleDepth(item), 0);
  return {
    expected: depthTotal / weightTotal,
    median: selected.median && sampleDepth(selected.median),
    firstSurface: selected.firstSurface && sampleDepth(selected.firstSurface),
    maximumWeight: sampleDepth(selected.maximumWeight)
  };
}

function expectPixel(
  outputs: Awaited<ReturnType<typeof readOutputs>>,
  index: number,
  expected: Record<Product, number | undefined>,
  tolerance = DEPTH_TOLERANCE
) {
  for (const name of PRODUCTS) {
    const output = outputs[name];
    if (!output) continue;
    const referenceDepth = expected[name];
    const value = output.depth[index];
    const detail = `${name} pixel ${index}: got depth ${value}, validity ${output.validity[index]}; expected ${referenceDepth ?? 'invalid'}`;
    expect(output.validity[index], detail).toBe(referenceDepth === undefined ? 0 : 1);
    expect(Number.isFinite(value), detail).toBe(true);
    if (referenceDepth === undefined) expect(value, detail).toBe(0);
    else expect(Math.abs(value - referenceDepth), detail).toBeLessThanOrEqual(tolerance);
  }
}

const AXIS_CAMERA = {
  ...SPLAT_TEST_PERSPECTIVE_CAMERA,
  principalPoint: [1.5, 1.5] as const,
  focalLength: [3, 3] as const
};

it('matches the float64 walk for two sheets and rewrites thresholds on the compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = SPLAT_TEST_TWO_SHEETS_SCENE;
    const {scene} = uploadScene(fixture, reference);
    const {frame} = addFrame(fixture, scene, AXIS_CAMERA, 3, 3);
    const output = allocateOutputs(fixture, 9);
    const runtime = fixture.view('float32', getGPUSplatDepthParameterValues(), 8);
    const depth = new GPUSplatDepth({frame, parameters: runtime.view, output: output.output});
    fixture.graph.add(depth);
    const oracle = compositeSplatImageOnCPU(computeSplatFrameOnCPU(reference, AXIS_CAMERA, frame));
    const expectedMean = (0.4 * 2 + 0.6 * 0.9 * 5) / 0.94;

    await fixture.run();
    let actual = await readOutputs(output);
    oracle.forEach((pixel, index) =>
      expectPixel(
        actual,
        index,
        referenceDepths(pixel, {}, item => item.depth)
      )
    );
    // An unweighted mean or a first-nonzero-alpha median gives the wrong centre result.
    expectPixel(actual, 4, {expected: expectedMean, median: 5, firstSurface: 5, maximumWeight: 5});
    expect(depth.port.firstSurface?.statistic).toBe('first-surface');
    expect(depth.port.expected?.statistic).toBe('expected');
    expect(await readIntegers(output.candidateOverflow.buffer, 4)).toEqual([0]);

    const settings = {firstSurfaceOpacity: 0.1, minimumOpacity: 0.95};
    runtime.buffer.write(getGPUSplatDepthParameterValues(settings), 8);
    await fixture.run();
    actual = await readOutputs(output);
    oracle.forEach((pixel, index) =>
      expectPixel(
        actual,
        index,
        referenceDepths(pixel, settings, item => item.depth)
      )
    );
    expectPixel(actual, 4, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    });
    expect(await readIntegers(output.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

function makeSheetScene(
  depths: readonly number[],
  opacities: readonly number[]
): SplatReferenceScene {
  return {
    positions: depths.flatMap(depth => [0, depth, 0]),
    scales: depths.flatMap(() => [0.75, 0.03125, 0.75]),
    rotations: depths.flatMap(() => [1, 0, 0, 0]),
    opacities,
    mask: depths.map(() => 1)
  };
}

it('distinguishes median from maximum weight and gives one surviving sheet the same depth in all products', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = makeSheetScene([8, 2, 5], [0.8, 0.45, 0.2]);
    const {scene} = uploadScene(fixture, reference);
    const {frame, cameraUpload} = addFrame(fixture, scene, AXIS_CAMERA, 3, 3);
    const output = allocateOutputs(fixture, 9);
    fixture.graph.add(new GPUSplatDepth({frame, output: output.output}));
    await fixture.run();

    // Weights .45, .11 and .352. The middle sheet crosses .5, but the first wins by weight.
    // Picking the maximum alpha of .8 would instead select the back sheet.
    expectPixel(await readOutputs(output), 4, {
      expected: (0.45 * 2 + 0.11 * 5 + 0.352 * 8) / 0.912,
      median: 5,
      firstSurface: 5,
      maximumWeight: 2
    });
    const camera = {...AXIS_CAMERA, near: 6};
    cameraUpload.buffer.write(getGPUSplatCameraParameterValues(camera), 4);
    await fixture.run();
    expectPixel(await readOutputs(output), 4, {
      expected: 8,
      median: 8,
      firstSurface: 8,
      maximumWeight: 8
    });
  } finally {
    fixture.destroy();
  }
});

it('uses the weight residual to pick a winner when both weights round to 0.25', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, opacityUpload} = uploadScene(fixture, makeSheetScene([5, 2], [1 / 3, 0.25]));
    const camera = {...AXIS_CAMERA, principalPoint: [0.5, 0.5] as const};
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(new GPUSplatDepth({frame, output: output.output}));
    await fixture.run();
    // 0.75 * f32(1/3) = 0.25 + 2^-27. A high-word comparison would keep the near row.
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 5
    });
    opacityUpload.buffer.write(Float32Array.of(Math.fround(1 / 3) - 2 ** -25, 0.25));
    await fixture.run();
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 2
    });
  } finally {
    fixture.destroy();
  }
});

it('finds the ray-plane peak on a grazing view and uses true per-pixel perspective range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {width, height, scales, quaternion} = rayOracle;
    const eye = rayOracle.eye as [number, number, number];
    const target = rayOracle.position as [number, number, number];
    const camera = {
      ...getSplatLookAtCamera({
        eye,
        target,
        width,
        height,
        verticalFieldOfViewDegrees: 60,
        near: 0.1,
        far: 32
      }),
      focalLength: [8, 10] as const
    };
    const orthographic: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: camera.viewMatrix,
      principalPoint: camera.principalPoint,
      pixelSize: [0.2, 0.3],
      near: camera.near,
      far: camera.far
    };
    const reference = {
      positions: target,
      scales,
      rotations: quaternion,
      opacities: [0.95],
      mask: [1]
    };
    const {scene, scaleUpload} = uploadScene(fixture, reference);
    const {frame, cameraUpload} = addFrame(fixture, scene, camera, width, height);
    const {frame: parallelFrame} = addFrame(
      fixture,
      scene,
      orthographic,
      width,
      height,
      'parallel-frame'
    );
    const center = allocateOutputs(fixture, width * height);
    const peak = allocateOutputs(fixture, width * height);
    const range = allocateOutputs(fixture, width * height);
    const parallel = allocateOutputs(fixture, width * height);
    const rangeSettings = fixture.view('float32', getGPUSplatDepthParameterValues(), 8);
    fixture.graph.add(new GPUSplatDepth({id: 'center', frame, output: center.output}));
    fixture.graph.add(
      new GPUSplatDepth({id: 'peak', frame, splatDepth: 'ray-maximum', scene, output: peak.output})
    );
    fixture.graph.add(
      new GPUSplatDepth({
        id: 'range',
        frame,
        depthKind: 'range',
        splatDepth: 'ray-maximum',
        scene,
        parameters: rangeSettings.view,
        output: range.output
      })
    );
    fixture.graph.add(
      new GPUSplatDepth({
        id: 'parallel',
        frame: parallelFrame,
        splatDepth: 'ray-maximum',
        scene,
        output: parallel.output
      })
    );
    await fixture.run();

    const [centerValues, peakValues, rangeValues, parallelValues] = await Promise.all(
      [center, peak, range, parallel].map(readOutputs)
    );
    const referenceFrame = computeSplatFrameOnCPU(reference, camera, frame);
    const parallelReference = computeSplatFrameOnCPU(reference, orthographic, parallelFrame);
    compositeSplatImageOnCPU(referenceFrame).forEach((pixel, index) => {
      const positionX = (index % width) + 0.5;
      const positionY = Math.floor(index / width) + 0.5;
      const rangeFactor = Math.hypot((positionX - width / 2) / 8, (positionY - height / 2) / 10, 1);
      expectPixel(
        centerValues,
        index,
        referenceDepths(pixel, {}, item => item.depth)
      );
      expectPixel(
        peakValues,
        index,
        referenceDepths(pixel, {}, () => rayOracle.perspectiveDepth[index]),
        RAY_DEPTH_TOLERANCE
      );
      expectPixel(
        rangeValues,
        index,
        referenceDepths(pixel, {}, () => rayOracle.perspectiveDepth[index] * rangeFactor),
        RAY_DEPTH_TOLERANCE
      );
    });
    compositeSplatImageOnCPU(parallelReference).forEach((pixel, index) => {
      expectPixel(
        parallelValues,
        index,
        referenceDepths(pixel, {}, () => rayOracle.orthographicDepth[index]),
        RAY_DEPTH_TOLERANCE
      );
    });

    const position = [5.5, 4.5] as const;
    const pixel = 4 * width + 5;
    const {origin, direction} = getSplatRayOnCPU(camera, position);
    // Intersect z_scene = 0 with o + t * r, then project the displacement onto camera forward.
    // As the vertical scale tends to zero the Gaussian's maximum converges to this intersection.
    // Using centre depth everywhere or normalizing the ray without converting t to z fails here.
    const intersectionDistance = -origin[2] / direction[2];
    const forward = [camera.viewMatrix[2], camera.viewMatrix[6], camera.viewMatrix[10]];
    const cameraZ =
      intersectionDistance * forward.reduce((sum, axis, index) => sum + axis * direction[index], 0);
    const centerZ = Math.hypot(...target.map((coordinate, index) => coordinate - eye[index]));
    const allProducts = (depth: number) => ({
      expected: depth,
      median: depth,
      firstSurface: depth,
      maximumWeight: depth
    });
    expectPixel(peakValues, pixel, allProducts(cameraZ), RAY_DEPTH_TOLERANCE);
    expectPixel(centerValues, pixel, allProducts(centerZ));
    expect(Math.abs(cameraZ - centerZ)).toBeGreaterThan(0.5);
    expectPixel(
      rangeValues,
      pixel,
      allProducts(cameraZ * Math.hypot(2 / 8, 1 / 10, 1)),
      RAY_DEPTH_TOLERANCE
    );

    // Reciprocal variance cannot be represented. The same buffers now exercise the centre fallback.
    scaleUpload.buffer.write(new Float32Array([scales[0], scales[1], 2 ** -70]), 8);
    cameraUpload.buffer.write(
      getGPUSplatCameraParameterValues({...camera, focalLength: [9, 11]}),
      4
    );
    rangeSettings.buffer.write(
      getGPUSplatDepthParameterValues({
        minimumOpacity: 0.99,
        firstSurfaceOpacity: 0.99
      }),
      8
    );
    await fixture.run();
    expectPixel(await readOutputs(peak), pixel, allProducts(centerZ));
    expectPixel(
      await readOutputs(range),
      pixel,
      {
        expected: undefined,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: undefined
      },
      RAY_DEPTH_TOLERANCE
    );
  } finally {
    fixture.destroy();
  }
});

it('forwards invalid rows and both candidate losses, then clears them and invalid depths on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = {
      ...makeSheetScene([5, 2, 1, 7], [0.9, 0.4, 0.5, 1.5]),
      scales: [0.75, 0.03, 0.75, 0.75, 0.03, 0.75, -1, 1, 1, 1, 1, 1],
      mask: [1, 1, 1, 0]
    };
    const {scene, scaleUpload} = uploadScene(fixture, reference);
    const camera = {...AXIS_CAMERA, principalPoint: [0.5, 0.5] as const};
    const shortFrame = addFrame(fixture, scene, camera, 1, 1, 'short-frame', 1);
    const longFrame = addFrame(fixture, scene, camera, 1, 1, 'long-frame', 2);
    const dropped = allocateOutputs(fixture, 1);
    const capped = allocateOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepth({
        id: 'dropped',
        frame: shortFrame.frame,
        maximumTileSplats: 2,
        output: dropped.output
      })
    );
    fixture.graph.add(
      new GPUSplatDepth({
        id: 'capped',
        frame: longFrame.frame,
        maximumTileSplats: 1,
        output: capped.output
      })
    );
    await fixture.run();
    expect(await readIntegers(shortFrame.overflow.buffer), 'frame lost a pair').toEqual([1]);
    expect(await readIntegers(longFrame.overflow.buffer), 'walk cap only').toEqual([0]);
    for (const output of [dropped, capped]) {
      expect(await readIntegers(output.candidateOverflow.buffer, 4)).toEqual([1]);
      expect(await readIntegers(output.invalidCount.buffer, 8)).toEqual([1]);
    }
    expectPixel(await readOutputs(dropped), 0, {
      expected: 5,
      median: 5,
      firstSurface: 5,
      maximumWeight: 5
    });
    expectPixel(await readOutputs(capped), 0, {
      expected: 2,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 2
    });

    for (const input of [shortFrame, longFrame])
      input.cameraUpload.buffer.write(getGPUSplatCameraParameterValues({...camera, near: 8}), 4);
    // Fix the invalid unmasked row; the masked bad opacity remains excluded from the count.
    scaleUpload.buffer.write(new Float32Array([1]), 8 + 6 * 4);
    await fixture.run();
    for (const output of [dropped, capped]) {
      expect(await readIntegers(output.candidateOverflow.buffer, 4)).toEqual([0]);
      expect(await readIntegers(output.invalidCount.buffer, 8)).toEqual([0]);
      expectPixel(await readOutputs(output), 0, {
        expected: undefined,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: undefined
      });
    }
  } finally {
    fixture.destroy();
  }
});

const IDENTITY_VIEW_MATRIX = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] as const;

const IDENTITY_ORTHOGRAPHIC: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: IDENTITY_VIEW_MATRIX,
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0,
  far: 6000
};

const IDENTITY_PERSPECTIVE = {
  kind: 'perspective',
  viewMatrix: IDENTITY_VIEW_MATRIX,
  focalLength: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0.125,
  far: 32
} as const;

it('crosses an exact first-surface threshold and preserves a value one float32 step below median', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, opacityUpload} = uploadScene(fixture, makeSheetScene([2, 5], [0.4, 0.9]));
    const camera = {...AXIS_CAMERA, principalPoint: [0.5, 0.5] as const};
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1);
    const settings = fixture.view(
      'float32',
      getGPUSplatDepthParameterValues({firstSurfaceOpacity: 0.4})
    );
    fixture.graph.add(new GPUSplatDepth({frame, output: output.output, parameters: settings.view}));
    await fixture.run();
    // Reconstructing opacity as 1 - (1 - alpha) rounds alpha below the identical threshold.
    expectPixel(await readOutputs(output), 0, {
      expected: (0.4 * 2 + 0.54 * 5) / 0.94,
      median: 5,
      firstSurface: 2,
      maximumWeight: 5
    });

    opacityUpload.buffer.write(Float32Array.of(0.5 - 2 ** -25, 0));
    await fixture.run();
    // The complement of this alpha rounds to 0.5; the alpha itself is one step below.
    expectPixel(await readOutputs(output), 0, {
      expected: 2,
      median: undefined,
      firstSurface: 2,
      maximumWeight: 2
    });
  } finally {
    fixture.destroy();
  }
});

it('uses the packed cap and rejects opacity one in the oracle and every Depth product', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = {
      positions: [0, 0, 2],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    };
    const camera = IDENTITY_ORTHOGRAPHIC;
    const {scene} = uploadScene(fixture, reference);
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1);
    const capWord = Math.fround(0.99);
    const parameters = fixture.view('float32', new Float32Array(3));
    fixture.graph.add(
      new GPUSplatDepth({frame, parameters: parameters.view, output: output.output})
    );
    const [pixel] = compositeSplatImageOnCPU(computeSplatFrameOnCPU(reference, camera, frame));
    const validDepths = {expected: 2, median: 2, firstSurface: 2, maximumWeight: 2};
    const missingDepths = {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    };
    for (const [settings, expected] of [
      [{minimumOpacity: capWord, firstSurfaceOpacity: capWord}, validDepths],
      [
        {minimumOpacity: capWord, firstSurfaceOpacity: 1},
        {...validDepths, firstSurface: undefined}
      ],
      [{minimumOpacity: 1, firstSurfaceOpacity: capWord}, missingDepths]
    ] as const) {
      const oracle = referenceDepths(pixel, settings, item => item.depth);
      expect(oracle).toEqual(expected);
      parameters.buffer.write(getGPUSplatDepthParameterValues(settings));
      await fixture.run();
      expectPixel(await readOutputs(output), 0, oracle, 0);
    }
  } finally {
    fixture.destroy();
  }
});

it('selects the third sheet at exact final opacity after a capped visit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = {
      positions: [0, 0, 1, 0, 0, 2, 0, 0, 3],
      scales: [1, 1, 1, 1, 1, 1, 1, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 25 / 32, 7 / 32]
    };
    const {scene} = uploadScene(fixture, reference);
    const {frame} = addFrame(fixture, scene, IDENTITY_ORTHOGRAPHIC, 1, 1);
    const output = allocateOutputs(fixture, 1, ['median', 'firstSurface', 'maximumWeight']);
    // The last complement product is (1/100) * (7/32) * (25/32) = 7/4096.
    const cutoff = 1 - 7 / 4096;
    const settings = {minimumOpacity: cutoff, firstSurfaceOpacity: cutoff};
    const parameters = fixture.view('float32', getGPUSplatDepthParameterValues(settings));
    fixture.graph.add(
      new GPUSplatDepth({frame, parameters: parameters.view, output: output.output})
    );
    const [pixel] = compositeSplatImageOnCPU(
      computeSplatFrameOnCPU(reference, IDENTITY_ORTHOGRAPHIC, frame)
    );
    const oracle = referenceDepths(pixel, settings, item => item.depth);
    expect(oracle).toMatchObject({median: 1, firstSurface: 3, maximumWeight: 1});
    await fixture.run();
    expectPixel(await readOutputs(output), 0, oracle, 0);
  } finally {
    fixture.destroy();
  }
});

it('matches the coverage validity bit below and at exact opacity equality', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, opacityUpload} = uploadScene(fixture, {
      ...makeSheetScene([2, 5], [0.75, 0.75 - 2 ** -24]),
      positions: [0, 0, 2, 0, 0, 5]
    });
    const {frame} = addFrame(fixture, scene, IDENTITY_ORTHOGRAPHIC, 1, 1);
    const output = allocateOutputs(fixture, 1, ['expected']);
    const opacity = fixture.view('float32', new Float32Array(1));
    const validity = fixture.view('uint32', new Uint32Array(1));
    const minimumOpacity = 0.9375;
    fixture.graph.add(new GPUSplatDepth({frame, minimumOpacity, output: output.output}));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame,
        minimumOpacity,
        output: {
          opacity: opacity.view,
          validity: validity.view,
          status: {candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view}
        }
      })
    );
    await fixture.run();
    // The published opacity rounds to the threshold, but the true opacity is 0.9375 - 2^-26.
    expect(await readFloats(opacity.buffer)).toEqual([minimumOpacity]);
    expect(await readIntegers(validity.buffer)).toEqual([0]);
    expect((await readOutputs(output)).expected).toEqual({depth: [0], validity: [0]});

    opacityUpload.buffer.write(Float32Array.of(0.75, 0.75));
    await fixture.run();
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expectPixel(await readOutputs(output), 0, {
      expected: 2.6,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'image sheets', depths: [2, 5, 9], alphas: [7 / 256, 0.4859437644481659, 0.5]},
  {name: 'first terrain stack', depths: [1, 4, 8], alphas: [0.25, 0.3333333134651184, 0.5]},
  {name: 'second terrain stack', depths: [1, 4, 8], alphas: [0.03125, 0.4838709533214569, 0.5]},
  {
    name: 'on-axis ray stack',
    depths: [1, 2, 3],
    alphas: [0.009999999776482582, 0.49494948983192444, 0.75]
  }
])('selects the third sheet when the $name prefix is below half opacity', async ({
  depths,
  alphas
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: depths.flatMap(depth => [0, 0, depth]),
      scales: depths.flatMap(() => [1, 1, 1]),
      rotations: depths.flatMap(() => [1, 0, 0, 0]),
      opacities: alphas
    });
    const {frame} = addFrame(fixture, scene, IDENTITY_ORTHOGRAPHIC, 1, 1, undefined, undefined, {
      lowPassVariance: 0
    });
    const output = allocateOutputs(fixture, 1, ['median', 'firstSurface']);
    fixture.graph.add(new GPUSplatDepth({frame, firstSurfaceOpacity: 0.5, output: output.output}));
    await fixture.run();
    // Independent float64 prefix checks for the exact uploaded words.
    const remaining = (1 - alphas[0]) * (1 - alphas[1]);
    expect(remaining).toBeGreaterThan(0.5);
    expect(remaining * (1 - alphas[2])).toBeLessThan(0.5);
    expectPixel(
      await readOutputs(output),
      0,
      {
        expected: undefined,
        median: depths[2],
        firstSurface: depths[2],
        maximumWeight: undefined
      },
      0
    );
  } finally {
    fixture.destroy();
  }
});

it('defaults to the terrain first-surface crossing and keeps weak expected depths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 0, cellSize: 1},
      {topElevation: 10, bottomElevation: 0}
    );
    const {scene, opacityUpload} = uploadScene(fixture, {
      ...makeSheetScene([1, 8], [0.2, 0.8]),
      positions: [0.5, -0.5, 9, 0.5, -0.5, 2]
    });
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1, ['expected', 'firstSurface']);
    fixture.graph.add(new GPUSplatDepth({frame, output: output.output}));
    await fixture.run();
    // The horizontal sheet peaks coincide with their centre depths. Elevation is 10 - 8 = 2.
    expect((await readOutputs(output)).firstSurface).toEqual({depth: [8], validity: [1]});

    opacityUpload.buffer.write(Float32Array.of(0.25, 0));
    await fixture.run();
    expectPixel(
      await readOutputs(output),
      0,
      {
        expected: 1,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: undefined
      },
      0
    );
  } finally {
    fixture.destroy();
  }
});

it('matches DSM and Profile at a zero first-surface threshold and clears zero-only depths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const topElevation = 10;
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 0, cellSize: 1},
      {topElevation, bottomElevation: 0}
    );
    const {scene} = uploadScene(fixture, {
      ...makeSheetScene([2, 5], [0, 0.75]),
      positions: [0.5, -0.5, 8, 0.5, -0.5, 5]
    });
    const {frame, cameraUpload} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepth({
        frame,
        output: output.output,
        minimumAlpha: 0,
        firstSurfaceOpacity: 0,
        minimumOpacity: 0
      })
    );
    const dsmElevation = fixture.view('float32', new Float32Array(1));
    const dsmValidity = fixture.view('uint32', new Uint32Array(1));
    const profileElevation = fixture.view('float32', new Float32Array(1));
    const profileStatus = fixture.view('uint32', new Uint32Array(1));
    const stations = fixture.graph.createDataView(
      fixture.view('float32', Float32Array.of(0.5, -0.5)).view.buffer,
      {format: 'float32x2', length: 1}
    );
    const terrainStatus = () => ({
      validCount: fixture.view('uint32', new Uint32Array(1)).view,
      candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view
    });
    fixture.graph.add(
      new GPUSplatToDSM({
        frame,
        splatDepth: 'center',
        parameters: fixture.view('float32', Float32Array.of(0, 0, 0, 1 / 255)).view,
        output: {elevations: dsmElevation.view, validity: dsmValidity.view, status: terrainStatus()}
      })
    );
    fixture.graph.add(
      new GPUSplatElevationProfile({
        frame,
        splatDepth: 'center',
        stations,
        parameters: fixture.view('float32', Float32Array.of(0, 0, 0)).view,
        output: {
          elevations: profileElevation.view,
          rowStatus: profileStatus.view,
          opacity: fixture.view('float32', new Float32Array(1)).view,
          dispersion: fixture.view('float32', new Float32Array(1)).view,
          status: {
            validCount: fixture.view('uint32', new Uint32Array(1)).view,
            candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    await fixture.run();
    const actual = await readOutputs(output);
    expectPixel(actual, 0, {
      expected: 5,
      median: 5,
      firstSurface: 5,
      maximumWeight: 5
    });
    const firstSurfaceElevation = topElevation - (actual.firstSurface?.depth[0] ?? NaN);
    expect(await readIntegers(dsmValidity.buffer)).toEqual([1]);
    expect(await readIntegers(profileStatus.buffer)).toEqual([0]);
    expect(await readFloats(dsmElevation.buffer)).toEqual([firstSurfaceElevation]);
    expect(await readFloats(profileElevation.buffer)).toEqual([firstSurfaceElevation]);

    // Replay the same frame with only the zero-alpha row in range.
    cameraUpload.buffer.write(
      getGPUSplatCameraParameterValues(
        getSplatNadirCamera(
          {width: 1, height: 1, westEdge: 0, northEdge: 0, cellSize: 1},
          {topElevation, bottomElevation: 7}
        )
      ),
      4
    );
    await fixture.run();
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {splatDepth: 'center', depth: 2, alpha: 0.75, firstSurfaceOpacity: 0.5, minimumOpacity: 0.875},
  {splatDepth: 'ray-maximum', depth: 5, alpha: 0.6, firstSurfaceOpacity: 0.5, minimumOpacity: 0.7},
  {splatDepth: 'center', depth: 2, alpha: 0.25, firstSurfaceOpacity: 0.1, minimumOpacity: 0.5}
] as const)('gates every $splatDepth depth at final opacity $minimumOpacity', async ({
  splatDepth,
  depth,
  alpha,
  firstSurfaceOpacity,
  minimumOpacity
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const topElevation = 10;
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 0, cellSize: 1},
      {topElevation, bottomElevation: 0}
    );
    const {scene} = uploadScene(fixture, {
      positions: [0.5, -0.5, topElevation - depth],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [alpha]
    });
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const mode = splatDepth === 'center' ? {splatDepth} : {splatDepth, scene};
    const settings = {firstSurfaceOpacity, minimumOpacity};
    const depthSettings = fixture.view('float32', getGPUSplatDepthParameterValues(settings));
    const dsmSettings = fixture.view('float32', getGPUSplatToDSMParameterValues(settings));
    const profileSettings = fixture.view(
      'float32',
      getGPUSplatElevationProfileParameterValues(settings)
    );
    const output = allocateOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepth({frame, ...mode, parameters: depthSettings.view, output: output.output})
    );
    const dsmElevation = fixture.view('float32', new Float32Array(1));
    const dsmValidity = fixture.view('uint32', new Uint32Array(1));
    const profileElevation = fixture.view('float32', new Float32Array(1));
    const profileStatus = fixture.view('uint32', new Uint32Array(1));
    const scalar = () => fixture.view('uint32', new Uint32Array(1)).view;
    const stations = fixture.graph.createDataView(
      fixture.view('float32', Float32Array.of(0.5, -0.5)).view.buffer,
      {format: 'float32x2', length: 1}
    );
    fixture.graph.add(
      new GPUSplatToDSM({
        frame,
        ...mode,
        parameters: dsmSettings.view,
        output: {
          elevations: dsmElevation.view,
          validity: dsmValidity.view,
          status: {validCount: scalar(), candidateOverflow: scalar()}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatElevationProfile({
        frame,
        ...mode,
        stations,
        parameters: profileSettings.view,
        output: {
          elevations: profileElevation.view,
          rowStatus: profileStatus.view,
          opacity: fixture.view('float32', new Float32Array(1)).view,
          dispersion: fixture.view('float32', new Float32Array(1)).view,
          status: {validCount: scalar(), candidateOverflow: scalar()}
        }
      })
    );
    await fixture.run();
    expectPixel(
      await readOutputs(output),
      0,
      {
        expected: undefined,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: undefined
      },
      0
    );
    expect(await readIntegers(dsmValidity.buffer)).toEqual([0]);
    expect(await readIntegers(profileStatus.buffer)).toEqual([
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.NO_SURFACE
    ]);

    const atEquality = {firstSurfaceOpacity, minimumOpacity: alpha};
    depthSettings.buffer.write(getGPUSplatDepthParameterValues(atEquality));
    dsmSettings.buffer.write(getGPUSplatToDSMParameterValues(atEquality));
    profileSettings.buffer.write(getGPUSplatElevationProfileParameterValues(atEquality));
    await fixture.run();
    expectPixel(
      await readOutputs(output),
      0,
      {
        expected: depth,
        median: alpha >= 0.5 ? depth : undefined,
        firstSurface: depth,
        maximumWeight: depth
      },
      0
    );
    expect(await readIntegers(dsmValidity.buffer)).toEqual([1]);
    expect(await readIntegers(profileStatus.buffer)).toEqual([
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID
    ]);
    expect(await readFloats(dsmElevation.buffer)).toEqual([topElevation - depth]);
    expect(await readFloats(profileElevation.buffer)).toEqual([topElevation - depth]);
  } finally {
    fixture.destroy();
  }
});

it('reproduces the common depth of a long stack whose small weights still contribute', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 130;
    const weightsScene: SplatReferenceScene = {
      positions: Array.from({length: rowCount}, () => [0, 0, 5000]).flat(),
      scales: Array.from({length: rowCount}, () => [1, 1, 1]).flat(),
      rotations: Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat(),
      opacities: Array.from({length: rowCount}, (_, row) => (row < 2 ? 63 / 64 : 0.00015))
    };
    const {scene} = uploadScene(fixture, weightsScene);
    const {frame} = addFrame(fixture, scene, IDENTITY_ORTHOGRAPHIC, 1, 1);
    const output = allocateOutputs(fixture, 1, ['expected']);
    const settings = {minimumAlpha: 0.0001};
    const reference = compositeSplatImageOnCPU(
      computeSplatFrameOnCPU(weightsScene, IDENTITY_ORTHOGRAPHIC, frame),
      settings
    )[0];
    expect(
      reference.contributions,
      `oracle transmittance: ${reference.transmittance}`
    ).toHaveLength(rowCount);
    fixture.graph.add(new GPUSplatDepth({frame, output: output.output, ...settings}));
    await fixture.run();
    // Independent rounding of sum(w*d) and sum(w) made this return approximately 4999.962.
    expectPixel(
      await readOutputs(output),
      0,
      {
        expected: 5000,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: undefined
      },
      0
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves the zero principal component of a grazing ray after exact quarter-turns in both directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, rotationUpload} = uploadScene(fixture, {
      positions: [1 / 1024, 0, 10],
      scales: [100, 1, 1 / 1024],
      rotations: [1, 0, 1, 0],
      opacities: [0.9]
    });
    const {frame} = addFrame(fixture, scene, IDENTITY_ORTHOGRAPHIC, 1, 1);
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({frame, output: output.output, splatDepth: 'ray-maximum', scene})
    );
    // Both quarter-turns swap the x and z principal axes up to sign. With diagonal
    // precision, the depth is Pzz * 10 / Pzz, regardless of the off-axis centre.
    const expected = {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 10
    };
    await fixture.run();
    expectPixel(await readOutputs(output), 0, expected);
    // Replay the opposite quarter-turn with an unnormalized quaternion and signed zero.
    rotationUpload.buffer.write(Float32Array.of(2, -0, -2, 0), 16);
    await fixture.run();
    expectPixel(await readOutputs(output), 0, expected);
  } finally {
    fixture.destroy();
  }
});

it('keeps an orthographic ray maximum after translating the scene and camera together', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatOrthographicCamera = {
      ...IDENTITY_ORTHOGRAPHIC,
      principalPoint: [0.25, 0.5],
      pixelSize: [1 / 1024, 1]
    };
    const {scene, positionUpload} = uploadScene(fixture, {
      positions: [0, 0, 10],
      scales: [1 / 1024, 1, 100],
      rotations: [1, 0, 1 / 1024, 0],
      opacities: [0.9]
    });
    const {frame, cameraUpload} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({frame, output: output.output, splatDepth: 'ray-maximum', scene})
    );
    // With ray origin x=1/4096, the precision quotient gives 10 - P_zx/(4096*P_zz).
    const expected = {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 10.12499676
    };
    await fixture.run();
    expectPixel(await readOutputs(output), 0, expected);
    positionUpload.buffer.write(Float32Array.of(8192, 0, 10), 4);
    cameraUpload.buffer.write(
      getGPUSplatCameraParameterValues({
        ...camera,
        viewMatrix: [...IDENTITY_VIEW_MATRIX.slice(0, 12), -8192, 0, 0, 1]
      }),
      4
    );
    await fixture.run();
    // Adding the subpixel offset to -8192 first rounds it away and gives approximately 10.
    expectPixel(await readOutputs(output), 0, expected);
  } finally {
    fixture.destroy();
  }
});

it('keeps the correct orthographic peak when oblique camera offsets round to the same word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const smallTilt = 2 ** -25;
    const {scene} = uploadScene(fixture, {
      positions: [-smallTilt, 0, 1],
      scales: [smallTilt, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const camera: GPUSplatOrthographicCamera = {
      ...IDENTITY_ORTHOGRAPHIC,
      viewMatrix: [1, 0, smallTilt, 0, 0, 1, 0, 0, -smallTilt, 0, 1, 0, 1, 0, 1, 1],
      principalPoint: [-0.5, 0.5],
      far: 4
    };
    const {frame} = addFrame(fixture, scene, camera, 1, 1, undefined, undefined, {
      lowPassVariance: 0.3
    });
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({frame, scene, splatDepth: 'ray-maximum', output: output.output})
    );
    await fixture.run();
    // The exact x offsets are 1 + smallTilt and 1. The centre cancels their difference.
    // Restoring its x component because the encoded offsets both equal 1 selects z 0.5.
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: 1
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    translation: 4096,
    center: 2 ** -13,
    depth: 10,
    scale: 1 / 1024,
    tilt: 1 / 1024,
    longScale: 100,
    alpha: 0.9,
    far: 20,
    lowPassVariance: 0.3,
    peak: 9.937502
  },
  {
    translation: 1,
    center: 2 ** -24,
    depth: 2,
    scale: 2 ** -24,
    tilt: 2 ** -25,
    longScale: 1,
    alpha: 1,
    far: 4,
    lowPassVariance: 0,
    peak: 1.5
  }
])('pins the orthographic displacement limit at translation $translation', async ({
  translation,
  center,
  depth,
  scale,
  tilt,
  longScale,
  alpha,
  far,
  lowPassVariance,
  peak
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: [center, 0, depth],
      scales: [scale, 1, longScale],
      rotations: [1, 0, tilt, 0],
      opacities: [alpha]
    });
    const camera: GPUSplatOrthographicCamera = {
      ...IDENTITY_ORTHOGRAPHIC,
      viewMatrix: [...IDENTITY_VIEW_MATRIX.slice(0, 12), translation, 0, 0, 1],
      principalPoint: [0.5 - translation, 0.5],
      far
    };
    const {frame} = addFrame(fixture, scene, camera, 1, 1, undefined, undefined, {lowPassVariance});
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({frame, scene, splatDepth: 'ray-maximum', output: output.output})
    );

    // Both cameras encode a centre-pixel ray from the origin in the +z direction.
    const scalar = () => fixture.view('uint32', new Uint32Array(1)).view;
    const grid = new GPUSplatRayGrid({
      dimensions: [1, 1, 1],
      scene,
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({
          origin: [-8, -8, -8],
          cellSize: 32
        })
      ).view,
      output: {
        cellOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: scalar(),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar()
        }
      }
    });
    fixture.graph.add(grid);
    const hit = fixture.view('float32', new Float32Array(1));
    const rayLoss = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUSplatRaycast({
        rayGrid: grid.port,
        scene,
        origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
        directions: fixture.view('float32x3', Float32Array.of(0, 0, 1)).view,
        tMax: far,
        hitMode: 'maximum-weight',
        output: {hitDistances: hit.view, status: {candidateOverflow: rayLoss.view}}
      })
    );
    await fixture.run();
    // Depth loses the centre x in the intermediate sum. Raycast samples the
    // scene-space ray directly and can still resolve the offset.
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: depth
    });
    expect(Math.abs((await readFloats(hit.buffer))[0] - peak)).toBeLessThanOrEqual(DEPTH_TOLERANCE);
    expect(await readIntegers(rayLoss.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'unequal square-pair cancellation on z',
    camera: IDENTITY_ORTHOGRAPHIC,
    position: [0.125, 0, 2],
    scales: [1, 1, 2 ** -14],
    quaternion: [1, 5, 5, 7],
    depth: 2
  },
  {
    name: 'ray-walk thin Gaussian on z',
    camera: IDENTITY_ORTHOGRAPHIC,
    position: [2 ** -20, 0, 1],
    scales: [1, 1, 2 ** -20],
    quaternion: [1, 5, 5, 7],
    depth: 1
  },
  {
    name: 'unequal square-pair cancellation on x',
    camera: {
      ...IDENTITY_ORTHOGRAPHIC,
      viewMatrix: [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    },
    position: [2, 0.125, 0],
    scales: [2 ** -14, 1, 1],
    quaternion: [1, 7, 5, 5],
    depth: 2
  }
])('shares the Frame rotation for $name', async ({camera, position, scales, quaternion, depth}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: position,
      scales,
      rotations: quaternion,
      opacities: [0.75]
    });
    const {frame} = addFrame(fixture, scene, camera, 1, 1);
    const output = allocateOutputs(fixture, 1, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({frame, scene, splatDepth: 'ray-maximum', output: output.output})
    );
    await fixture.run();
    // (1² + 7² - 5² - 5²) / 100 is zero. The other two axes have equal unit scale,
    // so the ray maximum has the centre depth even with displacement across the thin axis.
    expectPixel(await readOutputs(output), 0, {
      expected: undefined,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: depth
    });
    expect(await readIntegers(output.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps frame depth outside the ray Mahalanobis cutoff within a listed tile', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: [0.5, 0.5, 2],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const {frame} = addFrame(
      fixture,
      scene,
      {...IDENTITY_ORTHOGRAPHIC, principalPoint: [0, 0]},
      16,
      16,
      undefined,
      undefined,
      {tileSize: 16, lowPassVariance: 0, supportSigma: 1}
    );
    const output = allocateOutputs(fixture, 256, ['expected']);
    const cutoff = Math.exp(-2);
    const settings = fixture.view(
      'float32',
      getGPUSplatDepthParameterValues({
        minimumOpacity: cutoff - 2e-7
      })
    );
    fixture.graph.add(new GPUSplatDepth({frame, parameters: settings.view, output: output.output}));
    await fixture.run();
    // Frame alpha at (2.5, 0.5) is exp(-2), whereas the one-sigma ray support rejects m²=4.
    expect((await readOutputs(output)).expected?.validity[2]).toBe(1);
    expect((await readOutputs(output)).expected?.depth[2]).toBe(2);
    settings.buffer.write(getGPUSplatDepthParameterValues({minimumOpacity: cutoff + 2e-7}));
    await fixture.run();
    expect((await readOutputs(output)).expected?.validity[2]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes signed range from z and a mathematical peak from a forward observation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: [2, 0, 2],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const {frame} = addFrame(fixture, scene, IDENTITY_PERSPECTIVE, 2, 1);
    const rangeOutput = allocateOutputs(fixture, 2, ['expected']);
    const zOutput = allocateOutputs(fixture, 2, ['expected']);
    const range = new GPUSplatDepth({
      id: 'range-depth',
      frame,
      depthKind: 'range',
      output: rangeOutput.output
    });
    const z = new GPUSplatDepth({id: 'camera-depth', frame, output: zOutput.output});

    const zeroScene = uploadScene(fixture, {
      positions: [1, 0, 1],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    }).scene;
    const zeroCamera = {
      ...IDENTITY_PERSPECTIVE,
      principalPoint: [1.5, 0.5] as const,
      near: 0.1,
      far: 10
    };
    const {frame: zeroFrame, cameraUpload: zeroCameraUpload} = addFrame(
      fixture,
      zeroScene,
      zeroCamera,
      1,
      1,
      'zero-frame'
    );
    const zeroOutput = allocateOutputs(fixture, 1, ['expected']);
    const zero = new GPUSplatDepth({
      id: 'zero-depth',
      frame: zeroFrame,
      scene: zeroScene,
      splatDepth: 'ray-maximum',
      output: zeroOutput.output
    });
    for (const producer of [range, z, zero]) fixture.graph.add(producer);

    const unproject = (id: string, producer: GPUSplatDepth) => {
      const raster = producer.port.expected;
      if (!raster || raster.depthKind !== 'z') throw new Error('Unprojection requires a z raster');
      const {cameraKind, cameraParameters, width, height, depth, validity, depthKind} = raster;
      const input = {cameraKind, cameraParameters, width, height, depth, validity, depthKind};
      const positions = fixture.view('float32x3', new Float32Array(width * height * 3));
      const pointValidity = fixture.view('uint32', new Uint32Array(width * height));
      const invalidCount = fixture.view('uint32', new Uint32Array(1));
      fixture.graph.add(
        new GPUSplatDepthToPointCloud({
          ...input,
          id,
          output: {
            positions: positions.view,
            validity: pointValidity.view,
            status: {invalidDepthCount: invalidCount.view}
          }
        })
      );
      return {positions, pointValidity, invalidCount};
    };
    const forward = unproject('forward-points', z);
    const nonforward = unproject('zero-points', zero);
    await fixture.run();
    expect(range.port.expected?.depthKind).toBe('range');
    expectPixel(await readOutputs(rangeOutput), 1, {
      expected: 2 * Math.SQRT2,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    });
    expect((await readIntegers(forward.pointValidity.buffer))[1]).toBe(1);
    expect((await readFloats(forward.positions.buffer)).slice(3)).toEqual([2, 0, 2]);
    // (-1, 0, 1) dot (1, 0, 1) is exactly zero. The raster peak is valid but unusable as a point.
    expect((await readOutputs(zeroOutput)).expected).toEqual({depth: [0], validity: [1]});
    expect(await readIntegers(nonforward.pointValidity.buffer)).toEqual([0]);
    expect(await readIntegers(nonforward.invalidCount.buffer)).toEqual([1]);

    zeroCameraUpload.buffer.write(
      getGPUSplatCameraParameterValues({...zeroCamera, principalPoint: [1.75, 0.5]}),
      4
    );
    await fixture.run();
    // The shifted ray (-5/4, 0, 1) has peak (-1/4) / (41/16) = -4/41.
    expectPixel(await readOutputs(zeroOutput), 0, {
      expected: -4 / 41,
      median: undefined,
      firstSurface: undefined,
      maximumWeight: undefined
    });
    expect(await readIntegers(nonforward.pointValidity.buffer)).toEqual([0]);
    expect(await readIntegers(nonforward.invalidCount.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

const RAY_REVIEW_CASES = [
  {
    name: 'ignores the tiny scale on an axis perpendicular to the ray',
    reference: {
      positions: [0, 0, 2],
      scales: [1, 2 ** -70, 1],
      rotations: [1, 0, 0, 0],
      opacities: [0.9]
    },
    depthKind: 'z',
    depth: 1,
    contributingRow: 0
  },
  {
    name: 'keeps the signed perspective range of a peak behind the camera',
    reference: {
      positions: [-2, 0, 1],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [0.9]
    },
    depthKind: 'range',
    depth: -0.5 * Math.SQRT2,
    contributingRow: 0
  },
  {
    name: 'reads the contributing row across all three strided scene columns',
    reference: {
      positions: [0, 0, 2, 0, 0, 4],
      scales: [1, 1, 1, 4, 1, 2],
      rotations: [1, 0, 0, 0, 1, 0, 0, 1],
      opacities: [0.9, 0.9],
      mask: [0, 1]
    },
    depthKind: 'z',
    depth: 0.8,
    contributingRow: 1
  }
] as const;

it.each(RAY_REVIEW_CASES)('$name', async ({reference, depthKind, depth, contributingRow}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, reference);
    const {frame} = addFrame(fixture, scene, IDENTITY_PERSPECTIVE, 2, 1);
    const output = allocateOutputs(fixture, 2, ['maximumWeight']);
    fixture.graph.add(
      new GPUSplatDepth({
        frame,
        output: output.output,
        depthKind,
        splatDepth: 'ray-maximum',
        scene
      })
    );
    const referenceFrame = computeSplatFrameOnCPU(reference, IDENTITY_PERSPECTIVE, frame);
    const contributions = compositeSplatImageOnCPU(referenceFrame)[1].contributions;
    expect(
      contributions.map(item => item.row),
      `oracle contributions: ${JSON.stringify(contributions)}`
    ).toEqual([contributingRow]);
    await fixture.run();
    // The ray is (1,0,1). The first z quotient is 2/2. The isotropic case gives -1/2
    // before range conversion. The rotated second row gives 1/(1+1/4); ignoring its
    // rotation gives 3.2 and reading row zero gives 1. These terms are exact binary
    // fractions up to the final division or square root. Allow ~17 float32 ULP near one
    // for quaternion normalization, dot products, division and range conversion.
    expectPixel(
      await readOutputs(output),
      1,
      {
        expected: undefined,
        median: undefined,
        firstSurface: undefined,
        maximumWeight: depth
      },
      2e-6
    );
  } finally {
    fixture.destroy();
  }
});
