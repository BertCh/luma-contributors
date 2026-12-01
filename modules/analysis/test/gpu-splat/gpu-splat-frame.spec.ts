// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatNormals,
  GPUSplatToMesh,
  GPUSplatToVoxelGrid,
  GPUSplatTSDFFusion,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  getGPUSplatCameraParameterValues,
  getGPUSplatFrameParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  type GPUSplatCamera,
  type GPUSplatFrameOutput,
  type GPUSplatOrthographicCamera,
  type GPUSplatPerspectiveCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {createSaturatedCountScanNodes} from '../../src/analysis-core/kernels/scan-total';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import obliqueOracle from './gpu-splat-frame-oracle.json';
import {
  computeSplatFrameOnCPU,
  packSplatReferenceFrameForGPU,
  type SplatReferenceFrame,
  type SplatReferenceFrameOptions,
  type SplatReferenceScene
} from './reference/splat-reference';

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const perspective: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  viewMatrix: identity,
  focalLength: [40, 40],
  principalPoint: [15.25, 16.25],
  near: 1,
  far: 20
};
const orthographic: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: identity,
  pixelSize: [1, 1],
  principalPoint: [15.25, 16.25],
  near: -12,
  far: 12
};

type SceneRow = {
  position: readonly [number, number, number];
  scale?: readonly [number, number, number];
  rotation?: readonly [number, number, number, number];
  opacity?: number;
  mask?: number;
};

function makeScene(rows: SceneRow[]) {
  return {
    positions: new Float32Array(rows.flatMap(row => row.position)),
    scales: new Float32Array(rows.flatMap(row => row.scale ?? [1, 1, 1])),
    rotations: new Float32Array(rows.flatMap(row => row.rotation ?? [1, 0, 0, 0])),
    opacities: new Float32Array(rows.map(row => row.opacity ?? 0.75)),
    mask: new Uint32Array(rows.map(row => row.mask ?? 1))
  } satisfies SplatReferenceScene;
}

type FrameFixtureOptions = SplatReferenceFrameOptions & {pairCapacity: number; tileSize: number};

function makeFrameFixture(
  device: Device,
  scene: ReturnType<typeof makeScene>,
  camera: GPUSplatCamera,
  options: FrameFixtureOptions,
  packedSettings = true,
  includeDiagnostics = true
) {
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const {width, height, tileSize, pairCapacity} = options;
  const rowCount = scene.opacities.length;
  const recordWords = rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE;
  const tileOffsetWords = getSplatTileLayout(width, height, tileSize).tileCount + 1;
  // Use nonzero offsets on the numeric inputs to exercise component-word addressing.
  const positions = view('float32x3', scene.positions, 4);
  const scales = view('float32x3', scene.scales, 8);
  const rotationStorage = view(
    'float32',
    scene.rotations.length ? scene.rotations : new Float32Array(4),
    12
  );
  const rotations = graph.createDataView(rotationStorage.view.buffer, {
    format: 'float32x4',
    length: rowCount,
    byteOffset: 12
  });
  const opacities = view('float32', scene.opacities, 4);
  const mask = view('uint32', scene.mask, 4);
  const cameraParameters = view('float32', getGPUSplatCameraParameterValues(camera), 8);
  const parameters = packedSettings
    ? view('float32', getGPUSplatFrameParameterValues(options), 12)
    : undefined;
  const records = view('float32', new Float32Array(recordWords).fill(NaN), 4);
  const tileOffsets = view('uint32', new Uint32Array(tileOffsetWords).fill(0xffffffff), 4);
  const sceneRows =
    pairCapacity > 0
      ? view('uint32', new Uint32Array(pairCapacity).fill(0xffffffff), 8)
      : undefined;
  const pairView =
    sceneRows?.view ??
    graph.createDataView(view('uint32', new Uint32Array([0xffffffff])).view.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 0
    });
  const count = view('uint32', new Uint32Array([0xffffffff]), 4);
  const requiredCount = view('uint32', new Uint32Array([0xffffffff]), 8);
  const overflow = view('uint32', new Uint32Array([0xffffffff]), 12);
  const invalidCount = view('uint32', new Uint32Array([0xffffffff]), 16);
  const precisionCullCount = view('uint32', new Uint32Array([0xffffffff]), 20);
  const output: GPUSplatFrameOutput = {
    records: records.view,
    tileOffsets: tileOffsets.view,
    sceneRows: pairView,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      precisionCullCount: precisionCullCount.view,
      ...(includeDiagnostics ? {invalidCount: invalidCount.view} : {})
    }
  };
  const sceneViews = {
    positions: positions.view,
    scales: scales.view,
    rotations,
    opacities: opacities.view,
    ...(includeDiagnostics ? {mask: mask.view} : {})
  };
  const frame = new GPUSplatFrame({
    scene: sceneViews,
    width,
    height,
    tileSize,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    parameters: parameters?.view,
    lowPassVariance: options.lowPassVariance,
    supportSigma: options.supportSigma,
    output
  });
  graph.add(frame);
  return {
    ...fixture,
    frame: frame.port,
    scene: sceneViews,
    frameInputs: {
      positions: positions.buffer,
      opacities: opacities.buffer,
      rotations: rotationStorage.buffer,
      mask: mask.buffer,
      camera: cameraParameters.buffer,
      settings: parameters?.buffer
    },
    async readFrame() {
      const [
        recordValues,
        offsets,
        rows,
        counts,
        requiredCounts,
        overflowFlags,
        invalidCounts,
        precisionCullCounts
      ] = await Promise.all([
        readFloats(records.buffer, 4),
        readIntegers(tileOffsets.buffer, 4),
        sceneRows ? readIntegers(sceneRows.buffer, 8) : [],
        readIntegers(count.buffer, 4),
        readIntegers(requiredCount.buffer, 8),
        readIntegers(overflow.buffer, 12),
        readIntegers(invalidCount.buffer, 16),
        readIntegers(precisionCullCount.buffer, 20)
      ]);
      return {
        records: recordValues.slice(0, recordWords),
        tileOffsets: offsets,
        sceneRows: rows.slice(0, counts[0]),
        count: counts[0],
        requiredCount: requiredCounts[0],
        overflow: overflowFlags[0],
        invalidCount: invalidCounts[0],
        precisionCullCount: precisionCullCounts[0]
      };
    }
  };
}

type GPUFrameReadback = Awaited<ReturnType<ReturnType<typeof makeFrameFixture>['readFrame']>>;

function expectNear(actual: number, expected: number, tolerance: number, label: string) {
  const evidence = `${label} = ${actual}; expected ${expected} ± ${tolerance}`;
  expect(Number.isFinite(actual) && Number.isFinite(expected), evidence).toBe(true);
  expect(Math.abs(actual - expected), evidence).toBeLessThanOrEqual(tolerance);
}

function expectFrame(actual: GPUFrameReadback, reference: SplatReferenceFrame, label: string) {
  expect(
    {
      count: actual.count,
      required: actual.requiredCount,
      overflow: actual.overflow,
      invalid: actual.invalidCount
    },
    `${label} status`
  ).toEqual({
    count: reference.count,
    required: reference.requiredCount,
    overflow: reference.overflow,
    invalid: reference.invalidCount
  });
  expect(actual.tileOffsets, `${label} CSR offsets`).toEqual([...reference.tileOffsets]);
  expect(actual.sceneRows, `${label} sorted live pair rows`).toEqual([
    ...reference.sceneRows.subarray(0, reference.count)
  ]);
  expect(actual.records.length, `${label} record length`).toBe(reference.recordsFloat64.length);
  for (const [index, expected] of reference.recordsFloat64.entries()) {
    const word = index % GPU_SPLAT_FRAME_RECORD_STRIDE;
    const row = Math.floor(index / GPU_SPLAT_FRAME_RECORD_STRIDE);
    const describeWord = `${label} scene row ${row}, record word ${word}`;
    // Means 1e-3 px, depth 1e-5 scene units, conics relative 1e-4, amplitude 1e-6.
    // Only B that is zero to the oracle's precision receives a cancellation allowance,
    // scaled to sqrt(A * C). Every positive diagonal uses the full relative check.
    // Radii and missing records are exact.
    const recordStart = row * GPU_SPLAT_FRAME_RECORD_STRIDE;
    const crossScale = Math.sqrt(
      reference.recordsFloat64[recordStart + 3] * reference.recordsFloat64[recordStart + 5]
    );
    const conicTolerance =
      word === 4 && Math.abs(expected) <= crossScale * 1e-12
        ? Math.min(crossScale * 1e-7, 1e-7)
        : Math.abs(expected) * 1e-4;
    const tolerance =
      word <= 1 ? 1e-3 : word === 2 ? 1e-5 : word <= 5 ? conicTolerance : word === 6 ? 1e-6 : 0;
    const active = reference.recordsFloat64[row * GPU_SPLAT_FRAME_RECORD_STRIDE + 7] > 0;
    expectNear(actual.records[index], expected, active ? tolerance : 0, describeWord);
  }
}

function record(frame: GPUFrameReadback, row: number, word: number) {
  return frame.records[row * GPU_SPLAT_FRAME_RECORD_STRIDE + word];
}

function getRecordQuadratic(records: ArrayLike<number>, row: number, x: number, y: number) {
  const start = row * GPU_SPLAT_FRAME_RECORD_STRIDE;
  const radius = records[start + 7];
  if (radius === 0) return undefined;
  const offsetX = x - records[start];
  const offsetY = y - records[start + 1];
  return (
    records[start + 3] * offsetX ** 2 +
    2 * records[start + 4] * offsetX * offsetY +
    records[start + 5] * offsetY ** 2
  );
}

it('projects the perspective Jacobian, rotates conics and lists front splats first', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene([
    {position: [0, 0, 8], scale: [0.35, 0.35, 0.35]},
    {position: [0, 0, 4], scale: [0.35, 0.35, 0.35]},
    {position: [0, 0, 4], scale: [0.2, 0.55, 0.17]},
    {position: [0, 0, 4], scale: [0.2, 0.55, 0.17], rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2]},
    {
      position: [0.9, -0.65, 5],
      scale: [0.27, 0.49, 0.4],
      rotation: [0.9, 0.21, 0.38, -0.14],
      mask: 2
    },
    {position: [1000, 0, 6], scale: [0.1, 0.1, 0.1]},
    {position: [0, 0, 0.3]},
    {position: [NaN, 0, 4]},
    {position: [0, 0, 4], scale: [-1, 1, 1], mask: 0}
  ]);
  const options = {width: 46, height: 42, tileSize: 16, pairCapacity: 100};
  const fixture = makeFrameFixture(device, scene, perspective, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, perspective, options), 'perspective');
    expect(result.invalidCount, 'masked invalid row is excluded').toBe(1);

    // A pinhole implementation missing the 1/z term or the 0.3 pixel blur fails this equation.
    const axisConic = 1 / (((40 * 0.35) / 8) ** 2 + 0.3);
    expectNear(record(result, 0, 3), axisConic, axisConic * 1e-4, 'optical axis A');
    expectNear(record(result, 0, 4), 0, 1e-7, 'optical axis B');
    expectNear(record(result, 0, 5), axisConic, axisConic * 1e-4, 'optical axis C');
    // Ignoring the quaternion would leave A and C unchanged after a quarter turn.
    expectNear(record(result, 3, 3), record(result, 2, 5), 1e-5, 'quarter turn A');
    expectNear(record(result, 3, 5), record(result, 2, 3), 1e-5, 'quarter turn C');

    // Source order is far then near. Every shared tile must contain the near row first.
    let sharedTiles = 0;
    for (let tile = 0; tile + 1 < result.tileOffsets.length; tile++) {
      const list = result.sceneRows.slice(result.tileOffsets[tile], result.tileOffsets[tile + 1]);
      if (!list.includes(0) || !list.includes(1)) continue;
      sharedTiles++;
      expect(
        list.filter(row => row < 2),
        `shared tile ${tile}: ${list}`
      ).toEqual([1, 0]);
    }
    expect(sharedTiles).toBe(4);
  } finally {
    fixture.destroy();
  }
});

it('projects an exact perspective raster edge at x = 1 in both image widths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    focalLength: [41, 1],
    principalPoint: [0, 0.5],
    far: 100
  };
  const scene = makeScene([{position: [1, 0, 41]}]);
  for (const width of [1, 2]) {
    const fixture = makeFrameFixture(device, scene, camera, {
      width,
      height: 1,
      tileSize: 1,
      pairCapacity: width
    });
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      const x = record(result, 0, 0);
      // Divide-first rounds x below the edge. Frame can retain a centred-outside row
      // whose support overlaps the image, so check its mean and half-open classification.
      expect(x, `width ${width}: exact pixel edge`).toBe(1);
      expect(x < width ? Math.floor(x) : -1).toBe(width === 1 ? -1 : 1);
      expect(result.count).toBe(width);
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves the centred contribution when the perspective Jacobian alone overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const near = 2 ** -126;
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    focalLength: [8, 8],
    principalPoint: [0.5, 0.5],
    near,
    far: 1
  };
  const scene = makeScene([{position: [0, 0, near], scale: [near, near, near], opacity: 0.75}]);
  const fixture = makeFrameFixture(device, scene, camera, {
    width: 1,
    height: 1,
    tileSize: 1,
    pairCapacity: 1,
    lowPassVariance: 0
  });
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expect(result.records.slice(0, 4), 'centre, depth and conic A').toEqual([
      0.5,
      0.5,
      near,
      1 / 64
    ]);
    expectNear(record(result, 0, 4), 0, 0, 'conic B');
    expect(result.records.slice(5), 'conic C, amplitude and radius').toEqual([1 / 64, 0.75, 24]);
    expect(result.sceneRows).toEqual([0]);
    expect([result.count, result.requiredCount, result.overflow, result.invalidCount]).toEqual([
      1, 1, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('propagates unresolved support to Coverage when a centred radius overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0.5, 0.5] as const};
  const unresolved = {position: [0, 0, 1], scale: [2 ** 127, 1, 1], opacity: 0.8} as const;
  const scene = makeScene([unresolved, unresolved, {...unresolved, mask: 0}]);
  const fixture = makeFrameFixture(device, scene, camera, {
    width: 1,
    height: 1,
    tileSize: 1,
    pairCapacity: 1
  });
  try {
    const opacity = fixture.view('float32', Float32Array.of(NaN));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const precisionCullCount = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: fixture.frame,
        output: {
          opacity: opacity.view,
          status: {
            candidateOverflow: candidateOverflow.view,
            precisionCullCount: precisionCullCount.view
          }
        }
      })
    );
    await fixture.run();
    const result = await fixture.readFrame();
    expect(Object.is(record(result, 0, 7), -0), 'unresolved support marker').toBe(true);
    expect(Object.is(record(result, 1, 7), -0), 'second unresolved support marker').toBe(true);
    expect(Object.is(record(result, 2, 7), 0), 'masked radius').toBe(true);
    // Maintainer decision of 2026-12-01 (item 7): only pair capacity sets frame overflow.
    expect([
      result.count,
      result.requiredCount,
      result.overflow,
      result.invalidCount,
      result.precisionCullCount
    ]).toEqual([0, 0, 0, 0, 2]);
    expect(await readFloats(opacity.buffer)).toEqual([0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    expect(await readIntegers(precisionCullCount.buffer)).toEqual([2]);
  } finally {
    fixture.destroy();
  }
});

it('keeps a circular splat’s tile demand and coverage invariant under axial rotation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {width: 16, height: 16, tileSize: 8, pairCapacity: 1, lowPassVariance: 0};
  const camera = {...orthographic, principalPoint: [0, 0] as const};
  const scene = makeScene([{position: [4, 4, 1], scale: [1, 1, 0.25]}]);
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    const opacity = fixture.view('float32', new Float32Array(options.width * options.height));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: fixture.frame,
        output: {opacity: opacity.view, status: {candidateOverflow: candidateOverflow.view}}
      })
    );
    await fixture.run();
    const original = await fixture.readFrame();
    const originalOpacity = await readFloats(opacity.buffer);
    expectNear(originalOpacity[4 * options.width + 4], 0.75 * Math.exp(-0.25), 2e-6, 'inner pixel');
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);

    fixture.frameInputs.rotations.write(Float32Array.of(1, 0, 0, 6), 12);
    await fixture.run();
    const rotated = await fixture.readFrame();
    expect([record(rotated, 0, 7), rotated.requiredCount, rotated.overflow]).toEqual([3, 1, 0]);
    expect(rotated).toEqual(original);
    expect(await readFloats(opacity.buffer)).toEqual(originalOpacity);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps exact orthographic tile demand when a tilted circular splat twists', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {width: 16, height: 16, tileSize: 8, pairCapacity: 1, lowPassVariance: 0};
  const camera = {...orthographic, principalPoint: [0, 0] as const};
  const scene = makeScene([{position: [4, 4, 1], scale: [1, 1, 0.25], rotation: [1, 1, 0, 0]}]);
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    const opacity = fixture.view('float32', new Float32Array(options.width * options.height));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: fixture.frame,
        output: {opacity: opacity.view, status: {candidateOverflow: candidateOverflow.view}}
      })
    );
    // [9,9,-1,1] is the same axis with a different twist. Its rounded tangent
    // variance exceeds one even in the scalar probe with a one-ULP smaller inverse norm.
    for (const [tilt, twist] of [
      [1, 0],
      [1, 6],
      [1, 9],
      [1, 16384],
      [9, 1]
    ]) {
      // The unique axis stays on camera y, so the projected variance is diag(1, 1/16).
      const rotations = Float32Array.of(tilt, tilt, -twist, twist);
      fixture.frameInputs.rotations.write(rotations, 12);
      await fixture.run();
      const frame = await fixture.readFrame();
      const packed = packSplatReferenceFrameForGPU(
        computeSplatFrameOnCPU({...scene, rotations}, camera, options)
      );
      const label = `tilted splat with quaternion (${tilt},${tilt},${-twist},${twist})`;
      expect(
        [record(frame, 0, 7), frame.count, frame.requiredCount, frame.overflow],
        label
      ).toEqual([3, 1, 1, 0]);
      expect([packed.count, packed.requiredCount, packed.overflow], label).toEqual([
        frame.count,
        frame.requiredCount,
        frame.overflow
      ]);
      expect(frame.tileOffsets, label).toEqual([...packed.tileOffsets]);
      expect(frame.sceneRows, label).toEqual([...packed.sceneRows.subarray(0, packed.count)]);
      for (const [word, expected] of packed.records.entries()) {
        // The conic inverts variances 1 and 1/16. Budget 16 float32 ULPs at
        // its largest coefficient (16) for quaternion projection and inversion.
        const tolerance = word >= 3 && word <= 5 ? 16 * 2 ** -19 : 0;
        expectNear(record(frame, 0, word), expected, tolerance, `${label}, record word ${word}`);
      }
      expect(await readIntegers(candidateOverflow.buffer), label).toEqual([0]);
      const pixel = (await readFloats(opacity.buffer))[4 * options.width + 4];
      expectNear(pixel, 0.75 * Math.exp(-2.125), 2e-6, label);
    }

    // A real increase above the boundary still adds the fourth pixel of support.
    fixture.frameInputs.settings?.write(
      getGPUSplatFrameParameterValues({...options, supportSigma: 3 + 2 ** -20}),
      12
    );
    await fixture.run();
    const aboveBoundary = await fixture.readFrame();
    expect([
      record(aboveBoundary, 0, 7),
      aboveBoundary.requiredCount,
      aboveBoundary.overflow
    ]).toEqual([4, 4, 1]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('restricts the Gaussian to a slice, including the conditional mean and covariance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene([
    {position: [4, 3, 0], opacity: 0.8},
    {position: [4, 3, -1], opacity: 0.8},
    {
      position: [4, 3, 2],
      scale: [2, 1, 1],
      rotation: [Math.cos(Math.PI / 8), 0, Math.sin(Math.PI / 8), 0]
    }
  ]);
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: identity,
    principalPoint: [9.25, 8.25],
    pixelSize: [2, 0.5]
  };
  const options = {
    width: 39,
    height: 27,
    tileSize: 8,
    pairCapacity: 40,
    supportSigma: 2.7,
    lowPassVariance: 10
  };
  const fixture = makeFrameFixture(device, scene, camera, options, false);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, camera, options), 'slice');

    // Marginalizing across Z would wrongly leave off-plane amplitude at 0.8.
    expectNear(record(result, 0, 6), 0.8, 1e-6, 'slice at centre');
    expectNear(record(result, 1, 6), 0.8 * Math.exp(-0.5), 1e-6, 'slice one sigma away');
    // This rotated covariance has Sxz = -1.5 and Sxx = Szz = 2.5. Projecting
    // instead of conditioning gives mean x = 4 and variance x = 2.5 in scene units.
    expectNear(record(result, 2, 0), 9.25 + (4 + (1.5 * 2) / 2.5) / 2, 1e-3, 'conditional mean x');
    expectNear(record(result, 2, 3), 4 / (2.5 - 1.5 ** 2 / 2.5), 1e-4, 'conditional conic A');
  } finally {
    fixture.destroy();
  }
});

it('uses the north-up nadir grid and measures depth downward from the top elevation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {width: 35, height: 33, tileSize: 16, pairCapacity: 8};
  const camera = getSplatNadirCamera(
    {westEdge: 100, northEdge: 200, cellSize: 2, width: options.width, height: options.height},
    {topElevation: 50, bottomElevation: -10}
  );
  const scene = makeScene([{position: [105, 193, 13], scale: [0.8, 0.6, 0.3]}]);
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, camera, options), 'nadir');
    // A y-up or z-up camera basis gives the wrong row or depth.
    expect(result.records.slice(0, 3), 'nadir mean and depth').toEqual([2.5, 3.5, 37]);
  } finally {
    fixture.destroy();
  }
});

it('includes both nadir elevation bounds and excludes their adjacent exterior float32 rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 4};
  const topElevation = 1000;
  const bottomElevation = 100;
  const camera = getSplatNadirCamera(
    {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1},
    {topElevation, bottomElevation}
  );
  const belowBottom = bottomElevation - 2 ** -17;
  const aboveTop = topElevation + 2 ** -14;
  const scene = makeScene(
    [belowBottom, bottomElevation, topElevation, aboveTop].map(elevation => ({
      position: [0.5, 0.5, elevation]
    }))
  );
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, camera, options), 'nadir elevation bounds');
    expect(result.sceneRows).toEqual([2, 1]);
    expect(result.tileOffsets).toEqual([0, 2]);
    expect([result.count, result.requiredCount, result.overflow, result.invalidCount]).toEqual([
      2, 2, 0, 0
    ]);
    expect(record(result, 1, 2), 'bottom depth').toBe(900);
    expect(record(result, 2, 2), 'top depth').toBe(0);
    expect(result.records.slice(0, 8), 'row just below the bottom is zeroed').toEqual(
      Array(8).fill(0)
    );
    expect(result.records.slice(24), 'row just above the top is zeroed').toEqual(Array(8).fill(0));

    // Reuse the same compiled orthographic projection with the nadir marker cleared.
    // The two bottom depths both round to 900, so the generic depth test accepts both.
    const genericCamera = {...camera, nadirBottomElevation: undefined};
    fixture.frameInputs.camera.write(getGPUSplatCameraParameterValues(genericCamera), 8);
    await fixture.run();
    const generic = await fixture.readFrame();
    expect(generic.sceneRows).toEqual([2, 0, 1]);
    expect(generic.tileOffsets).toEqual([0, 3]);
    expect([generic.count, generic.requiredCount, generic.overflow, generic.invalidCount]).toEqual([
      3, 3, 0, 0
    ]);
    expect(record(generic, 0, 2), 'generic camera uses the rounded bottom depth').toBe(900);
  } finally {
    fixture.destroy();
  }
});

it('keeps a deterministic prefix one slot short and rewrites all outputs on per-frame replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene([
    {position: [0, 0, 2]},
    {position: [0, 0, -3]},
    {position: [0, 0, 1], rotation: [0, 0, 0, 0]}
  ]);
  const options = {width: 35, height: 34, tileSize: 16, pairCapacity: 7};
  const fixture = makeFrameFixture(device, scene, orthographic, options);
  try {
    await fixture.run();
    const before = await fixture.readFrame();
    expectFrame(before, computeSplatFrameOnCPU(scene, orthographic, options), 'one pair short');
    expect(
      [before.requiredCount, before.count, before.overflow, before.invalidCount],
      'overflowed frame'
    ).toEqual([8, 7, 1, 1]);
    expect(before.tileOffsets, 'capacity prefix produces a valid nine-tile CSR').toEqual([
      0, 2, 4, 4, 6, 7, 7, 7, 7, 7
    ]);
    expect(
      before.sceneRows,
      'drop the last tile of row 1, then sort retained pairs by signed depth'
    ).toEqual([1, 0, 1, 0, 1, 0, 0]);

    const replayCamera = {...orthographic, principalPoint: [7.25, 8.25] as const};
    const replayOptions = {...options, lowPassVariance: 0.1, supportSigma: 1};
    const replayScene = makeScene([
      {position: [0, 0, 2], opacity: 0.55},
      {position: [0, 0, -3], opacity: 0.4},
      {position: [0, 0, 1], rotation: [0, 0, 0, 0]}
    ]);
    // Make the previously invalid row masked on the second submission; the graph stays compiled.
    replayScene.mask[2] = 0;
    fixture.frameInputs.opacities.write(replayScene.opacities, 4);
    fixture.frameInputs.camera.write(getGPUSplatCameraParameterValues(replayCamera), 8);
    fixture.frameInputs.settings?.write(getGPUSplatFrameParameterValues(replayOptions), 12);
    // The graph imports a row-aligned packed mask with one leading word at byte offset 4.
    fixture.frameInputs.mask.write(replayScene.mask, 4);
    await fixture.run();
    const after = await fixture.readFrame();
    expectFrame(
      after,
      computeSplatFrameOnCPU(replayScene, replayCamera, replayOptions),
      'replayed frame'
    );
    expect(
      [after.requiredCount, after.count, after.overflow, after.invalidCount],
      'replayed status'
    ).toEqual([2, 2, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('uses inclusive upper tile bounds and exclusive outer image bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene([
    {position: [14, 5.5, 1]}, // Upper x equals the start of tile 1.
    {position: [18, 5.5, 1]}, // Lower x equals the start of tile 1.
    {position: [-2, 5.5, 1]}, // Upper x equals the image origin.
    {position: [35, 5.5, 1]} // Lower x equals the image width.
  ]);
  const camera: GPUSplatOrthographicCamera = {...orthographic, principalPoint: [0, 0]};
  const options = {
    width: 33,
    height: 13,
    tileSize: 16,
    pairCapacity: 6,
    lowPassVariance: 0,
    supportSigma: 2
  };
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(
      result,
      computeSplatFrameOnCPU(scene, camera, options),
      'support touches boundaries'
    );
    expect(result.tileOffsets, 'half-open image and conservative closed support').toEqual([
      0, 2, 4, 4
    ]);
    expect(result.sceneRows, 'boundary tile membership ordered by row').toEqual([0, 2, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('rewrites empty frames and reports overflow at zero pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const onePixelCamera = {...orthographic, principalPoint: [0.5, 0.5] as const};
  for (const [label, scene, camera, shape, expectedOffsets, expectedStatus] of [
    [
      'empty scene',
      makeScene([]),
      orthographic,
      {width: 33, height: 25, tileSize: 8, pairCapacity: 5},
      new Array<number>(21).fill(0),
      [0, 0, 0, 0]
    ],
    [
      'zero capacity at end of buffer',
      makeScene([{position: [0, 0, 1]}]),
      onePixelCamera,
      {width: 1, height: 1, tileSize: 1, pairCapacity: 0},
      [0, 0],
      [0, 1, 1, 0]
    ],
    [
      'zero capacity with invalid row',
      makeScene([{position: [0, 0, 1]}, {position: [0, 0, 1], opacity: 2}]),
      orthographic,
      {width: 33, height: 25, tileSize: 8, pairCapacity: 0},
      new Array<number>(21).fill(0),
      [0, 4, 1, 1]
    ]
  ] as const) {
    const fixture = makeFrameFixture(device, scene, camera, shape);
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      expectFrame(result, computeSplatFrameOnCPU(scene, camera, shape), label);
      expect(result.tileOffsets, label).toEqual(expectedOffsets);
      expect(
        [result.count, result.requiredCount, result.overflow, result.invalidCount],
        label
      ).toEqual(expectedStatus);
      expect(result.precisionCullCount, label).toBe(0);
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves exact and saturated pair totals with repeated offsets on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 257;
  const exactLimitPerRow = 0x00ff00ff;
  const fixture = makeSpatialFixture(device);
  try {
    const counts = fixture.view('uint32', new Uint32Array(rowCount).fill(exactLimitPerRow), 4);
    const offsets = fixture.view('uint32', new Uint32Array(rowCount).fill(99), 8);
    const total = fixture.view('uint32', new Uint32Array([11, 22, 33]), 12);
    for (const node of createSaturatedCountScanNodes(fixture.graph, {
      id: 'pairs',
      operation: 'GPUSplatFrame',
      counts: counts.view,
      offsets: offsets.view,
      rowCount,
      total: total.view,
      totalRow: 1
    })) {
      fixture.graph.add(node);
    }
    await fixture.run();
    expect(await readIntegers(total.buffer, 12)).toEqual([11, 0xffffffff, 33]);
    expect(await readIntegers(offsets.buffer, 8)).toEqual(
      Array.from({length: rowCount}, (_, row) => row * exactLimitPerRow)
    );

    counts.buffer.write(new Uint32Array([exactLimitPerRow + 1]), 4);
    await fixture.run(); // 2^32 exactly: the total must saturate instead of wrapping to zero.
    expect(await readIntegers(total.buffer, 12)).toEqual([11, 0xffffffff, 33]);
    expect(await readIntegers(offsets.buffer, 8)).toEqual(
      Array.from({length: rowCount}, (_, row) => row * exactLimitPerRow + Number(row > 0))
    );

    const replay = new Uint32Array(rowCount);
    replay[0] = 7;
    replay[rowCount - 1] = 2;
    counts.buffer.write(replay, 4);
    await fixture.run();
    expect(await readIntegers(total.buffer, 12)).toEqual([11, 9, 33]);
    expect(await readIntegers(offsets.buffer, 8)).toEqual([0, ...Array(rowCount - 1).fill(7)]);
  } finally {
    fixture.destroy();
  }
});

it('stably sorts signed depths and equal-depth rows through the radix route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depths = [4.5, 0, -6, 2, -0, -2, 4.5, -6];
  const scene = makeScene(
    Array.from({length: 80}, (_, row) => ({
      position: [0, 0, depths[row % depths.length]],
      mask: row === 8 ? 0 : 1,
      opacity: row === 9 ? -1 : 0.75
    }))
  );
  const options = {width: 40, height: 40, tileSize: 16, pairCapacity: 350};
  const fixture = makeFrameFixture(device, scene, orthographic, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, orthographic, options), 'signed radix depth');
    expect([result.count, result.overflow], 'radix route with sentinel pairs').toEqual([312, 0]);
    expect(result.sceneRows.slice(0, 6), 'stable leading negative-depth ties').toEqual([
      2, 7, 10, 15, 18, 23
    ]);
  } finally {
    fixture.destroy();
  }
});

it('matches an independent NumPy covariance oracle with an oblique rigid camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(
    obliqueOracle.rows.map(({position, scale, rotation, opacity}) => ({
      position: [position[0], position[1], position[2]],
      scale: [scale[0], scale[1], scale[2]],
      rotation: [rotation[0], rotation[1], rotation[2], rotation[3]],
      opacity
    }))
  );
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    viewMatrix: obliqueOracle.viewMatrix,
    focalLength: [37, 48],
    principalPoint: [24.25, 19.75]
  };
  const options = {width: 49, height: 43, tileSize: 8, pairCapacity: 90};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    const reference = computeSplatFrameOnCPU(scene, camera, options);
    expectFrame(
      result,
      {...reference, recordsFloat64: Float64Array.from(obliqueOracle.records)},
      'NumPy oblique'
    );
  } finally {
    fixture.destroy();
  }
});

it('flags a thin rotated conic that cannot represent its axial falloff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cosine = Math.fround(Math.SQRT1_2);
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: [cosine, cosine, 0, 0, -cosine, cosine, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    pixelSize: [1, 1],
    principalPoint: [0.5, 0.5]
  };
  const options = {width: 32, height: 32, tileSize: 16, pairCapacity: 4};
  for (const minorScale of [1 / 1024, 0.5]) {
    const scene = makeScene([{position: [0, 0, 0], scale: [32, minorScale, 1]}]);
    const reference = computeSplatFrameOnCPU(scene, camera, options);
    const referenceQuadratic = getRecordQuadratic(reference.recordsFloat64, 0, 16.5, 16.5);
    expectNear(referenceQuadratic ?? NaN, 0.5, 1e-6, 'analytic axial quadratic');
    const fixture = makeFrameFixture(device, scene, camera, options);
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      const quadratic = getRecordQuadratic(result.records, 0, 16.5, 16.5);
      if (minorScale < 0.5) {
        // The unguarded conic is [524288, -524288, 524288] and gives Q=0 at this pixel.
        expect(quadratic, `unrepresentable conic was published: ${result.records}`).toBeUndefined();
        expect(
          Object.is(record(result, 0, 7), -0),
          `precision-cull marker: ${result.records}`
        ).toBe(true);
        expect(result.tileOffsets).toEqual([0, 0, 0, 0, 0]);
        // Maintainer decision of 2026-12-01 (item 7): precision culls are not pair overflow.
        expect(
          [
            result.count,
            result.requiredCount,
            result.overflow,
            result.invalidCount,
            result.precisionCullCount
          ],
          'the frame counts the precision cull separately'
        ).toEqual([0, 0, 0, 0, 1]);
        fixture.frameInputs.mask.write(new Uint32Array([0]), 4);
        await fixture.run();
        const replayed = await fixture.readFrame();
        expect(Object.is(record(replayed, 0, 7), 0), 'masked row clears the precision marker').toBe(
          true
        );
        expect(
          [replayed.count, replayed.overflow, replayed.precisionCullCount],
          'precision loss is reset on replay'
        ).toEqual([0, 0, 0]);
      } else {
        expectFrame(result, reference, 'representable thin slice');
        expectNear(quadratic ?? NaN, 0.5, 1e-4, 'packed axial quadratic');
      }
    } finally {
      fixture.destroy();
    }
  }
});

it.each([
  {
    cause: 'projection precision',
    minorScale: 1 / 1024,
    pairCapacity: 64,
    capacityLoss: 0,
    precisionCulls: 1
  },
  {cause: 'pair capacity', minorScale: 0.5, pairCapacity: 1, capacityLoss: 1, precisionCulls: 0}
])('reports $cause independently through depth, coverage, fusion and meshing', async ({
  minorScale,
  pairCapacity,
  capacityLoss,
  precisionCulls
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cosine = Math.fround(Math.SQRT1_2);
  const camera: GPUSplatOrthographicCamera = {
    ...orthographic,
    viewMatrix: [cosine, cosine, 0, 0, -cosine, cosine, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    principalPoint: [0.5, 0.5]
  };
  const scene = makeScene([{position: [0, 0, 0], scale: [32, minorScale, 1]}]);
  const options = {width: 32, height: 32, tileSize: 16, pairCapacity, lowPassVariance: 0};
  const fixture = makeFrameFixture(device, scene, camera, options);
  const {graph, view} = fixture;
  const scalar = () => view('uint32', Uint32Array.of(0xffffffff));
  const pixels = options.width * options.height;
  const depthCapacity = scalar();
  const depthPrecision = scalar();
  const coverageCapacity = scalar();
  const coveragePrecision = scalar();
  const fusionCapacity = scalar();
  const fusionPrecision = scalar();
  const fusionComplete = scalar();
  const fusionCount = scalar();
  const meshCapacity = scalar();
  const meshPrecision = scalar();
  const meshComplete = scalar();
  const pixelWeights = view('float32', new Float32Array(pixels));

  try {
    const depth = new GPUSplatDepth({
      frame: fixture.frame,
      output: {
        expected: {
          depth: view('float32', new Float32Array(pixels)).view,
          validity: view('uint32', new Uint32Array(pixels)).view
        },
        status: {candidateOverflow: depthCapacity.view, precisionCullCount: depthPrecision.view}
      }
    });
    graph.add(depth);
    const coverage = new GPUSplatCoverage({
      frame: fixture.frame,
      output: {
        opacity: pixelWeights.view,
        status: {
          candidateOverflow: coverageCapacity.view,
          precisionCullCount: coveragePrecision.view
        }
      }
    });
    graph.add(coverage);

    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const distances = view('float32', new Float32Array(8).fill(-0.75));
    const weights = view('float32', new Float32Array(8).fill(3));
    const fieldStatus = {
      candidateOverflow: fusionCapacity.view,
      precisionCullCount: fusionPrecision.view
    };
    graph.add(
      new GPUSplatTSDFFusion({
        depthRaster: depth.port.expected,
        grid,
        truncation: 2,
        maximumWeight: 10,
        output: {
          distances: distances.view,
          weights: weights.view,
          status: {
            ...fieldStatus,
            count: fusionCount.view,
            nonfiniteDepthCount: scalar().view,
            invalidParameters: scalar().view,
            complete: fusionComplete.view
          }
        }
      })
    );
    graph.add(
      new GPUSplatToMesh({
        field: distances.view,
        weights: weights.view,
        // Exercise the field cause gate independently of the fusion certificate.
        fieldStatus,
        grid,
        output: {
          positions: view('float32x3', new Float32Array(9)).view,
          status: {
            count: scalar().view,
            requiredCount: scalar().view,
            overflow: scalar().view,
            candidateOverflow: meshCapacity.view,
            precisionCullCount: meshPrecision.view,
            complete: meshComplete.view
          }
        }
      })
    );

    const readScalars = async (...targets: ReturnType<typeof scalar>[]) =>
      Promise.all(targets.map(async target => (await readIntegers(target.buffer))[0]));
    await fixture.run();
    const frame = await fixture.readFrame();
    if (precisionCulls) {
      expect(frame.requiredCount).toBe(0);
      expect(Object.is(record(frame, 0, 7), -0)).toBe(true);
    } else {
      expect(frame.requiredCount).toBeGreaterThan(pairCapacity);
    }
    expect([frame.overflow, frame.precisionCullCount]).toEqual([capacityLoss, precisionCulls]);
    expect(await readScalars(depthCapacity, depthPrecision)).toEqual([
      capacityLoss,
      precisionCulls
    ]);
    expect(await readScalars(coverageCapacity, coveragePrecision)).toEqual([
      capacityLoss,
      precisionCulls
    ]);
    expect(await readScalars(fusionCapacity, fusionComplete, fusionPrecision, fusionCount)).toEqual(
      [capacityLoss, 0, precisionCulls, 0]
    );
    expect(await readScalars(meshCapacity, meshComplete, meshPrecision)).toEqual([
      capacityLoss,
      0,
      precisionCulls
    ]);
    expect(await readFloats(distances.buffer)).toEqual(new Array(8).fill(-0.75));
    expect(await readFloats(weights.buffer)).toEqual(new Array(8).fill(3));

    fixture.frameInputs.mask.write(Uint32Array.of(0), 4);
    await fixture.run();
    expect(await readScalars(fusionCapacity, fusionComplete, fusionPrecision)).toEqual([0, 1, 0]);
    expect(await readScalars(meshCapacity, meshComplete, meshPrecision)).toEqual([0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps a fractional footprint below its tile boundary at exact pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0, 0] as const, near: 0, far: 2};
  const options = {
    width: 32,
    height: 1,
    tileSize: 16,
    pairCapacity: 2,
    lowPassVariance: 0,
    supportSigma: 2
  };
  const scene = makeScene([
    {position: [8 - 2 ** -21, 0.5, 1], scale: [4, 4, 4], opacity: 1},
    {position: [24, 0.5, 1], opacity: 1}
  ]);
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(
      result,
      computeSplatFrameOnCPU(scene, camera, options),
      'fractional support endpoint'
    );
    expect([result.requiredCount, result.overflow, ...result.sceneRows]).toEqual([2, 0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('retains a pixel when a positive low pass crosses an integer support radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatCamera = {
    ...orthographic,
    pixelSize: [1 / 128, 1 / 128],
    principalPoint: [0.5, 0.5],
    near: 0,
    far: 2
  };
  for (const [positionX, lowPassVariance, supportSigma, expectedRadius] of [
    [-96.0078125, 0.3, 3, 12289],
    [-96.0078125, 0, 3, 0],
    [0, 0, 3, 12288],
    [0, 0.3, 3 - 2 ** -22, 12288]
  ] as const) {
    const scene = makeScene([{position: [positionX, 0, 1], scale: [32, 32, 1]}]);
    const options = {
      width: 1,
      height: 1,
      tileSize: 1,
      pairCapacity: 1,
      lowPassVariance,
      supportSigma
    };
    const fixture = makeFrameFixture(device, scene, camera, options);
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      expectFrame(
        result,
        computeSplatFrameOnCPU(scene, camera, options),
        `integer radius, low pass ${lowPassVariance}`
      );
      expect(
        record(result, 0, 7),
        `radius at x=${positionX}, blur=${lowPassVariance}, sigma=${supportSigma}`
      ).toBe(expectedRadius);
      if (expectedRadius === 12289) {
        const quadratic = getRecordQuadratic(result.records, 0, 0.5, 0.5) ?? NaN;
        const alpha = record(result, 0, 6) * Math.exp(-quadratic / 2);
        expectNear(alpha, 0.008326, 1e-6, 'alpha reaches the pixel after the radius grows');
        expect(alpha).toBeGreaterThan(1 / 255);
      } else if (positionX < 0) {
        expect(result.count, 'exact unblurred radius 12288 misses the pixel').toBe(0);
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps the exact quarter-turn conic free of shear for an elongated slice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: identity,
    principalPoint: [0.5, 0.5],
    pixelSize: [1 / 1024, 8]
  };
  const scene = makeScene([
    {position: [0, 0, 0], rotation: [1, 0, 0, 1], scale: [256, 1 / 1024, 1]}
  ]);
  const options = {width: 3, height: 34, tileSize: 16, pairCapacity: 3};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectNear(record(result, 0, 3), 1, 1e-4, 'exact rotation A');
    expectNear(record(result, 0, 4), 0, 1e-8, 'exact rotation B');
    expectNear(record(result, 0, 5), 1 / 1024, 1e-4 / 1024, 'exact rotation C');
    const quadratic = getRecordQuadratic(result.records, 0, 1.5, 32.5) ?? NaN;
    expectNear(quadratic, 2, 2e-4, 'exact rotation quadratic');
    expectNear(
      record(result, 0, 6) * Math.exp(-quadratic / 2),
      0.75 / Math.E,
      1e-5,
      'exact rotation alpha'
    );
  } finally {
    fixture.destroy();
  }
});

it('retains an axis-aligned conic with a very small relative determinant', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0.5, 0.5] as const, near: 0, far: 2};
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1, lowPassVariance: 0};
  const scene = makeScene([{position: [0, 0, 1], scale: [2 ** 32, 2 ** -32, 1]}]);
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(
      result,
      computeSplatFrameOnCPU(scene, camera, options),
      'extreme axis-aligned conic'
    );
    expectNear(record(result, 0, 3), 2 ** -64, 2 ** -64 * 1e-4, 'extreme conic A');
    expectNear(record(result, 0, 5), 2 ** 64, 2 ** 64 * 1e-4, 'extreme conic C');
    expect(result.count).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('retains a highly correlated packed conic with accurate weak-direction falloff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    focalLength: [1, 1],
    principalPoint: [0.5, 0.5],
    near: 1,
    far: 64
  };
  const scene = makeScene([{position: [32, 32, 32], scale: [1 / 16, 1 / 16, 16]}]);
  const options = {width: 4, height: 4, tileSize: 4, pairCapacity: 1, lowPassVariance: 0};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(
      result,
      computeSplatFrameOnCPU(scene, camera, options),
      'accurate high correlation'
    );
    expect([result.count, result.requiredCount, result.overflow, record(result, 0, 7)]).toEqual([
      1, 1, 0, 3
    ]);
    const centreQuadratic = getRecordQuadratic(result.records, 0, 1.5, 1.5) ?? NaN;
    expectNear(record(result, 0, 6) * Math.exp(-centreQuadratic / 2), 0.75, 1e-6, 'mean alpha');
    expectNear(
      getRecordQuadratic(result.records, 0, 2.5, 2.5) ?? NaN,
      4,
      1e-4,
      'weak-direction quadratic'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves an exact blurred integer radius at pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0, 0] as const, near: 0, far: 2};
  const scene = makeScene([
    {position: [12, 0.5, 1], scale: [25 / 32, 25 / 32, 25 / 32]},
    {position: [24, 0.5, 1]}
  ]);
  // The first variance is (25/32)^2 + 399/1024 = 1 exactly. A fourth pixel takes
  // its upper endpoint to tile 1 and spends the slot that belongs to row 1.
  const options = {
    width: 32,
    height: 1,
    tileSize: 16,
    pairCapacity: 2,
    lowPassVariance: 399 / 1024,
    supportSigma: 3
  };
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, camera, options), 'exact blurred radius');
    expect([record(result, 0, 7), record(result, 1, 7)]).toEqual([3, 4]);
    expect([result.count, result.requiredCount, result.overflow, ...result.sceneRows]).toEqual([
      2, 2, 0, 0, 1
    ]);
  } finally {
    fixture.destroy();
  }
});

it('rounds an unblurred product just above an integer up to the visible pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0, 0.5] as const, near: 0, far: 2};
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1, lowPassVariance: 0};
  for (const [centerX, scale, supportSigma, expectedRadius, expectedCount] of [
    [-16.5, Math.fround(16 / 3), 3, 17, 1],
    [-16.5, 4, 4, 0, 0],
    [0.5, 4, 4, 16, 1]
  ]) {
    const scene = makeScene([
      {
        position: [centerX, 0, 1],
        scale: [scale, scale, scale],
        rotation: centerX > 0 ? [0, 1, 1, 1] : undefined
      }
    ]);
    const shape = {...options, supportSigma};
    const fixture = makeFrameFixture(device, scene, camera, shape);
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      const label = `unblurred radius at x=${centerX}, scale=${scale}, sigma=${supportSigma}`;
      expectFrame(result, computeSplatFrameOnCPU(scene, camera, shape), label);
      expect([record(result, 0, 7), result.count], label).toEqual([expectedRadius, expectedCount]);
      if (expectedRadius === 17) {
        const quadratic = getRecordQuadratic(result.records, 0, 0.5, 0.5) ?? NaN;
        const alpha = record(result, 0, 6) * Math.exp(-quadratic / 2);
        expectNear(alpha, 0.0046645687, 1e-7, 'pixel above the alpha cutoff');
        expect(alpha).toBeGreaterThan(1 / 255);
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('clears visible conic loss when the thin slice moves entirely off-image', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cosine = Math.fround(Math.SQRT1_2);
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: [cosine, cosine, 0, 0, -cosine, cosine, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    pixelSize: [1, 1],
    principalPoint: [0.5, 0.5]
  };
  const scene = makeScene([{position: [0, 0, 0], scale: [32, 1 / 1024, 1]}]);
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const before = await fixture.readFrame();
    // Maintainer decision of 2026-12-01 (item 7): the marker has its own count.
    expect([before.overflow, before.precisionCullCount], 'visible precision loss').toEqual([0, 1]);
    expect(Object.is(record(before, 0, 7), -0)).toBe(true);
    scene.positions[0] = 1024;
    fixture.frameInputs.positions.write(scene.positions, 4);
    await fixture.run();
    const after = await fixture.readFrame();
    expectFrame(
      after,
      computeSplatFrameOnCPU(scene, camera, options),
      'fully off-image thin slice'
    );
    expect(after.records, 'outside footprint clears the marker').toEqual(new Array(8).fill(0));
    expect([after.count, after.requiredCount, after.overflow, after.precisionCullCount]).toEqual([
      0, 0, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('preserves camera-relative depth and front-to-back order across elevation cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sine = 2 ** -13;
  const camera: GPUSplatOrthographicCamera = {
    ...orthographic,
    viewMatrix: [1, 0, sine, 0, 0, 1, 0, 0, -sine, 0, 1, 0, 0, 0, -4096, 1],
    pixelSize: [4, 4],
    principalPoint: [4, 4],
    near: 0,
    far: 3
  };
  const scene = makeScene([{position: [1, 0, 4097]}, {position: [0, 0, 4097]}]);
  const options = {width: 8, height: 8, tileSize: 8, pairCapacity: 2};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const before = await fixture.readFrame();
    expectFrame(before, computeSplatFrameOnCPU(scene, camera, options), 'translated depths');
    expect([record(before, 0, 2), record(before, 1, 2)], 'depth words after cancellation').toEqual([
      1 + sine,
      1
    ]);
    expect(before.sceneRows, 'farther row 0 sorts behind row 1').toEqual([1, 0]);
    const clipped = {...camera, far: 1 + 2 ** -14};
    fixture.frameInputs.camera.write(getGPUSplatCameraParameterValues(clipped), 8);
    await fixture.run();
    const after = await fixture.readFrame();
    expectFrame(
      after,
      computeSplatFrameOnCPU(scene, clipped, options),
      'translated depth clipping replay'
    );
    expect(after.sceneRows, 'far-plane clipping removes only the farther row').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('feeds the sign-bearing camera centre to covariance Normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sine = 2 ** -13;
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    viewMatrix: [1, -sine, 0, 0, sine, 1, 0, 0, 0, 0, 1, 0, -4096, 0, 0, 1],
    focalLength: [1, 1],
    principalPoint: [0.5, 0.5]
  };
  const scene = makeScene([{position: [4096, 1, 2], scale: [0.25, 1, 1]}]);
  const fixture = makeFrameFixture(device, scene, camera, {
    width: 1,
    height: 1,
    tileSize: 1,
    pairCapacity: 1
  });
  try {
    const normals = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const validity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: fixture.frame,
        scene: fixture.scene,
        output: {
          normals: normals.view,
          validity: validity.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    const result = await fixture.readFrame();
    expect(result.records.slice(0, 3)).toEqual([0.5 + sine / 2, 0.75, 2]);
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    const [axisX] = await readFloats(normals.buffer);
    // Camera centre (s, 0.5, 2) lies on the positive side of the shortest axis (1, -s, 0).
    expectNear(axisX, -1, 2e-6, 'camera-facing normal x');
  } finally {
    fixture.destroy();
  }
});

it.each([
  [0.125, 2, 2 ** -14],
  [2 ** -20, 1, 2 ** -20]
])('projects and samples the shared thin-axis rotation at scene x=%s and depth %s', async (x, z, thinScale) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0.5, 0.5] as const, near: 0, far: 4};
  const scene = makeScene([
    {position: [x, 0, z], rotation: [1, 5, 5, 7], scale: [1, 1, thinScale]}
  ]);
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    const depth = fixture.view('float32', Float32Array.of(NaN));
    const validity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatDepth({
        frame: fixture.frame,
        scene: fixture.scene,
        splatDepth: 'ray-maximum',
        output: {
          maximumWeight: {depth: depth.view, validity: validity.view},
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    const frame = await fixture.readFrame();
    expectFrame(frame, computeSplatFrameOnCPU(scene, camera, options), 'thin-axis Frame output');
    expect(frame.sceneRows).toEqual([0]);
    expect(frame.overflow).toBe(0);
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    const [maximumWeight] = await readFloats(depth.buffer);
    // Rzz = (1² + 7² - 5² - 5²) / 100 = 0. The horizontal thin axis cannot shift the depth.
    expectNear(maximumWeight, z, 2e-5, 'ray-maximum depth');
  } finally {
    fixture.destroy();
  }
});

it('preserves the exactly zero diagonal of a general quaternion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatOrthographicCamera = {
    ...orthographic,
    pixelSize: [1 / 1024, 8],
    principalPoint: [0.5, 0.5],
    near: 0,
    far: 2
  };
  const scene = makeScene([
    {position: [0, 0, 1], rotation: [1, 7, 5, 5], scale: [256, 1 / 1024, 1 / 1024]}
  ]);
  const options = {width: 4, height: 34, tileSize: 16, pairCapacity: 3, lowPassVariance: 0};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    const expectedC = 0.00152587890624;
    // (1² + 7² - 5² - 5²) / 100 = 0. The equal short axes cancel the cross term.
    expectNear(record(result, 0, 3), 1, 1e-4, 'quaternion cancellation A');
    expectNear(record(result, 0, 4), 0, 1e-8, 'quaternion cancellation B');
    expectNear(record(result, 0, 5), expectedC, expectedC * 1e-4, 'quaternion cancellation C');
    const quadratic = getRecordQuadratic(result.records, 0, 1.5, 26.5) ?? NaN;
    expectNear(
      record(result, 0, 6) * Math.exp(-quadratic / 2),
      0.27159884,
      1e-5,
      'quaternion cancellation alpha'
    );
  } finally {
    fixture.destroy();
  }
});

it('agrees with voxel density on the support of the shared exact-zero rotation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0.5, 0.5] as const};
  const scene = makeScene([
    {position: [0, 0, 0], rotation: [1, 7, 5, 5], scale: [2 ** -30, 2, 2], opacity: 1}
  ]);
  const fixture = makeFrameFixture(device, scene, camera, {
    width: 2,
    height: 1,
    tileSize: 2,
    pairCapacity: 1,
    lowPassVariance: 0
  });
  try {
    const density = fixture.view('float32', Float32Array.of(NaN));
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff));
    const candidateOverflow = scalar();
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene: fixture.scene,
        grid: {origin: [0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]},
        output: {
          density: density.view,
          status: {
            candidateOverflow: candidateOverflow.view,
            invalidCount: scalar().view,
            approximation: scalar().view,
            unresolvedCount: scalar().view
          }
        }
      })
    );
    await fixture.run();
    const frame = await fixture.readFrame();
    expect([frame.count, frame.overflow]).toEqual([1, 0]);
    // Rxx is exactly zero. At world [1,0,0] there is no displacement along the thin axis.
    const quadratic = getRecordQuadratic(frame.records, 0, 1.5, 0.5) ?? NaN;
    const [voxelDensity] = await readFloats(density.buffer);
    expectNear(quadratic, 0.25, 2e-6, 'frame quadratic at world [1,0,0]');
    expectNear(voxelDensity, Math.exp(-0.125), 2e-6, 'voxel density at world [1,0,0]');
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('normalizes a subnormal slice depth axis before conditioning', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: identity,
    principalPoint: [0.5, 0.5],
    pixelSize: [1, 1]
  };
  const scene = makeScene([{position: [0, 0, 0], scale: [1, 1, 2 ** -127]}]);
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1};
  const fixture = makeFrameFixture(device, scene, camera, options);
  try {
    await fixture.run();
    const result = await fixture.readFrame();
    expectFrame(result, computeSplatFrameOnCPU(scene, camera, options), 'subnormal central slice');
    expect([result.count, result.requiredCount, result.overflow]).toEqual([1, 1, 0]);
    const [, , , first, cross, second, amplitude, radius] = result.records;
    expectNear(first, 1, 0, 'central slice conic A');
    expectNear(cross, 0, 0, 'central slice conic B');
    expectNear(second, 1, 0, 'central slice conic C');
    expect([amplitude, radius]).toEqual([0.75, 3]);
  } finally {
    fixture.destroy();
  }
});

it('clears a row that becomes invalid without mask or invalid-count bindings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {...orthographic, principalPoint: [0.5, 0.5] as const, near: 0, far: 2};
  const scene = makeScene([{position: [0, 0, 1]}]);
  const options = {width: 1, height: 1, tileSize: 1, pairCapacity: 1};
  const fixture = makeFrameFixture(device, scene, camera, options, true, false);
  try {
    await fixture.run();
    const before = await fixture.readFrame();
    expect(
      [before.count, before.requiredCount, before.overflow],
      'active row before replay'
    ).toEqual([1, 1, 0]);
    expect(before.tileOffsets).toEqual([0, 1]);
    fixture.frameInputs.opacities.write(new Float32Array([2]), 4);
    await fixture.run();
    const after = await fixture.readFrame();
    expect(after.records, 'no temporary invalid sentinel in the published record').toEqual(
      new Array(8).fill(0)
    );
    expect(after.tileOffsets).toEqual([0, 0]);
    expect([after.count, after.requiredCount, after.overflow], 'invalid row after replay').toEqual([
      0, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('compares a nonzero covariance cross term at an integer support boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera: GPUSplatPerspectiveCamera = {
    ...perspective,
    focalLength: [1, 1],
    principalPoint: [0.5, 0.5],
    near: 0.5,
    far: 2
  };
  const options = {
    width: 8,
    height: 8,
    tileSize: 8,
    pairCapacity: 1,
    lowPassVariance: 0,
    supportSigma: 1
  };
  // At unit scale the screen factors are [1,0,-2] and [0,1,-2].
  // The radius-3 budget has diagonal gaps 4 and a cross term of magnitude 4.
  for (const [depthScale, radius] of [
    [1, 3],
    [1 + 2 ** -23, 4]
  ]) {
    const scene = makeScene([{position: [2, 2, 1], scale: [1, 1, depthScale]}]);
    const fixture = makeFrameFixture(device, scene, camera, options);
    try {
      await fixture.run();
      const result = await fixture.readFrame();
      expectFrame(
        result,
        computeSplatFrameOnCPU(scene, camera, options),
        `cross term at depth scale ${depthScale}`
      );
      expect(record(result, 0, 7), 'semidefinite support boundary').toBe(radius);
    } finally {
      fixture.destroy();
    }
  }
});
