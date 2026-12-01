// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatToDSMParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthVariance,
  GPUSplatFrame,
  GPUSplatOrthomosaic,
  GPUSplatToDSM,
  type GPUSplatOrthographicCamera,
  type GPUSplatRasterGrid,
  type GPUSplatDepthOutput,
  type GPUSplatDepthSettings,
  type GPUSplatToDSMProps,
  type GPUSplatToDSMSettings,
  type GPUSplatToDSMSurface
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import planeOracle from './gpu-splat-to-dsm-oracle.json';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceComposite,
  type SplatReferenceCompositeOptions,
  type SplatReferenceContribution,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  getSplatTestTerrainElevation,
  packSplatTestScene,
  SPLAT_TEST_TERRAIN_BOX,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_NADIR_CAMERA,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';

const SURFACES = ['first-surface', 'expected', 'median', 'last-surface'] as const;
const ELEVATION_TOLERANCE = 2e-5; // Absolute scene units for comparisons with the float64 oracle.
const PLANE_TOLERANCE = 3e-4; // Absolute scene units, including the flat splats' finite thickness.
const OPACITY_TOLERANCE = 1e-5; // Absolute opacity, including f32 exp/multiply and tail rounding.
const singleCell = {width: 1, height: 1, cellSize: 1, westEdge: 0, northEdge: 1};

type SceneRow = {
  position: number[];
  scale?: number[];
  rotation?: number[];
  opacity?: number;
  mask?: number;
};

function makeScene(rows: readonly SceneRow[]): SplatReferenceScene {
  return {
    positions: rows.flatMap(row => row.position),
    scales: rows.flatMap(row => row.scale ?? [1, 1, 0.1]),
    rotations: rows.flatMap(row => row.rotation ?? [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity ?? 1),
    mask: rows.map(row => row.mask ?? 1)
  };
}

function makeFixture(
  device: WebGPUDevice,
  input: SplatReferenceScene,
  grid: GPUSplatRasterGrid,
  camera: GPUSplatOrthographicCamera,
  pairCapacity = input.opacities.length,
  lowPassVariance = 0
) {
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const scene = packSplatTestScene(input);
  const rowCount = scene.opacities.length;
  const tileSize = 16;
  const {width, height} = grid;
  const pixels = width * height;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const packedRotations = view('float32', scene.rotations, 12);
  const cameraParameters = view('float32', getGPUSplatCameraParameterValues(camera), 8);
  const mask = view('uint32', scene.mask ?? new Uint32Array(rowCount).fill(1), 4);
  const opacityUpload = view('float32', scene.opacities, 4);
  const scaleUpload = view('float32x3', scene.scales, 8);
  const sceneViews = {
    positions: view('float32x3', scene.positions, 4).view,
    scales: scaleUpload.view,
    rotations: graph.createDataView(packedRotations.view.buffer, {
      format: 'float32x4',
      length: rowCount,
      byteOffset: 12
    }),
    opacities: opacityUpload.view,
    mask: mask.view
  };
  const frameOverflow = view('uint32', Uint32Array.of(9), 4);
  const frame = new GPUSplatFrame({
    scene: sceneViews,
    cameraKind: 'orthographic',
    cameraParameters: cameraParameters.view,
    width,
    height,
    tileSize,
    lowPassVariance,
    output: {
      records: view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE), 4).view,
      tileOffsets: view('uint32', new Uint32Array(tileCount + 1), 4).view,
      sceneRows: view('uint32', new Uint32Array(pairCapacity), 4).view,
      status: {
        count: view('uint32', Uint32Array.of(9), 4).view,
        requiredCount: view('uint32', Uint32Array.of(9), 4).view,
        overflow: frameOverflow.view
      }
    }
  });
  graph.add(frame);

  function addDSM(
    id: string,
    settings: GPUSplatToDSMSettings = {},
    props: Pick<
      GPUSplatToDSMProps,
      'surface' | 'splatDepth' | 'maximumTileSplats' | 'elevationRaster'
    > = {},
    parameterMode: 'buffer' | 'literal' = 'buffer'
  ) {
    const parameters = view('float32', getGPUSplatToDSMParameterValues(settings), 4);
    const elevations = view('float32', new Float32Array(pixels).fill(73), 4);
    const validity = view('uint32', new Uint32Array(pixels).fill(9), 4);
    const opacity = view('float32', new Float32Array(pixels).fill(73), 8);
    const heightRange = view('float32', new Float32Array(pixels).fill(73), 12);
    const validCount = view('uint32', Uint32Array.of(9), 4);
    const candidateOverflow = view('uint32', Uint32Array.of(9), 4);
    const dsm = new GPUSplatToDSM({
      ...settings,
      ...props,
      id,
      ...(props.splatDepth === 'center'
        ? {splatDepth: 'center' as const}
        : {splatDepth: props.splatDepth, scene: sceneViews}),
      frame: frame.port,
      parameters: parameterMode === 'buffer' ? parameters.view : undefined,
      output: {
        elevations: elevations.view,
        validity: validity.view,
        opacity: opacity.view,
        heightRange: heightRange.view,
        status: {validCount: validCount.view, candidateOverflow: candidateOverflow.view}
      }
    });
    graph.add(dsm);
    return {
      parameters: parameters.buffer,
      elevation: dsm.outputElevation,
      views: {
        elevations: elevations.view,
        validity: validity.view,
        validCount: validCount.view,
        candidateOverflow: candidateOverflow.view
      },
      async read() {
        const [elevationsOut, validityOut, opacityOut, heightRangeOut, validCountOut, overflowOut] =
          await Promise.all([
            readFloats(elevations.buffer, 4),
            readIntegers(validity.buffer, 4),
            readFloats(opacity.buffer, 8),
            readFloats(heightRange.buffer, 12),
            readIntegers(validCount.buffer, 4),
            readIntegers(candidateOverflow.buffer, 4)
          ]);
        return {
          elevations: elevationsOut,
          validity: validityOut,
          opacity: opacityOut,
          heightRange: heightRangeOut,
          validCount: validCountOut[0],
          candidateOverflow: overflowOut[0]
        };
      }
    };
  }

  function addDepth(
    product: Exclude<keyof GPUSplatDepthOutput, 'status'>,
    settings: GPUSplatDepthSettings = {}
  ) {
    const depth = view('float32', new Float32Array(pixels));
    const validity = view('uint32', new Uint32Array(pixels));
    // The computed product key always supplies one raster.
    const output = {
      [product]: {depth: depth.view, validity: validity.view},
      status: {candidateOverflow: view('uint32', Uint32Array.of(9)).view}
    } as GPUSplatDepthOutput;
    graph.add(
      new GPUSplatDepth({
        id: `depth-${product}`,
        frame: frame.port,
        ...settings,
        output
      })
    );
    return {
      async read() {
        return {
          depth: await readFloats(depth.buffer),
          validity: await readIntegers(validity.buffer)
        };
      }
    };
  }

  return {
    ...fixture,
    async run() {
      const nativeDevice = device.handle;
      const pendingErrors: Promise<GPUError | null>[] = [];
      const popErrorScope = nativeDevice.popErrorScope.bind(nativeDevice);
      // Capture the nested runtime scopes so shader errors surface before readback.
      const spy = vi.spyOn(nativeDevice, 'popErrorScope').mockImplementation(() => {
        const result = popErrorScope();
        pendingErrors.push(result);
        return result;
      });
      nativeDevice.pushErrorScope('internal');
      nativeDevice.pushErrorScope('validation');
      try {
        await fixture.run();
      } finally {
        void nativeDevice.popErrorScope();
        void nativeDevice.popErrorScope();
        spy.mockRestore();
      }
      const errors = (await Promise.all(pendingErrors)).flatMap(error =>
        error ? [error.message] : []
      );
      expect(errors, errors[0] ?? 'DSM WebGPU submission').toEqual([]);
    },
    addDSM,
    addDepth,
    frame: frame.port,
    scene: sceneViews,
    cameraBuffer: cameraParameters.buffer,
    opacityBuffer: opacityUpload.buffer,
    scaleBuffer: scaleUpload.buffer,
    maskBuffer: mask.buffer,
    frameOverflowBuffer: frameOverflow.buffer,
    reference: (options?: SplatReferenceCompositeOptions) =>
      compositeSplatImageOnCPU(
        computeSplatFrameOnCPU(scene, camera, {
          width,
          height,
          tileSize,
          lowPassVariance
        }),
        options
      )
  };
}

type Readback = Awaited<ReturnType<ReturnType<ReturnType<typeof makeFixture>['addDSM']>['read']>>;

function expectNear(actual: number, expected: number, tolerance: number, label: string): void {
  const evidence = `${label}: got ${actual}, expected ${expected} ± ${tolerance}`;
  expect(Number.isFinite(actual) && Number.isFinite(expected), evidence).toBe(true);
  expect(Math.abs(actual - expected), evidence).toBeLessThanOrEqual(tolerance);
}

function getExpectedCell(
  composite: SplatReferenceComposite,
  surface: GPUSplatToDSMSurface,
  getElevation: (sample: SplatReferenceContribution) => number,
  settings: GPUSplatToDSMSettings = {}
) {
  const samples = composite.contributions.filter(sample => sample.weight > 0);
  const elevations = samples.map(getElevation);
  let elevation: number | undefined;
  if (surface === 'expected' && samples.length > 0) {
    elevation =
      samples.reduce((sum, sample, index) => sum + sample.weight * elevations[index], 0) /
      samples.reduce((sum, sample) => sum + sample.weight, 0);
  }
  if (surface === 'first-surface' || surface === 'median') {
    const threshold = surface === 'median' ? 0.5 : (settings.firstSurfaceOpacity ?? 0.5);
    const crossing = samples.findIndex(
      sample => 1 - sample.transmittanceBefore * (1 - sample.alpha) >= threshold
    );
    elevation = elevations[crossing];
  }
  if (surface === 'last-surface') {
    const eligible = elevations.filter(
      (_, index) => samples[index].weight >= (settings.lastSurfaceMinimumWeight ?? 1 / 255)
    );
    if (eligible.length > 0) elevation = Math.min(...eligible);
  }
  if (surface === 'maximum-weight') {
    const largestWeight = samples.reduce((largest, sample) => Math.max(largest, sample.weight), 0);
    elevation = elevations[samples.findIndex(sample => sample.weight === largestWeight)];
  }
  const valid =
    elevation !== undefined && composite.opacity >= (settings.minimumOpacity ?? 1 / 255);
  return {
    elevation: valid ? elevation : 0,
    opacity: valid ? composite.opacity : 0,
    heightRange: valid ? Math.max(...elevations) - Math.min(...elevations) : 0,
    validity: Number(valid)
  };
}

function expectRaster(
  actual: Readback,
  reference: readonly SplatReferenceComposite[],
  surface: GPUSplatToDSMSurface,
  getElevation: (sample: SplatReferenceContribution, pixel: number) => number,
  settings?: GPUSplatToDSMSettings
) {
  let validCount = 0;
  for (const [pixel, composite] of reference.entries()) {
    const expected = getExpectedCell(
      composite,
      surface,
      sample => getElevation(sample, pixel),
      settings
    );
    const label = `${surface} pixel ${pixel}`;
    expect(actual.validity[pixel], `${label} validity, opacity ${composite.opacity}`).toBe(
      expected.validity
    );
    expectNear(
      actual.elevations[pixel],
      expected.elevation ?? 0,
      ELEVATION_TOLERANCE,
      `${label} elevation`
    );
    expectNear(actual.opacity[pixel], expected.opacity, OPACITY_TOLERANCE, `${label} opacity`);
    expectNear(
      actual.heightRange[pixel],
      expected.heightRange,
      ELEVATION_TOLERANCE,
      `${label} height range`
    );
    validCount += expected.validity;
  }
  expect(actual.validCount, `${surface} valid-cell count`).toBe(validCount);
  expect(actual.candidateOverflow, `${surface} candidate overflow`).toBe(0);
}

it('recovers a horizontal opaque sheet at elevation 12 with all four surface selections', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...singleCell, width: 3, height: 3, northEdge: 3};
  const topElevation = 41;
  const camera = getSplatNadirCamera(grid, {topElevation, bottomElevation: -2});
  const fixture = makeFixture(
    device,
    makeScene([{position: [1.5, 1.5, 12], scale: [3, 3, 0.1]}]),
    grid,
    camera
  );
  try {
    const outputs = SURFACES.map(surface => fixture.addDSM(surface, {}, {surface}));
    await fixture.run();
    const oracle = fixture.reference();
    for (const [index, output] of outputs.entries()) {
      const actual = await output.read();
      expectRaster(actual, oracle, SURFACES[index], sample => topElevation - sample.depth);
      expect(actual.validity, `${SURFACES[index]} opaque sheet support`).toEqual(Array(9).fill(1));
      for (const [pixel, elevation] of actual.elevations.entries()) {
        // Returning camera depth (29) or forgetting the sign on scene z fails this sheet.
        expectNear(elevation, 12, ELEVATION_TOLERANCE, `${SURFACES[index]} sheet pixel ${pixel}`);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('blends a canopy over ground, then replays thresholds, camera elevation and mask on one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const topElevation = 50;
  const camera = getSplatNadirCamera(singleCell, {topElevation, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 30], opacity: 0.4},
      {position: [0.5, 0.5, 10], opacity: 0.9},
      {position: [0.5, 0.5, 45], mask: 0},
      {position: [0.5, 0.5, 40], scale: [0, 1, 0.1]}
    ]),
    singleCell,
    camera
  );
  try {
    const outputs = SURFACES.map(surface =>
      fixture.addDSM(surface, {firstSurfaceOpacity: 0.3}, {surface})
    );
    const [firstSurface, , , lastSurface] = outputs;
    await fixture.run();
    const oracle = fixture.reference();
    // Using raw opacity as the mean weight gives the wrong result here.
    const closedForms = [30, (0.4 * 30 + 0.54 * 10) / 0.94, 10, 10];
    for (const [index, output] of outputs.entries()) {
      const actual = await output.read();
      const surface = SURFACES[index];
      expectRaster(actual, oracle, surface, sample => topElevation - sample.depth, {
        firstSurfaceOpacity: 0.3
      });
      expectNear(
        actual.elevations[0],
        closedForms[index],
        ELEVATION_TOLERANCE,
        `${surface} canopy/ground`
      );
      expectNear(actual.opacity[0], 0.94, OPACITY_TOLERANCE, `${surface} canopy/ground opacity`);
      expectNear(actual.heightRange[0], 20, ELEVATION_TOLERANCE, `${surface} canopy/ground span`);
    }

    firstSurface.parameters.write(getGPUSplatToDSMParameterValues({firstSurfaceOpacity: 0.5}), 4);
    lastSurface.parameters.write(
      getGPUSplatToDSMParameterValues({lastSurfaceMinimumWeight: 0.6}),
      4
    );
    fixture.cameraBuffer.write(
      getGPUSplatCameraParameterValues(
        getSplatNadirCamera(singleCell, {topElevation: 73, bottomElevation: 0})
      ),
      8
    );
    await fixture.run();
    const second = await firstSurface.read();
    expectNear(
      second.elevations[0],
      10,
      ELEVATION_TOLERANCE,
      'higher threshold and changed camera top'
    );
    expect([second.validity[0], second.validCount, second.candidateOverflow]).toEqual([1, 1, 0]);
    expect(await lastSurface.read()).toEqual({
      elevations: [0],
      validity: [0],
      opacity: [0],
      heightRange: [0],
      validCount: 0,
      candidateOverflow: 0
    });

    fixture.maskBuffer.write(new Uint32Array(4), 4);
    await fixture.run();
    for (const [index, output] of outputs.entries()) {
      expect(await output.read(), `masked replay ${SURFACES[index]}`).toEqual({
        elevations: [0],
        validity: [0],
        opacity: [0],
        heightRange: [0],
        validCount: 0,
        candidateOverflow: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {surface: 'first-surface', canopyOpacity: 0.4, firstSurfaceOpacity: 0.4, elevation: 30},
  {surface: 'median', canopyOpacity: 0.5 - 2 ** -25, firstSurfaceOpacity: 0.5, elevation: 10},
  {surface: 'median', canopyOpacity: 0.5, firstSurfaceOpacity: 0.5, elevation: 30}
] as const)('selects the inclusive $surface crossing at canopy alpha $canopyOpacity', async ({
  surface,
  canopyOpacity,
  firstSurfaceOpacity,
  elevation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const topElevation = 50;
  const camera = getSplatNadirCamera(singleCell, {topElevation, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 30], opacity: canopyOpacity},
      {position: [0.5, 0.5, 10], opacity: 0.9}
    ]),
    singleCell,
    camera
  );
  try {
    const result = fixture.addDSM('crossing', {firstSurfaceOpacity}, {surface}, 'literal');
    await fixture.run();
    const actual = await result.read();
    expectRaster(actual, fixture.reference(), surface, sample => topElevation - sample.depth, {
      firstSurfaceOpacity: Math.fround(firstSurfaceOpacity)
    });
    // Reconstructing opacity through the float32 complement misses equality at 0.4 and
    // can reach the median one row early when alpha is one float32 step below 0.5.
    expectNear(actual.elevations[0], elevation, ELEVATION_TOLERANCE, `${surface} crossing`);
  } finally {
    fixture.destroy();
  }
});

it('keeps the elevation of a constant sheet with highly unequal blending weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const topElevation = 1012;
  const camera = getSplatNadirCamera(singleCell, {topElevation, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene(
      Array.from({length: 129}, (_, row) => ({
        position: [0.5, 0.5, 12],
        opacity: row === 0 ? 0.5 : 4e-8
      }))
    ),
    singleCell,
    camera
  );
  try {
    const result = fixture.addDSM('flat-expected', {minimumAlpha: 0}, {surface: 'expected'});
    await fixture.run();
    const actual = await result.read();
    const reference = fixture.reference({minimumAlpha: 0});
    expect(reference[0].contributions).toHaveLength(129);
    expectRaster(actual, reference, 'expected', sample => topElevation - sample.depth);
    // Independent sums of weighted depth and weight can round away different small terms.
    expect(actual.elevations, 'constant elevation').toEqual([12]);
    expect(actual.heightRange, 'constant height range').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('selects maximum blending weight rather than maximum raw alpha', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const topElevation = 50;
  const camera = getSplatNadirCamera(singleCell, {topElevation, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 30], opacity: 0.4},
      {position: [0.5, 0.5, 20], opacity: 0.4},
      {position: [0.5, 0.5, 10], opacity: 0.9}
    ]),
    singleCell,
    camera
  );
  try {
    const result = fixture.addDSM('maximum-weight', {}, {surface: 'maximum-weight'});
    await fixture.run();
    const actual = await result.read();
    expectRaster(
      actual,
      fixture.reference(),
      'maximum-weight',
      sample => topElevation - sample.depth
    );
    // The weights are 0.4, 0.24 and 0.324. Choosing raw alpha would instead give elevation 10.
    expectNear(actual.elevations[0], 30, ELEVATION_TOLERANCE, 'maximum-weight elevation');
  } finally {
    fixture.destroy();
  }
});

it('requires positive weight for a physical surface even with zero cutoffs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const settings = {minimumAlpha: 0, minimumOpacity: 0, firstSurfaceOpacity: 0};
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 8], opacity: 0},
      {position: [0.5, 0.5, 5], opacity: 0.75}
    ]),
    singleCell,
    camera
  );
  try {
    const first = fixture.addDSM('first', settings);
    const heaviest = fixture.addDSM('heaviest', settings, {surface: 'maximum-weight'});
    const depth = fixture.addDepth('firstSurface', settings);
    await fixture.run();
    expect(await depth.read()).toEqual({depth: [5], validity: [1]});
    for (const surface of [first, heaviest]) {
      expect(await surface.read()).toMatchObject({elevations: [5], validity: [1], validCount: 1});
    }

    fixture.cameraBuffer.write(
      getGPUSplatCameraParameterValues(
        getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 7})
      ),
      8
    );
    await fixture.run();
    expect(await depth.read()).toEqual({depth: [0], validity: [0]});
    for (const surface of [first, heaviest]) {
      expect(await surface.read()).toEqual({
        elevations: [0],
        validity: [0],
        validCount: 0,
        opacity: [0],
        heightRange: [0],
        candidateOverflow: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('carries the exact opacity cutoff through publication and rewrites validity at equality', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const minimumOpacity = 0.9375;
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 8], opacity: 0.75},
      {position: [0.5, 0.5, 5], opacity: 0.75 - 2 ** -24}
    ]),
    singleCell,
    camera
  );
  const {graph, view} = fixture;
  try {
    const dsm = fixture.addDSM('cutoff', {minimumOpacity});
    const coverageOpacity = view('float32', Float32Array.of(73));
    const coverageValidity = view('uint32', Uint32Array.of(9));
    graph.add(
      new GPUSplatCoverage({
        frame: fixture.frame,
        minimumOpacity,
        output: {
          opacity: coverageOpacity.view,
          validity: coverageValidity.view,
          status: {candidateOverflow: view('uint32', Uint32Array.of(9)).view}
        }
      })
    );
    const mosaicValidity = view('uint32', Uint32Array.of(9));
    const sceneColors = view('float32', Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0));
    const mosaicColors = view('float32', new Float32Array(4));
    graph.add(
      new GPUSplatOrthomosaic({
        frame: fixture.frame,
        scene: {
          colors: graph.createDataView(sceneColors.view.buffer, {format: 'float32x4', length: 2})
        },
        minimumOpacity,
        output: {
          colors: graph.createDataView(mosaicColors.view.buffer, {format: 'float32x4', length: 1}),
          validity: mosaicValidity.view,
          status: {candidateOverflow: view('uint32', Uint32Array.of(9)).view}
        }
      })
    );
    for (const [rearOpacity, valid] of [
      [0.75 - 2 ** -24, 0],
      [0.75, 1]
    ] as const) {
      const opacity = 1 - (1 - 0.75) * (1 - rearOpacity);
      expect(opacity).toBe(minimumOpacity - (valid ? 0 : 2 ** -26));
      expect(Math.fround(opacity)).toBe(minimumOpacity);
      fixture.opacityBuffer.write(Float32Array.of(0.75, rearOpacity), 4);
      await fixture.run();
      expect(await readFloats(coverageOpacity.buffer)).toEqual([minimumOpacity]);
      expect(await readIntegers(coverageValidity.buffer)).toEqual([valid]);
      expect(await readIntegers(mosaicValidity.buffer)).toEqual([valid]);
      expect(await dsm.read()).toEqual({
        elevations: [valid ? 8 : 0],
        validity: [valid],
        validCount: valid,
        opacity: [valid ? minimumOpacity : 0],
        heightRange: [valid ? 3 : 0],
        candidateOverflow: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  [0.25, 0.3333333134651184, 0.5],
  [0.03125, 0.4838709533214569, 0.5]
])('crosses half opacity only at the third sheet (%s, %s, %s)', async (front, middle, rear) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 9], opacity: front},
      {position: [0.5, 0.5, 6], opacity: middle},
      {position: [0.5, 0.5, 2], opacity: rear}
    ]),
    singleCell,
    camera
  );
  try {
    const prefixOpacity = 1 - (1 - front) * (1 - middle);
    expect(prefixOpacity).toBeLessThan(0.5);
    expect(Math.fround(prefixOpacity)).toBe(0.5);
    const first = fixture.addDSM('first');
    const median = fixture.addDSM('median', {}, {surface: 'median'});
    const depthFirst = fixture.addDepth('firstSurface');
    const depthMedian = fixture.addDepth('median');
    await fixture.run();
    for (const dsm of [first, median]) {
      expect(await dsm.read()).toMatchObject({elevations: [2], validity: [1], validCount: 1});
    }
    for (const depth of [depthFirst, depthMedian]) {
      expect(await depth.read()).toEqual({depth: [8], validity: [1]});
    }
  } finally {
    fixture.destroy();
  }
});

it('distinguishes maximum weights that round to the same float32 value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const rear = Math.fround(1 / 3);
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, 8], opacity: 0.25},
      {position: [0.5, 0.5, 5], opacity: rear}
    ]),
    singleCell,
    camera
  );
  try {
    const dsm = fixture.addDSM('winner', {}, {surface: 'maximum-weight'});
    const depth = fixture.addDepth('maximumWeight');
    expect(0.75 * rear).toBeGreaterThan(0.25);
    expect(Math.fround(0.75 * rear)).toBe(0.25);
    for (const [rearOpacity, elevation] of [
      [rear, 5],
      [rear - 2 ** -25, 8]
    ] as const) {
      fixture.opacityBuffer.write(Float32Array.of(0.25, rearOpacity), 4);
      await fixture.run();
      expect(await dsm.read()).toMatchObject({elevations: [elevation], validity: [1]});
      expect(await depth.read()).toEqual({depth: [10 - elevation], validity: [1]});
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {front: 0.2, rear: 0.8, frontElevation: 9, rearElevation: 2},
  {front: 0.4, rear: 0.9, frontElevation: 8, rearElevation: 5},
  {front: 0.25, rear: 0, frontElevation: 9, rearElevation: 2}
])('shares the first-surface and minimum-opacity defaults ($front, $rear)', async ({
  front,
  rear,
  frontElevation,
  rearElevation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {position: [0.5, 0.5, frontElevation], opacity: front},
      {position: [0.5, 0.5, rearElevation], opacity: rear}
    ]),
    singleCell,
    camera
  );
  try {
    const surface = rear > 0 ? 'first-surface' : 'expected';
    const elevation = rear > 0 ? rearElevation : frontElevation;
    const dsm = fixture.addDSM('defaults', {}, {surface, splatDepth: 'center'}, 'literal');
    const depth = fixture.addDepth(surface === 'first-surface' ? 'firstSurface' : 'expected');
    await fixture.run();
    expect(await dsm.read()).toMatchObject({elevations: [elevation], validity: [1], validCount: 1});
    expect(await depth.read()).toEqual({depth: [10 - elevation], validity: [1]});
  } finally {
    fixture.destroy();
  }
});

it('keeps a quarter-turned thin Gaussian at constant elevation along the vertical ray', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 50, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {
        position: [0.5, 0.5 - 2 ** -11, 12],
        scale: [1, 100, 0.001],
        rotation: [1, 1, 0, 0]
      }
    ]),
    singleCell,
    camera
  );
  try {
    const result = fixture.addDSM('quarter-turn');
    await fixture.run();
    const actual = await result.read();
    expectRaster(actual, fixture.reference(), 'first-surface', () => 12);
    // A residual vertical component on the narrow axis is amplified by the precision ratio.
    expectNear(actual.elevations[0], 12, ELEVATION_TOLERANCE, 'vertical Gaussian elevation');
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], scale: [1, 1, 2 ** -14]},
  {rotation: [1, 7, 5, 5], scale: [2 ** -14, 1, 1]}
])('uses the shared exact quaternion diagonal for $rotation', async ({rotation, scale}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([{position: [0.375, 0.5, 8], opacity: 0.9, scale, rotation}]),
    singleCell,
    camera,
    1,
    0.3
  );
  try {
    const dsm = fixture.addDSM('thin-rotation');
    await fixture.run();
    const actual = await dsm.read();
    expect([actual.validity[0], actual.candidateOverflow]).toEqual([1, 0]);
    // P_zx is zero since the thin axis has an exact zero in z or x, and
    // the two equal scales contribute the rest of an orthogonal basis.
    expectNear(actual.elevations[0], 8, ELEVATION_TOLERANCE, 'exact zero vertical correction');
  } finally {
    fixture.destroy();
  }
});

it('preserves a representable ray slope when the unscaled denominator underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const spacing = 2 ** -70;
  const grid = {...singleCell, cellSize: spacing, northEdge: spacing};
  const camera = getSplatNadirCamera(grid, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {
        position: [0, spacing / 2, 5],
        scale: [spacing, 2 * spacing, 1],
        rotation: [1, 0, spacing, 0],
        opacity: 0.9
      }
    ]),
    grid,
    camera
  );
  try {
    const dsm = fixture.addDSM('extreme-slope');
    await fixture.run();
    const raster = await dsm.read();
    expect([raster.validity[0], raster.candidateOverflow]).toEqual([1, 0]);
    // Sigma_zx / Sigma_xx tends to (2e) / (5e²), applied over horizontal distance e/2.
    expectNear(raster.elevations[0], 5.2, ELEVATION_TOLERANCE, 'exponent-scaled DSM slope');
  } finally {
    fixture.destroy();
  }
});

it('ignores an exactly horizontal subnormal axis in the ray-depth correction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([{position: [0, 0.5, 5], scale: [1, 1, 0.5], rotation: [2, 0, 1, 0], opacity: 0.9}]),
    singleCell,
    camera,
    1,
    0.3
  );
  try {
    const dsm = fixture.addDSM('horizontal-thin-axis');
    await fixture.run();
    const ordinary = await dsm.read();
    fixture.scaleBuffer.write(Float32Array.of(1, 2 ** -140, 0.5), 8);
    await fixture.run();
    const thin = await dsm.read();

    // The rotation's vertical row is (-4/5, 0, 3/5). For x and z, the
    // inverse variances are 1 and 4, giving P_zx/P_zz = 9/13.
    expectNear(thin.elevations[0], 5 - 9 / 26, ELEVATION_TOLERANCE, 'horizontal subnormal');
    expect(thin).toMatchObject({
      elevations: ordinary.elevations,
      validity: [1],
      heightRange: [0],
      validCount: 1,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'reviewed rotation', position: [0, 0.5, 5], rotation: [2 ** 100, 0, 2 ** -60, 0]},
  {
    name: 'rotation with northward correction',
    position: [0.5, 0, 5],
    rotation: [2 ** 100, 2 ** 98, 2 ** -60, 0]
  }
])('uses centre depth when a subnormal axis only rounds to horizontal ($name)', async ({
  position,
  rotation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([{position, scale: [2 ** -140, 1, 2 ** -60], rotation, opacity: 0.9}]),
    singleCell,
    camera,
    1,
    0.3
  );
  try {
    const dsm = fixture.addDSM('rounded-horizontal-axis');
    await fixture.run();
    // In both rotations w*y is nonzero even though normalized y rounds to zero.
    // With the added x tilt, dropping the thin axis would shift elevation by 4/15.
    expect(await dsm.read()).toMatchObject({
      elevations: [5],
      validity: [1],
      validCount: 1,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('pairs centre-depth variance with centre sampling and measures ray-maximum spread separately', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene(
      [-1, 1].map(sign => ({
        position: [-0.5, 0.5, 5],
        scale: [2, 1, 1],
        rotation: [Math.cos(Math.PI / 8), 0, sign * Math.sin(Math.PI / 8), 0],
        opacity: 0.5
      }))
    ),
    singleCell,
    camera
  );
  const {graph, view} = fixture;
  try {
    const center = fixture.addDSM('dsm-center', {}, {surface: 'expected', splatDepth: 'center'});
    const ray = fixture.addDSM('dsm-ray-maximum', {}, {surface: 'expected'});
    const variances = (['center', 'ray-maximum'] as const).map(splatDepth => {
      const variance = view('float32', Float32Array.of(73));
      const validity = view('uint32', Uint32Array.of(9));
      const producer = new GPUSplatDepthVariance({
        id: `variance-${splatDepth}`,
        frame: fixture.frame,
        ...(splatDepth === 'center' ? {splatDepth} : {splatDepth, scene: fixture.scene}),
        output: {
          variance: variance.view,
          validity: validity.view,
          status: {
            ambiguousCount: view('uint32', Uint32Array.of(9)).view,
            candidateOverflow: view('uint32', Uint32Array.of(9)).view
          }
        }
      });
      expect(producer.port).toMatchObject({splatDepth, depthKind: 'z'});
      graph.add(producer);
      return {variance, validity};
    });
    await fixture.run();
    expect(await center.read()).toMatchObject({elevations: [5], validity: [1], heightRange: [0]});
    const [centerVariance, rayVariance] = variances;
    expect(await readIntegers(centerVariance.validity.buffer)).toEqual([1]);
    expect(await readFloats(centerVariance.variance.buffer)).toEqual([0]);

    const rayRaster = await ray.read();
    expect(rayRaster.validity).toEqual([1]);
    // Both projected variances are 2.5. Conditional shifts are +/- 0.6, and the
    // normalized weight ratio is 1 : (1 - alpha) for the two tied centre depths.
    const alpha = 0.5 * Math.exp(-0.2);
    // The negative y rotation is first (row tie-break), so elevation 5.6 gets the larger weight.
    const elevation = 5 + (0.6 * alpha) / (2 - alpha);
    const variance = (1.2 ** 2 * (1 - alpha)) / (2 - alpha) ** 2;
    expectNear(rayRaster.heightRange[0], 1.2, ELEVATION_TOLERANCE, 'ray-maximum height span');
    expectNear(rayRaster.elevations[0], elevation, ELEVATION_TOLERANCE, 'expected ray elevation');
    expect(await readIntegers(rayVariance.validity.buffer)).toEqual([1]);
    expectNear(
      (await readFloats(rayVariance.variance.buffer))[0],
      variance,
      ELEVATION_TOLERANCE,
      'ray-maximum variance in squared scene units'
    );
  } finally {
    fixture.destroy();
  }
});

it('selects the lowest corrected elevation even when the frame visits it first', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 50, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([
      {
        position: [0.5, 1.5, 12],
        scale: planeOracle.north.scales,
        rotation: planeOracle.north.quaternion
      },
      {position: [0.5, 0.5, 11.875]}
    ]),
    singleCell,
    camera
  );
  try {
    const result = fixture.addDSM('lowest-corrected', {}, {surface: 'last-surface'});
    await fixture.run();
    const actual = await result.read();
    const reference = fixture.reference();
    expect(reference[0].contributions.map(sample => sample.row)).toEqual([0, 1]);
    for (const sample of reference[0].contributions) {
      expect(sample.weight, `row ${sample.row} is eligible`).toBeGreaterThan(1 / 255);
    }
    const tiltedElevation = 12 - planeOracle.north.gradient[1];
    expectRaster(actual, reference, 'last-surface', sample =>
      sample.row === 0 ? tiltedElevation : 11.875
    );
    // Unconditionally replacing the selection on the last visit would return 11.875.
    expectNear(
      actual.elevations[0],
      tiltedElevation,
      ELEVATION_TOLERANCE,
      'lowest corrected return'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves elevation and validity across equivalent north-up camera encodings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 50, bottomElevation: 0});
  const fixture = makeFixture(device, makeScene([{position: [0.5, 0.5, 12]}]), singleCell, camera);
  try {
    const result = fixture.addDSM('equivalent-cameras');
    await fixture.run();
    const original = await result.read();
    expect(original.validity).toEqual([1]);
    expectNear(original.elevations[0], 12, ELEVATION_TOLERANCE, 'canonical camera elevation');

    const shiftedMatrix = [...camera.viewMatrix];
    shiftedMatrix[12] = -0.5;
    shiftedMatrix[13] = 0.5;
    fixture.cameraBuffer.write(
      getGPUSplatCameraParameterValues({
        ...camera,
        viewMatrix: shiftedMatrix,
        principalPoint: [0.5, 0.5]
      }),
      8
    );
    await fixture.run();
    expect(await result.read(), 'shifted optical origin has identical pixel rays').toEqual(
      original
    );
  } finally {
    fixture.destroy();
  }
});

it.each(
  Object.entries(planeOracle)
)('recovers the 20-degree %s plane at cell centres', async (name, plane) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 8, height: 8, cellSize: 0.5, westEdge: -2, northEdge: 3};
  const topElevation = 30;
  const camera = getSplatNadirCamera(grid, {topElevation, bottomElevation: 0});
  const planeHeight = (east: number, north: number) =>
    10 + plane.planeGradient[0] * east + plane.planeGradient[1] * north;
  const rows = [-0.5, 1, 2.5].flatMap(north =>
    [-1.5, 0, 1.5].map(east => ({
      position: [east, north, planeHeight(east, north)],
      rotation: plane.quaternion,
      scale: plane.scales
    }))
  );
  const fixture = makeFixture(device, makeScene(rows), grid, camera);
  try {
    const rayMaximum = fixture.addDSM('ray-maximum');
    const center = fixture.addDSM('center', {}, {splatDepth: 'center'});
    await fixture.run();
    const [rayActual, centerActual] = await Promise.all([rayMaximum.read(), center.read()]);
    const reference = fixture.reference();
    const cellCenter = (pixel: number) => ({
      east: grid.westEdge + ((pixel % grid.width) + 0.5) * grid.cellSize,
      north: grid.northEdge - (Math.floor(pixel / grid.width) + 0.5) * grid.cellSize
    });
    expectRaster(centerActual, reference, 'first-surface', sample => topElevation - sample.depth);
    expectRaster(rayActual, reference, 'first-surface', (sample, pixel) => {
      const {east, north} = cellCenter(pixel);
      return (
        topElevation -
        sample.depth +
        plane.gradient[0] * (east - rows[sample.row].position[0]) +
        plane.gradient[1] * (north - rows[sample.row].position[1])
      );
    });

    const pixels = grid.width * grid.height;
    expect(rayActual.validity, `${name} plane coverage`).toEqual(Array(pixels).fill(1));
    let staircaseError = 0;
    for (const [pixel, elevation] of rayActual.elevations.entries()) {
      const {east, north} = cellCenter(pixel);
      const expected = planeHeight(east, north);
      expectNear(
        elevation,
        expected,
        PLANE_TOLERANCE,
        `${name} closed plane at (${east}, ${north})`
      );
      staircaseError = Math.max(
        staircaseError,
        Math.abs(centerActual.elevations[pixel] - expected)
      );
    }
    // Choosing centre depth for both branches would preserve the staircase and fail.
    expect(staircaseError, `${name} centre-depth staircase error`).toBeGreaterThan(0.05);
    if (name === 'north') {
      expect(
        Math.min(...rayActual.elevations.slice(0, grid.width)),
        'northern row 0 is highest'
      ).toBeGreaterThan(Math.max(...rayActual.elevations.slice(grid.width)));
    }
  } finally {
    fixture.destroy();
  }
});

it('places the shared terrain box on the correct north-up cells at its top elevation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = SPLAT_TEST_TERRAIN_GRID;
  const camera = SPLAT_TEST_TERRAIN_NADIR_CAMERA;
  const fixture = makeFixture(device, SPLAT_TEST_TERRAIN_SCENE, grid, camera);
  try {
    const result = fixture.addDSM('terrain');
    await fixture.run();
    const actual = await result.read();
    expectRaster(actual, fixture.reference(), 'first-surface', sample => 8 - sample.depth);
    const {minimum, maximum} = SPLAT_TEST_TERRAIN_BOX;
    for (const [pixel, elevation] of actual.elevations.entries()) {
      const east = (pixel % grid.width) + 0.5;
      const north = grid.northEdge - Math.floor(pixel / grid.width) - 0.5;
      const inBox =
        east >= minimum[0] && east <= maximum[0] && north >= minimum[1] && north <= maximum[1];
      expectNear(
        elevation,
        inBox ? maximum[2] : getSplatTestTerrainElevation(east, north),
        ELEVATION_TOLERANCE,
        `terrain cell (${east}, ${north}), box=${inBox}`
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('counts a valid cell after a hole without implying a live prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...singleCell, width: 2};
  const camera = getSplatNadirCamera(grid, {topElevation: 10, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([{position: [1.5, 0.5, 5], scale: [0.125, 0.125, 0.125]}]),
    grid,
    camera
  );
  try {
    const dsm = fixture.addDSM('hole-before-surface');
    await fixture.run();
    expect(await dsm.read()).toMatchObject({elevations: [0, 5], validity: [0, 1], validCount: 1});

    fixture.maskBuffer.write(Uint32Array.of(0), 4);
    await fixture.run();
    expect(await dsm.read()).toMatchObject({elevations: [0, 0], validity: [0, 0], validCount: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {pairCapacity: 1, maximumTileSplats: 3, frameOverflow: 1},
  {pairCapacity: 2, maximumTileSplats: 1, frameOverflow: 0}
])('reports candidate loss and clears status after replay ($pairCapacity, $maximumTileSplats)', async options => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = getSplatNadirCamera(singleCell, {topElevation: 20, bottomElevation: 0});
  const fixture = makeFixture(
    device,
    makeScene([{position: [0.5, 0.5, 12]}, {position: [0.5, 0.5, 8]}]),
    singleCell,
    camera,
    options.pairCapacity
  );
  try {
    const result = fixture.addDSM(
      'bounded',
      {},
      {
        maximumTileSplats: options.maximumTileSplats,
        elevationRaster: {grid: singleCell, verticalDatum: 'EPSG:5773'}
      }
    );
    const elevation = result.elevation;
    expect(elevation?.grid.affine).toEqual([1, 0, 0, 0, -1, 1]);
    expect(elevation?.verticalDatum).toBe('EPSG:5773');
    expect(elevation?.band.verticalDatum).toBe('EPSG:5773');
    expect(elevation?.band.storage.values).toBe(result.views.elevations);
    expect(elevation?.band.validity).toBe(result.views.validity);
    expect(elevation?.status.validCount).toBe(result.views.validCount);
    expect(elevation?.status.candidateOverflow).toBe(result.views.candidateOverflow);
    await fixture.run();
    expect(await readIntegers(fixture.frameOverflowBuffer, 4)).toEqual([options.frameOverflow]);
    const truncated = await result.read();
    expect(truncated.validity).toEqual([1]);
    expect(truncated.candidateOverflow).toBe(1);
    expect(truncated.validCount).toBe(1);
    expectNear(truncated.elevations[0], 12, ELEVATION_TOLERANCE, 'truncated foreground');

    fixture.maskBuffer.write(Uint32Array.of(0, 0), 4);
    await fixture.run();
    expect(await readIntegers(fixture.frameOverflowBuffer, 4)).toEqual([0]);
    expect(await result.read()).toEqual({
      elevations: [0],
      validity: [0],
      opacity: [0],
      heightRange: [0],
      validCount: 0,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});
