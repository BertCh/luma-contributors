// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatFrame,
  GPUSplatToPointCloud,
  GPUSplatViewshed,
  getGPUSplatCameraParameterValues,
  getGPUSplatElevationProfileGridBounds,
  getGPUSplatToPointCloudParameterValues,
  getGPUSplatViewshedParameterValues,
  getSplatCubeFaceCameras,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_VIEWSHED_STATUS_INACTIVE,
  GPU_SPLAT_VIEWSHED_STATUS_INVALID,
  GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED,
  GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE,
  GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED,
  GPU_SPLAT_VIEWSHED_STATUS_VISIBLE,
  type GPUSplatOrthographicCamera,
  type GPUSplatPerspectiveCamera,
  type GPUSplatViewshedProps,
  type GPUSplatViewshedSettings
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-viewshed-oracle.json';
import {
  compositeSplatPositionOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  getSplatTestTerrainElevation,
  packSplatTestScene,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_NADIR_CAMERA,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';

const NO_OCCLUDER = 0xffffffff;
// Includes conic projection, exponential evaluation and the float32 sample-position error.
const PROJECTED_ABSOLUTE_TOLERANCE = 2e-5;
// Centred sheets remove the projection and exponential error. Allow eight float32 unit
// roundoffs for the small product, including the final store.
const CENTRED_PRODUCT_RELATIVE_TOLERANCE = 8 * 2 ** -24;
const VISIBLE = GPU_SPLAT_VIEWSHED_STATUS_VISIBLE;
const OCCLUDED = GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED;
const INVALID = GPU_SPLAT_VIEWSHED_STATUS_INVALID;
const OUTSIDE = GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE;
const TRUNCATED = GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED;
const IDENTITY_CAMERA: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  focalLength: [4, 4],
  principalPoint: [4.5, 4.5],
  near: 0.125,
  far: 12
};
const SHEET_SCENE: SplatReferenceScene = {
  positions: [0, 0, 2, 0, 0, 5],
  scales: [1 / 16, 1 / 16, 1 / 64, 0.5, 0.5, 1 / 64],
  rotations: [1, 0, 0, 0, 1, 0, 0, 0],
  opacities: [0.9, 0]
};

function makeCentredSheets(
  depths: readonly number[],
  opacities: readonly number[]
): SplatReferenceScene {
  return {
    positions: depths.flatMap(depth => [0, 0, depth]),
    scales: depths.flatMap(() => [1, 1, 1]),
    rotations: depths.flatMap(() => [1, 0, 0, 0]),
    opacities: Float32Array.from(opacities)
  };
}

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Camera = GPUSplatPerspectiveCamera | GPUSplatOrthographicCamera;
type Target = readonly [number, number, number];
type FrameShape = {width: number; height: number; tileSize: number; lowPassVariance?: number};

function addFrame(
  fixture: Fixture,
  scene: SplatReferenceScene,
  camera: Camera,
  shape: FrameShape,
  pairCapacity: number,
  id = 'test-frame'
) {
  const {width, height, tileSize} = shape;
  const packed = packSplatTestScene(scene);
  const rowCount = packed.opacities.length;
  const rotationWords = fixture.view('float32', packed.rotations);
  const rotations = fixture.graph.createDataView(rotationWords.view.buffer, {
    format: 'float32x4',
    length: rowCount
  });
  const opacities = fixture.view('float32', packed.opacities);
  const mask = fixture.view('uint32', packed.mask ?? new Uint32Array(rowCount).fill(1));
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera), 8);
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const pairRows =
    pairCapacity === 0
      ? fixture.graph.createDataView(fixture.view('uint32', Uint32Array.of(0)).view.buffer, {
          format: 'uint32',
          byteOffset: 4,
          length: 0
        })
      : fixture.view('uint32', new Uint32Array(pairCapacity)).view;
  const frame = new GPUSplatFrame({
    ...shape,
    id,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    scene: {
      positions: fixture.view('float32x3', packed.positions).view,
      scales: fixture.view('float32x3', packed.scales).view,
      rotations,
      opacities: opacities.view,
      mask: mask.view
    },
    output: {
      records: fixture.view(
        'float32',
        new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
        16
      ).view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      pairRows,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame, opacities, mask, cameraParameters};
}

function addViewshed(
  fixture: Fixture,
  frame: GPUSplatFrame,
  targets: readonly Target[] | GraphDataView<'float32x3'>,
  options: {
    id?: string;
    maximumTileSplats?: number;
    settings?: GPUSplatViewshedSettings;
    packed?: boolean;
  } & Pick<
    GPUSplatViewshedProps,
    'targetValidity' | 'targetCount' | 'targetStatus' | 'gridBounds'
  > = {}
) {
  const targetView =
    'format' in targets
      ? targets
      : fixture.view('float32x3', new Float32Array(targets.flat()), 12).view;
  const targetCount = targetView.length;
  const {settings, packed, ...viewOptions} = options;
  const parameters = packed
    ? fixture.view('float32', getGPUSplatViewshedParameterValues(settings), 4)
    : undefined;
  const transmittance = fixture.view('float32', new Float32Array(targetCount).fill(Number.NaN), 8);
  const targetStatus = fixture.view('uint32', new Uint32Array(targetCount).fill(99), 4);
  const occluderRows = fixture.view('uint32', new Uint32Array(targetCount).fill(99), 12);
  const occluderDepths = fixture.view('float32', new Float32Array(targetCount).fill(Number.NaN));
  const visibleCount = fixture.view('uint32', new Uint32Array([99]), 4);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([99]), 8);
  fixture.graph.add(
    new GPUSplatViewshed({
      ...settings,
      ...viewOptions,
      frame: frame.port,
      targets: targetView,
      parameters: parameters?.view,
      output: {
        transmittance: transmittance.view,
        targetStatus: targetStatus.view,
        occluderRows: occluderRows.view,
        occluderDepths: occluderDepths.view,
        status: {visibleCount: visibleCount.view, candidateOverflow: candidateOverflow.view}
      }
    })
  );
  async function read() {
    const [values, codes, rows, depths, count, overflow] = await Promise.all([
      readFloats(transmittance.buffer, 8),
      readIntegers(targetStatus.buffer, 4),
      readIntegers(occluderRows.buffer, 12),
      readFloats(occluderDepths.buffer),
      readIntegers(visibleCount.buffer, 4),
      readIntegers(candidateOverflow.buffer, 8)
    ]);
    return {
      values: values.slice(0, targetCount),
      codes: codes.slice(0, targetCount),
      rows: rows.slice(0, targetCount),
      depths: depths.slice(0, targetCount),
      count,
      overflow
    };
  }
  return {read, parameters};
}

function compareFloat(
  actual: number,
  expected: number,
  context: string,
  absoluteTolerance = PROJECTED_ABSOLUTE_TOLERANCE
) {
  const detail = `${context}, actual ${actual}, expected ${expected}, absolute tolerance ${absoluteTolerance}`;
  expect(Number.isFinite(actual), detail).toBe(true);
  expect(Math.abs(actual - expected), detail).toBeLessThanOrEqual(absoluteTolerance);
}

function compareCentredProduct(actual: number, expected: number, context: string) {
  expect(actual, `${context}, received ${actual}`).toBeGreaterThan(0);
  compareFloat(actual, expected, context, expected * CENTRED_PRODUCT_RELATIVE_TOLERANCE);
}

function getExpectedTargets(
  scene: SplatReferenceScene,
  camera: Camera,
  shape: FrameShape,
  targets: readonly Target[],
  settings: GPUSplatViewshedSettings = {}
) {
  const frame = computeSplatFrameOnCPU(scene, camera, shape);
  return targets.map(target => {
    if (!target.every(Number.isFinite))
      return {transmittance: 0, code: INVALID, row: NO_OCCLUDER, depth: 0};
    const matrix = camera.viewMatrix;
    const transform = (axis: number) =>
      matrix[axis] * target[0] +
      matrix[axis + 4] * target[1] +
      matrix[axis + 8] * target[2] +
      matrix[axis + 12];
    const depth = transform(2);
    const perspective = camera.kind === 'perspective';
    let pixel: [number, number] = [-1, -1];
    if (depth <= camera.far && (!perspective || depth > 0)) {
      pixel = [
        camera.principalPoint[0] +
          (perspective
            ? (camera.focalLength[0] * transform(0)) / depth
            : transform(0) / camera.pixelSize[0]),
        camera.principalPoint[1] +
          (perspective
            ? (camera.focalLength[1] * transform(1)) / depth
            : transform(1) / camera.pixelSize[1])
      ];
    }
    if (pixel[0] < 0 || pixel[1] < 0 || pixel[0] >= shape.width || pixel[1] >= shape.height)
      return {transmittance: 0, code: OUTSIDE, row: NO_OCCLUDER, depth: 0};
    const {contributions} = compositeSplatPositionOnCPU(frame, pixel, {
      minimumAlpha: settings.minimumAlpha
    });
    let transmittance = 1;
    let occluder = {weight: 0, row: NO_OCCLUDER, depth: 0};
    for (const contribution of contributions) {
      if (contribution.depth >= depth - (settings.depthBias ?? 0)) break;
      transmittance *= 1 - contribution.alpha;
      if (contribution.weight > occluder.weight) occluder = contribution;
    }
    return {
      transmittance,
      code: transmittance >= (settings.visibilityThreshold ?? 0.5) ? VISIBLE : OCCLUDED,
      row: occluder.row,
      depth: occluder.depth
    };
  });
}

function compareWithReference(
  result: Awaited<ReturnType<ReturnType<typeof addViewshed>['read']>>,
  expected: ReturnType<typeof getExpectedTargets>,
  context: string
) {
  const codes = expected.map(target => target.code);
  expect(result.codes, `${context} codes ${result.codes}`).toEqual(codes);
  expect(result.rows, `${context} occluder rows ${result.rows}`).toEqual(
    expected.map(target => target.row)
  );
  expect(result.count, `${context} visible count ${result.count}`).toEqual([
    codes.filter(code => code === VISIBLE).length
  ]);
  expect(result.overflow, `${context} overflow ${result.overflow}`).toEqual([0]);
  for (const [row, datum] of expected.entries()) {
    compareFloat(result.values[row], datum.transmittance, `${context} target ${row} T`);
    compareFloat(result.depths[row], datum.depth, `${context} target ${row} occluder depth`);
  }
}

it('composes fixed and compact depth points with an independent observer and replays loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {width: 1, height: 1, cellSize: 1, westEdge: -0.5, northEdge: 0.5};
    const shape = {...grid, tileSize: 1};
    const camera = getSplatNadirCamera(grid, {topElevation: 5, bottomElevation: -1});
    const source = addFrame(
      fixture,
      {
        ...makeCentredSheets([0, -0.5], [0.9, 0.9]),
        mask: Uint32Array.of(0, 0)
      },
      camera,
      shape,
      1,
      'target-source-frame'
    );
    const observer = addFrame(
      fixture,
      makeCentredSheets([], []),
      camera,
      shape,
      0,
      'empty-observer'
    );
    const scalar = () => fixture.view('uint32', Uint32Array.of(99));
    const sourceLoss = scalar();
    const depth = new GPUSplatDepth({
      frame: source.frame.port,
      output: {
        maximumWeight: {
          depth: fixture.view('float32', Float32Array.of(NaN)).view,
          validity: scalar().view
        },
        status: {candidateOverflow: sourceLoss.view}
      }
    });
    const depthRaster = depth.port.maximumWeight;
    if (!depthRaster) throw new Error('Missing target depth raster');
    fixture.graph.add(depth);
    const pointPositions = () => fixture.view('float32x3', Float32Array.of(99, 99, 99));
    const fixedPoints = pointPositions();
    const fixedValidity = scalar();
    const fixedLoss = scalar();
    const fixedOutput = {
      positions: fixedPoints.view,
      validity: fixedValidity.view,
      status: {invalidDepthCount: scalar().view, candidateOverflow: fixedLoss.view}
    };
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        id: 'fixed-target-points',
        depthRaster,
        output: fixedOutput
      })
    );
    const compactPoints = pointPositions();
    const liveCount = scalar();
    const compactLoss = scalar();
    const compactOutput = {
      positions: compactPoints.view,
      ids: scalar().view,
      status: {
        count: liveCount.view,
        requiredCount: scalar().view,
        overflow: scalar().view,
        invalidDepthCount: scalar().view,
        candidateOverflow: compactLoss.view
      }
    };
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        id: 'compact-target-points',
        depthRaster,
        compact: true,
        output: compactOutput
      })
    );
    const fixed = addViewshed(fixture, observer.frame, fixedOutput.positions, {
      id: 'fixed-target-viewshed',
      targetValidity: fixedOutput.validity,
      targetStatus: fixedOutput.status
    });
    const compact = addViewshed(fixture, observer.frame, compactOutput.positions, {
      id: 'compact-target-viewshed',
      targetCount: compactOutput.status.count,
      targetStatus: compactOutput.status
    });
    const selection = fixture.view('uint32', Uint32Array.of(0));
    const selected = addViewshed(fixture, observer.frame, fixedOutput.positions, {
      id: 'selected-target-viewshed',
      targetValidity: selection.view
    });
    const assertResult = async (query: typeof fixed, code: number, loss: number) => {
      const result = await query.read();
      expect(result).toEqual({
        values: [code === VISIBLE ? 1 : 0],
        codes: [code],
        rows: [NO_OCCLUDER],
        depths: [0],
        count: [code === VISIBLE ? 1 : 0],
        overflow: [loss]
      });
    };

    await fixture.run();
    await assertResult(fixed, INVALID, 0);
    await assertResult(compact, GPU_SPLAT_VIEWSHED_STATUS_INACTIVE, 0);

    source.mask.buffer.write(Uint32Array.of(1, 0));
    await fixture.run();
    expect(await readFloats(fixedPoints.buffer)).toEqual([0, 0, 0]);
    expect(await readFloats(compactPoints.buffer)).toEqual([0, 0, 0]);
    await assertResult(fixed, VISIBLE, 0);
    await assertResult(compact, VISIBLE, 0);
    await assertResult(selected, INVALID, 0);

    selection.buffer.write(Uint32Array.of(7));
    source.mask.buffer.write(Uint32Array.of(1, 1));
    await fixture.run();
    expect(await readIntegers(sourceLoss.buffer)).toEqual([1]);
    expect(await readIntegers(fixedLoss.buffer)).toEqual([1]);
    expect(await readIntegers(compactLoss.buffer)).toEqual([1]);
    await assertResult(fixed, VISIBLE, 1);
    await assertResult(compact, VISIBLE, 1);
    await assertResult(selected, VISIBLE, 0);

    source.mask.buffer.write(Uint32Array.of(0, 0));
    await fixture.run();
    expect(await readIntegers(liveCount.buffer)).toEqual([0]);
    await assertResult(fixed, INVALID, 0);
    await assertResult(compact, GPU_SPLAT_VIEWSHED_STATUS_INACTIVE, 0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
])('propagates sampler fallback with complete=%s and clears on exact replay', async includeComplete => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {width: 1, height: 1, cellSize: 1, westEdge: 2999.5, northEdge: 3000.5};
    const camera = getSplatNadirCamera(grid, {topElevation: 3010, bottomElevation: 2990});
    const {frame} = addFrame(fixture, SPLAT_TEST_EMPTY_SCENE, camera, {...grid, tileSize: 1}, 0);
    const centre = [3000, 3000, 3000];
    const rotations = fixture.graph.createDataView(
      fixture.view('float32', Float32Array.of(1, 0, 0, 0)).view.buffer,
      {format: 'float32x4', length: 1}
    );
    const parameters = fixture.view(
      'uint32',
      getGPUSplatToPointCloudParameterValues({seed: 214, maximumSigma: 1})
    );
    const positions = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const scalar = () => fixture.view('uint32', Uint32Array.of(99));
    const validity = scalar();
    const count = scalar();
    const overflow = scalar();
    const approximation = scalar();
    const complete = includeComplete ? scalar() : undefined;
    const status = {
      count: count.view,
      requiredCount: scalar().view,
      invalidCount: scalar().view,
      overflow: overflow.view,
      approximation: approximation.view,
      ...(complete && {complete: complete.view})
    };
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: fixture.view('float32x3', Float32Array.from(centre)).view,
          scales: fixture.view('float32x3', Float32Array.of(0.001, 0.001, 0.001)).view,
          opacities: fixture.view('float32', Float32Array.of(1)).view,
          rotations
        },
        samplesPerSplat: 1,
        includeCenters: false,
        parameters: parameters.view,
        output: {
          positions: positions.view,
          sourceRows: scalar().view,
          validity: validity.view,
          status
        }
      })
    );
    const viewshed = addViewshed(fixture, frame, positions.view, {
      targetValidity: validity.view,
      targetCount: status.count,
      targetStatus: status
    });

    await fixture.run();
    expect(await readFloats(positions.buffer), 'rounded proposal falls back to the centre').toEqual(
      centre
    );
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expect(await readIntegers(count.buffer)).toEqual([1]);
    expect(await readIntegers(overflow.buffer)).toEqual([0]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
    if (complete) expect(await readIntegers(complete.buffer)).toEqual([0]);
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [1]
    });

    // Zero radius requests an exact centre without triggering the fallback.
    parameters.buffer.write(getGPUSplatToPointCloudParameterValues({seed: 214, maximumSigma: 0}));
    await fixture.run();
    expect(await readFloats(positions.buffer), 'exact replay keeps the same target').toEqual(
      centre
    );
    expect(await readIntegers(approximation.buffer)).toEqual([0]);
    if (complete) expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('tests nominal and authored nadir edges before rounding pixel coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 1, height: 1, tileSize: 1};
    const elevation = {topElevation: 10, bottomElevation: 0};
    const empty = makeCentredSheets([], []);
    const largeGrid = {...shape, westEdge: 0, northEdge: 41, cellSize: 41};
    const {frame: largeFrame} = addFrame(
      fixture,
      empty,
      getSplatNadirCamera(largeGrid, elevation),
      shape,
      0,
      'large-nadir-edge'
    );
    const nominal = addViewshed(
      fixture,
      largeFrame,
      [
        [41, 20, 5],
        [20, 0, 5],
        [20, 20, 5]
      ],
      {
        id: 'nominal-nadir-viewshed'
      }
    );
    const smallGrid = {...shape, westEdge: 0, northEdge: 1, cellSize: 3.9};
    const smallerEdge = 3.8999998569488525;
    const smallerGrid = {...smallGrid, cellSize: smallerEdge};
    const camera = getSplatNadirCamera(smallGrid, elevation);
    const otherCamera = getSplatNadirCamera(smallerGrid, elevation);
    expect(getGPUSplatCameraParameterValues(camera)).toEqual(
      getGPUSplatCameraParameterValues(otherCamera)
    );
    const {frame: smallFrame} = addFrame(fixture, empty, camera, shape, 0, 'small-nadir-edge');
    const interior = addViewshed(fixture, smallFrame, [[smallerEdge, 0.5, 5]], {
      id: 'authored-interior-viewshed',
      gridBounds: fixture.view('float32', getGPUSplatElevationProfileGridBounds(smallGrid), 8).view
    });
    const boundary = addViewshed(fixture, smallFrame, [[smallerEdge, 0.5, 5]], {
      id: 'authored-boundary-viewshed',
      gridBounds: fixture.view('float32', getGPUSplatElevationProfileGridBounds(smallerGrid), 8)
        .view
    });
    await fixture.run();
    expect(await nominal.read()).toMatchObject({
      codes: [OUTSIDE, OUTSIDE, VISIBLE],
      values: [0, 0, 1],
      count: [1]
    });
    expect(await interior.read()).toMatchObject({codes: [VISIBLE], values: [1], count: [1]});
    expect(await boundary.read()).toMatchObject({codes: [OUTSIDE], values: [0], count: [0]});
  } finally {
    fixture.destroy();
  }
});

it('uses the tagged nadir bottom elevation before depth rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {width: 1, height: 1, cellSize: 1, westEdge: 0, northEdge: 1};
    const camera = getSplatNadirCamera(grid, {topElevation: 1000, bottomElevation: 100});
    const {frame} = addFrame(fixture, SPLAT_TEST_EMPTY_SCENE, camera, {...grid, tileSize: 1}, 0);
    const belowBottom = 100 - 2 ** -17;
    expect(Math.fround(belowBottom)).toBeLessThan(100);
    expect(Math.fround(1000 - belowBottom)).toBe(900);
    const targets = fixture.view('float32x3', Float32Array.of(0.5, 0.5, belowBottom));
    const viewshed = addViewshed(fixture, frame, targets.view);

    await fixture.run();
    expect(await viewshed.read()).toEqual({
      codes: [OUTSIDE],
      values: [0],
      count: [0],
      rows: [NO_OCCLUDER],
      depths: [0],
      overflow: [0]
    });

    targets.buffer.write(Float32Array.of(0.5, 0.5, 100));
    await fixture.run();
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [0]
    });

    targets.buffer.write(Float32Array.of(0.5, 0.5, 1001));
    await fixture.run();
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes the empty walk and frame loss for an end-of-buffer pair view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 1, height: 1, tileSize: 1};
    const camera = {...IDENTITY_CAMERA, principalPoint: [0.5, 0.5]} as const;
    const {frame, mask} = addFrame(fixture, makeCentredSheets([2], [0.9]), camera, shape, 0);
    expect(frame.port.pairRows.byteOffset).toBe(4);
    const viewshed = addViewshed(fixture, frame, [[0, 0, 3]]);
    await fixture.run();
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [1]
    });
    mask.buffer.write(Uint32Array.of(0));
    await fixture.run();
    expect(await viewshed.read()).toMatchObject({
      codes: [VISIBLE],
      values: [1],
      count: [1],
      overflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  [1, OUTSIDE, 0],
  [2, VISIBLE, 1]
])('projects the exact perspective edge in an image %i column(s) wide', async (width, code, count) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatPerspectiveCamera = {
      ...IDENTITY_CAMERA,
      focalLength: [41, 1],
      principalPoint: [0, 0.5],
      far: 64
    };
    const {frame} = addFrame(
      fixture,
      makeCentredSheets([], []),
      camera,
      {
        width,
        height: 1,
        tileSize: 1
      },
      0
    );
    const viewshed = addViewshed(fixture, frame, [[1, 0, 41]]);
    await fixture.run();
    expect(await viewshed.read()).toMatchObject({codes: [code], count: [count], values: [count]});
  } finally {
    fixture.destroy();
  }
});

it('projects exact target positions and replays the camera, opacity and signed depth cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const targets = [
      [0, 0, 6],
      [0, 0, 1 / 16],
      [0, 0, 2],
      [0.1875, 0, 6],
      [0.5625, 0, 6],
      [12, 0, 6],
      [0, 0, -1],
      [0, 0, 13],
      [Number.NaN, 0, 6]
    ] as const;
    const {frame, opacities, cameraParameters} = addFrame(
      fixture,
      SHEET_SCENE,
      IDENTITY_CAMERA,
      shape,
      2
    );
    const viewshed = addViewshed(fixture, frame, targets, {packed: true});
    await fixture.run();
    const initial = await viewshed.read();
    expect(initial.codes, `initial codes ${initial.codes}`).toEqual([
      OCCLUDED,
      VISIBLE,
      VISIBLE,
      OCCLUDED,
      VISIBLE,
      OUTSIDE,
      OUTSIDE,
      OUTSIDE,
      INVALID
    ]);
    compareFloat(initial.values[0], oracle.opaqueSheet, 'single sheet with alpha 0.9');
    compareFloat(initial.values[1], oracle.clear, 'in front of sheet and near plane');
    // An inclusive depth test would incorrectly attenuate a target at the centre depth.
    compareFloat(initial.values[2], oracle.clear, 'exact sheet depth at zero bias');
    // Both targets are within [4, 5) x [4, 5). Snapping to the pixel centre yields 0.1 for both.
    compareFloat(initial.values[3], oracle.narrowSheet[0], 'one sigma from projected mean');
    compareFloat(initial.values[4], oracle.narrowSheet[1], 'three sigma from projected mean');
    compareWithReference(
      initial,
      getExpectedTargets(SHEET_SCENE, IDENTITY_CAMERA, shape, targets),
      'initial'
    );

    const extended = {depthBias: -0.25, visibilityThreshold: 0.05};
    viewshed.parameters?.buffer.write(getGPUSplatViewshedParameterValues(extended), 4);
    await fixture.run();
    const biased = await viewshed.read();
    compareFloat(biased.values[2], oracle.opaqueSheet, 'negative bias includes a same-depth sheet');
    expect(biased.codes[2], `same-depth code at lower threshold ${biased.codes[2]}`).toBe(VISIBLE);
    compareWithReference(
      biased,
      getExpectedTargets(SHEET_SCENE, IDENTITY_CAMERA, shape, targets, extended),
      'biased replay'
    );

    const twoSheets = {...SHEET_SCENE, opacities: [0.4, 0.5]};
    opacities.buffer.write(new Float32Array(twoSheets.opacities));
    viewshed.parameters?.buffer.write(getGPUSplatViewshedParameterValues(), 4);
    await fixture.run();
    const attenuated = await viewshed.read();
    // A sum would give T=0.1, and a maximum-alpha test would give T=0.5.
    compareFloat(attenuated.values[0], oracle.twoSheets, 'two sheets at centre');
    // The alpha 0.5 rear sheet drops T by 0.3, less than the front sheet's 0.4.
    expect(attenuated.rows[0], `row with largest blending weight ${attenuated.rows[0]}`).toBe(0);
    compareWithReference(
      attenuated,
      getExpectedTargets(twoSheets, IDENTITY_CAMERA, shape, targets),
      'two sheet replay'
    );

    const alphaCutoff = {minimumAlpha: 0.5};
    viewshed.parameters?.buffer.write(getGPUSplatViewshedParameterValues(alphaCutoff), 4);
    await fixture.run();
    const thresholdTie = await viewshed.read();
    compareFloat(
      thresholdTie.values[0],
      0.5,
      'minimum alpha keeps the rear sheet exactly at the cutoff'
    );
    expect(
      thresholdTie.codes[0],
      `code at exactly the visibility threshold ${thresholdTie.codes[0]}`
    ).toBe(VISIBLE);
    compareWithReference(
      thresholdTie,
      getExpectedTargets(twoSheets, IDENTITY_CAMERA, shape, targets, alphaCutoff),
      'threshold replay'
    );

    const clippedCamera = {...IDENTITY_CAMERA, far: 5};
    viewshed.parameters?.buffer.write(getGPUSplatViewshedParameterValues(), 4);
    cameraParameters.buffer.write(getGPUSplatCameraParameterValues(clippedCamera), 8);
    await fixture.run();
    compareWithReference(
      await viewshed.read(),
      getExpectedTargets(twoSheets, clippedCamera, shape, targets),
      'camera replay'
    );
  } finally {
    fixture.destroy();
  }
});

it('shows canopy shadow from a nadir orthographic frame of the shared terrain scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {...SPLAT_TEST_TERRAIN_GRID, tileSize: 4};
    const settings = {depthBias: 0.5};
    const camera = SPLAT_TEST_TERRAIN_NADIR_CAMERA;
    const targets = [
      [3.5, 3.5],
      [0.5, 0.5],
      [7.5, 7.5]
    ].map(([east, north]): Target => [east, north, getSplatTestTerrainElevation(east, north)]);
    const {frame} = addFrame(fixture, SPLAT_TEST_TERRAIN_SCENE, camera, shape, 512);
    const viewshed = addViewshed(fixture, frame, targets, {settings});
    await fixture.run();
    const result = await viewshed.read();
    expect(
      result.codes,
      `under and beside canopy codes ${result.codes}, T ${result.values}`
    ).toEqual([OCCLUDED, VISIBLE, VISIBLE]);
    compareWithReference(
      result,
      getExpectedTargets(SPLAT_TEST_TERRAIN_SCENE, camera, shape, targets, settings),
      'orthographic canopy'
    );
  } finally {
    fixture.destroy();
  }
});

it('propagates frame and tile caps and resets both statuses on a masked replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const scene = {...SHEET_SCENE, opacities: [0.4, 0.5]};
    const targets = [
      [0, 0, 6],
      [0, 0, 1],
      [0, 0, 5]
    ] as const;
    const pairCapped = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 1, 'pair-capped-frame');
    const tileCapped = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 2, 'tile-capped-frame');
    const pairQueries = addViewshed(fixture, pairCapped.frame, targets, {
      id: 'pair-capped-viewshed'
    });
    const tileQueries = addViewshed(fixture, tileCapped.frame, targets, {
      id: 'tile-capped-viewshed',
      maximumTileSplats: 1
    });
    await fixture.run();
    const frameLoss = await pairQueries.read();
    expect(frameLoss.overflow, `frame loss ${frameLoss.overflow}`).toEqual([1]);
    const tileLoss = await tileQueries.read();
    expect(tileLoss.overflow, `tile loss ${tileLoss.overflow}`).toEqual([1]);
    expect(tileLoss.codes, `overfull tile target codes ${tileLoss.codes}`).toEqual([
      TRUNCATED,
      VISIBLE,
      VISIBLE
    ]);
    expect(
      tileLoss.count,
      `visible count with an omitted sheet at the cutoff ${tileLoss.count}`
    ).toEqual([2]);
    expect(tileLoss.rows, `occluders observed before cap ${tileLoss.rows}`).toEqual([
      0,
      NO_OCCLUDER,
      0
    ]);
    compareFloat(tileLoss.values[0], 0.6, 'capped result is an upper bound');
    compareFloat(tileLoss.values[1], 1, 'depth cutoff verified before the tile cap');
    compareFloat(tileLoss.values[2], 0.6, 'first omitted sheet is exactly at the cutoff');

    const mask = new Uint32Array([0, 0]);
    pairCapped.mask.buffer.write(mask);
    tileCapped.mask.buffer.write(mask);
    await fixture.run();
    const expected = getExpectedTargets({...scene, mask}, IDENTITY_CAMERA, shape, targets);
    compareWithReference(
      await pairQueries.read(),
      expected,
      'frame overflow reset after all rows are masked'
    );
    compareWithReference(
      await tileQueries.read(),
      expected,
      'tile overflow reset after all rows are masked'
    );
  } finally {
    fixture.destroy();
  }
});

it('uses the first omitted depth when the entire capped prefix fails the alpha test', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const scene = {...SHEET_SCENE, opacities: [0, 0.5]};
    const {frame} = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 2);
    const viewshed = addViewshed(fixture, frame, [[0, 0, 5]], {
      packed: true,
      maximumTileSplats: 1
    });
    await fixture.run();
    const atCutoff = await viewshed.read();
    // The zero-opacity first sheet never reaches visit. The omitted sheet is at the cutoff.
    expect(atCutoff.codes, 'omitted sheet at the cutoff').toEqual([VISIBLE]);
    expect(atCutoff.count, 'resolved target contributes to the visible count').toEqual([1]);
    expect(atCutoff.values, 'clear transmittance at the cutoff').toEqual([1]);
    expect(atCutoff.rows, 'no observed occluder').toEqual([NO_OCCLUDER]);
    expect(atCutoff.depths, 'no observed occluder depth').toEqual([0]);
    expect(atCutoff.overflow, 'the tile-wide cap flag is independent of target depth').toEqual([1]);

    viewshed.parameters?.buffer.write(getGPUSplatViewshedParameterValues({depthBias: -0.25}), 4);
    await fixture.run();
    const beyondCutoff = await viewshed.read();
    expect(beyondCutoff.codes, 'omitted sheet now precedes the biased cutoff').toEqual([TRUNCATED]);
    expect(beyondCutoff.count, 'truncated target is excluded from the visible count').toEqual([0]);
    expect(beyondCutoff.values, 'observed prefix still has no attenuation').toEqual([1]);
    expect(beyondCutoff.overflow, 'the tile still exceeds the cap').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses the compositor floor at the cap and reports tile overflow for an empty target batch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const scene: SplatReferenceScene = {
      positions: [2, 4, 6, 8].flatMap(depth => [0, 0, depth]),
      scales: Array.from({length: 4}, () => [0.5, 0.5, 0.125]).flat(),
      rotations: Array.from({length: 4}, () => [1, 0, 0, 0]).flat(),
      opacities: [1, 1, 1, 0.5]
    };
    const targets = [[0, 0, 10]] as const;
    const {frame, mask, opacities} = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 4);
    const atFloor = addViewshed(fixture, frame, targets, {
      id: 'at-floor-viewshed',
      maximumTileSplats: 2
    });
    const belowFloor = addViewshed(fixture, frame, targets, {
      id: 'below-floor-viewshed',
      maximumTileSplats: 3
    });
    const emptyBatch = addViewshed(fixture, frame, [], {
      id: 'empty-batch-viewshed',
      maximumTileSplats: 2
    });
    await fixture.run();

    // Rounded complements of the two capped alphas give T = 1e-4 exactly in float32.
    // Recomputing the complement as 1 - roundedAlpha would incorrectly certify this cap exit.
    const capped = await atFloor.read();
    compareCentredProduct(capped.values[0], 1e-4, 'two maximum-alpha sheets at the strict floor');
    expect(capped.codes, `at-floor target status ${capped.codes}, T ${capped.values}`).toEqual([
      TRUNCATED
    ]);
    expect(capped.overflow, `at-floor candidate overflow ${capped.overflow}`).toEqual([1]);

    const terminated = await belowFloor.read();
    const [expected] = getExpectedTargets(scene, IDENTITY_CAMERA, shape, targets);
    compareCentredProduct(
      terminated.values[0],
      expected.transmittance,
      'three maximum-alpha sheets below the floor'
    );
    expect(
      terminated.codes,
      `below-floor target status ${terminated.codes}, T ${terminated.values}`
    ).toEqual([OCCLUDED]);
    expect(terminated.overflow, `below-floor candidate overflow ${terminated.overflow}`).toEqual([
      1
    ]);

    const empty = await emptyBatch.read();
    expect(empty.count, `empty batch visible count ${empty.count}`).toEqual([0]);
    expect(empty.overflow, `empty batch candidate overflow ${empty.overflow}`).toEqual([1]);

    const nearFloorOpacities = Float32Array.of(1, 0.29296875, 0.9858563542366028, 0.5);
    opacities.buffer.write(nearFloorOpacities);
    await fixture.run();
    const roundedFloor = await belowFloor.read();
    const expectedNearFloor = 0.01 * (1 - nearFloorOpacities[1]) * (1 - nearFloorOpacities[2]);
    // Both publish as the same float32, but only the exact tie should report truncation.
    expect(expectedNearFloor).toBeLessThan(1e-4);
    expect(Math.fround(expectedNearFloor)).toBe(Math.fround(1e-4));
    compareCentredProduct(
      roundedFloor.values[0],
      expectedNearFloor,
      'strictly below the floor after three sheets'
    );
    expect(
      roundedFloor.codes,
      `rounded-floor codes ${roundedFloor.codes}, T ${roundedFloor.values}`
    ).toEqual([OCCLUDED]);
    expect(
      roundedFloor.overflow,
      `rounded-floor candidate overflow ${roundedFloor.overflow}`
    ).toEqual([1]);

    mask.buffer.write(new Uint32Array([1, 0, 0, 0]));
    await fixture.run();
    const replayed = await emptyBatch.read();
    expect(replayed.count, `empty batch replay visible count ${replayed.count}`).toEqual([0]);
    expect(replayed.overflow, `empty batch overflow after masking ${replayed.overflow}`).toEqual([
      0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('keeps a coincident target clear under camera cancellation and resolves a sub-ULP cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const orthographic: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: IDENTITY_CAMERA.viewMatrix,
      pixelSize: [1, 1],
      principalPoint: [4, 4],
      near: 0,
      far: 8192
    };
    const rotated: GPUSplatOrthographicCamera = {
      ...orthographic,
      viewMatrix: [0.8, 0, 0.6, 0, 0, 1, 0, 0, -0.6, 0, 0.8, 0, 0, 0, 5004, 1],
      far: 10
    };
    const coincident = [-3000, 0, -4000] as const;
    const rotatedScene = {...makeCentredSheets([0], [0.9]), positions: coincident};
    const rotatedFrame = addFrame(fixture, rotatedScene, rotated, shape, 1, 'rotated-frame');
    const rotatedQuery = addViewshed(fixture, rotatedFrame.frame, [coincident], {
      id: 'coincident-query',
      packed: true
    });

    const sheetDepth = 4095.89990234375;
    const targetDepth = 4096;
    const bias = 0.1;
    const distantScene = makeCentredSheets([sheetDepth], [0.9]);
    const distantFrame = addFrame(fixture, distantScene, orthographic, shape, 1, 'distant-frame');
    const distantQuery = addViewshed(fixture, distantFrame.frame, [[0, 0, targetDepth]], {
      id: 'distant-query',
      settings: {depthBias: bias}
    });
    await fixture.run();

    const tied = await rotatedQuery.read();
    compareCentredProduct(tied.values[0], 1, 'coincident centre and query with zero bias');
    expect(tied.codes, `coincident codes ${tied.codes}`).toEqual([VISIBLE]);
    expect(tied.rows, `coincident occluder rows ${tied.rows}`).toEqual([NO_OCCLUDER]);

    const biased = await distantQuery.read();
    // The rounded cutoff equals the sheet depth, though their exact packed gap exceeds the bias.
    expect(Math.fround(targetDepth - Math.fround(bias))).toBe(sheetDepth);
    expect(targetDepth - sheetDepth).toBeGreaterThan(Math.fround(bias));
    compareCentredProduct(biased.values[0], 1 - Math.fround(0.9), 'sheet before the biased cutoff');
    expect(biased.codes, `biased depth codes ${biased.codes}`).toEqual([OCCLUDED]);
    expect(biased.rows, `biased depth occluder rows ${biased.rows}`).toEqual([0]);
    expect(biased.depths, `biased depth occluder depths ${biased.depths}`).toEqual([sheetDepth]);

    rotatedQuery.parameters?.buffer.write(
      getGPUSplatViewshedParameterValues({depthBias: -0.01}),
      4
    );
    await fixture.run();
    const extended = await rotatedQuery.read();
    compareCentredProduct(
      extended.values[0],
      1 - Math.fround(0.9),
      'same frame extends through the coincident sheet'
    );
    expect(extended.codes, `extended coincident codes ${extended.codes}`).toEqual([OCCLUDED]);
    expect(extended.rows, `extended coincident occluder rows ${extended.rows}`).toEqual([0]);
    const packedMatrix = getGPUSplatCameraParameterValues(rotated);
    const packedDepth =
      packedMatrix[2] * coincident[0] + packedMatrix[10] * coincident[2] + packedMatrix[14];
    compareFloat(extended.depths[0], packedDepth, 'cancelled camera depth', 2 ** -22);
  } finally {
    fixture.destroy();
  }
});

it('uses unrounded blending weights and transmittance for occluder and visibility decisions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const scene = makeCentredSheets([2, 5], [0.25, Math.fround(1 / 3)]);
    const {frame} = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 2);
    const query = addViewshed(fixture, frame, [[0, 0, 6]]);
    await fixture.run();
    const result = await query.read();
    const [expected] = getExpectedTargets(scene, IDENTITY_CAMERA, shape, [[0, 0, 6]]);
    expect(Math.fround(expected.transmittance)).toBe(0.5);
    compareCentredProduct(
      result.values[0],
      expected.transmittance,
      'two sheets whose published T rounds to 0.5'
    );
    expect(result.codes, `near-threshold codes ${result.codes}, T ${result.values}`).toEqual([
      OCCLUDED
    ]);
    expect(result.rows, `near-tied dominant rows ${result.rows}`).toEqual([1]);
    expect(result.depths, `near-tied dominant depths ${result.depths}`).toEqual([5]);
    expect(result.count, `near-threshold visible count ${result.count}`).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('samples the cube diagonal inside overlapped camera faces', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8};
    const cameras = getSplatCubeFaceCameras([0, 0, 0], {
      width: 8,
      near: 0.125,
      far: 12,
      overlapSeams: true
    });
    const queries = cameras.map((camera, faceIndex) => {
      const {frame} = addFrame(
        fixture,
        SPLAT_TEST_EMPTY_SCENE,
        camera,
        shape,
        0,
        `cube-frame-${faceIndex}`
      );
      return addViewshed(fixture, frame, [[-1, 0, -1]], {id: `cube-query-${faceIndex}`});
    });
    await fixture.run();
    const results = await Promise.all(queries.map(query => query.read()));
    const codes = results.map(result => result.codes[0]);
    expect(codes, `diagonal target codes by cube face ${codes}`).toEqual([
      OUTSIDE,
      VISIBLE,
      OUTSIDE,
      OUTSIDE,
      OUTSIDE,
      VISIBLE
    ]);
    expect(results[1].values, 'first in-frame face transmittance').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('bounds the full un-terminated product even when frame loss changes the floor exit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {width: 8, height: 8, tileSize: 8, lowPassVariance: 0};
    const scene = makeCentredSheets([2, 4, 8, 6], [1, 0.98, 1, 0.6]);
    const targets = [[0, 0, 10]] as const;
    const settings = {visibilityThreshold: 0.00005};
    const fullFrame = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 4, 'full-floor-frame');
    const cappedFrame = addFrame(fixture, scene, IDENTITY_CAMERA, shape, 3, 'capped-floor-frame');
    const fullQuery = addViewshed(fixture, fullFrame.frame, targets, {
      id: 'full-floor-query',
      settings
    });
    const cappedQuery = addViewshed(fixture, cappedFrame.frame, targets, {
      id: 'capped-floor-query',
      settings
    });
    await fixture.run();
    const [full, capped] = await Promise.all([fullQuery.read(), cappedQuery.read()]);
    const [expected] = getExpectedTargets(scene, IDENTITY_CAMERA, shape, targets, settings);
    compareCentredProduct(
      full.values[0],
      expected.transmittance,
      'complete frame exits at depth six'
    );
    const cappedProduct = 0.01 * (1 - Math.fround(0.98)) * 0.01;
    compareCentredProduct(capped.values[0], cappedProduct, 'incomplete frame exits at depth eight');
    const fullUnterminated = expected.transmittance * 0.01;
    expect(capped.values[0], 'partial bound on physical product').toBeGreaterThan(fullUnterminated);
    expect(capped.values[0], 'partial output relative to complete floor exit').toBeLessThan(
      full.values[0]
    );
    expect(full.codes, `complete frame codes ${full.codes}, T ${full.values}`).toEqual([VISIBLE]);
    expect(capped.codes, `incomplete frame codes ${capped.codes}, T ${capped.values}`).toEqual([
      OCCLUDED
    ]);
    expect(full.overflow).toEqual([0]);
    expect(capped.overflow).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
