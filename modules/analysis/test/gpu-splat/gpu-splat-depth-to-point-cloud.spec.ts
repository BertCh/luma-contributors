// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatFrame,
  GPUSplatNormals,
  GPUSplatOrthomosaic,
  GPUSplatTSDFFusion,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatOrthographicCamera,
  getGPUSplatCameraParameterValues,
  getSplatLookAtCamera,
  getSplatNadirCamera,
  type GPUSplatPerspectiveCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import planeOracle from './gpu-splat-depth-to-point-cloud-oracle.json';
import {unprojectSplatPositionOnCPU} from './reference/splat-reference';

const POISON = 0xffffffff;

function expectClose(actual: number, expected: number, absoluteTolerance: number, label: string) {
  expect(Number.isFinite(actual), `${label}: expected ${expected}, got ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: expected ${expected}, got ${actual}`
  ).toBeLessThanOrEqual(absoluteTolerance);
}

function expectColumn(
  actual: readonly number[],
  expected: readonly number[],
  label: string,
  relativeTolerance = 0
) {
  expect(actual.length, label).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    const target = expected[index];
    expectClose(
      actual[index],
      target,
      relativeTolerance * Math.max(1, Math.abs(target)),
      `${label}[${index}]`
    );
  }
}

function rgbaView(fixture: ReturnType<typeof makeSpatialFixture>, data: Float32Array, offset = 0) {
  const {buffer, view} = fixture.view('float32', data, offset);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: 'float32x4',
      byteOffset: offset,
      length: data.length / 4
    })
  };
}

function getCameraCoordinates(camera: GPUSplatPerspectiveCamera, position: number[]) {
  const matrix = camera.viewMatrix;
  return [0, 1, 2].map(
    row =>
      matrix[row] * position[0] +
      matrix[4 + row] * position[1] +
      matrix[8 + row] * position[2] +
      matrix[12 + row]
  );
}

it('unprojects a nadir raster at north-up cell centres and publishes NaN positions for masked rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: -10, northEdge: 20, cellSize: 2.5, width: 3, height: 2};
    const topElevation = 31;
    const camera = getSplatNadirCamera(grid, {topElevation, bottomElevation: -5});
    const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
    const depth = fixture.view('float32', new Float32Array(6).fill(4));
    const validity = fixture.view('uint32', new Uint32Array(6).fill(7));
    const inputNormals = fixture.view(
      'float32x3',
      new Float32Array(Array.from({length: 6}, () => [1, 2, -3]).flat())
    );
    const inputColorWords = Float32Array.from({length: 24}, (_, index) => index / 32);
    const inputColors = rgbaView(fixture, inputColorWords, 4);
    const positions = fixture.view('float32x3', new Float32Array(18).fill(NaN), 4);
    const pointValidity = fixture.view('uint32', new Uint32Array(6).fill(POISON));
    const normals = fixture.view('float32x3', new Float32Array(18).fill(NaN));
    const colors = rgbaView(fixture, new Float32Array(24).fill(NaN), 8);
    const invalidDepthCount = fixture.view('uint32', new Uint32Array([POISON]));
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        cameraKind: 'orthographic',
        depthKind: 'z',
        cameraParameters: cameraParameters.view,
        width: grid.width,
        height: grid.height,
        depth: depth.view,
        validity: validity.view,
        normals: inputNormals.view,
        normalSpace: 'camera',
        colors: inputColors.view,
        output: {
          positions: positions.view,
          validity: pointValidity.view,
          normals: normals.view,
          colors: colors.view,
          status: {invalidDepthCount: invalidDepthCount.view}
        }
      })
    );
    await fixture.run();

    // Pixel corners or a bottom-up raster both put these points away from the north-up centres.
    const expected = Array.from({length: 6}, (_, index) => [
      grid.westEdge + ((index % grid.width) + 0.5) * grid.cellSize,
      grid.northEdge - (Math.floor(index / grid.width) + 0.5) * grid.cellSize,
      topElevation - 4
    ]).flat();
    expectColumn(await readFloats(positions.buffer, 4), expected, 'nadir xyz', 1e-5);
    expect(await readIntegers(pointValidity.buffer), 'nadir validity').toEqual([1, 1, 1, 1, 1, 1]);
    expect(await readIntegers(invalidDepthCount.buffer), 'initial invalidDepthCount').toEqual([0]);
    // Nadir reverses the camera y and z axes. Translation and renormalization would fail this.
    expectColumn(
      await readFloats(normals.buffer),
      Array.from({length: 6}, () => [1, -2, 3]).flat(),
      'rotated normals',
      1e-5
    );
    expectColumn(await readFloats(colors.buffer, 8), [...inputColorWords], 'fixed RGBA');

    depth.buffer.write(new Float32Array([-2, NaN, Infinity, 0, -4, 8]));
    validity.buffer.write(new Uint32Array([1, 1, 0, 1, 0, 0]));
    await fixture.run();
    const replayPositions = await readFloats(positions.buffer, 4);
    expectColumn(
      replayPositions.slice(0, 3),
      [...expected.slice(0, 2), topElevation + 2],
      'signed nadir point',
      1e-5
    );
    expectColumn(
      replayPositions.slice(9, 12),
      [...expected.slice(9, 11), topElevation],
      'zero-depth nadir point',
      1e-5
    );
    expect([...replayPositions.slice(3, 9), ...replayPositions.slice(12)]).toEqual(
      Array(12).fill(NaN)
    );
    expect(await readIntegers(pointValidity.buffer), 'replayed nadir validity').toEqual([
      1, 0, 0, 1, 0, 0
    ]);
    expect(await readIntegers(invalidDepthCount.buffer), 'only the unmasked NaN counts').toEqual([
      1
    ]);
    expectColumn(
      await readFloats(normals.buffer),
      [1, -2, 3, 0, 0, 0, 0, 0, 0, 1, -2, 3, 0, 0, 0, 0, 0, 0],
      'replayed normals',
      1e-5
    );
    expectColumn(
      await readFloats(colors.buffer, 8),
      [
        ...inputColorWords.slice(0, 4),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        ...inputColorWords.slice(12, 16),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0
      ],
      'replayed RGBA'
    );
  } finally {
    fixture.destroy();
  }
});

it('round-trips a tilted perspective plane and replays changed principal point and focal lengths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 3;
    const height = 3;
    const cameraDepth = 6.25;
    const centred = getSplatLookAtCamera({
      eye: [4, -3, 8],
      target: [1, 2, 4],
      verticalFieldOfViewDegrees: 60,
      width,
      height,
      near: 0.1,
      far: 20
    });
    const shifted: GPUSplatPerspectiveCamera = {
      ...centred,
      focalLength: [2.5, 4],
      principalPoint: [1.75, 0.75]
    };
    const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(centred));
    const depth = fixture.view('float32', new Float32Array(width * height).fill(cameraDepth));
    const validity = fixture.view('uint32', new Uint32Array(width * height).fill(1));
    const positions = fixture.view('float32x3', new Float32Array(width * height * 3).fill(NaN));
    const pointValidity = fixture.view('uint32', new Uint32Array(width * height).fill(POISON));
    const invalidDepthCount = fixture.view('uint32', new Uint32Array([POISON]));
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        cameraKind: 'perspective',
        depthKind: 'z',
        cameraParameters: cameraParameters.view,
        width,
        height,
        depth: depth.view,
        validity: validity.view,
        output: {
          positions: positions.view,
          validity: pointValidity.view,
          status: {invalidDepthCount: invalidDepthCount.view}
        }
      })
    );
    for (const [camera, oracle, onAxis] of [
      [centred, planeOracle.centred, true],
      [shifted, planeOracle.shifted, false]
    ] as const) {
      cameraParameters.buffer.write(getGPUSplatCameraParameterValues(camera));
      await fixture.run();
      const returned = await readFloats(positions.buffer);
      expectColumn(returned, oracle, `NumPy scene coordinates (centred=${onAxis})`, 1e-5);
      expect(await readIntegers(pointValidity.buffer)).toEqual(Array(width * height).fill(1));
      expect(await readIntegers(invalidDepthCount.buffer)).toEqual([0]);
      for (let index = 0; index < width * height; index++) {
        const horizontal = (index % width) + 0.5;
        const vertical = Math.floor(index / width) + 0.5;
        const point = returned.slice(index * 3, index * 3 + 3);
        expectColumn(
          point,
          unprojectSplatPositionOnCPU(camera, [horizontal, vertical], cameraDepth),
          `float64 reference for pixel ${index} (centred=${onAxis})`,
          1e-5
        );
        const [cameraX, cameraY, cameraZ] = getCameraCoordinates(camera, point);
        const label = `pixel ${index} (centred=${onAxis})`;
        expectClose(cameraZ, cameraDepth, 1e-4, `${label} axial plane depth`);
        expectClose(
          (camera.focalLength[0] * cameraX) / cameraZ + camera.principalPoint[0],
          horizontal,
          1e-4,
          `${label} round-trip u`
        );
        expectClose(
          (camera.focalLength[1] * cameraY) / cameraZ + camera.principalPoint[1],
          vertical,
          1e-4,
          `${label} round-trip v`
        );
        if (index === 4) {
          // Using integer centres (u = column, v = row), or hard-coding the image centre
          // in place of the principal point, fails one of these two optical-axis checks.
          expectClose(cameraX, onAxis ? 0 : -0.625, 1e-4, 'centre pixel axial x');
          expectClose(cameraY, onAxis ? 0 : 1.171875, 1e-4, 'centre pixel axial y');
        }
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('compacts a strided raster in pixel order, publishes overflow, and clears counts on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 5;
    const height = 3;
    const capacity = 3;
    const pixelCount = width * height;
    const camera = getSplatLookAtCamera({
      eye: [0, 0, 0],
      target: [0, 0, 1],
      up: [0, -1, 0],
      width,
      height,
      verticalFieldOfViewDegrees: 60,
      near: 0.1,
      far: 10
    });
    const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
    const depthWords = new Float32Array([NaN, Infinity, 2, NaN, 4, 5, 6, 7, 8, 9, 3, 9, -1, 9, 5]);
    const depth = fixture.view('float32', depthWords);
    const validity = fixture.view(
      'uint32',
      new Uint32Array([1, 1, 2, 0, 3, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1])
    );
    const normalWords = Float32Array.from({length: pixelCount * 3}, (_, index) => index - 16);
    const colorWords = Float32Array.from({length: pixelCount * 4}, (_, index) => index / 64);
    const normalFlags = Uint32Array.from({length: pixelCount}, (_, pixel) => (pixel === 2 ? 0 : 7));
    const colorFlags = Uint32Array.from({length: pixelCount}, (_, pixel) =>
      pixel === 4 || pixel === 12 ? 0 : 5
    );
    const inputNormalValidity = fixture.view('uint32', normalFlags);
    const inputColorValidity = fixture.view('uint32', colorFlags);
    const normalValidity = fixture.view('uint32', new Uint32Array(capacity).fill(POISON));
    const colorValidity = fixture.view('uint32', new Uint32Array(capacity).fill(POISON));
    const inputNormals = fixture.view('float32x3', normalWords);
    const inputColors = rgbaView(fixture, colorWords);
    const positions = fixture.view('float32x3', new Float32Array(capacity * 3).fill(NaN));
    const ids = fixture.view('uint32', new Uint32Array(capacity).fill(POISON));
    const normals = fixture.view('float32x3', new Float32Array(capacity * 3).fill(NaN));
    const colors = rgbaView(fixture, new Float32Array(capacity * 4).fill(NaN));
    const scalar = () => fixture.view('uint32', new Uint32Array([POISON]));
    const status = {
      invalidDepthCount: scalar(),
      count: scalar(),
      requiredCount: scalar(),
      overflow: scalar()
    };
    const readStatus = async () =>
      Promise.all(
        [status.invalidDepthCount, status.count, status.requiredCount, status.overflow].map(
          async ({buffer}) => (await readIntegers(buffer))[0]
        )
      );
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        compact: true,
        cameraKind: 'perspective',
        depthKind: 'z',
        cameraParameters: cameraParameters.view,
        width,
        height,
        stride: 2,
        depth: depth.view,
        validity: validity.view,
        normals: inputNormals.view,
        normalValidity: inputNormalValidity.view,
        colors: inputColors.view,
        colorValidity: inputColorValidity.view,
        output: {
          positions: positions.view,
          ids: ids.view,
          normals: normals.view,
          normalValidity: normalValidity.view,
          colors: colors.view,
          colorValidity: colorValidity.view,
          status: {
            invalidDepthCount: status.invalidDepthCount.view,
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view
          }
        }
      })
    );
    async function checkPrefix(expectedIds: number[], frameDepths: Float32Array) {
      expect(
        (await readIntegers(ids.buffer)).slice(0, expectedIds.length),
        'source pixel ids'
      ).toEqual(expectedIds);
      const scenePoints = expectedIds.flatMap(pixel =>
        unprojectSplatPositionOnCPU(
          camera,
          [(pixel % width) + 0.5, Math.floor(pixel / width) + 0.5],
          frameDepths[pixel]
        )
      );
      expectColumn(
        (await readFloats(positions.buffer)).slice(0, expectedIds.length * 3),
        scenePoints,
        'compact scene points',
        1e-5
      );
      const paddedIds = [...expectedIds, ...Array(capacity - expectedIds.length).fill(-1)];
      expect(await readIntegers(normalValidity.buffer)).toEqual(
        paddedIds.map(pixel => Number(Boolean(normalFlags[pixel])))
      );
      expect(await readIntegers(colorValidity.buffer)).toEqual(
        paddedIds.map(pixel => Number(Boolean(colorFlags[pixel])))
      );
      expectColumn(
        (await readFloats(normals.buffer)).slice(0, expectedIds.length * 3),
        expectedIds.flatMap(pixel =>
          normalFlags[pixel] ? [...normalWords.slice(pixel * 3, pixel * 3 + 3)] : [0, 0, 0]
        ),
        'compact scene normals'
      );
      expectColumn(
        (await readFloats(colors.buffer)).slice(0, expectedIds.length * 4),
        expectedIds.flatMap(pixel =>
          colorFlags[pixel] ? [...colorWords.slice(pixel * 4, pixel * 4 + 4)] : [0, 0, 0, 0]
        ),
        'compact RGBA'
      );
    }
    await fixture.run();
    // Sampled pixels are 0, 2, 4, 10, 12, 14. The unsampled Inf at 1 counts as bad depth.
    expect(await readStatus(), 'invalidDepthCount, count, requiredCount, overflow').toEqual([
      3, 3, 4, 1
    ]);
    await checkPrefix([2, 4, 10], depthWords);

    const replayDepths = depthWords.slice();
    replayDepths[0] = 6;
    replayDepths[12] = 7;
    replayDepths[14] = 0;
    depth.buffer.write(replayDepths);
    validity.buffer.write(new Uint32Array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]));
    await fixture.run();
    expect(
      await readStatus(),
      'replayed invalidDepthCount, count, requiredCount, overflow'
    ).toEqual([1, 2, 2, 0]);
    await checkPrefix([0, 12], replayDepths);
    expect((await readFloats(positions.buffer)).slice(6)).toEqual([NaN, NaN, NaN]);

    validity.buffer.write(new Uint32Array(pixelCount));
    await fixture.run();
    expect(await readStatus(), 'all masked clears every status word').toEqual([0, 0, 0, 0]);
    expect(await readFloats(positions.buffer)).toEqual(Array(3 * capacity).fill(NaN));
    expect(await readIntegers(normalValidity.buffer)).toEqual(Array(capacity).fill(0));
    expect(await readIntegers(colorValidity.buffer)).toEqual(Array(capacity).fill(0));
  } finally {
    fixture.destroy();
  }
});

const PIXEL_CENTRED_CAMERA: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  focalLength: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0.1,
  far: 10
};

type Fixture = ReturnType<typeof makeSpatialFixture>;

const CENTRED_ORTHOGRAPHIC: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: PIXEL_CENTRED_CAMERA.viewMatrix,
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: -1,
  far: 10
};

function scalar(fixture: Fixture) {
  return fixture.view('uint32', Uint32Array.of(POISON));
}

function addFrame(
  fixture: Fixture,
  camera: GPUSplatPerspectiveCamera | GPUSplatOrthographicCamera,
  width: number,
  height: number,
  centres: readonly number[],
  scaleValues: readonly number[],
  opacityValues: readonly number[]
) {
  const rowCount = opacityValues.length;
  const positions = fixture.view('float32x3', Float32Array.from(centres));
  const mask = fixture.view('uint32', new Uint32Array(rowCount).fill(1));
  const scene = {
    positions: positions.view,
    scales: fixture.view('float32x3', Float32Array.from(scaleValues)).view,
    rotations: rgbaView(fixture, Float32Array.from(opacityValues.flatMap(() => [1, 0, 0, 0]))).view,
    opacities: fixture.view('float32', Float32Array.from(opacityValues)).view,
    mask: mask.view
  };
  // These fixtures occupy one tile.
  const records = fixture.view(
    'float32',
    new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE)
  );
  const frame = new GPUSplatFrame({
    scene,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    width,
    height,
    output: {
      records: records.view,
      tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(rowCount)).view,
      status: {
        count: scalar(fixture).view,
        requiredCount: scalar(fixture).view,
        overflow: scalar(fixture).view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame, scene, positions, mask, records};
}

function addDepth(
  fixture: Fixture,
  {frame, scene}: ReturnType<typeof addFrame>,
  settings: Pick<
    ConstructorParameters<typeof GPUSplatDepth>[0],
    'id' | 'depthKind' | 'splatDepth' | 'maximumTileSplats'
  > = {}
) {
  const length = frame.port.width * frame.port.height;
  const depth = fixture.view('float32', new Float32Array(length).fill(NaN));
  const validity = fixture.view('uint32', new Uint32Array(length).fill(POISON));
  const loss = scalar(fixture);
  const {splatDepth, ...depthSettings} = settings;
  const props = {
    ...depthSettings,
    frame: frame.port,
    output: {
      expected: {depth: depth.view, validity: validity.view},
      status: {candidateOverflow: loss.view}
    }
  };
  const contributor = new GPUSplatDepth(
    splatDepth === 'ray-maximum' ? {...props, splatDepth, scene} : {...props, splatDepth}
  );
  const depthRaster = contributor.port.expected;
  fixture.graph.add(contributor);
  return {depthRaster, depth, validity, loss};
}

function makeFixedPoints(fixture: Fixture, length: number) {
  const positions = fixture.view('float32x3', new Float32Array(3 * length).fill(99));
  const validity = fixture.view('uint32', new Uint32Array(length).fill(POISON));
  const invalidDepthCount = scalar(fixture);
  const candidateOverflow = scalar(fixture);
  return {
    positions,
    validity,
    invalidDepthCount,
    candidateOverflow,
    output: {
      positions: positions.view,
      validity: validity.view,
      status: {invalidDepthCount: invalidDepthCount.view, candidateOverflow: candidateOverflow.view}
    }
  };
}

it.each([
  {route: 'typed', width: 2},
  {route: 'raw', width: 1}
])('propagates overflow and completeness from a real Depth product through the $route route', async ({
  route,
  width
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      CENTRED_ORTHOGRAPHIC,
      width,
      width,
      [0, 0, 2],
      [1, 1, 1],
      [0.75]
    );
    const {depthRaster, loss} = addDepth(fixture, source);
    const overflow = scalar(fixture);
    const complete = scalar(fixture);
    // The producer supplies the candidate flag. The enclosing observation supplies the
    // additional overflow and complete flags, independently of the Depth tile walk.
    const raw = {
      cameraKind: depthRaster.cameraKind,
      cameraParameters: depthRaster.cameraParameters,
      width,
      height: width,
      depthKind: depthRaster.depthKind,
      depth: depthRaster.depth,
      validity: depthRaster.validity,
      depthStatus: {...depthRaster.status, overflow: overflow.view, complete: complete.view}
    };
    const points = makeFixedPoints(fixture, width * width);
    if (route === 'typed') {
      fixture.graph.add(
        new GPUSplatDepthToPointCloud({
          depthRaster: {
            ...depthRaster,
            status: {...depthRaster.status, overflow: overflow.view, complete: complete.view}
          },
          output: points.output
        })
      );
    } else {
      fixture.graph.add(new GPUSplatDepthToPointCloud({...raw, output: points.output}));
    }
    const fusionLoss = scalar(fixture);
    const fusionComplete = scalar(fixture);
    const fusionCount = scalar(fixture);
    if (route === 'raw') {
      fixture.graph.add(
        new GPUSplatTSDFFusion({
          ...raw,
          grid: {origin: [-0.5, -0.5, 1.5], cellSize: 1, dimensions: [1, 1, 1]},
          truncation: 1,
          maximumWeight: 4,
          output: {
            distances: fixture.view('float32', Float32Array.of(1)).view,
            weights: fixture.view('float32', Float32Array.of(0)).view,
            status: {
              count: fusionCount.view,
              nonfiniteDepthCount: scalar(fixture).view,
              candidateOverflow: fusionLoss.view,
              invalidParameters: scalar(fixture).view,
              complete: fusionComplete.view
            }
          }
        })
      );
    }
    const expectedPositions = Array.from({length: width * width}, (_, pixel) => [
      pixel % width,
      Math.floor(pixel / width),
      2
    ]).flat();
    for (const [isComplete, didOverflow, expectedLoss] of [
      [0, 0, 1],
      [1, 1, 1],
      [1, 0, 0],
      [1, 1, 1]
    ]) {
      overflow.buffer.write(Uint32Array.of(didOverflow));
      complete.buffer.write(Uint32Array.of(isComplete));
      await fixture.run();
      expect(await readIntegers(loss.buffer), 'Depth producer loss').toEqual([0]);
      expect(await readIntegers(points.candidateOverflow.buffer), 'cloud loss').toEqual([
        expectedLoss
      ]);
      expect(await readIntegers(points.validity.buffer)).toEqual(Array(width * width).fill(1));
      expectColumn(await readFloats(points.positions.buffer), expectedPositions, 'retained points');
      if (route === 'raw') {
        expect(await readIntegers(fusionLoss.buffer), 'fusion capacity loss').toEqual([
          didOverflow
        ]);
        expect(await readIntegers(fusionComplete.buffer), 'fusion submission certificate').toEqual([
          1 - expectedLoss
        ]);
        expect(await readIntegers(fusionCount.buffer), 'voxels updated').toEqual([
          1 - expectedLoss
        ]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('propagates depth candidate loss on replay and writes adjacent status words in separate passes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      PIXEL_CENTRED_CAMERA,
      1,
      1,
      [0, 0, 2, 0, 0, 6],
      [1, 1, 1, 1, 1, 1],
      [0.5, 0.5]
    );
    const {depthRaster, loss: upstreamLoss} = addDepth(fixture, source, {maximumTileSplats: 1});
    const positions = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const ids = fixture.view('uint32', new Uint32Array([POISON]));
    const adjacentStatus = fixture.view('uint32', new Uint32Array([POISON, POISON]));
    const invalidDepthCount = fixture.graph.createDataView(adjacentStatus.view.buffer, {
      format: 'uint32',
      length: 1
    });
    const count = fixture.graph.createDataView(adjacentStatus.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const requiredCount = fixture.view('uint32', new Uint32Array([POISON]));
    const overflow = fixture.view('uint32', new Uint32Array([POISON]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([POISON]));
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        compact: true,
        depthRaster,
        output: {
          positions: positions.view,
          ids: ids.view,
          status: {
            invalidDepthCount,
            count,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            candidateOverflow: candidateOverflow.view
          }
        }
      })
    );
    for (const loss of [1, 0]) {
      source.mask.buffer.write(Uint32Array.of(1, loss));
      await fixture.run();
      expect(await readIntegers(upstreamLoss.buffer), 'Depth producer loss').toEqual([loss]);
      expectColumn(
        await readFloats(positions.buffer),
        [0, 0, 2],
        `scene point with candidate loss ${loss}`
      );
      expect(await readIntegers(ids.buffer), `pixel ID with candidate loss ${loss}`).toEqual([0]);
      expect(
        await readIntegers(adjacentStatus.buffer),
        'adjacent invalidDepthCount and count'
      ).toEqual([0, 1]);
      expect(await readIntegers(requiredCount.buffer), 'locally required count').toEqual([1]);
      expect(await readIntegers(overflow.buffer), 'cloud capacity overflow').toEqual([0]);
      expect(
        await readIntegers(candidateOverflow.buffer),
        'propagated depth candidate overflow'
      ).toEqual([loss]);
    }
  } finally {
    fixture.destroy();
  }
});

it('rotates camera normals by the inverse rotation and preserves scene normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // R maps (x, y, z) to (-y, x, z). Using R in place of R transpose flips
    // the sign of the expected camera-frame conversion in this case.
    const camera = fixture.view(
      'float32',
      getGPUSplatCameraParameterValues({
        ...PIXEL_CENTRED_CAMERA,
        viewMatrix: [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
      })
    );
    const depth = fixture.view('float32', new Float32Array([1]));
    const validity = fixture.view('uint32', new Uint32Array([1]));
    const inputNormals = fixture.view('float32x3', new Float32Array([1, 0, 0]));
    const cases = (['camera', 'scene'] as const).map(normalSpace => {
      const positions = fixture.view('float32x3', new Float32Array(3).fill(NaN));
      const normals = fixture.view('float32x3', new Float32Array(3).fill(NaN));
      const pointValidity = fixture.view('uint32', new Uint32Array([POISON]));
      const invalidDepthCount = fixture.view('uint32', new Uint32Array([POISON]));
      const candidateOverflow = fixture.view('uint32', new Uint32Array([POISON]));
      fixture.graph.add(
        new GPUSplatDepthToPointCloud({
          id: `unproject-${normalSpace}-normal`,
          cameraKind: 'perspective',
          depthKind: 'z',
          cameraParameters: camera.view,
          width: 1,
          height: 1,
          depth: depth.view,
          validity: validity.view,
          normals: inputNormals.view,
          normalSpace,
          output: {
            positions: positions.view,
            normals: normals.view,
            validity: pointValidity.view,
            status: {
              invalidDepthCount: invalidDepthCount.view,
              candidateOverflow: candidateOverflow.view
            }
          }
        })
      );
      return {normalSpace, normals, candidateOverflow};
    });
    await fixture.run();
    for (const {normalSpace, normals, candidateOverflow} of cases) {
      expectColumn(
        await readFloats(normals.buffer),
        normalSpace === 'camera' ? [0, -1, 0] : [1, 0, 0],
        `${normalSpace} normal, exact rotation`
      );
      expect(
        await readIntegers(candidateOverflow.buffer),
        'no upstream loss flag for standalone raster'
      ).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the preceding scan block total when scattering compact IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 17;
    const height = 16;
    const pixelCount = width * height;
    const selected = [0, 255, 256, 271];
    const mask = new Uint32Array(pixelCount);
    for (const pixel of selected) mask[pixel] = 1;
    const camera = fixture.view('float32', getGPUSplatCameraParameterValues(PIXEL_CENTRED_CAMERA));
    const depth = fixture.view('float32', new Float32Array(pixelCount).fill(1));
    const validity = fixture.view('uint32', mask);
    const ids = fixture.view('uint32', new Uint32Array(4).fill(POISON));
    const positions = fixture.view('float32x3', new Float32Array(12).fill(NaN));
    const scalar = () => fixture.view('uint32', new Uint32Array([POISON]));
    const count = scalar();
    const requiredCount = scalar();
    const overflow = scalar();
    const invalidDepthCount = scalar();
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        compact: true,
        cameraKind: 'perspective',
        depthKind: 'z',
        cameraParameters: camera.view,
        width,
        height,
        depth: depth.view,
        validity: validity.view,
        output: {
          positions: positions.view,
          ids: ids.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidDepthCount: invalidDepthCount.view
          }
        }
      })
    );
    for (const expected of [selected, selected.slice(2)]) {
      await fixture.run();
      // Missing scan offsets would let block two overwrite rows already written by block one.
      expect(
        (await readIntegers(ids.buffer)).slice(0, expected.length),
        'ordered compact source IDs'
      ).toEqual(expected);
      expect(await readIntegers(count.buffer), 'live compact count').toEqual([expected.length]);
      expect(
        await readIntegers(requiredCount.buffer),
        'unclamped count across scan blocks'
      ).toEqual([expected.length]);
      expect(await readIntegers(overflow.buffer), 'compact overflow').toEqual([0]);
      expect(await readIntegers(invalidDepthCount.buffer), 'invalid depth count').toEqual([0]);
      mask.fill(0, 0, 256);
      validity.buffer.write(mask);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects a real off-axis range product and reconstructs the matching z product', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = addFrame(fixture, PIXEL_CENTRED_CAMERA, 2, 1, [2, 0, 2], [1, 1, 1], [0.75]);
    const range = addDepth(fixture, scene, {id: 'range-depth', depthKind: 'range'});
    const axial = addDepth(fixture, scene, {id: 'axial-depth', depthKind: 'z'});
    const points = makeFixedPoints(fixture, 2);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          depthRaster: range.depthRaster,
          output: points.output
        })
    ).toThrow(/depthRaster.depthKind must be 'z'/);
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        depthRaster: axial.depthRaster,
        output: points.output
      })
    );
    await fixture.run();
    // The off-axis ray is (1, 0, 1). Its unit direction has z = 1/sqrt(2).
    expectClose((await readFloats(range.depth.buffer))[1], 2 * Math.SQRT2, 5e-7, 'off-axis range');
    expect((await readIntegers(range.validity.buffer))[1]).toBe(1);
    expectColumn(
      (await readFloats(points.positions.buffer)).slice(3),
      [2, 0, 2],
      'off-axis axial point',
      1e-6
    );
    expect((await readIntegers(points.validity.buffer))[1]).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('treats zero and negative perspective ray maxima as missing observations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {...PIXEL_CENTRED_CAMERA, principalPoint: [1.5, 0.5] as const};
    const scene = addFrame(fixture, camera, 1, 1, [1, 0, 1], [2, 2, 2], [1]);
    const depth = addDepth(fixture, scene, {splatDepth: 'ray-maximum'});
    const points = makeFixedPoints(fixture, 1);
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        depthRaster: depth.depthRaster,
        output: points.output
      })
    );
    for (const centreX of [1, 2]) {
      scene.positions.buffer.write(Float32Array.of(centreX, 0, 1));
      await fixture.run();
      expect(await readIntegers(depth.validity.buffer)).toEqual([1]);
      // Isotropic peak: dot((-1,0,1), centre) / 2, irrespective of the common scale.
      expectClose(
        (await readFloats(depth.depth.buffer))[0],
        (1 - centreX) / 2,
        1e-6,
        'signed ray maximum'
      );
      expect(await readIntegers(points.validity.buffer)).toEqual([0]);
      expect(await readFloats(points.positions.buffer)).toEqual([NaN, NaN, NaN]);
      expect(await readIntegers(points.invalidDepthCount.buffer)).toEqual([1]);
      expect(await readIntegers(points.candidateOverflow.buffer)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('round-trips the reviewed near-rigid camera through real Frame and Depth at the pixel edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...CENTRED_ORTHOGRAPHIC,
      viewMatrix: [Math.fround(1.00004), ...CENTRED_ORTHOGRAPHIC.viewMatrix.slice(1)],
      principalPoint: [-8191, 0.5] as const
    };
    const packed = getGPUSplatCameraParameterValues(camera);
    const scene = addFrame(fixture, camera, 1, 1, [8191.5, 0, 2], [1, 1, 1], [0.75]);
    const {depthRaster} = addDepth(fixture, scene);
    const points = makeFixedPoints(fixture, 1);
    fixture.graph.add(new GPUSplatDepthToPointCloud({depthRaster, output: points.output}));
    await fixture.run();
    expect(packed[0]).toBe(1);
    expect((await readFloats(scene.records.buffer))[0], 'frame pixel x').toBe(0.5);
    expect(await readIntegers(points.validity.buffer)).toEqual([1]);
    const point = await readFloats(points.positions.buffer);
    expectColumn(point, [8191.5, 0, 2], 'round-tripped scene point');
    expect(
      point[0] * packed[0] * packed[16] + packed[18],
      'forward projection of extracted point'
    ).toBe(0.5);
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
] as const)('keeps genuine origin neighbors and clears replay holes with compact=%s', async compact => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatOrthographicCamera = {
      ...CENTRED_ORTHOGRAPHIC,
      viewMatrix: [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      principalPoint: [1.5, 0.5],
      pixelSize: [0.25, 1]
    };
    const validity = fixture.view('uint32', Uint32Array.of(1, 0));
    const raw = {
      cameraKind: 'orthographic',
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      width: 2,
      height: 1,
      depthKind: 'z',
      depth: fixture.view('float32', Float32Array.of(0, 0)).view,
      validity: validity.view
    } as const;
    const points = makeFixedPoints(fixture, 2);
    const count = scalar(fixture);
    fixture.graph.add(
      new GPUSplatDepthToPointCloud(
        compact
          ? {
              ...raw,
              compact,
              output: {
                positions: points.positions.view,
                ids: fixture.view('uint32', Uint32Array.of(POISON, POISON)).view,
                status: {
                  ...points.output.status,
                  count: count.view,
                  requiredCount: scalar(fixture).view,
                  overflow: scalar(fixture).view
                }
              }
            }
          : {...raw, output: points.output}
      )
    );
    const indices = scalar(fixture);
    const counts = scalar(fixture);
    const squaredDistances = fixture.view('float32', Float32Array.of(NaN));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: points.positions.view,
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
    for (const keep of [0, 1, 0]) {
      validity.buffer.write(Uint32Array.of(1, keep));
      await fixture.run();
      const coordinates = await readFloats(points.positions.buffer);
      expectColumn(coordinates.slice(0, 3), [0.25, 0, 0], 'query point');
      if (keep) {
        expectColumn(coordinates.slice(3), [0, 0, 0], 'genuine origin point');
        expect(await readFloats(squaredDistances.buffer)).toEqual([0.0625]);
      } else {
        expect(coordinates.slice(3)).toEqual([NaN, NaN, NaN]);
      }
      expect(await readIntegers(counts.buffer)).toEqual([keep]);
      expect(await readIntegers(indices.buffer)).toEqual([keep ? 1 : POISON]);
      if (compact) expect(await readIntegers(count.buffer)).toEqual([1 + keep]);
      else expect(await readIntegers(points.validity.buffer)).toEqual([1, keep]);
    }
  } finally {
    fixture.destroy();
  }
});

it('gathers independent normal and colour validity and propagates each real producer loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {westEdge: -0.5, northEdge: 0.5, cellSize: 1, width: 1, height: 1},
      {topElevation: 8, bottomElevation: 0}
    );
    const source = addFrame(
      fixture,
      camera,
      1,
      1,
      [0, 0, 6, 0, 0, 3],
      [0.25, 1, 1, 1, 1, 0.25],
      [0.25, 0.75]
    );
    const depth = addDepth(fixture, source, {maximumTileSplats: 2});
    const noOverflow = fixture.view('uint32', Uint32Array.of(0));
    const complete = fixture.view('uint32', Uint32Array.of(1));
    const depthRaster = {
      ...depth.depthRaster,
      status: {...depth.depthRaster.status, overflow: noOverflow.view, complete: complete.view}
    };
    const sceneColors = rgbaView(fixture, Float32Array.of(1, 0, 0, 1, 0, 1, 0, 1));
    const cases = [false, true].map(compact => {
      const suffix = compact ? 'compact' : 'fixed';
      const inputNormals = fixture.view('float32x3', Float32Array.of(99, 99, 99));
      const inputNormalValidity = scalar(fixture);
      const normalLoss = scalar(fixture);
      const normalOverflow = fixture.view('uint32', Uint32Array.of(0));
      const normalProps = {
        id: `attribute-normals-${suffix}`,
        space: 'camera',
        output: {
          normals: inputNormals.view,
          validity: inputNormalValidity.view,
          status: {candidateOverflow: normalLoss.view}
        }
      } as const;
      fixture.graph.add(
        new GPUSplatNormals(
          compact
            ? {...normalProps, method: 'depth', depthRaster: depth.depthRaster}
            : {
                ...normalProps,
                method: 'covariance',
                frame: source.frame.port,
                scene: source.scene,
                maximumTileSplats: 1
              }
        )
      );

      const inputColors = rgbaView(fixture, Float32Array.of(99, 99, 99, 99));
      const inputColorValidity = scalar(fixture);
      const colorLoss = scalar(fixture);
      const colorOverflow = fixture.view('uint32', Uint32Array.of(0));
      fixture.graph.add(
        new GPUSplatOrthomosaic({
          id: `attribute-colors-${suffix}`,
          frame: source.frame.port,
          scene: {colors: sceneColors.view},
          maximumTileSplats: compact ? 1 : 2,
          minimumOpacity: compact ? 0.5 : 0.25,
          output: {
            colors: inputColors.view,
            validity: inputColorValidity.view,
            status: {candidateOverflow: colorLoss.view}
          }
        })
      );
      const normals = fixture.view('float32x3', Float32Array.of(99, 99, 99));
      const normalValidity = scalar(fixture);
      const colors = rgbaView(fixture, Float32Array.of(99, 99, 99, 99));
      const colorValidity = scalar(fixture);
      const points = makeFixedPoints(fixture, 1);
      const count = scalar(fixture);
      const props = {
        id: `attribute-cloud-${suffix}`,
        depthRaster,
        normals: inputNormals.view,
        normalSpace: 'camera',
        normalValidity: inputNormalValidity.view,
        normalStatus: {
          candidateOverflow: normalLoss.view,
          overflow: normalOverflow.view,
          complete: complete.view
        },
        colors: inputColors.view,
        colorValidity: inputColorValidity.view,
        colorStatus: {
          candidateOverflow: colorLoss.view,
          overflow: colorOverflow.view,
          complete: complete.view
        }
      } as const;
      const attributes = {
        normals: normals.view,
        normalValidity: normalValidity.view,
        colors: colors.view,
        colorValidity: colorValidity.view
      };
      fixture.graph.add(
        new GPUSplatDepthToPointCloud(
          compact
            ? {
                ...props,
                compact,
                output: {
                  ...attributes,
                  positions: points.positions.view,
                  ids: scalar(fixture).view,
                  status: {
                    ...points.output.status,
                    count: count.view,
                    requiredCount: scalar(fixture).view,
                    overflow: scalar(fixture).view
                  }
                }
              }
            : {...props, output: {...points.output, ...attributes}}
        )
      );

      return {
        compact,
        normals,
        normalValidity,
        normalLoss,
        normalOverflow,
        inputNormalValidity,
        colors,
        colorValidity,
        colorLoss,
        colorOverflow,
        inputColorValidity,
        points,
        pointPresence: compact ? count : points.validity
      };
    });

    for (const keep of [
      [1, 1],
      [1, 0],
      [0, 1],
      [0, 0]
    ]) {
      source.mask.buffer.write(Uint32Array.from(keep));
      await fixture.run();
      expect(await readIntegers(depth.loss.buffer), 'complete depth walk').toEqual([0]);
      const loss = Number(keep[0] && keep[1]);
      const pointPresent = Number(keep.some(Boolean));
      for (const result of cases) {
        // Each route has exactly one capped independent producer. The depth-derived normal
        // route has no neighbours at all, while the capped covariance route returns +x.
        expect(await readIntegers(result.normalLoss.buffer)).toEqual([result.compact ? 0 : loss]);
        expect(await readIntegers(result.colorLoss.buffer)).toEqual([result.compact ? loss : 0]);
        expect(await readIntegers(result.points.candidateOverflow.buffer)).toEqual([loss]);
        expect(await readIntegers(result.pointPresence.buffer)).toEqual([pointPresent]);

        const expectedNormalValidity = result.compact ? 0 : pointPresent;
        const expectedColorValidity = result.compact ? Number(!keep[0] && keep[1]) : pointPresent;
        expect(await readIntegers(result.inputNormalValidity.buffer)).toEqual([
          expectedNormalValidity
        ]);
        expect(await readIntegers(result.normalValidity.buffer)).toEqual([expectedNormalValidity]);
        expect(await readIntegers(result.inputColorValidity.buffer)).toEqual([
          expectedColorValidity
        ]);
        expect(await readIntegers(result.colorValidity.buffer)).toEqual([expectedColorValidity]);
        expectColumn(
          await readFloats(result.normals.buffer),
          expectedNormalValidity ? (keep[0] ? [1, 0, 0] : [0, 0, 1]) : [0, 0, 0],
          'gathered scene normal',
          1e-6
        );
        const expectedColor = !expectedColorValidity
          ? [0, 0, 0, 0]
          : loss
            ? [4 / 13, 9 / 13, 0, 13 / 16]
            : keep[0]
              ? [1, 0, 0, 0.25]
              : [0, 1, 0, 0.75];
        expectColumn(await readFloats(result.colors.buffer), expectedColor, 'gathered RGBA', 1e-6);
        if (!pointPresent) {
          expect(await readFloats(result.points.positions.buffer)).toEqual([NaN, NaN, NaN]);
        }
      }
    }
    source.mask.buffer.write(Uint32Array.of(1, 0));
    for (const field of ['normalOverflow', 'colorOverflow'] as const) {
      for (const value of [1, 0]) {
        for (const result of cases) result[field].buffer.write(Uint32Array.of(value));
        await fixture.run();
        for (const result of cases) {
          expect(await readIntegers(result.normalLoss.buffer)).toEqual([0]);
          expect(await readIntegers(result.colorLoss.buffer)).toEqual([0]);
          expect(await readIntegers(result.points.candidateOverflow.buffer), field).toEqual([
            value
          ]);
          expect(await readIntegers(result.pointPresence.buffer)).toEqual([1]);
        }
      }
    }
  } finally {
    fixture.destroy();
  }
});
