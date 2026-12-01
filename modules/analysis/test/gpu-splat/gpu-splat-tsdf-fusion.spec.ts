// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatTSDFFusionParameterValues,
  getSplatLookAtCamera,
  getSplatNadirCamera,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatToMesh,
  GPUSplatTSDFFusion,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatCamera,
  type GPUSplatFramePort,
  type GPUSplatOrthographicCamera,
  type GPUSplatPerspectiveCamera,
  type GPUSplatTSDFFusionProps,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-tsdf-fusion-oracle.json';
import {unprojectSplatPositionOnCPU} from './reference/splat-reference';

// Absolute float32 tolerance for normalized distances and the small integer/fractional weights.
const ABSOLUTE_TOLERANCE = 2e-6;

async function expectVoxels(
  buffer: Buffer,
  expected: readonly number[],
  field: string,
  offset = 0
) {
  const actual = await readFloats(buffer, offset);
  expect(actual, field).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    const message = `${field} voxel ${index}: got ${value}, expected ${expected[index]}`;
    expect(Number.isFinite(value), message).toBe(true);
    expect(Math.abs(value - expected[index]), message).toBeLessThanOrEqual(ABSOLUTE_TOLERANCE);
  }
}

function makeOutputs(fixture: ReturnType<typeof makeSpatialFixture>, cells: number) {
  const distanceOffset = 12;
  const distances = fixture.view('float32', new Float32Array(cells).fill(NaN), distanceOffset);
  const weights = fixture.view('float32', new Float32Array(cells).fill(-777));
  const count = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const nonfiniteDepthCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const invalidParameters = fixture.view('uint32', new Uint32Array([0xffffffff]), 8);
  const complete = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const output = {
    distances: distances.view,
    weights: weights.view,
    status: {
      count: count.view,
      nonfiniteDepthCount: nonfiniteDepthCount.view,
      candidateOverflow: candidateOverflow.view,
      invalidParameters: invalidParameters.view,
      complete: complete.view
    }
  };
  return {
    distances,
    distanceOffset,
    weights,
    count,
    nonfiniteDepthCount,
    candidateOverflow,
    invalidParameters,
    complete,
    output
  };
}

it('integrates a nadir plane at voxel centres and resets the whole field and status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPUSplatVoxelGrid = {origin: [0, 0, -1], dimensions: [2, 2, 7], cellSize: 1};
    const camera = getSplatNadirCamera(
      {westEdge: 0, northEdge: 2, cellSize: 1, width: 2, height: 2},
      {topElevation: 6, bottomElevation: -2}
    );
    const measuredDepth = 3.5;
    const depth = fixture.view('float32', new Float32Array(4).fill(measuredDepth), 4);
    const validity = fixture.view('uint32', new Uint32Array(4).fill(3));
    const targets = makeOutputs(fixture, 28);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        width: 2,
        height: 2,
        depth: depth.view,
        validity: validity.view,
        camera,
        grid,
        truncation: 2,
        maximumWeight: 10,
        reset: true,
        output: targets.output
      })
    );
    await fixture.run();
    // The float64 camera reference puts the surface at 6 - 3.5 = 2.5. At layer k,
    // z = k - 0.5, so sdf = k - 3. Sampling corners, using the opposite sign or
    // clamping and integrating the whole back half gives different fields and counts.
    expect(unprojectSplatPositionOnCPU(camera, [0.5, 0.5], measuredDepth)[2]).toBe(2.5);
    const expected = [1, -1, -0.5, 0, 0.5, 1, 1].flatMap(value => Array(4).fill(value));
    await expectVoxels(
      targets.distances.buffer,
      expected,
      'nadir distance',
      targets.distanceOffset
    );
    await expectVoxels(
      targets.weights.buffer,
      [0, 1, 1, 1, 1, 1, 1].flatMap(value => Array(4).fill(value)),
      'nadir weight'
    );
    expect(await readIntegers(targets.count.buffer), 'nadir update count').toEqual([24]);
    expect(
      await readIntegers(targets.nonfiniteDepthCount.buffer),
      'nadir invalid depth count'
    ).toEqual([0]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([1]);

    depth.buffer.write(new Float32Array([NaN, NaN, Infinity, 3.5]), 4);
    validity.buffer.write(new Uint32Array([2, 0, 1, 0]));
    await fixture.run();
    await expectVoxels(
      targets.distances.buffer,
      Array(28).fill(1),
      'reset distances',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, Array(28).fill(0), 'reset weights');
    expect(await readIntegers(targets.count.buffer), 'replay update count').toEqual([0]);
    expect(
      await readIntegers(targets.nonfiniteDepthCount.buffer),
      'two invalid pixels sampled by seven layers'
    ).toEqual([14]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);

    validity.buffer.write(new Uint32Array(4));
    await fixture.run();
    expect(
      await readIntegers(targets.nonfiniteDepthCount.buffer),
      'all invalid depths masked on replay'
    ).toEqual([0]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('fuses perspective views with weights 1 and 3 and applies the cap after averaging', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPUSplatVoxelGrid = {origin: [-0.5, -0.5, 1], dimensions: [1, 1, 4], cellSize: 1};
    const makeCamera = (eyeHeight: number) =>
      getSplatLookAtCamera({
        eye: [0, 0, eyeHeight],
        target: [0, 0, eyeHeight + 1],
        up: [0, -1, 0],
        verticalFieldOfViewDegrees: 60,
        width: 1,
        height: 1,
        near: 0.25,
        far: 4
      });
    const settings = {camera: makeCamera(0), truncation: 2, maximumWeight: 3};
    const cameraParameters = fixture.view(
      'float32',
      getGPUSplatCameraParameterValues(settings.camera),
      4
    );
    const depth = fixture.view('float32', new Float32Array([2.5]));
    const validity = fixture.view('uint32', new Uint32Array([1]));
    const pixelWeights = fixture.view('float32', new Float32Array([1]));
    const parameters = fixture.view(
      'float32',
      getGPUSplatTSDFFusionParameterValues(settings, grid)
    );
    const targets = makeOutputs(fixture, 4);
    // Seed an unobserved volume. The GPU reset is exercised by the neighboring cases.
    targets.weights.buffer.write(new Float32Array(4));
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        truncation: settings.truncation,
        maximumWeight: settings.maximumWeight,
        cameraKind: 'perspective',
        cameraParameters: cameraParameters.view,
        width: 1,
        height: 1,
        grid,
        depth: depth.view,
        validity: validity.view,
        pixelWeights: pixelWeights.view,
        parameters: parameters.view,
        output: targets.output
      })
    );

    await fixture.run();
    // The optical axis sees z = 1.5, 2.5, 3.5 and 4.5, depth 2.5, and truncation 2.
    const first = [0.5, 0, -0.5, -1];
    await expectVoxels(
      targets.distances.buffer,
      first,
      'first-view distance',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, [1, 1, 1, 1], 'first-view weight');
    expect(await readIntegers(targets.count.buffer), 'first-view update count').toEqual([4]);
    expect(
      await readIntegers(targets.nonfiniteDepthCount.buffer),
      'first-view invalid count'
    ).toEqual([0]);

    const nextCamera = makeCamera(0.5);
    cameraParameters.buffer.write(getGPUSplatCameraParameterValues(nextCamera), 4);
    pixelWeights.buffer.write(new Float32Array([3]));
    await fixture.run();
    // Moving the camera +0.5 moves the plane to scene z=3, so each sample gains 0.25.
    // Capping the denominator to 3 or using an unweighted mean fails this assertion.
    const second = [0.6875, 0.1875, -0.3125, -0.8125];
    await expectVoxels(
      targets.distances.buffer,
      second,
      'weighted replay distance',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, [3, 3, 3, 3], 'saturated weight');
    expect(await readIntegers(targets.count.buffer), 'weighted replay update count').toEqual([4]);

    depth.buffer.write(new Float32Array([2]));
    await fixture.run();
    const third = [0.59375, 0.09375, -0.40625, -0.90625];
    await expectVoxels(
      targets.distances.buffer,
      third,
      'saturated replay distance',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, [3, 3, 3, 3], 'still-saturated weight');

    const outsideCamera = {...nextCamera, principalPoint: [1, 0.5] as const};
    cameraParameters.buffer.write(getGPUSplatCameraParameterValues(outsideCamera), 4);
    await fixture.run();
    await expectVoxels(
      targets.distances.buffer,
      third,
      'outside-image distance',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, [3, 3, 3, 3], 'outside-image weight');
    expect(await readIntegers(targets.count.buffer), 'right edge is outside').toEqual([0]);
    expect(
      await readIntegers(targets.nonfiniteDepthCount.buffer),
      'outside-image invalid count'
    ).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('orders two camera instances on the same volume and matches a float64 nonuniform scene oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 4;
    const height = 3;
    const grid: GPUSplatVoxelGrid = {origin: [-2, -1.5, 1], dimensions: [4, 3, 4], cellSize: 1};
    const nadir = getSplatNadirCamera(
      {westEdge: -2, northEdge: 1.5, cellSize: 1, width, height},
      {topElevation: 6, bottomElevation: 0}
    );
    const perspective: GPUSplatPerspectiveCamera = {
      kind: 'perspective',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.25, 0, -0.75, 1],
      focalLength: [2.5, 2],
      principalPoint: [2, 1.5],
      near: 0.25,
      far: 20
    };
    const targets = makeOutputs(fixture, 48);
    const secondCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const secondNonfiniteDepthCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const floatRaster = (values: readonly (number | null)[]) =>
      fixture.view(
        'float32',
        Float32Array.from(values, value => value ?? NaN)
      ).view;
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        id: 'tsdf-oracle-nadir',
        width,
        height,
        grid,
        camera: nadir,
        truncation: oracle.nadir.truncation,
        maximumWeight: oracle.nadir.maximumWeight,
        depth: floatRaster(oracle.nadir.depth),
        validity: fixture.view('uint32', Uint32Array.from(oracle.nadir.validity)).view,
        reset: true,
        output: targets.output
      })
    );
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        id: 'tsdf-oracle-perspective',
        width,
        height,
        grid,
        camera: perspective,
        truncation: oracle.perspective.truncation,
        maximumWeight: oracle.perspective.maximumWeight,
        depth: floatRaster(oracle.perspective.depth),
        validity: fixture.view('uint32', Uint32Array.from(oracle.perspective.validity)).view,
        pixelWeights: floatRaster(oracle.perspective.pixelWeights),
        output: {
          ...targets.output,
          status: {
            count: secondCount.view,
            nonfiniteDepthCount: secondNonfiniteDepthCount.view,
            candidateOverflow: fixture.view('uint32', new Uint32Array([0xffffffff])).view,
            invalidParameters: fixture.view('uint32', new Uint32Array([0xffffffff])).view,
            complete: fixture.view('uint32', new Uint32Array([0xffffffff])).view
          }
        }
      })
    );
    await fixture.run();
    await expectVoxels(
      targets.distances.buffer,
      oracle.distances,
      'ordered distance oracle',
      targets.distanceOffset
    );
    await expectVoxels(targets.weights.buffer, oracle.weights, 'ordered weight oracle');
    expect(await readIntegers(targets.count.buffer), 'nadir update count').toEqual([
      oracle.nadirStatus.count
    ]);
    expect(await readIntegers(targets.nonfiniteDepthCount.buffer), 'nadir invalid count').toEqual([
      oracle.nadirStatus.invalidCount
    ]);
    expect(await readIntegers(secondCount.buffer), 'perspective update count').toEqual([
      oracle.perspectiveStatus.count
    ]);
    expect(
      await readIntegers(secondNonfiniteDepthCount.buffer),
      'perspective invalid count'
    ).toEqual([oracle.perspectiveStatus.invalidCount]);
  } finally {
    fixture.destroy();
  }
});

function addRowFusion(
  fixture: ReturnType<typeof makeSpatialFixture>,
  {
    depths,
    pixelWeights,
    ...props
  }: Pick<GPUSplatTSDFFusionProps, 'id' | 'grid' | 'truncation' | 'maximumWeight' | 'reset'> & {
    camera: GPUSplatCamera;
    depths: readonly number[];
    pixelWeights?: readonly number[];
  }
) {
  const voxelCount = props.grid.dimensions.reduce((total, size) => total * size, 1);
  const targets = makeOutputs(fixture, voxelCount);
  const parameters = fixture.view(
    'float32',
    getGPUSplatTSDFFusionParameterValues(props, props.grid)
  );
  const depth = fixture.view('float32', Float32Array.from(depths));
  fixture.graph.add(
    new GPUSplatTSDFFusion({
      depthKind: 'z',
      ...props,
      width: depths.length,
      height: 1,
      depth: depth.view,
      validity: fixture.view('uint32', new Uint32Array(depths.length).fill(1)).view,
      pixelWeights: pixelWeights
        ? fixture.view('float32', Float32Array.from(pixelWeights)).view
        : undefined,
      parameters: parameters.view,
      output: targets.output
    })
  );
  return {...targets, parameters, depth};
}

it('preserves the inclusive nadir truncation boundary a kilometre below the camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPUSplatVoxelGrid = {origin: [0, 0, -0.4], cellSize: 0.4, dimensions: [1, 1, 1]};
    const camera = getSplatNadirCamera(
      {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1},
      {topElevation: 1000, bottomElevation: -2}
    );
    const settings = {camera, truncation: 0.2, maximumWeight: 4};
    const targets = addRowFusion(fixture, {...settings, grid, depths: [1000], reset: true});

    await fixture.run();
    // Depth 1000 observes scene z = 0. The packed voxel lies one truncation below it.
    // Subtracting a rounded camera-space centre gives -0.200012207, outside the band.
    await expectVoxels(
      targets.distances.buffer,
      [-1],
      'inclusive boundary distance',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'inclusive boundary weight').toEqual([1]);
    expect(await readIntegers(targets.count.buffer), 'inclusive boundary count').toEqual([1]);

    const truncation = 0.20001;
    targets.parameters.buffer.write(
      getGPUSplatTSDFFusionParameterValues({...settings, truncation}, grid)
    );
    await fixture.run();
    const centreResidual = -Math.fround(0.4) / 2;
    await expectVoxels(
      targets.distances.buffer,
      [centreResidual / Math.fround(truncation)],
      'strictly inside boundary distance',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'strictly inside boundary weight').toEqual([
      1
    ]);
    expect(await readIntegers(targets.count.buffer), 'strictly inside boundary count').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

const IDENTITY_VIEW = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

it('resolves an exact perspective pixel tie and excludes the half-open right edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatPerspectiveCamera = {
      kind: 'perspective',
      viewMatrix: IDENTITY_VIEW,
      focalLength: [41, 1],
      principalPoint: [0, 0.5],
      near: 1,
      far: 100
    };
    const grid: GPUSplatVoxelGrid = {origin: [0.5, -0.5, 40.5], cellSize: 1, dimensions: [1, 1, 1]};
    const shared = {camera, grid, truncation: 1, maximumWeight: 4, reset: true};
    const interior = addRowFusion(fixture, {...shared, id: 'interior-edge', depths: [40, 42]});
    const edge = addRowFusion(fixture, {...shared, id: 'right-edge', depths: [40]});
    const {records} = addRenderFrame(fixture, camera, 2, 1, [[1, 0, 41]], [1]);

    await fixture.run();
    // Exactly 41 * 1 / 41 = 1. Dividing before multiplying rounds below the edge,
    // selects depth 40 instead of 42 on the wide image, and updates the narrow image.
    expect((await readFloats(records.buffer))[0], 'Frame projects to x=1').toBe(1);
    await expectVoxels(
      interior.distances.buffer,
      [1],
      'higher-index pixel distance',
      interior.distanceOffset
    );
    expect(await readFloats(interior.weights.buffer), 'higher-index pixel weight').toEqual([1]);
    expect(await readIntegers(interior.count.buffer), 'higher-index pixel count').toEqual([1]);
    await expectVoxels(edge.distances.buffer, [1], 'outside pixel distance', edge.distanceOffset);
    expect(await readFloats(edge.weights.buffer), 'outside pixel weight').toEqual([0]);
    expect(await readIntegers(edge.count.buffer), 'outside pixel count').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves both fine-grid voxel centres when the camera shares the grid origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cellSize = 2 ** -10;
    const grid: GPUSplatVoxelGrid = {origin: [8192, 0, 0], cellSize, dimensions: [2, 1, 1]};
    const camera = getSplatNadirCamera(
      {westEdge: 8192, northEdge: cellSize, cellSize, width: 2, height: 1},
      {topElevation: 1, bottomElevation: -1}
    );
    const targets = addRowFusion(fixture, {
      grid,
      camera,
      truncation: 1,
      maximumWeight: 4,
      reset: true,
      depths: [1, 1]
    });

    await fixture.run();
    // The exact columns are 0.5 and 1.5. Rounding scene x before subtracting 8192
    // gives columns 0 and 2, dropping the second voxel.
    await expectVoxels(
      targets.distances.buffer,
      [cellSize / 2, cellSize / 2],
      'fine-grid distances',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'both fine-grid voxel weights').toEqual([
      1, 1
    ]);
    expect(await readIntegers(targets.count.buffer), 'both fine-grid voxel updates').toEqual([2]);

    // Replay with distinct depths to show that each voxel samples its own column.
    targets.depth.buffer.write(new Float32Array([1, 1.25]));
    await fixture.run();
    await expectVoxels(
      targets.distances.buffer,
      [cellSize / 2, 0.25 + cellSize / 2],
      'fine-grid distances from distinct columns',
      targets.distanceOffset
    );
    expect(await readIntegers(targets.count.buffer), 'both fine-grid replay updates').toEqual([2]);
  } finally {
    fixture.destroy();
  }
});

it('applies the column-major camera rotation and replays with a changed truncation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [1.5, 0.5],
      near: 0,
      far: 4
    };
    const grid: GPUSplatVoxelGrid = {
      origin: [-0.25, 0.75, 1.75],
      cellSize: 0.5,
      dimensions: [1, 1, 1]
    };
    const settings = {camera, truncation: 1, maximumWeight: 4};
    const targets = addRowFusion(fixture, {...settings, grid, depths: [1, 2, 3], reset: true});

    await fixture.run();
    // (0, 1, 2) -> (-1, 0, 2) -> pixel (0.5, 0.5). Transposing the rotation hits
    // column 2, changing the distance from -1 to +1.
    await expectVoxels(
      targets.distances.buffer,
      [-1],
      'rotated camera distance',
      targets.distanceOffset
    );
    expect(await readIntegers(targets.count.buffer), 'rotated camera update').toEqual([1]);

    targets.parameters.buffer.write(
      getGPUSplatTSDFFusionParameterValues({...settings, truncation: 2}, grid)
    );
    await fixture.run();
    await expectVoxels(
      targets.distances.buffer,
      [-0.5],
      'rotated camera replay distance',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'rotated camera replay weight').toEqual([1]);
    expect(await readIntegers(targets.count.buffer), 'rotated camera replay update').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses the rounded accumulated weight when it lies one float32 step below the cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: IDENTITY_VIEW,
      pixelSize: [1, 1],
      principalPoint: [0.5, 0.5],
      near: 0,
      far: 4
    };
    const grid: GPUSplatVoxelGrid = {origin: [-0.5, -0.5, 1.5], cellSize: 1, dimensions: [1, 1, 1]};
    const previousWeight = Math.fround(0.04);
    const observationWeight = Math.fround(0.01);
    const maximumWeight = Math.fround(0.05);
    const targets = addRowFusion(fixture, {
      grid,
      camera,
      truncation: 1,
      maximumWeight,
      depths: [2],
      pixelWeights: [observationWeight]
    });
    targets.distances.buffer.write(new Float32Array([0]), targets.distanceOffset);
    targets.weights.buffer.write(new Float32Array([previousWeight]));

    await fixture.run();
    const expectedWeight = Math.fround(previousWeight + observationWeight);
    expect(expectedWeight).toBeLessThan(maximumWeight);
    expect(
      await readFloats(targets.weights.buffer),
      'round the sum before applying the cap'
    ).toEqual([expectedWeight]);
    await expectVoxels(
      targets.distances.buffer,
      [0],
      'zero-residual distance',
      targets.distanceOffset
    );
    expect(await readIntegers(targets.count.buffer), 'weight update count').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

type Fixture = ReturnType<typeof makeSpatialFixture>;

function addRenderFrame(
  fixture: Fixture,
  camera: GPUSplatCamera,
  width: number,
  height: number,
  positions: readonly (readonly [number, number, number])[],
  opacities: readonly number[],
  scale = 2
) {
  const rowCount = positions.length;
  const rotations = fixture.view(
    'float32',
    Float32Array.from(positions.flatMap(() => [1, 0, 0, 0]))
  );
  const mask = fixture.view('uint32', new Uint32Array(rowCount).fill(1));
  const scene = {
    positions: fixture.view('float32x3', Float32Array.from(positions.flat())).view,
    scales: fixture.view('float32x3', new Float32Array(3 * rowCount).fill(scale)).view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: fixture.view('float32', Float32Array.from(opacities)).view,
    mask: mask.view
  };
  // Every seam fixture here fits in one 8x8 tile.
  const records = fixture.view(
    'float32',
    new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE)
  );
  const frame = new GPUSplatFrame({
    scene,
    width,
    height,
    tileSize: 8,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera), 4).view,
    output: {
      records: records.view,
      tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(rowCount)).view,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1)).view,
        invalidCount: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame: frame.port, records, scene, mask};
}

function addRenderedDepth(
  fixture: Fixture,
  frame: GPUSplatFramePort,
  options: {
    id?: string;
    product?: 'expected' | 'maximumWeight';
    rayMaximumScene?: ReturnType<typeof addRenderFrame>['scene'];
    maximumTileSplats?: number;
    depthKind?: 'z' | 'range';
    includeInvalidCount?: boolean;
  } = {}
) {
  const {product = 'maximumWeight', rayMaximumScene, includeInvalidCount, ...props} = options;
  const count = frame.width * frame.height;
  const depth = fixture.view('float32', new Float32Array(count).fill(NaN));
  const validity = fixture.view('uint32', new Uint32Array(count).fill(0xffffffff));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const invalidCount = includeInvalidCount
    ? fixture.view('uint32', new Uint32Array([0xffffffff]))
    : undefined;
  const depthProduct = {depth: depth.view, validity: validity.view};
  const producer = new GPUSplatDepth({
    ...props,
    ...(rayMaximumScene
      ? {splatDepth: 'ray-maximum' as const, scene: rayMaximumScene}
      : {splatDepth: 'center' as const}),
    frame,
    output: {
      ...(product === 'expected' ? {expected: depthProduct} : {maximumWeight: depthProduct}),
      status: {
        candidateOverflow: candidateOverflow.view,
        ...(invalidCount ? {invalidCount: invalidCount.view} : {})
      }
    }
  });
  fixture.graph.add(producer);
  const raster = producer.port[product];
  if (!raster) throw new Error(`Missing depth product ${product}`);
  return {depth, validity, candidateOverflow, invalidCount, raster};
}

const ORTHOGRAPHIC_CAMERA: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: IDENTITY_VIEW,
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: -4,
  far: 4
};
const PERSPECTIVE_CAMERA: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  viewMatrix: IDENTITY_VIEW,
  focalLength: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0.1,
  far: 10
};

it('skips a valid but truncated GPUSplatDepth pixel and resumes fusion when the overflow clears', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, mask} = addRenderFrame(
      fixture,
      ORTHOGRAPHIC_CAMERA,
      1,
      1,
      [
        [0, 0, 1],
        [0, 0, 3]
      ],
      [0.25, 0.75]
    );
    const depth = addRenderedDepth(fixture, frame, {maximumTileSplats: 1});
    const targets = makeOutputs(fixture, 1);
    targets.distances.buffer.write(new Float32Array([0.25]), targets.distanceOffset);
    targets.weights.buffer.write(new Float32Array([2]));
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthRaster: depth.raster,
        grid: {origin: [-0.5, -0.5, 1.5], cellSize: 1, dimensions: [1, 1, 1]},
        truncation: 1,
        maximumWeight: 4,
        pixelWeights: fixture.view('float32', new Float32Array([1])).view,
        output: targets.output
      })
    );

    await fixture.run();
    // The uncapped weights would be 0.25 and 0.5625. The capped walk reports the
    // nearer splat's depth, even though it is a valid pixel and its signed distance is -1.
    expect(await readFloats(depth.depth.buffer), 'truncated depth').toEqual([1]);
    expect(await readIntegers(depth.validity.buffer), 'truncated depth retains validity').toEqual([
      1
    ]);
    expect(await readIntegers(depth.candidateOverflow.buffer, 4), 'depth overflow').toEqual([1]);
    expect(await readIntegers(targets.candidateOverflow.buffer, 4), 'fusion loss').toEqual([1]);
    expect(await readIntegers(targets.invalidParameters.buffer, 8)).toEqual([0]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);
    await expectVoxels(
      targets.distances.buffer,
      [0.25],
      'preserved distance',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'preserved weight').toEqual([2]);
    expect(await readIntegers(targets.count.buffer), 'skipped update count').toEqual([0]);
    expect(await readIntegers(targets.nonfiniteDepthCount.buffer), 'skipped depth count').toEqual([
      0
    ]);

    mask.buffer.write(new Uint32Array([0, 1]));
    await fixture.run();
    expect(await readFloats(depth.depth.buffer), 'complete depth').toEqual([3]);
    expect(await readIntegers(depth.candidateOverflow.buffer, 4), 'depth overflow clears').toEqual([
      0
    ]);
    expect(await readIntegers(targets.candidateOverflow.buffer, 4), 'fusion loss clears').toEqual([
      0
    ]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([1]);
    await expectVoxels(
      targets.distances.buffer,
      [0.5],
      'complete view fuses +1',
      targets.distanceOffset
    );
    expect(await readFloats(targets.weights.buffer), 'weight after complete view').toEqual([3]);
    expect(await readIntegers(targets.count.buffer), 'complete view update count').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('rejects truncated Coverage weights independently of complete Depth and resumes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, mask} = addRenderFrame(
      fixture,
      ORTHOGRAPHIC_CAMERA,
      1,
      1,
      [
        [0, 0, 1],
        [0, 0, 3]
      ],
      [0.5, 0.5]
    );
    const depth = addRenderedDepth(fixture, frame, {maximumTileSplats: 2});
    const candidates = [1, 2].map(maximumTileSplats => {
      const opacity = fixture.view('float32', new Float32Array([NaN]));
      const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
      const output = {opacity: opacity.view, status: {candidateOverflow: candidateOverflow.view}};
      const coverage = new GPUSplatCoverage({
        id: `coverage-${maximumTileSplats}`,
        frame,
        maximumTileSplats,
        output
      });
      fixture.graph.add(coverage);
      const targets = makeOutputs(fixture, 1);
      targets.distances.buffer.write(new Float32Array([1]), targets.distanceOffset);
      targets.weights.buffer.write(new Float32Array([1]));
      fixture.graph.add(
        new GPUSplatTSDFFusion({
          id: `coverage-fusion-${maximumTileSplats}`,
          depthRaster: depth.raster,
          pixelWeights: output.opacity,
          weightStatus: coverage.status,
          grid: {origin: [-0.5, -0.5, 1.5], cellSize: 1, dimensions: [1, 1, 1]},
          truncation: 1,
          maximumWeight: 4,
          output: targets.output
        })
      );
      return {opacity, candidateOverflow, targets};
    });
    const [capped, full] = candidates;

    await fixture.run();
    expect(await readFloats(depth.depth.buffer), 'front depth').toEqual([1]);
    expect(await readIntegers(depth.candidateOverflow.buffer, 4), 'Depth is complete').toEqual([0]);
    expect(await readFloats(capped.opacity.buffer), 'capped opacity').toEqual([0.5]);
    expect(await readFloats(full.opacity.buffer), 'complete opacity').toEqual([0.75]);
    expect(
      await readIntegers(capped.candidateOverflow.buffer),
      'only capped Coverage loses a row'
    ).toEqual([1]);
    expect(await readIntegers(full.candidateOverflow.buffer)).toEqual([0]);
    expect(await readIntegers(capped.targets.candidateOverflow.buffer, 4)).toEqual([1]);
    expect(await readIntegers(full.targets.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(capped.targets.count.buffer)).toEqual([0]);
    expect(await readIntegers(full.targets.count.buffer)).toEqual([1]);
    expect(await readFloats(capped.targets.weights.buffer)).toEqual([1]);
    expect(await readFloats(full.targets.weights.buffer)).toEqual([1.75]);
    // For the complete weight, (1 - 0.75) / (1 + 0.75) = 1/7. Integrating the
    // incomplete weight would give 1/3, whereas the gate must retain the seeded 1.
    await expectVoxels(
      capped.targets.distances.buffer,
      [1],
      'gated confidence',
      capped.targets.distanceOffset
    );
    await expectVoxels(
      full.targets.distances.buffer,
      [1 / 7],
      'complete confidence',
      full.targets.distanceOffset
    );

    mask.buffer.write(new Uint32Array([1, 0]));
    await fixture.run();
    expect(
      await readIntegers(capped.targets.candidateOverflow.buffer, 4),
      'weight loss clears'
    ).toEqual([0]);
    expect(await readIntegers(capped.targets.count.buffer), 'fusion resumes').toEqual([1]);
    expect(await readFloats(capped.targets.weights.buffer), 'replay weight').toEqual([1.5]);
    await expectVoxels(
      capped.targets.distances.buffer,
      [1 / 3],
      'complete replay',
      capped.targets.distanceOffset
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'negative perspective peak',
    camera: PERSPECTIVE_CAMERA,
    position: [-2, 0, 1],
    opacity: 0.9,
    width: 2,
    pixel: 1,
    origin: [0, -0.5, 0],
    depth: -0.5,
    product: 'maximumWeight'
  },
  {
    name: 'zero perspective peak',
    camera: {...PERSPECTIVE_CAMERA, principalPoint: [1.5, 0.5]},
    position: [1, 0, 1],
    opacity: 1,
    width: 1,
    pixel: 0,
    origin: [-1, -0.5, 0],
    depth: 0,
    product: 'expected'
  },
  {
    name: 'negative orthographic peak',
    camera: ORTHOGRAPHIC_CAMERA,
    position: [0, 0, -0.5],
    opacity: 0.9,
    width: 1,
    pixel: 0,
    origin: [-0.5, -0.5, 0],
    depth: -0.5,
    product: 'maximumWeight'
  }
] as const)('applies the observation rule to a valid $name from ray-maximum Depth', async ({
  camera,
  position,
  opacity,
  width,
  pixel,
  origin,
  depth,
  product
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, scene} = addRenderFrame(fixture, camera, width, 1, [position], [opacity]);
    const rendered = addRenderedDepth(fixture, frame, {rayMaximumScene: scene, product});
    const targets = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthRaster: rendered.raster,
        grid: {origin, cellSize: 1, dimensions: [1, 1, 1]},
        truncation: 1,
        maximumWeight: 4,
        reset: true,
        output: targets.output
      })
    );

    await fixture.run();
    expect((await readFloats(rendered.depth.buffer))[pixel], 'mathematical ray peak').toBe(depth);
    expect((await readIntegers(rendered.validity.buffer))[pixel], 'valid rendered depth').toBe(1);
    expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(targets.nonfiniteDepthCount.buffer)).toEqual([0]);
    const integrates = camera.kind === 'orthographic';
    expect(await readIntegers(targets.count.buffer)).toEqual([Number(integrates)]);
    expect(await readFloats(targets.weights.buffer)).toEqual([Number(integrates)]);
    await expectVoxels(
      targets.distances.buffer,
      [integrates ? -1 : 1],
      'fused distance',
      targets.distanceOffset
    );
  } finally {
    fixture.destroy();
  }
});

it('matches the Frame and centre-depth raster under oblique camera cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sine = 2 ** -13;
    const camera: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: [1, 0, sine, 0, 0, 1, 0, 0, -sine, 0, 1, 0, 0, 0, -4096, 1],
      pixelSize: [4, 4],
      principalPoint: [4, 4],
      near: 0,
      far: 3
    };
    const {frame} = addRenderFrame(fixture, camera, 8, 8, [[1, 0, 4097]], [1]);
    const rendered = addRenderedDepth(fixture, frame);
    const targets = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthRaster: rendered.raster,
        grid: {origin: [0.5, -0.5, 4096.5], cellSize: 1, dimensions: [1, 1, 1]},
        truncation: 2 ** -14,
        maximumWeight: 4,
        reset: true,
        output: targets.output
      })
    );

    await fixture.run();
    const pixel = 4 + 8 * 4;
    expect((await readFloats(rendered.depth.buffer))[pixel], 'compensated Frame depth').toBe(
      1 + sine
    );
    expect((await readIntegers(rendered.validity.buffer))[pixel]).toBe(1);
    expect(await readIntegers(targets.count.buffer)).toEqual([1]);
    expect(await readFloats(targets.weights.buffer)).toEqual([1]);
    await expectVoxels(targets.distances.buffer, [0], 'coincident voxel', targets.distanceOffset);
  } finally {
    fixture.destroy();
  }
});

it('rejects a real off-axis range descriptor and fuses the matching camera-z descriptor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addRenderFrame(fixture, PERSPECTIVE_CAMERA, 2, 1, [[2, 0, 2]], [1]);
    const range = addRenderedDepth(fixture, frame, {id: 'signed-range', depthKind: 'range'});
    const depth = addRenderedDepth(fixture, frame, {id: 'camera-z', depthKind: 'z'});
    const targets = makeOutputs(fixture, 1);
    const props = {
      grid: {origin: [1.5, -0.5, 1.5], cellSize: 1, dimensions: [1, 1, 1]} as const,
      maximumWeight: 4,
      truncation: 1,
      reset: true,
      output: targets.output
    };
    expect(() => new GPUSplatTSDFFusion({...props, depthRaster: range.raster})).toThrow(
      "gpu-splat-tsdf-fusion depthKind must be 'z'"
    );
    fixture.graph.add(new GPUSplatTSDFFusion({...props, depthRaster: depth.raster}));

    await fixture.run();
    // For x/z = 1, y/z = 0, range is z * sqrt(2). Treating it as z would
    // give a spurious positive distance at this surface.
    expect((await readFloats(range.depth.buffer))[1]).toBeCloseTo(2 * Math.SQRT2, 6);
    expect((await readIntegers(range.validity.buffer))[1]).toBe(1);
    expect((await readFloats(depth.depth.buffer))[1]).toBe(2);
    expect(await readIntegers(targets.count.buffer)).toEqual([1]);
    await expectVoxels(
      targets.distances.buffer,
      [0],
      'camera-z voxel distance',
      targets.distanceOffset
    );
  } finally {
    fixture.destroy();
  }
});

it('recovers the front-facing centre of a coarse voxel after split camera cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sine = 2 ** -13;
    const camera: GPUSplatPerspectiveCamera = {
      ...PERSPECTIVE_CAMERA,
      viewMatrix: [1, 0, sine, 0, 0, 1, 0, 0, -sine, 0, 1, 0, -1, 0, 0, 1],
      near: sine / 2,
      far: 1
    };
    const {frame} = addRenderFrame(fixture, camera, 1, 1, [[1, 0, 0]], [1], sine);
    const rendered = addRenderedDepth(fixture, frame);
    const targets = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthRaster: rendered.raster,
        grid: {origin: [-4095, -4096, -4096], cellSize: 8192, dimensions: [1, 1, 1]},
        truncation: 1,
        maximumWeight: 4,
        reset: true,
        output: targets.output
      })
    );

    await fixture.run();
    // The voxel centre is exactly the splat position. Its full camera-space depth is sine.
    // The staged origin and rotated offset alone round to -4096.5 and 4096.5.
    expect(await readFloats(rendered.depth.buffer)).toEqual([sine]);
    expect(await readIntegers(rendered.validity.buffer)).toEqual([1]);
    expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(targets.count.buffer)).toEqual([1]);
    expect(await readFloats(targets.weights.buffer)).toEqual([1]);
    expect(await readFloats(targets.distances.buffer, targets.distanceOffset)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {scale: 2, expected: 0},
  {scale: 0, expected: 1}
])('refuses to overwrite a real Depth invalid-row count of $expected', async ({
  scale,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addRenderFrame(fixture, ORTHOGRAPHIC_CAMERA, 1, 1, [[0, 0, 1]], [0.9], scale);
    const rendered = addRenderedDepth(fixture, frame, {
      product: 'expected',
      includeInvalidCount: true
    });
    const targets = makeOutputs(fixture, 1);
    const settings = {
      depthRaster: rendered.raster,
      grid: {origin: [-0.5, -0.5, 0.5], cellSize: 1, dimensions: [1, 1, 1]} as const,
      truncation: 1,
      maximumWeight: 4,
      reset: true
    };

    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...settings,
          output: {
            ...targets.output,
            status: {...targets.output.status, count: rendered.raster.status.invalidCount!}
          }
        })
    ).toThrow('output.status.count conflicts with depthRaster.status.invalidCount');
    fixture.graph.add(new GPUSplatTSDFFusion({...settings, output: targets.output}));

    await fixture.run();
    expect(await readIntegers(rendered.invalidCount!.buffer), 'preserved Depth tally').toEqual([
      expected
    ]);
    expect(await readIntegers(targets.count.buffer), 'independent TSDF tally').toEqual([
      1 - expected
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
])('preserves both fields for invalid runtime settings with reset=%s', async reset => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPUSplatVoxelGrid = {origin: [0, 0, 1], cellSize: 1, dimensions: [2, 2, 2]};
    const targets = makeOutputs(fixture, 8);
    const initialDistance = -0.75;
    targets.distances.buffer.write(
      new Float32Array(8).fill(initialDistance),
      targets.distanceOffset
    );
    targets.weights.buffer.write(new Float32Array(8).fill(1));
    const liveSettings = new Float32Array([1, 4, 0, 0, 1, 0.5]);
    const parameters = fixture.view('float32', liveSettings);
    const overflow = fixture.view('uint32', new Uint32Array([0]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0]));
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        width: 1,
        height: 1,
        depth: fixture.view('float32', new Float32Array([1])).view,
        validity: fixture.view('uint32', new Uint32Array([1])).view,
        depthStatus: {
          overflow: overflow.view,
          candidateOverflow: candidateOverflow.view,
          precisionCullCount: fixture.view('uint32', new Uint32Array([0])).view
        },
        camera: ORTHOGRAPHIC_CAMERA,
        grid,
        truncation: 1,
        maximumWeight: 4,
        parameters: parameters.view,
        reset,
        output: targets.output
      })
    );

    for (const [word, invalid] of [
      [5, 0],
      [5, 2 ** -149],
      [5, -1],
      [5, Infinity],
      [5, NaN],
      [0, 0],
      [0, NaN],
      [1, -1],
      [1, Infinity],
      [2, NaN]
    ]) {
      const invalidSettings = liveSettings.slice();
      invalidSettings[word] = invalid;
      parameters.buffer.write(invalidSettings);
      await fixture.run();
      expect(await readFloats(targets.distances.buffer, targets.distanceOffset)).toEqual(
        Array(8).fill(initialDistance)
      );
      expect(await readFloats(targets.weights.buffer)).toEqual(Array(8).fill(1));
      expect(await readIntegers(targets.count.buffer)).toEqual([0]);
      expect(await readIntegers(targets.nonfiniteDepthCount.buffer)).toEqual([0]);
      expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([0]);
      expect(await readIntegers(targets.invalidParameters.buffer, 8)).toEqual([1]);
      expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);
    }

    overflow.buffer.write(Uint32Array.of(1));
    await fixture.run();
    expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([1]);
    expect(await readIntegers(targets.invalidParameters.buffer, 8)).toEqual([1]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);
    expect(await readFloats(targets.distances.buffer, targets.distanceOffset)).toEqual(
      Array(8).fill(initialDistance)
    );
    expect(await readFloats(targets.weights.buffer)).toEqual(Array(8).fill(1));
    overflow.buffer.write(Uint32Array.of(0));

    parameters.buffer.write(liveSettings);
    if (!reset) {
      overflow.buffer.write(new Uint32Array([1]));
      await fixture.run();
      expect(
        await readIntegers(targets.candidateOverflow.buffer, 4),
        'raw overflow alone gates fusion'
      ).toEqual([1]);
      expect(await readIntegers(targets.invalidParameters.buffer, 8)).toEqual([0]);
      expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);
      expect(await readIntegers(targets.count.buffer)).toEqual([0]);
      expect(await readFloats(targets.weights.buffer)).toEqual(Array(8).fill(1));
      overflow.buffer.write(new Uint32Array([0]));
    }
    await fixture.run();
    // The unit pixel covers the first x/y centre at both z layers, 1.25 and 1.75.
    const expectedDistances = Array(8).fill(reset ? 1 : initialDistance);
    expectedDistances[0] = reset ? -0.25 : -0.5;
    expectedDistances[4] = -0.75;
    const expectedWeights = Array(8).fill(reset ? 0 : 1);
    expectedWeights[0] = expectedWeights[4] = reset ? 1 : 2;
    expect(await readFloats(targets.distances.buffer, targets.distanceOffset)).toEqual(
      expectedDistances
    );
    expect(await readFloats(targets.weights.buffer)).toEqual(expectedWeights);
    expect(await readIntegers(targets.count.buffer)).toEqual([2]);
    expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(targets.invalidParameters.buffer, 8)).toEqual([0]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('extracts the fused plane through Mesh and drops its triangles when replay clears a column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPUSplatVoxelGrid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]};
    const volume = makeOutputs(fixture, 8);
    const validity = fixture.view('uint32', new Uint32Array(4).fill(1));
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        depthKind: 'z',
        width: 2,
        height: 2,
        depth: fixture.view('float32', new Float32Array(4).fill(1)).view,
        validity: validity.view,
        camera: {...ORTHOGRAPHIC_CAMERA, principalPoint: [0, 0]},
        grid,
        truncation: 1,
        maximumWeight: 4,
        reset: true,
        output: volume.output
      })
    );
    const positions = fixture.view('float32x3', new Float32Array(18).fill(NaN));
    const normals = fixture.view('float32x3', new Float32Array(18).fill(NaN));
    const count = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const requiredCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const meshComplete = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: volume.output.distances,
        weights: volume.output.weights,
        fieldStatus: {
          candidateOverflow: volume.output.status.candidateOverflow,
          complete: volume.output.status.complete
        },
        isovalue: 0,
        minimumWeight: 0,
        orientation: 'increasing',
        output: {
          positions: positions.view,
          normals: normals.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            candidateOverflow: candidateOverflow.view,
            complete: meshComplete.view
          }
        }
      })
    );

    await fixture.run();
    expect(await readFloats(volume.distances.buffer, volume.distanceOffset)).toEqual([
      0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5
    ]);
    expect(await readIntegers(count.buffer)).toEqual([2]);
    expect(await readIntegers(requiredCount.buffer)).toEqual([2]);
    expect(await readIntegers(overflow.buffer)).toEqual([0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    expect(await readIntegers(meshComplete.buffer)).toEqual([1]);
    const vertices = await readFloats(positions.buffer);
    const directions = await readFloats(normals.buffer);
    const corners = new Set<string>();
    for (let offset = 0; offset < vertices.length; offset += 3) {
      const [x, y, z] = vertices.slice(offset, offset + 3);
      expect(z).toBe(1);
      corners.add(`${x},${y}`);
      const [normalX, normalY, normalZ] = directions.slice(offset, offset + 3);
      expect([Math.abs(normalX), Math.abs(normalY), normalZ]).toEqual([0, 0, -1]);
    }
    expect(corners).toEqual(new Set(['0.5,0.5', '1.5,0.5', '0.5,1.5', '1.5,1.5']));

    validity.buffer.write(new Uint32Array([0, 1, 1, 1]));
    await fixture.run();
    expect(await readFloats(volume.weights.buffer)).toEqual([0, 1, 1, 1, 0, 1, 1, 1]);
    expect(await readIntegers(count.buffer)).toEqual([0]);
    expect(await readIntegers(requiredCount.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rejects precision loss from weights even when the depth raster is valid and complete', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const targets = makeOutputs(fixture, 1);
    targets.distances.buffer.write(Float32Array.of(0.25), targets.distanceOffset);
    targets.weights.buffer.write(Float32Array.of(1));
    const inputPrecision = fixture.view('uint32', Uint32Array.of(2), 4);
    const outputPrecision = fixture.view('uint32', Uint32Array.of(0xffffffff), 8);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        camera: ORTHOGRAPHIC_CAMERA,
        width: 1,
        height: 1,
        depthKind: 'z',
        depth: fixture.view('float32', Float32Array.of(1)).view,
        validity: fixture.view('uint32', Uint32Array.of(1)).view,
        pixelWeights: fixture.view('float32', Float32Array.of(1)).view,
        weightStatus: {precisionCullCount: inputPrecision.view},
        grid: {origin: [-0.5, -0.5, 1.5], dimensions: [1, 1, 1], cellSize: 1},
        truncation: 1,
        maximumWeight: 4,
        output: {
          ...targets.output,
          status: {...targets.output.status, precisionCullCount: outputPrecision.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(targets.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([0]);
    expect(await readIntegers(outputPrecision.buffer, 8)).toEqual([2]);
    expect(await readIntegers(targets.count.buffer)).toEqual([0]);
    expect(await readFloats(targets.weights.buffer)).toEqual([1]);

    inputPrecision.buffer.write(Uint32Array.of(0), 4);
    await fixture.run();
    expect(await readIntegers(targets.complete.buffer, 4)).toEqual([1]);
    expect(await readIntegers(outputPrecision.buffer, 8)).toEqual([0]);
    expect(await readIntegers(targets.count.buffer)).toEqual([1]);
    expect(await readFloats(targets.weights.buffer)).toEqual([2]);
  } finally {
    fixture.destroy();
  }
});
