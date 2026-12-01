// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatCrossSectionPosition,
  getSplatNadirCamera,
  getSplatSliceCamera,
  getSplatTileLayout,
  GPUSplatCoverage,
  GPUSplatCrossSection,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatFrame,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  computeSplatFrameOnCPU,
  packSplatReferenceFrameForGPU,
  unprojectSplatPositionOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

const TILE_SIZE = 16;

function addFrame(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: SplatReferenceScene,
  camera: GPUSplatCamera,
  width: number,
  height: number,
  {
    tileSize = TILE_SIZE,
    pairCapacity,
    lowPassVariance
  }: {
    tileSize?: number;
    pairCapacity?: number;
    lowPassVariance?: number;
  } = {}
) {
  const packed = packSplatTestScene(scene);
  const rowCount = packed.opacities.length;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const positions = fixture.view('float32x3', packed.positions);
  const rotationWords = fixture.view('float32', packed.rotations);
  const sceneInputs = {
    positions: positions.view,
    scales: fixture.view('float32x3', packed.scales).view,
    rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: fixture.view('float32', packed.opacities).view,
    ...(packed.mask ? {mask: fixture.view('uint32', packed.mask).view} : {})
  };
  const count = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const requiredCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const precisionCullCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const records = fixture.view(
    'float32',
    new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE).fill(NaN)
  );
  const frame = new GPUSplatFrame({
    width,
    height,
    tileSize,
    lowPassVariance,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    scene: sceneInputs,
    output: {
      records: records.view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(pairCapacity ?? rowCount * tileCount)).view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        precisionCullCount: precisionCullCount.view,
        invalidCount: invalidCount.view
      }
    }
  });
  fixture.graph.add(frame);
  return {
    frame,
    scene: sceneInputs,
    positions,
    records,
    count,
    requiredCount,
    invalidCount,
    overflow,
    precisionCullCount
  };
}

const IDENTITY_VIEW = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const UNIT_ORTHOGRAPHIC_CAMERA = {
  kind: 'orthographic',
  viewMatrix: IDENTITY_VIEW,
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0,
  far: 4
} as const;

it.each([
  [10, 1 - 2 ** -26, 1, 2, [0, 0, 1], [0.5, 0.5]],
  [0, 1 + 2 ** -25, 0, 2 - 2 ** -25, [8191.5, 0, 2], [-8191, 0.5]]
] as const)('matches the real frame at rounded camera word %s', async (word, value, near, far, position, principalPoint) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...UNIT_ORTHOGRAPHIC_CAMERA,
      viewMatrix: IDENTITY_VIEW.map((lane, index) => (index === word ? value : lane)),
      near,
      far,
      principalPoint
    };
    const scene = {positions: position, scales: [1, 1, 1], rotations: [1, 0, 0, 0], opacities: [1]};
    const producer = addFrame(fixture, scene, camera, 1, 1);
    const reference = packSplatReferenceFrameForGPU(
      computeSplatFrameOnCPU(scene, camera, {width: 1, height: 1})
    );
    await fixture.run();
    expect(await readIntegers(producer.count.buffer)).toEqual([1]);
    expect(reference.count).toBe(1);
    expect((await readFloats(producer.records.buffer)).slice(0, 3)).toEqual([
      ...reference.records.slice(0, 3)
    ]);
  } finally {
    fixture.destroy();
  }
});

it('matches the real frame for exact circular support at pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {...UNIT_ORTHOGRAPHIC_CAMERA, principalPoint: [0, 0] as const};
    const options = {width: 16, height: 16, tileSize: 8, pairCapacity: 1, lowPassVariance: 0};
    const scene = {
      positions: [4, 4, 1],
      scales: [1, 1, 0.25],
      rotations: [1, 1, -6, 6],
      opacities: [1]
    };
    const producer = addFrame(fixture, scene, camera, options.width, options.height, options);
    const reference = packSplatReferenceFrameForGPU(computeSplatFrameOnCPU(scene, camera, options));
    await fixture.run();
    const actual = await readFloats(producer.records.buffer);
    expect(actual.slice(0, 3)).toEqual([4, 4, 1]);
    expect(actual.slice(6)).toEqual([1, 3]);
    expect(reference.records[7]).toBe(3);
    for (const lane of [3, 4, 5]) {
      // The projected variances are 1 and 1/16. Allow 3e-5 absolute for float32
      // quaternion products and the resulting inversion at maximal precision entry 16.
      expect(Math.abs(actual[lane] - reference.records[lane])).toBeLessThanOrEqual(3e-5);
    }
    expect(await readIntegers(producer.count.buffer)).toEqual([reference.count]);
    expect(await readIntegers(producer.requiredCount.buffer)).toEqual([1]);
    expect(reference.requiredCount).toBe(1);
    expect(await readIntegers(producer.overflow.buffer)).toEqual([0]);
    expect(reference.overflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('shares the thin-axis rotation between Frame and ray-maximum Depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const outputs = addFrame(
      fixture,
      {
        positions: [0.125, 0, 2],
        scales: [1, 1, 2 ** -14],
        rotations: [1, 5, 5, 7],
        opacities: [0.75]
      },
      UNIT_ORTHOGRAPHIC_CAMERA,
      1,
      1
    );
    const depth = fixture.view('float32', new Float32Array([NaN]));
    const validity = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatDepth({
        frame: outputs.frame.port,
        scene: outputs.scene,
        splatDepth: 'ray-maximum',
        output: {
          maximumWeight: {depth: depth.view, validity: validity.view},
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    const [depthValue] = await readFloats(depth.buffer);
    expect(Math.abs(depthValue - 2), `ray-maximum depth was ${depthValue}`).toBeLessThanOrEqual(
      2e-5
    );
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the same packed camera for projection and transpose unprojection at a raster edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...UNIT_ORTHOGRAPHIC_CAMERA,
      viewMatrix: [Math.fround(1.00004), ...IDENTITY_VIEW.slice(1)],
      principalPoint: [-8191, 0.5] as const
    };
    const scene = {
      positions: [8191.5, 0, 2],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [0.75]
    };
    const outputs = addFrame(fixture, scene, camera, 1, 1);
    const depth = fixture.view('float32', new Float32Array([NaN]));
    const validity = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const depthLoss = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatDepth({
        frame: outputs.frame.port,
        output: {
          maximumWeight: {depth: depth.view, validity: validity.view},
          status: {candidateOverflow: depthLoss.view}
        }
      })
    );
    const points = fixture.view('float32x3', new Float32Array([NaN, NaN, NaN]));
    const pointValidity = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const pointInvalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const depthInput = {depth: depth.view, validity: validity.view, depthKind: 'z'} as const;
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        cameraKind: 'orthographic',
        cameraParameters: outputs.frame.port.cameraParameters,
        width: 1,
        height: 1,
        ...depthInput,
        output: {
          positions: points.view,
          validity: pointValidity.view,
          status: {invalidDepthCount: pointInvalidCount.view}
        }
      })
    );
    await fixture.run();
    const record = await readFloats(outputs.records.buffer);
    expect(record.slice(0, 3)).toEqual([0.5, 0.5, 2]);
    const reference = packSplatReferenceFrameForGPU(
      computeSplatFrameOnCPU(scene, camera, {width: 1, height: 1})
    );
    expect(record.slice(0, 3)).toEqual([...reference.records.slice(0, 3)]);
    expect(await readIntegers(outputs.count.buffer)).toEqual([1]);
    const point = await readFloats(points.buffer);
    expect(point).toEqual([8191.5, 0, 2]);
    expect(point).toEqual(unprojectSplatPositionOnCPU(camera, [0.5, 0.5], record[2]));
    expect(await readIntegers(pointValidity.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('labels a cross-section pixel on the same packed plane the Frame samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatSliceCamera({
      origin: [0, 0, 1000 + 2 ** -15],
      columnDirection: [1, 0, 0],
      rowDirection: [0, 1, 0],
      pixelSize: 1
    });
    const outputs = addFrame(
      fixture,
      {
        positions: [0.5, 0.5, 1000],
        scales: [1, 1, 2 ** -15],
        rotations: [1, 0, 0, 0],
        opacities: [0.8]
      },
      camera,
      1,
      1
    );
    const density = fixture.view('float32', new Float32Array([NaN]));
    const occupancy = fixture.view('float32', new Float32Array([NaN]));
    const validity = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatCrossSection({
        frame: outputs.frame.port,
        output: {
          fieldDensity: density.view,
          occupancy: occupancy.view,
          validity: validity.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    const label = getGPUSplatCrossSectionPosition(camera, 0, 0);
    const actual = (await readFloats(density.buffer))[0];
    expect(label).toEqual([0.5, 0.5, 1000]);
    expect(actual).toBe(Math.fround(0.8 * Math.exp(-0.5 * ((label[2] - 1000) / 2 ** -15) ** 2)));
    expect(await readIntegers(validity.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('retains a perspective splat with finite screen factors at the normal depth limit or reports loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const near = 2 ** -126;
    const camera: GPUSplatCamera = {
      kind: 'perspective',
      viewMatrix: IDENTITY_VIEW,
      focalLength: [8, 8],
      principalPoint: [0.5, 0.5],
      near,
      far: 1
    };
    const outputs = addFrame(
      fixture,
      {
        positions: [0, 0, near],
        scales: [near, near, near],
        rotations: [1, 0, 0, 0],
        opacities: [0.75]
      },
      camera,
      1,
      1
    );
    await fixture.run();
    const [count] = await readIntegers(outputs.count.buffer);
    const [overflow] = await readIntegers(outputs.overflow.buffer);
    const [precisionCulls] = await readIntegers(outputs.precisionCullCount.buffer);
    const record = await readFloats(outputs.records.buffer);
    expect(await readIntegers(outputs.invalidCount.buffer)).toEqual([0]);
    if (count === 1) {
      expect([overflow, precisionCulls]).toEqual([0, 0]);
      expect(record.slice(0, 3)).toEqual([0.5, 0.5, near]);
      // The projected standard deviation is exactly 8 before the default low pass.
      const conic = 1 / (64 + 0.3);
      for (const index of [3, 5]) {
        expect(Math.abs(record[index] - conic)).toBeLessThanOrEqual(conic * 1e-5);
      }
    } else {
      // Maintainer decision of 2026-12-01 (item 7): precision culls have a separate count.
      expect([count, overflow, precisionCulls], `record [${record}]`).toEqual([0, 0, 1]);
      expect(Object.is(record[7], -0)).toBe(true);
    }
  } finally {
    fixture.destroy();
  }
});

it('excludes a masked invalid scale from the Frame invalid count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const outputs = addFrame(
      fixture,
      {
        positions: [0, 0, 2],
        scales: [0, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [1],
        mask: [0]
      },
      UNIT_ORTHOGRAPHIC_CAMERA,
      1,
      1
    );
    await fixture.run();
    expect(await readIntegers(outputs.invalidCount.buffer)).toEqual([0]);
    expect(await readIntegers(outputs.count.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  [1000.2, 999, 2 ** -14],
  [1000, 100, 2 ** -17]
])('includes the nadir bottom plane at %s / %s and excludes the next lower float32 elevation', async (topElevation, bottomElevation, elevationStep) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
      {topElevation, bottomElevation}
    );
    const outputs = addFrame(
      fixture,
      {
        positions: [0.5, 0.5, bottomElevation],
        scales: [1, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [1]
      },
      camera,
      1,
      1
    );
    await fixture.run();
    const visible = await readIntegers(outputs.count.buffer);
    const depth = (await readFloats(outputs.records.buffer))[2];
    expect(
      visible,
      `z=${bottomElevation}, projected depth ${depth}, camera far ${camera.far}`
    ).toEqual([1]);
    expect(depth, 'float32 depth at the inclusive bottom plane').toBe(Math.fround(camera.far));

    const previousElevation = bottomElevation - elevationStep;
    outputs.positions.buffer.write(new Float32Array([0.5, 0.5, previousElevation]));
    await fixture.run();
    const culled = await readIntegers(outputs.count.buffer);
    expect(culled, `z=${previousElevation}, camera far ${camera.far}`).toEqual([0]);
    expect(await readIntegers(outputs.requiredCount.buffer)).toEqual([0]);
    expect(await readIntegers(outputs.invalidCount.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('projects representable scene positions relative to the unrounded nadir grid edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: 437_250.3, northEdge: 5_207_815.7, cellSize: 0.25, width: 1, height: 1};
    const camera = getSplatNadirCamera(grid, {topElevation: 2, bottomElevation: 0});
    const east = 437_250.5;
    const north = 5_207_815.5;
    const outputs = addFrame(
      fixture,
      {
        positions: [east, north, 1],
        scales: [0.25, 0.25, 0.25],
        rotations: [1, 0, 0, 0],
        opacities: [1]
      },
      camera,
      grid.width,
      grid.height
    );
    await fixture.run();
    const [meanX, meanY] = await readFloats(outputs.records.buffer);
    const expectedX = (east - grid.westEdge) / grid.cellSize;
    const expectedY = (grid.northEdge - north) / grid.cellSize;
    // Subtraction and the power-of-two scale are exact here. Allow two float32 unit roundoffs
    // for packing the residual and adding it to the projected mean.
    const tolerance = 2 ** -23;
    expect(
      Math.abs(meanX - expectedX),
      `mean x ${meanX}, expected ${expectedX}`
    ).toBeLessThanOrEqual(tolerance);
    expect(
      Math.abs(meanY - expectedY),
      `mean y ${meanY}, expected ${expectedY}`
    ).toBeLessThanOrEqual(tolerance);
    expect(await readIntegers(outputs.count.buffer)).toEqual([1]);
    expect(await readIntegers(outputs.overflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves the thin rotated slice contribution or explicitly reports loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera: GPUSplatCamera = {
      kind: 'slice',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0]
    };
    const width = 64;
    const height = 64;
    const outputs = addFrame(
      fixture,
      {
        positions: [0.5, 0.5, 0],
        scales: [100, 1 / 1024, 1],
        rotations: [3, 0, 0, 1],
        opacities: [1]
      },
      camera,
      width,
      height
    );
    const opacity = fixture.view('float32', new Float32Array(width * height).fill(NaN));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const coveragePrecision = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: outputs.frame.port,
        output: {
          opacity: opacity.view,
          status: {
            candidateOverflow: candidateOverflow.view,
            precisionCullCount: coveragePrecision.view
          }
        }
      })
    );
    await fixture.run();

    const actual = (await readFloats(opacity.buffer))[30 * width + 40];
    const [invalidCount] = await readIntegers(outputs.invalidCount.buffer);
    const [overflow] = await readIntegers(outputs.overflow.buffer);
    const [candidateLoss] = await readIntegers(candidateOverflow.buffer);
    const [precisionCulls] = await readIntegers(outputs.precisionCullCount.buffer);
    expect(await readIntegers(coveragePrecision.buffer)).toEqual([precisionCulls]);
    const [count] = await readIntegers(outputs.count.buffer);
    const [requiredCount] = await readIntegers(outputs.requiredCount.buffer);
    const record = await readFloats(outputs.records.buffer);
    const negativeZeroRadius = Object.is(record[7], -0);
    const label = `pixel [40.5,30.5], opacity ${actual}, record [${record}], negative-zero radius ${negativeZeroRadius}, count ${count}, requiredCount ${requiredCount}, invalidCount ${invalidCount}, overflow ${overflow}, candidateOverflow ${candidateLoss}, precisionCullCount ${precisionCulls}`;
    expect(Number.isFinite(actual), label).toBe(true);
    expect(invalidCount, label).toBe(0);
    // Maintainer decision of 2026-12-01 (item 7): precision culls have a separate count.
    // A retained row sees a displacement of 50 along the 100-pixel axis, so alpha = exp(-1/8).
    if (count === 0) {
      expect(negativeZeroRadius, label).toBe(true);
      expect([requiredCount, overflow, candidateLoss, precisionCulls], label).toEqual([0, 0, 0, 1]);
      expect(actual, label).toBe(0);
    } else {
      // Radius 300 covers the entire 4-by-4 tile grid, within the allocated capacity.
      expect([count, requiredCount, overflow, candidateLoss, precisionCulls], label).toEqual([
        16, 16, 0, 0, 0
      ]);
      expect(Math.abs(actual - Math.exp(-0.125)), label).toBeLessThanOrEqual(2e-5);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects or propagates the incomplete certificate supplied with an empty frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
      {topElevation: 1, bottomElevation: 0}
    );
    const zeroScalar = () => fixture.view('uint32', new Uint32Array([0])).view;
    const status = {
      count: zeroScalar(),
      requiredCount: zeroScalar(),
      overflow: zeroScalar(),
      precisionCullCount: zeroScalar(),
      complete: zeroScalar()
    };
    const frame = {
      cameraKind: camera.kind,
      width: 1,
      height: 1,
      tileSize: 1,
      rowCount: 0,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      records: fixture.view('float32', new Float32Array(0)).view,
      tileOffsets: fixture.view('uint32', new Uint32Array([0, 0])).view,
      sceneRows: fixture.view('uint32', new Uint32Array(0)).view,
      status
    };
    const output = fixture.view('float32', new Float32Array([NaN]));
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    let coverage: GPUSplatCoverage;
    try {
      coverage = new GPUSplatCoverage({
        frame,
        output: {opacity: output.view, status: {candidateOverflow: candidateOverflow.view}}
      });
    } catch (error) {
      expect(String(error)).toMatch(/frame\.status\.complete.*unsupported/);
      return;
    }
    fixture.graph.add(coverage);
    await fixture.run();
    expect(
      await readIntegers(candidateOverflow.buffer),
      'empty frame with status.complete = 0'
    ).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('rejects an unresolved-row count on the original Depth input frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
      {topElevation: 2, bottomElevation: 0}
    );
    const scalar = (value: number) => fixture.view('uint32', new Uint32Array([value])).view;
    const frame = {
      cameraKind: camera.kind,
      width: 1,
      height: 1,
      tileSize: 1,
      rowCount: 1,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      records: fixture.view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
      tileOffsets: fixture.view('uint32', new Uint32Array([0, 0])).view,
      sceneRows: fixture.view('uint32', new Uint32Array(0)).view,
      status: {
        count: scalar(0),
        requiredCount: scalar(0),
        overflow: scalar(0),
        precisionCullCount: scalar(0),
        unresolvedCount: scalar(1)
      }
    };
    expect(
      () =>
        new GPUSplatDepth({
          frame,
          output: {
            expected: {
              depth: fixture.view('float32', new Float32Array([NaN])).view,
              validity: scalar(0)
            },
            status: {candidateOverflow: scalar(0xffffffff)}
          }
        })
    ).toThrow(/frame\.status\.unresolvedCount.*unsupported/);
  } finally {
    fixture.destroy();
  }
});
