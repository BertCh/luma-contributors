// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  pixelCentreToEdge
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  GPU_POSE_RECORD_CONVERT_ROW_STATUS
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUDepthUnprojection} from '../../../src/raster-analysis/depth-unprojection/index';
import {
  GPUDepthTSDFFusion,
  GPUTSDFESDF,
  getGPUDepthTSDFFusionParameterValues,
  getGPUDepthTSDFSurfaceGrid,
  type GPUDepthTSDFFusionStatus,
  type GPUTSDFESDFStatus
} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceStatus
} from '../../../src/raster-analysis/volume-isosurface/index';
import {GPUSplatTSDFFusion} from '../../../src/splat-analysis/operations/gpu-splat-tsdf-fusion';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BACK_POSE,
  computeSphereESDFOracle,
  fuseDepthOnCPU,
  IDENTITY_POSE,
  makeSphereCamera,
  renderSphereFrame,
  SIDE_POSE,
  SPHERE_GRID,
  type OracleFrame,
  type OracleGrid
} from './depth-tsdf-oracle';

type Fixture = ReturnType<typeof makeSpatialFixture>;

const OFFSET = 4;
const TSDF_TOLERANCE = 2e-5;
const METRIC_TOLERANCE = 6e-5;
const FUSION_STATUS = [
  'count',
  'invalidCount',
  'invalidParameters',
  'inputIncomplete',
  'complete'
] as const;
const ESDF_STATUS = ['invalidParameters', 'inputIncomplete', 'complete', 'approximation'] as const;
const MESH_STATUS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;
const AXIAL_CAMERA = {intrinsics: [1, 1, 0, 0], cameraToWorld: IDENTITY_POSE} as const;
const SPLAT_IDENTITY_VIEW_MATRIX = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] as const;

function allocateStatus<Field extends string>(fixture: Fixture, fields: readonly Field[]) {
  const allocateWord = () => fixture.view('uint32', Uint32Array.of(0xdeadbeef), OFFSET);
  const storage = Object.fromEntries(fields.map(name => [name, allocateWord()])) as Record<
    Field,
    ReturnType<typeof allocateWord>
  >;
  return {
    views: Object.fromEntries(fields.map(name => [name, storage[name].view])) as Record<
      Field,
      GraphDataView<'uint32'>
    >,
    async read() {
      return Object.fromEntries(
        await Promise.all(
          fields.map(async name => {
            const [word] = await readIntegers(storage[name].buffer, OFFSET);
            return [name, word];
          })
        )
      );
    }
  };
}

function expectFloatRows(
  actual: readonly number[],
  expected: ArrayLike<number>,
  tolerance: number
) {
  expect(actual).toHaveLength(expected.length);
  for (const [row, value] of actual.entries()) {
    if (Number.isNaN(expected[row])) {
      expect(value, `row ${row}`).toBeNaN();
    } else {
      expect(
        Number.isFinite(value) && Math.abs(value - expected[row]) <= tolerance,
        `row ${row}: ${value} versus ${expected[row]} (absolute tolerance ${tolerance})`
      ).toBe(true);
    }
  }
}

function makeFusion(
  device: Device,
  grid: OracleGrid,
  first: OracleFrame,
  options: {
    truncation: number;
    maximumWeight: number;
    reset?: boolean;
    useColor?: boolean;
    staticCamera?: boolean;
  }
) {
  const fixture = makeSpatialFixture(device);
  const {graph} = fixture;
  const {width, height, scale, offset, noDataValue} = first;
  const cellCount = grid.dimensions[0] * grid.dimensions[1] * grid.dimensions[2];
  const placement = fixture.view('float32', getGPUVolumeVoxelizationParameterValues(grid), OFFSET);
  const volumeGrid = {dimensions: grid.dimensions, parameters: placement.view};
  const pixels = fixture.view('float32', first.range ?? first.depth!, OFFSET);
  const mask = first.validity && fixture.view('uint32', first.validity, OFFSET);
  const color = options.useColor
    ? fixture.view(
        'float32x3',
        first.color ?? new Float32Array(width * height * 3).fill(NaN),
        OFFSET
      )
    : undefined;
  const colorWords = options.useColor
    ? fixture.view('float32', new Float32Array(cellCount * 4), OFFSET)
    : undefined;
  const colorState =
    colorWords &&
    graph.createDataView(colorWords.view.buffer, {
      format: 'float32x4',
      length: cellCount,
      byteOffset: OFFSET
    });
  const inputComplete = fixture.view('uint32', Uint32Array.of(1), OFFSET);
  const pose = fixture.view('float32', packGPUPoseRecord(first.camera.cameraToWorld), OFFSET);
  const pinhole = fixture.view('float32', Float32Array.from(first.camera.intrinsics), OFFSET);
  const distances = fixture.view('float32', new Float32Array(cellCount).fill(1), OFFSET);
  const weights = fixture.view('float32', new Float32Array(cellCount), OFFSET);
  const validity = fixture.view('uint32', new Uint32Array(cellCount).fill(99), OFFSET);
  const status = allocateStatus(fixture, FUSION_STATUS);
  const output = {
    distances: distances.view,
    weights: weights.view,
    validity: validity.view,
    color: colorState,
    status: status.views as GPUDepthTSDFFusionStatus
  };
  const frameSettings = options.staticCamera
    ? {...first.camera, truncation: options.truncation, maximumWeight: options.maximumWeight}
    : {
        cameraToWorld: pose.view,
        intrinsics: pinhole.view,
        parameters: fixture.view(
          'float32',
          getGPUDepthTSDFFusionParameterValues({
            truncation: options.truncation,
            maximumWeight: options.maximumWeight
          }),
          OFFSET
        ).view
      };
  const band = {
    id: 'observation',
    format: 'float32',
    storage: {kind: 'buffer', values: pixels.view},
    validity: mask?.view,
    scale,
    offset,
    noDataValue
  } as const;
  try {
    graph.add(
      new GPUDepthTSDFFusion({
        grid: volumeGrid,
        image: {width, height},
        reset: options.reset,
        ...frameSettings,
        inputComplete: inputComplete.view,
        color: color?.view,
        ...(first.range === undefined ? {depth: band} : {range: band}),
        output
      })
    );
  } catch (error) {
    fixture.destroy();
    throw error;
  }

  return {
    fixture,
    volumeGrid,
    cellCount,
    output,
    inputComplete,
    pose,
    placement,
    seedGeometry(distanceValues: ArrayLike<number>, weightValues: ArrayLike<number>) {
      distances.buffer.write(Float32Array.from(distanceValues), OFFSET);
      weights.buffer.write(Float32Array.from(weightValues), OFFSET);
    },
    writeFrame(frame: OracleFrame) {
      pixels.buffer.write(frame.range ?? frame.depth!, OFFSET);
      if (mask && frame.validity) mask.buffer.write(frame.validity, OFFSET);
      if (color && frame.color) color.buffer.write(frame.color, OFFSET);
      pose.buffer.write(packGPUPoseRecord(frame.camera.cameraToWorld), OFFSET);
      pinhole.buffer.write(Float32Array.from(frame.camera.intrinsics), OFFSET);
    },
    async expectVolume(
      expected: ReturnType<typeof fuseDepthOnCPU>,
      badParameters = 0,
      incomplete = 0
    ) {
      expectFloatRows(
        await readFloats(distances.buffer, OFFSET),
        expected.distances,
        TSDF_TOLERANCE
      );
      expect(await readFloats(weights.buffer, OFFSET)).toEqual([...expected.weights]);
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual([...expected.validity]);
      if (colorWords) {
        expectFloatRows(
          await readFloats(colorWords.buffer, OFFSET),
          expected.color,
          TSDF_TOLERANCE
        );
      }
      const skipped = (badParameters | incomplete) !== 0;
      expect(await status.read()).toEqual({
        count: skipped ? 0 : expected.count,
        invalidCount: skipped ? 0 : expected.invalidCount,
        invalidParameters: badParameters,
        inputIncomplete: incomplete,
        complete: Number(!skipped && expected.invalidCount === 0)
      });
    }
  };
}

function makeESDFOutput(fixture: Fixture, cellCount: number) {
  const distances = fixture.view('float32', new Float32Array(cellCount).fill(42), OFFSET);
  const validity = fixture.view('uint32', new Uint32Array(cellCount).fill(42), OFFSET);
  const status = allocateStatus(fixture, ESDF_STATUS);
  return {
    output: {
      distances: distances.view,
      validity: validity.view,
      status: status.views as GPUTSDFESDFStatus
    },
    readDistances: () => readFloats(distances.buffer, OFFSET),
    readValidity: () => readIntegers(validity.buffer, OFFSET),
    async expectField(
      field: {distances: ArrayLike<number>; validity: Uint32Array},
      badGrid = 0,
      incomplete = 0
    ) {
      expectFloatRows(
        await readFloats(distances.buffer, OFFSET),
        field.distances,
        METRIC_TOLERANCE
      );
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual([...field.validity]);
      const usable = Number((badGrid | incomplete) === 0);
      expect(await status.read()).toEqual({
        invalidParameters: badGrid,
        inputIncomplete: incomplete,
        complete: usable,
        approximation: usable
      });
    }
  };
}

function addStandaloneESDF(
  fixture: Fixture,
  grid: OracleGrid,
  radius: number,
  distances: Float32Array,
  validity: Uint32Array,
  inputComplete?: GraphDataView<'uint32'>
) {
  const source = fixture.view('float32', distances, OFFSET);
  const observed = fixture.view('uint32', validity, OFFSET);
  const placement = fixture.view('float32', getGPUVolumeVoxelizationParameterValues(grid), OFFSET);
  const esdf = makeESDFOutput(fixture, distances.length);
  fixture.graph.add(
    new GPUTSDFESDF({
      grid: {dimensions: grid.dimensions, parameters: placement.view},
      distances: source.view,
      validity: observed.view,
      maximumDistanceInVoxels: radius,
      inputComplete,
      output: esdf.output
    })
  );
  return {source, observed, esdf};
}

function makeColor(pixelCount: number, frame: number) {
  const values = new Float32Array(pixelCount * 3);
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    values.set([(pixel % 7) / 8, frame / 4, (pixel % 3) / 4], pixel * 3);
  }
  return values;
}

it('matches the sphere oracle through three calibrated poses, keeping metric ESDF GPU-resident', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frames = [IDENTITY_POSE, SIDE_POSE, BACK_POSE].map((pose, frame) => ({
    ...renderSphereFrame(16, 13, makeSphereCamera(pose)),
    color: makeColor(16 * 13, frame)
  }));
  const options = {truncation: 0.75, maximumWeight: 2, useColor: true};
  const fusion = makeFusion(device, SPHERE_GRID, frames[0], options);
  const {fixture, volumeGrid, output, cellCount} = fusion;
  try {
    const radius = 2;
    const esdf = makeESDFOutput(fixture, cellCount);
    fixture.graph.add(
      new GPUTSDFESDF({
        grid: volumeGrid,
        distances: output.distances,
        validity: output.validity,
        maximumDistanceInVoxels: radius,
        inputComplete: output.status.complete,
        output: esdf.output
      })
    );
    let prior: ReturnType<typeof fuseDepthOnCPU> | undefined;
    for (const frame of frames) {
      fusion.writeFrame(frame);
      const expected = fuseDepthOnCPU(
        SPHERE_GRID,
        frame,
        options.truncation,
        options.maximumWeight,
        prior
      );
      const metric = computeSphereESDFOracle(SPHERE_GRID, expected, radius);
      expect(expected.count).toBeGreaterThan(0);
      expect(metric.seeds.length).toBeGreaterThan(0);
      expect([...metric.distances].some(distance => distance < 0)).toBe(true);
      await fixture.run();
      await fusion.expectVolume(expected);
      await esdf.expectField(metric);
      prior = expected;
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps state on rejected submissions and clears untouched cells on a valid reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [-0.25, -0.25, 1.25], voxelSize: 0.5, dimensions: [1, 1, 6]};
  const frame = {
    ...renderSphereFrame(1, 1, AXIAL_CAMERA),
    color: Float32Array.of(1, 0, 0),
    noDataValue: -999
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 0.5,
    maximumWeight: 1,
    reset: true,
    useColor: true
  });
  const {fixture, cellCount, volumeGrid, output} = fusion;
  try {
    const esdf = makeESDFOutput(fixture, cellCount);
    fixture.graph.add(
      new GPUTSDFESDF({
        grid: volumeGrid,
        distances: output.distances,
        validity: output.validity,
        maximumDistanceInVoxels: 2,
        inputComplete: output.status.complete,
        output: esdf.output
      })
    );
    const expected = fuseDepthOnCPU(grid, frame, 0.5, 1);
    const noMetric = {
      distances: new Float64Array(cellCount).fill(NaN),
      validity: new Uint32Array(cellCount)
    };
    await fixture.run();
    await fusion.expectVolume(expected);
    await esdf.expectField(computeSphereESDFOracle(grid, expected, 2));

    const malformedPose = packGPUPoseRecord(frame.camera.cameraToWorld);
    malformedPose[0] = -1; // Reflect the right basis only, making the pose left-handed.
    fusion.pose.buffer.write(malformedPose, OFFSET);
    await fixture.run();
    await fusion.expectVolume(expected, 1);
    await esdf.expectField(noMetric, 0, 1);

    fusion.pose.buffer.write(packGPUPoseRecord(frame.camera.cameraToWorld), OFFSET);
    fusion.inputComplete.buffer.write(Uint32Array.of(0), OFFSET);
    await fixture.run();
    await fusion.expectVolume(expected, 0, 1);
    await esdf.expectField(noMetric, 0, 1);

    const preseeded = {
      ...expected,
      distances: new Float64Array(cellCount).fill(-0.25),
      weights: new Float64Array(cellCount).fill(2),
      validity: new Uint32Array(cellCount).fill(1)
    };
    fusion.seedGeometry(preseeded.distances, preseeded.weights);
    fusion.inputComplete.buffer.write(Uint32Array.of(2), OFFSET);
    await fixture.run();
    await fusion.expectVolume(preseeded, 0, 1);
    await esdf.expectField(noMetric, 0, 1);

    fusion.inputComplete.buffer.write(Uint32Array.of(1), OFFSET);
    fusion.placement.buffer.write(Float32Array.of(0, 0, 0, 0), OFFSET);
    await fixture.run();
    await fusion.expectVolume(preseeded, 1);
    await esdf.expectField(noMetric, 1, 1);

    fusion.placement.buffer.write(getGPUVolumeVoxelizationParameterValues(grid), OFFSET);
    const missing = {...frame, depth: Float32Array.of(-999)};
    fusion.writeFrame(missing);
    await fixture.run();
    await fusion.expectVolume(fuseDepthOnCPU(grid, missing, 0.5, 1));
    await esdf.expectField(noMetric);

    const malformed = {...frame, depth: Float32Array.of(Infinity)};
    fusion.writeFrame(malformed);
    await fixture.run();
    await fusion.expectVolume(fuseDepthOnCPU(grid, malformed, 0.5, 1));
    await esdf.expectField(noMetric, 0, 1);

    const masked = {...malformed, validity: Uint32Array.of(0)};
    fusion.writeFrame(masked);
    await fixture.run();
    await fusion.expectVolume(fuseDepthOnCPU(grid, masked, 0.5, 1));
    await esdf.expectField(noMetric);
  } finally {
    fixture.destroy();
  }
});

it('keeps colour out of free space and averages a new sample after both weights saturate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [-0.25, -0.25, 1.25], voxelSize: 0.5, dimensions: [1, 1, 6]};
  const first = {...renderSphereFrame(1, 1, AXIAL_CAMERA), color: Float32Array.of(1, 0, 0)};
  const fusion = makeFusion(device, grid, first, {
    truncation: 0.5,
    maximumWeight: 1,
    useColor: true
  });
  try {
    const prior = fuseDepthOnCPU(grid, first, 0.5, 1);
    await fusion.fixture.run();
    await fusion.expectVolume(prior);
    const changed = {...first, depth: Float32Array.of(2.5), color: Float32Array.of(0, 0, 1)};
    fusion.writeFrame(changed);
    await fusion.fixture.run();
    await fusion.expectVolume(fuseDepthOnCPU(grid, changed, 0.5, 1, prior));
  } finally {
    fusion.fixture.destroy();
  }
});

it('agrees with splat axial fusion on a usable frame and preserves raster state on rejected reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [0.8125, -0.5, 1.25], voxelSize: 1, dimensions: [1, 1, 1]};
  const frame: OracleFrame = {
    width: 2,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(4, 1.5),
    validity: Uint32Array.of(1, 1)
  };
  const fusion = makeFusion(device, grid, frame, {truncation: 0.5, maximumWeight: 4, reset: true});
  const {fixture} = fusion;
  try {
    const splatDistances = fixture.view('float32', Float32Array.of(1), OFFSET);
    const splatWeights = fixture.view('float32', Float32Array.of(0), OFFSET);
    const count = fixture.view('uint32', Uint32Array.of(99), OFFSET);
    const complete = fixture.view('uint32', Uint32Array.of(99), OFFSET);
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        width: frame.width,
        height: frame.height,
        depthKind: 'z',
        depth: fixture.view('float32', frame.depth, OFFSET).view,
        validity: fixture.view('uint32', Uint32Array.of(1, 1), OFFSET).view,
        depthStatus: {
          complete: fusion.inputComplete.view,
          precisionCullCount: fixture.view('uint32', Uint32Array.of(0), OFFSET).view
        },
        camera: {
          kind: 'perspective',
          viewMatrix: SPLAT_IDENTITY_VIEW_MATRIX,
          focalLength: [1, 1],
          principalPoint: [
            pixelCentreToEdge(AXIAL_CAMERA.intrinsics[2]),
            pixelCentreToEdge(AXIAL_CAMERA.intrinsics[3])
          ],
          near: 0.25,
          far: 4
        },
        grid: {origin: grid.origin, dimensions: grid.dimensions, cellSize: grid.voxelSize},
        truncation: 0.5,
        maximumWeight: 4,
        reset: true,
        output: {
          distances: splatDistances.view,
          weights: splatWeights.view,
          status: {
            count: count.view,
            complete: complete.view,
            nonfiniteDepthCount: fixture.view('uint32', Uint32Array.of(99), OFFSET).view,
            candidateOverflow: fixture.view('uint32', Uint32Array.of(99), OFFSET).view,
            invalidParameters: fixture.view('uint32', Uint32Array.of(99), OFFSET).view
          }
        }
      })
    );
    const expected = fuseDepthOnCPU(grid, frame, 0.5, 4);
    expect([...expected.distances]).toEqual([-0.5]);
    await fixture.run();
    await fusion.expectVolume(expected);
    expect(await readFloats(splatDistances.buffer, OFFSET)).toEqual([-0.5]);
    expect(await readFloats(splatWeights.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(count.buffer, OFFSET)).toEqual([1]);

    fusion.inputComplete.buffer.write(Uint32Array.of(0), OFFSET);
    await fixture.run();
    await fusion.expectVolume(expected, 0, 1);
    expect(await readFloats(splatDistances.buffer, OFFSET)).toEqual([1]);
    expect(await readFloats(splatWeights.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(count.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rejects a voxel whose unrounded centre is behind the truncation band', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const voxelSize = 1 + 2 ** -23;
  const grid: OracleGrid = {
    origin: [-voxelSize / 2, -voxelSize / 2, 4],
    voxelSize,
    dimensions: [1, 1, 1]
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(4),
    color: Float32Array.of(1, 0, 0)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 0.5,
    maximumWeight: 4,
    useColor: true
  });
  try {
    expect(Math.fround(grid.origin[2] + voxelSize / 2)).toBe(4.5);
    const expected = fuseDepthOnCPU(grid, frame, 0.5, 4);
    expect(expected.count).toBe(0);
    expect([...expected.weights]).toEqual([0]);
    expect([...expected.color]).toEqual([0, 0, 0, 0]);
    await fusion.fixture.run();
    await fusion.expectVolume(expected);
  } finally {
    fusion.fixture.destroy();
  }
});

it('keeps the grid-to-camera subtraction remainder in the truncation decision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const truncation = 2 ** -24;
  const grid: OracleGrid = {
    origin: [-truncation, -truncation, truncation],
    voxelSize: 2 ** -23,
    dimensions: [1, 1, 1]
  };
  const camera = {...AXIAL_CAMERA, cameraToWorld: [...IDENTITY_POSE.slice(0, 11), -1]};
  const frame: OracleFrame = {width: 1, height: 1, camera, depth: Float32Array.of(1)};
  const fusion = makeFusion(device, grid, frame, {truncation, maximumWeight: 4});
  try {
    expect(Math.fround(grid.origin[2] - camera.cameraToWorld[11])).toBe(1);
    const expected = fuseDepthOnCPU(grid, frame, truncation, 4);
    expect(expected.count).toBe(0);
    expect([...expected.weights]).toEqual([0]);
    await fusion.fixture.run();
    await fusion.expectVolume(expected);
  } finally {
    fusion.fixture.destroy();
  }
});

it('uses the same resident pinhole and rotated, translated pose for point lifting and TSDF', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph} = fixture;
    const poseValues = Float32Array.of(0, 0, -1, 4, 0, 1, 0, 1, 1, 0, 0, 2);
    const pose = fixture.view('float32', poseValues, OFFSET);
    const pinhole = fixture.view('float32', Float32Array.of(2, 3, 0, 0), OFFSET);
    const depth = fixture.view('float32', Float32Array.of(NaN, 2, 2), OFFSET);
    const point = fixture.view('float32x3', new Float32Array(3), OFFSET);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'test-shared-point-lifting',
        operation: 'test-shared-point-lifting',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('cameraToWorld', pose.view),
          getWGSLKernelBinding('intrinsics', pinhole.view),
          getWGSLKernelBinding('depthValues', depth.view),
          getWGSLKernelBinding('pointOutput', point.view, 'read_write')
        ],
        declarations:
          GPU_CAMERA_GEOMETRY_WGSL +
          getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose') +
          getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole'),
        body: /* wgsl */ `
let pixel = vec2f(1.0, 0.0);
let cameraPoint = unprojectPinhole(pixel, depthValues[depthValuesOffset + 1u],
  load_intrinsics(intrinsicsOffset));
let scenePoint = applyPoseRecord(load_cameraToWorld(cameraToWorldOffset), cameraPoint);
pointOutput[pointOutputOffset] = scenePoint.x;
pointOutput[pointOutputOffset + 1u] = scenePoint.y;
pointOutput[pointOutputOffset + 2u] = scenePoint.z;
`
      })
    );

    const settings = fixture.view(
      'float32',
      getGPUDepthTSDFFusionParameterValues({
        truncation: 0.5,
        maximumWeight: 4
      }),
      OFFSET
    );
    const placement = fixture.view(
      'float32',
      getGPUVolumeVoxelizationParameterValues({
        origin: [1.5, 0.5, 2.5],
        voxelSize: 1
      }),
      OFFSET
    );
    const distances = fixture.view('float32', Float32Array.of(1, 1), OFFSET);
    const weights = fixture.view('float32', new Float32Array(2), OFFSET);
    const validity = fixture.view('uint32', new Uint32Array(2), OFFSET);
    const status = allocateStatus(fixture, FUSION_STATUS);
    graph.add(
      new GPUDepthTSDFFusion({
        image: {width: 3, height: 1},
        grid: {dimensions: [2, 1, 1], parameters: placement.view},
        depth: {
          id: 'shared-depth',
          format: 'float32',
          storage: {kind: 'buffer', values: depth.view}
        },
        cameraToWorld: pose.view,
        intrinsics: pinhole.view,
        parameters: settings.view,
        output: {
          distances: distances.view,
          weights: weights.view,
          validity: validity.view,
          status: status.views as GPUDepthTSDFFusionStatus
        }
      })
    );
    await fixture.run();
    expectFloatRows(await readFloats(point.buffer, OFFSET), [2, 1, 3], 2e-6);
    expectFloatRows(await readFloats(distances.buffer, OFFSET), [0, 1], TSDF_TOLERANCE);
    expect(await readFloats(weights.buffer, OFFSET)).toEqual([1, 1]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1, 1]);

    // A 1e-5 drift in the first rotation column is within the shared pose tolerance.
    poseValues[8] = 1.00001;
    pose.buffer.write(poseValues, OFFSET);
    await fixture.run();
    expectFloatRows(await readFloats(point.buffer, OFFSET), [2, 1, 2 + poseValues[8]], 2e-6);
    expectFloatRows(await readFloats(distances.buffer, OFFSET), [0, 1], TSDF_TOLERANCE);
    expect(await readFloats(weights.buffer, OFFSET)).toEqual([2, 2]);
    expect(await status.read()).toMatchObject({count: 2, complete: 1, invalidParameters: 0});
  } finally {
    fixture.destroy();
  }
});

it('integrates on-surface geometry while retaining colour and colour weight for an invalid RGB sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [-0.5, -0.5, 0.5], voxelSize: 1, dimensions: [1, 1, 1]};
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1),
    color: Float32Array.of(1, 0.5, 0)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 0.5,
    maximumWeight: 4,
    useColor: true
  });
  try {
    const prior = fuseDepthOnCPU(grid, frame, 0.5, 4);
    await fusion.fixture.run();
    await fusion.expectVolume(prior);

    const changed = {...frame, color: Float32Array.of(0, NaN, 1)};
    const expected = fuseDepthOnCPU(grid, changed, 0.5, 4, prior);
    expect([...expected.weights]).toEqual([2]);
    expect([...expected.color]).toEqual([1, 0.5, 0, 1]);
    fusion.writeFrame(changed);
    await fusion.fixture.run();
    await fusion.expectVolume(expected);
  } finally {
    fusion.fixture.destroy();
  }
});

it('converts calibrated off-axis range using the sampled ray and accepts a depth-only input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [2.75, -0.25, 3.25], voxelSize: 0.5, dimensions: [1, 1, 3]};
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: {...AXIAL_CAMERA, intrinsics: [1, 1, -0.75, 0]},
    range: Float32Array.of(9),
    scale: 0.5,
    offset: 0.5
  };
  const fusion = makeFusion(device, grid, frame, {truncation: 0.75, maximumWeight: 4});
  try {
    // The calibrated range is five. The pixel ray has length 1.25 and hits at z = 4.
    await fusion.fixture.run();
    await fusion.expectVolume(fuseDepthOnCPU(grid, frame, 0.75, 4));
  } finally {
    fusion.fixture.destroy();
  }
});

it('uses half-open image bounds and resolves a half-pixel tie toward the larger column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [-2, -0.5, 0.5], voxelSize: 1, dimensions: [4, 1, 1]};
  const frame: OracleFrame = {
    width: 2,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1, 1.25)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 0.5,
    maximumWeight: 4,
    staticCamera: true
  });
  try {
    const expected = fuseDepthOnCPU(grid, frame, 0.5, 4);
    expect([...expected.distances]).toEqual([1, 0, 0.5, 1]);
    expect([...expected.validity]).toEqual([0, 1, 1, 0]);
    await fusion.fixture.run();
    await fusion.expectVolume(expected);
  } finally {
    fusion.fixture.destroy();
  }
});

it('feeds the zero set into indexed marching cubes at the voxel-centre affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {origin: [-1, -1, 1.5], voxelSize: 1, dimensions: [2, 2, 2]};
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(2.25)
  };
  const fusion = makeFusion(device, grid, frame, {truncation: 1, maximumWeight: 4});
  const {fixture, output} = fusion;
  try {
    const positions = fixture.view('float32x3', new Float32Array(24), OFFSET);
    const normals = fixture.view('float32x3', new Float32Array(24), OFFSET);
    const triangleWords = fixture.view('uint32', new Uint32Array(24), OFFSET);
    const triangles = fixture.graph.createDataView(triangleWords.view.buffer, {
      format: 'uint32x3',
      length: 8,
      byteOffset: OFFSET
    });
    const sourceCellRows = fixture.view('uint32', new Uint32Array(8).fill(99), OFFSET);
    const status = allocateStatus(fixture, MESH_STATUS);
    fixture.graph.add(
      new GPUVolumeIsosurface({
        grid: getGPUDepthTSDFSurfaceGrid(grid.dimensions, grid),
        values: output.distances,
        validity: output.validity,
        output: {
          positions: positions.view,
          normals: normals.view,
          triangles,
          sourceCellRows: sourceCellRows.view,
          status: status.views as GPUVolumeIsosurfaceStatus
        }
      })
    );
    await fixture.run();
    expect(await status.read()).toEqual({
      count: 2,
      requiredCount: 2,
      vertexCount: 4,
      requiredVertexCount: 4,
      overflow: 0,
      complete: 1
    });
    const points = (await readFloats(positions.buffer, OFFSET)).slice(0, 12);
    const geometricCorners = [];
    for (let coordinate = 0; coordinate < points.length; coordinate += 3) {
      expectFloatRows([points[coordinate + 2]], [2.25], TSDF_TOLERANCE);
      geometricCorners.push(`${points[coordinate]},${points[coordinate + 1]}`);
    }
    expect(geometricCorners.sort()).toEqual(['-0.5,-0.5', '-0.5,0.5', '0.5,-0.5', '0.5,0.5']);
    expectFloatRows(
      (await readFloats(normals.buffer, OFFSET)).slice(0, 12),
      [0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1],
      TSDF_TOLERANCE
    );
    expect((await readIntegers(sourceCellRows.buffer, OFFSET)).slice(0, 2)).toEqual([0, 0]);
    const indices = (await readIntegers(triangleWords.buffer, OFFSET)).slice(0, 6);
    expect(new Set(indices)).toEqual(new Set([0, 1, 2, 3]));
    const doubledAreas = [0, 3].map(start => {
      const triangle = indices.slice(start, start + 3);
      expect(new Set(triangle).size).toBe(3);
      const [first, second, third] = triangle.map(vertex => 3 * vertex);
      const firstColumn = points[second] - points[first];
      const firstRow = points[second + 1] - points[first + 1];
      const secondColumn = points[third] - points[first];
      const secondRow = points[third + 1] - points[first + 1];
      return firstColumn * secondRow - firstRow * secondColumn;
    });
    expect(doubledAreas[0] * doubledAreas[1]).toBeGreaterThan(0);
    expect((Math.abs(doubledAreas[0]) + Math.abs(doubledAreas[1])) / 2).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('measures off-axis ESDF from one subvoxel seed and ignores unknown endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {origin: [0, 0, 0], voxelSize: 0.5, dimensions: [3, 3, 3]};
    const distances = new Float32Array(27).fill(0.75);
    const validity = new Uint32Array(27);
    for (const row of [0, 1, 13, 26]) validity[row] = 1;
    distances[0] = -0.25;
    const {source, observed, esdf} = addStandaloneESDF(fixture, grid, 2, distances, validity);
    await fixture.run();
    await esdf.expectField(computeSphereESDFOracle(grid, {distances, validity}, 2));

    // A lone zero centre is a seed without an observed neighbour of the opposite sign.
    distances[0] = 0;
    validity[1] = 0;
    validity[2] = 1;
    source.buffer.write(distances, OFFSET);
    observed.buffer.write(validity, OFFSET);
    const metric = computeSphereESDFOracle(grid, {distances, validity}, 2);
    expect(metric.distances[2]).toBe(1);
    expect(metric.validity[1]).toBe(0);
    await fixture.run();
    await esdf.expectField(metric);

    // A GPU that flushes subnormal operands still has to distinguish these signs from zero.
    const subnormalUnit = 2 ** -149;
    distances[0] = -subnormalUnit;
    distances[1] = 3 * subnormalUnit;
    validity[1] = 1;
    validity[2] = 0;
    source.buffer.write(distances, OFFSET);
    observed.buffer.write(validity, OFFSET);
    await fixture.run();
    await esdf.expectField(computeSphereESDFOracle(grid, {distances, validity}, 2));
  } finally {
    fixture.destroy();
  }
});

it('keeps strictly out-of-radius crossings invalid even when the squared sum rounds to the radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {origin: [0, 0, 0], voxelSize: 1, dimensions: [2, 2, 1]};
    const distances = Float32Array.of(-1 / 8192, 1, -1 / 8192, 1);
    const validity = Uint32Array.of(1, 1, 1, 0);
    const certificate = fixture.view('uint32', Uint32Array.of(1), OFFSET);
    const {esdf} = addStandaloneESDF(fixture, grid, 1, distances, validity, certificate.view);
    const expected = computeSphereESDFOracle(grid, {distances, validity}, 1);
    expect(Math.fround(1 + (1 / 8193) ** 2)).toBe(1);
    expect([...expected.validity]).toEqual([1, 1, 0, 0]);
    await fixture.run();
    expect((await esdf.readValidity())[2]).toBe(0);
    expect((await esdf.readDistances())[2]).toBeNaN();
    await esdf.expectField(expected);

    certificate.buffer.write(Uint32Array.of(2), OFFSET);
    await fixture.run();
    await esdf.expectField(
      {
        distances: new Float64Array(4).fill(NaN),
        validity: new Uint32Array(4)
      },
      0,
      1
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves signed subvoxel distances near either edge endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {origin: [0, 0, 0], voxelSize: 1, dimensions: [2, 1, 1]};
    const tiny = 2 ** -25;
    const distances = Float32Array.of(1, -tiny);
    const validity = Uint32Array.of(1, 1);
    const {source, esdf} = addStandaloneESDF(fixture, grid, 1, distances, validity);
    const expectedMagnitude = tiny / (1 + tiny);
    expect(Math.fround(1 / (1 + tiny))).toBe(1);
    for (const [nearEndpoint, sign] of [
      [1, -1],
      [0, 1]
    ] as const) {
      if (nearEndpoint === 0) {
        distances.set([tiny, -1]);
        source.buffer.write(distances, OFFSET);
      }
      await fixture.run();
      const actual = (await esdf.readDistances())[nearEndpoint];
      expect((await esdf.readValidity())[nearEndpoint]).toBe(1);
      expect(actual * sign).toBeGreaterThan(0);
      expectFloatRows([actual], [sign * expectedMagnitude], 2 ** -45);
      await esdf.expectField(computeSphereESDFOracle(grid, {distances, validity}, 1));
    }
  } finally {
    fixture.destroy();
  }
});

it('marks a nonzero query invalid when squared subvoxel distance underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {origin: [0, 0, 0], voxelSize: 2 ** 60, dimensions: [2, 1, 1]};
    const distances = Float32Array.of(2 ** -100, -1);
    const validity = Uint32Array.of(1, 1);
    const metric = computeSphereESDFOracle(grid, {distances, validity}, 1);
    expect(metric.distances[0]).toBe(2 ** -40);
    const {esdf} = addStandaloneESDF(fixture, grid, 1, distances, validity);
    await fixture.run();
    await esdf.expectField({
      distances: Float64Array.of(NaN, -(2 ** 60)),
      validity: Uint32Array.of(0, 1)
    });
  } finally {
    fixture.destroy();
  }
});

it('uses one resident inverted pose and pinhole for unprojection, TSDF, surface and ESDF', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph} = fixture;
  const grid: OracleGrid = {origin: [11.5, 1, 2], voxelSize: 1, dimensions: [2, 2, 2]};
  // From world to camera: (3 - worldZ, worldY - 2, worldX - 10).
  const worldToCamera = fixture.view(
    'float32',
    packGPUPoseRecord([0, 0, -1, 3, 0, 1, 0, -2, 1, 0, 0, -10]),
    OFFSET
  );
  try {
    const cameraToWorld = fixture.view(
      'float32',
      new Float32Array(GPU_POSE_RECORD_LAYOUT.wordCount),
      OFFSET
    );
    const poseStatus = fixture.view('uint32', Uint32Array.of(99), OFFSET);
    const frameComplete = fixture.view('uint32', Uint32Array.of(1), OFFSET);
    const inputComplete = fixture.view('uint32', Uint32Array.of(99), OFFSET);
    graph.add(
      new GPUPoseRecordConvert({
        mode: 'invert',
        poseCount: 1,
        records: worldToCamera.view,
        output: {records: cameraToWorld.view, rowStatus: poseStatus.view}
      })
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'mapping-input-status',
        operation: 'MappingCompositionFixture',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('poseStatus', poseStatus.view),
          getWGSLKernelBinding('frameComplete', frameComplete.view),
          getWGSLKernelBinding('inputComplete', inputComplete.view, 'read_write')
        ],
        body: `
let usable = poseStatus[poseStatusOffset] == ${GPU_POSE_RECORD_CONVERT_ROW_STATUS.ok}u &&
  frameComplete[frameCompleteOffset] == 1u;
inputComplete[inputCompleteOffset] = select(0u, 1u, usable);`
      })
    );

    const image = {width: 2, height: 2};
    const intrinsics = fixture.view(
      'float32',
      packGPUPinholeRecord({fx: 2, fy: 2, cx: 0.5, cy: 0.5}),
      OFFSET
    );
    const samples = fixture.view('float32', Float32Array.of(2.125, 2.375, 2.125, 2.375), OFFSET);
    const depth = {
      id: 'rotated-camera-depth',
      format: 'float32',
      storage: {kind: 'buffer', values: samples.view}
    } as const;
    const camera = {
      cameraToWorld: cameraToWorld.view,
      intrinsics: intrinsics.view,
      inputComplete: inputComplete.view
    };
    const positions = fixture.view('float32x3', new Float32Array(12), OFFSET);
    const pointValidity = fixture.view('uint32', new Uint32Array(4), OFFSET);
    const pixelRows = fixture.view('uint32', new Uint32Array(4).fill(99), OFFSET);
    const pointStatus = allocateStatus(fixture, [
      'complete',
      'approximation',
      'converged',
      'iterationLimitReached'
    ]);
    const pointComplete = pointStatus.views.complete;
    graph.add(
      new GPUDepthUnprojection({
        ...camera,
        depth,
        grid: image,
        output: {
          positions: positions.view,
          validity: pointValidity.view,
          pixelRows: pixelRows.view,
          status: {
            complete: pointComplete,
            approximation: pointStatus.views.approximation,
            converged: pointStatus.views.converged,
            iterationLimitReached: pointStatus.views.iterationLimitReached
          }
        }
      })
    );

    const volumeGrid = {
      dimensions: grid.dimensions,
      parameters: fixture.view('float32', getGPUVolumeVoxelizationParameterValues(grid), OFFSET)
        .view
    };
    const distances = fixture.view('float32', new Float32Array(8), OFFSET);
    const weights = fixture.view('float32', new Float32Array(8), OFFSET);
    const validity = fixture.view('uint32', new Uint32Array(8), OFFSET);
    const fusionStatus = allocateStatus(fixture, FUSION_STATUS);
    const fusionOutput = {
      distances: distances.view,
      validity: validity.view,
      weights: weights.view,
      status: fusionStatus.views as GPUDepthTSDFFusionStatus
    };
    graph.add(
      new GPUDepthTSDFFusion({
        ...camera,
        depth,
        image,
        reset: true,
        grid: volumeGrid,
        truncation: 2,
        maximumWeight: 1,
        output: fusionOutput
      })
    );

    const meshPositions = fixture.view('float32x3', new Float32Array(24), OFFSET);
    const triangleWords = fixture.view('uint32', new Uint32Array(24), OFFSET);
    const meshStatus = allocateStatus(fixture, MESH_STATUS);
    graph.add(
      new GPUVolumeIsosurface({
        grid: getGPUDepthTSDFSurfaceGrid(grid.dimensions, grid),
        values: fusionOutput.distances,
        validity: fusionOutput.validity,
        output: {
          positions: meshPositions.view,
          normals: fixture.view('float32x3', new Float32Array(24), OFFSET).view,
          triangles: graph.createDataView(triangleWords.view.buffer, {
            format: 'uint32x3',
            length: 8,
            byteOffset: OFFSET
          }),
          sourceCellRows: fixture.view('uint32', new Uint32Array(8), OFFSET).view,
          status: meshStatus.views as GPUVolumeIsosurfaceStatus
        }
      })
    );

    const esdf = makeESDFOutput(fixture, 8);
    graph.add(
      new GPUTSDFESDF({
        grid: volumeGrid,
        distances: fusionOutput.distances,
        validity: fusionOutput.validity,
        inputComplete: fusionOutput.status.complete,
        maximumDistanceInVoxels: 1,
        output: esdf.output
      })
    );

    // The current frame fills both x planes. Column 1 covers z=2.5, column 0 covers z=3.5.
    // Each nearest ESDF seed is on the same x edge. TSDF divides the axial residual by 2 m.
    const metricDistances = [0.375, -0.625, 0.375, -0.625, 0.125, -0.875, 0.125, -0.875];
    const normalizedDistances = [
      0.1875, -0.3125, 0.1875, -0.3125, 0.0625, -0.4375, 0.0625, -0.4375
    ];
    const depthPoints = [
      12.125, 1.46875, 3.53125, 12.375, 1.40625, 2.40625, 12.125, 2.53125, 3.53125, 12.375, 2.59375,
      2.40625
    ];
    await fixture.run();
    expectFloatRows(await readFloats(positions.buffer, OFFSET), depthPoints, METRIC_TOLERANCE);
    expect(await readIntegers(pixelRows.buffer, OFFSET)).toEqual([0, 1, 2, 3]);
    expect(await readIntegers(pointValidity.buffer, OFFSET)).toEqual([1, 1, 1, 1]);
    expect(await readFloats(weights.buffer, OFFSET)).toEqual(new Array<number>(8).fill(1));
    expectFloatRows(
      await readFloats(distances.buffer, OFFSET),
      normalizedDistances,
      TSDF_TOLERANCE
    );
    await esdf.expectField({distances: metricDistances, validity: new Uint32Array(8).fill(1)});
    expect(await meshStatus.read()).toEqual({
      count: 2,
      requiredCount: 2,
      vertexCount: 4,
      requiredVertexCount: 4,
      overflow: 0,
      complete: 1
    });
    const mesh = (await readFloats(meshPositions.buffer, OFFSET)).slice(0, 12);
    const triangleIndices = (await readIntegers(triangleWords.buffer, OFFSET)).slice(0, 6);
    expect(
      Array.from({length: 4}, (_, row) => mesh.slice(3 * row, 3 * row + 3).join(',')).sort()
    ).toEqual(['12.125,1.5,3.5', '12.125,2.5,3.5', '12.375,1.5,2.5', '12.375,2.5,2.5']);

    // Invalidate a later observation independently of camera geometry. The persistent surface
    // still uses the preceding volume. ESDF is gated by the latest fusion certificate.
    frameComplete.buffer.write(Uint32Array.of(0), OFFSET);
    await fixture.run();
    expect(await readIntegers(pointValidity.buffer, OFFSET)).toEqual([0, 0, 0, 0]);
    expect(await pointStatus.read()).toMatchObject({complete: 0});
    expect(await fusionStatus.read()).toMatchObject({complete: 0, inputIncomplete: 1, count: 0});
    expectFloatRows(
      await readFloats(distances.buffer, OFFSET),
      normalizedDistances,
      TSDF_TOLERANCE
    );
    expect(await meshStatus.read()).toMatchObject({count: 2, complete: 1});
    expect((await readFloats(meshPositions.buffer, OFFSET)).slice(0, 12)).toEqual(mesh);
    expect((await readIntegers(triangleWords.buffer, OFFSET)).slice(0, 6)).toEqual(triangleIndices);
    await esdf.expectField(
      {distances: new Float32Array(8).fill(NaN), validity: new Uint32Array(8)},
      0,
      1
    );

    frameComplete.buffer.write(Uint32Array.of(1), OFFSET);
    worldToCamera.buffer.write(Float32Array.of(1), OFFSET + 2 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect(await readIntegers(poseStatus.buffer, OFFSET)).toEqual([
      GPU_POSE_RECORD_CONVERT_ROW_STATUS.invalidInput
    ]);
    expect(await readIntegers(inputComplete.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(pointValidity.buffer, OFFSET)).toEqual([0, 0, 0, 0]);
    expect(await fusionStatus.read()).toMatchObject({complete: 0, inputIncomplete: 1, count: 0});
    expectFloatRows(
      await readFloats(distances.buffer, OFFSET),
      normalizedDistances,
      TSDF_TOLERANCE
    );
    expect((await readFloats(meshPositions.buffer, OFFSET)).slice(0, 12)).toEqual(mesh);
    expect((await readIntegers(triangleWords.buffer, OFFSET)).slice(0, 6)).toEqual(triangleIndices);
  } finally {
    fixture.destroy();
  }
});
