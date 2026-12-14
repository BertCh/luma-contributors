// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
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
  createSeededDepthSamples,
  createSeededESDFSamples,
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
    pinhole,
    band,
    placement,
    readDistances: () => readFloats(distances.buffer, OFFSET),
    readDistanceBits: () => readIntegers(distances.buffer, OFFSET),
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
  return {source, observed, esdf, placement};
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
    const {source, esdf, placement} = addStandaloneESDF(
      fixture,
      grid,
      1,
      distances,
      validity,
      certificate.view
    );
    const expected = computeSphereESDFOracle(grid, {distances, validity}, 1);
    expect(Math.fround(1 + (1 / 8193) ** 2)).toBe(1);
    expect([...expected.validity]).toEqual([1, 1, 0, 0]);
    await fixture.run();
    expect((await esdf.readValidity())[2]).toBe(0);
    expect((await esdf.readDistances())[2]).toBeNaN();
    await esdf.expectField(expected);

    // The transverse offset already consumes the radius. A positive axial square
    // excludes this query even when the square itself is below binary32 range.
    source.buffer.write(Float32Array.of(-(2 ** -100), 1, -(2 ** -100), 1), OFFSET);
    await fixture.run();
    expect((await esdf.readValidity()).slice(2)).toEqual([0, 0]);
    expect((await esdf.readDistances())[2]).toBeNaN();
    source.buffer.write(distances, OFFSET);

    certificate.buffer.write(Uint32Array.of(2), OFFSET);
    await fixture.run();
    const missing = {distances: new Float64Array(4).fill(NaN), validity: new Uint32Array(4)};
    await esdf.expectField(missing, 0, 1);
    placement.buffer.write(Float32Array.of(0, 0, 0, 0), OFFSET);
    await fixture.run();
    await esdf.expectField(missing, 1, 1);
    certificate.buffer.write(Uint32Array.of(1), OFFSET);
    await fixture.run();
    await esdf.expectField(missing, 1, 0);
    placement.buffer.write(getGPUVolumeVoxelizationParameterValues(grid), OFFSET);
    await fixture.run();
    await esdf.expectField(expected);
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

it('does not certify an ESDF surface for a strictly positive dyadic TSDF observation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-0.5, -0.5, -0.25],
    voxelSize: 1
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(0.25 + 2 ** -25)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 1 / 32,
    maximumWeight: 4
  });
  try {
    const esdf = makeESDFOutput(fusion.fixture, 1);
    fusion.fixture.graph.add(
      new GPUTSDFESDF({
        grid: fusion.volumeGrid,
        distances: fusion.output.distances,
        validity: fusion.output.validity,
        inputComplete: fusion.output.status.complete,
        maximumDistanceInVoxels: 1,
        output: esdf.output
      })
    );
    await fusion.fixture.run();
    const expected = fuseDepthOnCPU(grid, frame, 1 / 32, 4);
    await fusion.expectVolume(expected);
    expect(await fusion.readDistances()).toEqual([2 ** -20]); // (depth - 1/4) / (1/32)
    await esdf.expectField({distances: [NaN], validity: Uint32Array.of(0)});
  } finally {
    fusion.fixture.destroy();
  }
});

it('distinguishes the last point below a rounded half-pixel tie from the tie itself', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-(2 ** -26), -0.5, 0.5],
    voxelSize: 1
  };
  const frame: OracleFrame = {
    width: 2,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1, 2)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 1,
    maximumWeight: 4,
    reset: true
  });
  try {
    await fusion.fixture.run();
    expect(await fusion.readDistances()).toEqual([0]);
    await fusion.expectVolume(fuseDepthOnCPU(grid, frame, 1, 4));
    const tie: OracleGrid = {...grid, origin: [0, -0.5, 0.5]};
    fusion.placement.buffer.write(getGPUVolumeVoxelizationParameterValues(tie), OFFSET);
    await fusion.fixture.run();
    expect(await fusion.readDistances()).toEqual([1]);
    await fusion.expectVolume(fuseDepthOnCPU(tie, frame, 1, 4));
  } finally {
    fusion.fixture.destroy();
  }
});

it('rejects the second layer when 1.5 times the voxel size rounds down onto the truncation face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const voxelSize = 1 + 3 * 2 ** -23;
  const grid: OracleGrid = {
    dimensions: [1, 1, 2],
    origin: [-voxelSize / 2, -voxelSize / 2, 0],
    voxelSize
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1 + 4 * 2 ** -23)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 0.5,
    maximumWeight: 4
  });
  try {
    // Layer 1 is 1/2 + 2^-24 behind the sample. Layer 0 is in free space.
    await fusion.fixture.run();
    await fusion.expectVolume({
      distances: Float64Array.of(1, 1),
      weights: Float64Array.of(1, 0),
      validity: Uint32Array.of(1, 0),
      color: new Float64Array(8),
      count: 1,
      invalidCount: 0
    });
  } finally {
    fusion.fixture.destroy();
  }
});

it('rejects a crossing whose axial squared correction alone rounds onto the radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {
      dimensions: [3, 2, 2],
      origin: [0, 0, 0],
      voxelSize: 1
    };
    const distances = new Float32Array(12);
    distances[0] = 1;
    distances[10] = 0.7071068286895752;
    distances[11] = -1;
    const validity = new Uint32Array(12);
    for (const row of [0, 10, 11]) validity[row] = 1;
    const {esdf} = addStandaloneESDF(fixture, grid, 2, distances, validity);
    const fraction = distances[10] / (1 + distances[10]);
    expect((1 + fraction) ** 2 + 2).toBeGreaterThan(4);
    await fixture.run();
    expect((await esdf.readValidity())[0]).toBe(0);
    expect((await esdf.readDistances())[0]).toBeNaN();
    await esdf.expectField(computeSphereESDFOracle(grid, {distances, validity}, 2));
  } finally {
    fixture.destroy();
  }
});

it('rejects the same out-of-tolerance shear through the resident TSDF pose view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-0.5, -0.5, 0.5],
    voxelSize: 1
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 1,
    maximumWeight: 4,
    reset: true
  });
  try {
    const shear = Float32Array.from(IDENTITY_POSE);
    shear[1] = 0.0020005;
    const offDiagonal = Math.fround(Math.sqrt(0.002));
    const gramDiagonal = Float32Array.of(1, -offDiagonal, 0, 0, offDiagonal, 1, 0, 0, 0, 0, 1, 0);
    for (const encoded of [shear, gramDiagonal]) {
      fusion.pose.buffer.write(encoded, OFFSET);
      await fusion.fixture.run();
      await fusion.expectVolume(
        {
          distances: Float64Array.of(1),
          weights: Float64Array.of(0),
          validity: Uint32Array.of(0),
          color: new Float64Array(4),
          count: 0,
          invalidCount: 0
        },
        1
      );
    }
  } finally {
    fusion.fixture.destroy();
  }
});

it('retains malformed observed TSDF state without certifying it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-0.5, -0.5, 0.5],
    voxelSize: 1
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(1.25)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 1,
    maximumWeight: 4
  });
  try {
    fusion.seedGeometry([NaN], [1]);
    await fusion.fixture.run();
    await fusion.expectVolume({
      distances: Float64Array.of(NaN),
      weights: Float64Array.of(1),
      validity: Uint32Array.of(0),
      color: new Float64Array(4),
      count: 0,
      invalidCount: 1
    });
  } finally {
    fusion.fixture.destroy();
  }
});

it('matches 24 signed-depth and range cases per form with one replay pipeline each', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const asRange of [false, true]) {
    const cases = createSeededDepthSamples(asRange);
    const [first] = cases;
    const fusion = makeFusion(device, first.grid, first.frame, {
      truncation: first.truncation,
      maximumWeight: first.maximumWeight,
      reset: true
    });
    try {
      for (const {grid, frame, expected} of cases) {
        fusion.placement.buffer.write(getGPUVolumeVoxelizationParameterValues(grid), OFFSET);
        fusion.writeFrame(frame);
        await fusion.fixture.run();
        // Projection and the lookup are exact here. Even 48 f32 roundoff units at
        // the largest sample (under 3.25 m) divided by the band (9/16 m) give < 2e-5.
        await fusion.expectVolume(expected);
      }
      const last = await fusion.readDistanceBits();
      await fusion.fixture.run();
      expect(await fusion.readDistanceBits()).toEqual(last);
    } finally {
      fusion.fixture.destroy();
    }
  }
}, 45_000);

it('matches 24 single-crossing metric ESDF fields through one replay pipeline', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const cases = createSeededESDFSamples();
  try {
    const [first] = cases;
    const {source, observed, esdf} = addStandaloneESDF(
      fixture,
      first.grid,
      first.radius,
      first.distances,
      first.validity
    );
    for (const {distances, validity, expected} of cases) {
      source.buffer.write(distances, OFFSET);
      observed.buffer.write(validity, OFFSET);
      await fixture.run();
      // One interpolation and the three axis contributions give fewer than 32 binary32
      // roundoff units at the largest admitted metric distance (2 * 3/8 m).
      expectFloatRows(await esdf.readDistances(), expected.distances, 32 * 2 ** -24 * 0.75);
      await esdf.expectField(expected);
    }
  } finally {
    fixture.destroy();
  }
}, 45_000);

it('samples the final pixel of the largest declared image axis and excludes its upper face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-0.5, -0.5, 0.5],
    voxelSize: 1
  };
  const depth = new Float32Array(8192).fill(Infinity);
  depth[8191] = 1.5;
  const frame: OracleFrame = {
    width: depth.length,
    height: 1,
    depth,
    camera: {...AXIAL_CAMERA, intrinsics: [1, 1, 8190.5, 0]}
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: 1,
    maximumWeight: 1,
    reset: true
  });
  try {
    await fusion.fixture.run();
    await fusion.expectVolume({
      distances: Float64Array.of(0.5),
      weights: Float64Array.of(1),
      color: new Float64Array(4),
      validity: Uint32Array.of(1),
      count: 1,
      invalidCount: 0
    });
    fusion.writeFrame({
      ...frame,
      camera: {...AXIAL_CAMERA, intrinsics: [1, 1, 8191.5, 0]}
    });
    await fusion.fixture.run();
    await fusion.expectVolume({
      distances: Float64Array.of(1),
      weights: Float64Array.of(0),
      color: new Float64Array(4),
      validity: Uint32Array.of(0),
      count: 0,
      invalidCount: 0
    });
  } finally {
    fusion.fixture.destroy();
  }
});

it('includes the last cell within the maximum ESDF radius and excludes the next cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: OracleGrid = {
      dimensions: [34, 1, 1],
      origin: [0, 0, 0],
      voxelSize: 0.25
    };
    const distances = new Float32Array(34).fill(0.5);
    distances[0] = 0;
    const validity = new Uint32Array(34);
    validity[0] = validity[32] = validity[33] = 1;
    const {esdf} = addStandaloneESDF(fixture, grid, 32, distances, validity);
    const expected = {
      distances: new Float64Array(34).fill(NaN),
      validity: new Uint32Array(34)
    };
    expected.distances[0] = 0;
    expected.distances[32] = 8;
    expected.validity[0] = expected.validity[32] = 1;
    await fixture.run();
    await esdf.expectField(expected);
  } finally {
    fixture.destroy();
  }
});

function addFusionESDF(fusion: ReturnType<typeof makeFusion>, radius = 1) {
  const esdf = makeESDFOutput(fusion.fixture, fusion.cellCount);
  fusion.fixture.graph.add(
    new GPUTSDFESDF({
      grid: fusion.volumeGrid,
      distances: fusion.output.distances,
      validity: fusion.output.validity,
      inputComplete: fusion.output.status.complete,
      maximumDistanceInVoxels: radius,
      output: esdf.output
    })
  );
  return esdf;
}

it('keeps exact off-axis range surfaces as zero seeds for neighbouring ESDF queries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 800;
  const height = 240;
  const ranges = new Float32Array(width * height).fill(3.25);
  const frame: OracleFrame = {
    width,
    height,
    camera: {...AXIAL_CAMERA, intrinsics: [600, 600, 200, 120]},
    range: ranges
  };
  const grid: OracleGrid = {
    dimensions: [1, 1, 2],
    origin: [1.125, -0.125, 2.625],
    voxelSize: 0.25
  };
  const fusion = makeFusion(device, grid, frame, {truncation: 1, maximumWeight: 1, reset: true});
  try {
    const esdf = addFusionESDF(fusion, 4);
    for (const [x, z, range] of [
      [1.25, 3, 3.25],
      [2, 3.75, 4.25],
      [1.75, 6, 6.25]
    ]) {
      // Each triple is dyadic and Pythagorean. The second centre projects to an integer pixel.
      expect(x * x + z * z).toBe(range * range);
      const column = 200 + (600 * x) / z;
      expect(Number.isInteger(column)).toBe(true);
      const placement: OracleGrid = {...grid, origin: [x - 0.125, -0.125, z - 0.375]};
      ranges.fill(range);
      fusion.writeFrame(frame);
      fusion.placement.buffer.write(getGPUVolumeVoxelizationParameterValues(placement), OFFSET);
      await fusion.fixture.run();
      expect((await fusion.readDistances())[0]).toBeGreaterThan(0);
      expect((await fusion.readDistanceBits())[1]).toBe(0);
      await fusion.expectVolume(fuseDepthOnCPU(placement, frame, 1, 1));
      expect(await esdf.readDistances()).toEqual([0.25, 0]);
      await esdf.expectField({distances: [0.25, 0], validity: Uint32Array.of(1, 1)});
    }
  } finally {
    fusion.fixture.destroy();
  }
});

it('preserves calibrated axial and range residuals before the ESDF seed decision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const truncation = 2 ** -25;
  const grid: OracleGrid = {dimensions: [1, 1, 1], origin: [-0.5, -0.5, 0.5], voxelSize: 1};
  const cases: OracleFrame[] = [
    {
      width: 1,
      height: 1,
      camera: AXIAL_CAMERA,
      depth: Float32Array.of(1),
      scale: 1,
      offset: truncation
    },
    {
      width: 1,
      height: 1,
      camera: {...AXIAL_CAMERA, intrinsics: [1, 1, -(2 ** -13), 0]},
      range: Float32Array.of(1)
    }
  ];
  for (const frame of cases) {
    const fusion = makeFusion(device, grid, frame, {truncation, maximumWeight: 1});
    try {
      const esdf = addFusionESDF(fusion);
      await fusion.fixture.run();
      const actual = (await fusion.readDistances())[0];
      if (frame.range === undefined) {
        expect(actual).toBe(1);
      } else {
        // Rationalize 1/sqrt(1+x²) - 1 so the reference keeps the small difference.
        const square = 2 ** -26;
        const length = Math.sqrt(1 + square);
        const wanted = -square / (length * (length + 1) * truncation);
        expect(actual).toBeLessThan(0);
        // The candidate and stable denominator use fewer than 16 binary32 rounding units.
        expect(Math.abs(actual - wanted)).toBeLessThanOrEqual(16 * 2 ** -24 * Math.abs(wanted));
      }
      await fusion.expectVolume(fuseDepthOnCPU(grid, frame, truncation, 1));
      await esdf.expectField({distances: [NaN], validity: Uint32Array.of(0)});
    } finally {
      fusion.fixture.destroy();
    }
  }
});

it('repicks the projected sample after a voxel product cancels a grid origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const size = 1 + 3 * 2 ** -23;
  const grid: OracleGrid = {
    dimensions: [2, 1, 1],
    origin: [-Math.fround(1.5 * size), -size / 2, 1 / 16 - size / 2],
    voxelSize: size
  };
  const frame: OracleFrame = {
    width: 2,
    height: 1,
    camera: {
      ...AXIAL_CAMERA,
      intrinsics: [2 ** 20, 1, 0, 0]
    },
    depth: Float32Array.of(1 / 16, 1 + 1 / 16)
  };
  const fusion = makeFusion(device, grid, frame, {truncation: 1, maximumWeight: 1});
  try {
    const esdf = addFusionESDF(fusion);
    expect((grid.origin[0] + 1.5 * size) * 2 ** 20 * 16).toBe(1);
    await fusion.fixture.run();
    expect(await fusion.readDistances()).toEqual([1, 1]);
    await fusion.expectVolume({
      distances: Float64Array.of(1, 1),
      weights: Float64Array.of(0, 1),
      validity: Uint32Array.of(0, 1),
      color: new Float64Array(8),
      count: 1,
      invalidCount: 0
    });
    await esdf.expectField({distances: [NaN, NaN], validity: Uint32Array.of(0, 0)});
  } finally {
    fusion.fixture.destroy();
  }
});

it('keeps an observed zero surface under a large common camera and grid translation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const halfSize = 2 ** -62;
  const grid: OracleGrid = {
    dimensions: [1, 1, 1],
    origin: [-halfSize, -halfSize, 0],
    voxelSize: 2 * halfSize
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: AXIAL_CAMERA,
    depth: Float32Array.of(halfSize)
  };
  const fusion = makeFusion(device, grid, frame, {
    truncation: halfSize,
    maximumWeight: 1,
    reset: true
  });
  try {
    const esdf = addFusionESDF(fusion);
    for (const translation of [0, 2 ** 60]) {
      const placement = {...grid, origin: [-halfSize, -halfSize, translation] as const};
      fusion.placement.buffer.write(getGPUVolumeVoxelizationParameterValues(placement), OFFSET);
      fusion.writeFrame({
        ...frame,
        camera: {...AXIAL_CAMERA, cameraToWorld: [...IDENTITY_POSE.slice(0, 11), translation]}
      });
      await fusion.fixture.run();
      expect(await fusion.readDistanceBits()).toEqual([0]);
      await fusion.expectVolume({
        distances: Float64Array.of(0),
        weights: Float64Array.of(1),
        validity: Uint32Array.of(1),
        color: new Float64Array(4),
        count: 1,
        invalidCount: 0
      });
      await esdf.expectField({distances: [0], validity: Uint32Array.of(1)});
    }
  } finally {
    fusion.fixture.destroy();
  }
});

it('rejects the same resident shear in both TSDF and depth unprojection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: OracleGrid = {dimensions: [1, 1, 1], origin: [-0.5, -0.5, 0.5], voxelSize: 1};
  const frame: OracleFrame = {width: 1, height: 1, camera: AXIAL_CAMERA, depth: Float32Array.of(1)};
  const fusion = makeFusion(device, grid, frame, {truncation: 1, maximumWeight: 1});
  try {
    const {fixture} = fusion;
    const pointValidity = fixture.view('uint32', Uint32Array.of(99), OFFSET);
    const pointStatus = allocateStatus(fixture, [
      'complete',
      'approximation',
      'converged',
      'iterationLimitReached'
    ]);
    fixture.graph.add(
      new GPUDepthUnprojection({
        cameraToWorld: fusion.pose.view,
        intrinsics: fusion.pinhole.view,
        inputComplete: fusion.inputComplete.view,
        depth: fusion.band,
        grid: {width: 1, height: 1},
        output: {
          positions: fixture.view('float32x3', new Float32Array(3), OFFSET).view,
          validity: pointValidity.view,
          pixelRows: fixture.view('uint32', Uint32Array.of(99), OFFSET).view,
          status: pointStatus.views
        }
      })
    );
    const shear = Float32Array.from(IDENTITY_POSE);
    shear[1] = 0.0020005;
    fusion.pose.buffer.write(shear, OFFSET);
    await fixture.run();
    await fusion.expectVolume(
      {
        distances: Float64Array.of(1),
        weights: Float64Array.of(0),
        validity: Uint32Array.of(0),
        color: new Float64Array(4),
        count: 0,
        invalidCount: 0
      },
      1
    );
    expect.soft(await readIntegers(pointValidity.buffer, OFFSET)).toEqual([0]);
    expect.soft((await pointStatus.read()).complete).toBe(0);

    // This Gram entry exceeds the rounded-down float32 cutoff and is below 1/500.
    const control = Float32Array.from(IDENTITY_POSE);
    control[1] = Math.fround(0.002) - 2 ** -32;
    control[4] = 2 ** -34;
    fusion.pose.buffer.write(control, OFFSET);
    await fixture.run();
    await fusion.expectVolume({
      distances: Float64Array.of(0),
      weights: Float64Array.of(1),
      validity: Uint32Array.of(1),
      color: new Float64Array(4),
      count: 1,
      invalidCount: 0
    });
    expect(await readIntegers(pointValidity.buffer, OFFSET)).toEqual([1]);
    expect((await pointStatus.read()).complete).toBe(1);
  } finally {
    fusion.fixture.destroy();
  }
});
