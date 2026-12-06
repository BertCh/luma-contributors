// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_POSE_RECORD_LAYOUT,
  packGPUBrownConradyRecord,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  packGPUQuaternionPoseRecord,
  pixelEdgeToCentre
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  GPU_POSE_RECORD_CONVERT_ROW_STATUS
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {
  GPUDepthUnprojection,
  GPUDepthUnprojectionOperation,
  getGPUDepthUnprojectionOptionsValues,
  getGPUDepthUnprojectionParameterValues,
  type GPUDepthUnprojectionDepthKind,
  type GPUDepthUnprojectionParameters
} from '../../../src/raster-analysis/depth-unprojection/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  bracketFoldedLensRoot,
  makeDistortedDepthFixture,
  makeStridedDepthFixture,
  unprojectDepthReference
} from './depth-unprojection-reference';

const STATUS_NAMES = ['complete', 'approximation', 'converged', 'iterationLimitReached'] as const;

function expectFloats(actual: ArrayLike<number>, expected: readonly number[], tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `word ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `word ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function createTestGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function attach<Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'>(
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset = 0
  ) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {
        id: `depth-unprojection-buffer-${buffers.length}`,
        byteLength: buffer.byteLength,
        usage: buffer.usage
      },
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset})};
  }
  function makeScalar() {
    return attach(createOutputBuffer(device, 1), 'uint32', 1);
  }
  return {graph, buffers, attach, makeScalar};
}

it('feeds packed XYZ and validity into the coordinate adapter and rewrites holes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, buffers, attach, makeScalar} = createTestGraph(device);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const fixture = makeStridedDepthFixture();
  const pixelCount = 15;
  const pointCount = 6;
  const sentinel = 237;

  try {
    const depth = attach(createInputBuffer(device, fixture.depth), 'float32', pixelCount);
    const depthValidity = attach(createInputBuffer(device, fixture.mask), 'uint32', pixelCount);
    const parameterValues = getGPUDepthUnprojectionParameterValues(fixture.parameters);
    const parameters = attach(
      createInputBuffer(device, parameterValues),
      'float32',
      parameterValues.length
    );
    const inputComplete = attach(createInputBuffer(device, Uint32Array.of(1)), 'uint32', 1);
    const colors = attach(createInputBuffer(device, fixture.colors), 'float32x4', pixelCount);
    const normals = attach(createInputBuffer(device, fixture.normals), 'float32x3', pixelCount);
    const colorMask = attach(createInputBuffer(device, fixture.colorMask), 'uint32', pixelCount);
    const normalMask = attach(createInputBuffer(device, fixture.normalMask), 'uint32', pixelCount);
    const positionWords = pointCount * 3;
    const completeWord = positionWords + 2;
    const positions = attach(
      createOutputBuffer(device, completeWord + 1),
      'float32x3',
      pointCount,
      4
    );
    positions.buffer.write(new Float32Array(positionWords + 2).fill(sentinel));
    const pixelRows = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const validity = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const gatheredColors = attach(
      createOutputBuffer(device, pointCount * 4),
      'float32x4',
      pointCount
    );
    const gatheredNormals = attach(
      createOutputBuffer(device, pointCount * 3),
      'float32x3',
      pointCount
    );
    const colorValidity = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const normalValidity = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const status = {
      complete: graph.createDataView(positions.view.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: completeWord * Uint32Array.BYTES_PER_ELEMENT
      }),
      approximation: makeScalar(),
      converged: makeScalar(),
      iterationLimitReached: makeScalar()
    };

    const unprojection = new GPUDepthUnprojection({
      grid: {width: fixture.width, height: fixture.height},
      stride: fixture.stride,
      maximumIterations: 0,
      depth: {
        id: 'depth',
        format: 'float32',
        storage: {kind: 'buffer', values: depth.view},
        validity: depthValidity.view
      },
      parameters: parameters.view,
      inputComplete: inputComplete.view,
      colors: colors.view,
      normals: normals.view,
      colorValidity: colorMask.view,
      normalValidity: normalMask.view,
      output: {
        positions: positions.view,
        pixelRows: pixelRows.view,
        validity: validity.view,
        colors: gatheredColors.view,
        normals: gatheredNormals.view,
        colorValidity: colorValidity.view,
        normalValidity: normalValidity.view,
        status: {
          complete: status.complete,
          approximation: status.approximation.view,
          converged: status.converged.view,
          iterationLimitReached: status.iterationLimitReached.view
        }
      }
    });
    graph.add(unprojection);
    const horizontal = attach(createOutputBuffer(device, pointCount * 2), 'float32x2', pointCount);
    const elevations = attach(createOutputBuffer(device, pointCount), 'float32', pointCount);
    const pointRows = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const horizontalValidity = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const elevationValidity = attach(createOutputBuffer(device, pointCount), 'uint32', pointCount);
    const pointViewsComplete = makeScalar();
    graph.add(
      new GPUPointCloudCoordinateViews({
        positions: positions.view,
        mask: validity.view,
        spatialContext: unprojection.spatialContext,
        output: {
          positions: horizontal.view,
          elevations: elevations.view,
          sourceRows: pointRows.view,
          validity: horizontalValidity.view,
          elevationValidity: elevationValidity.view,
          status: {complete: pointViewsComplete.view}
        }
      })
    );
    compiled = graph.compile();

    async function expectFrame(
      expected: ReturnType<typeof unprojectDepthReference>,
      complete: number,
      approximation = 0,
      iterationLimitReached = 0
    ) {
      const packed = await readFloat32(positions.buffer, completeWord);
      const pointWords = packed.slice(1, -1);
      expect(packed[0]).toBe(sentinel);
      expect(packed[positionWords + 1]).toBe(sentinel);
      expectFloats(
        pointWords,
        expected.flatMap(row => row.position),
        2e-6
      );
      expect(await readUint32(pixelRows.buffer)).toEqual(expected.map(row => row.pixelRow));
      expect(await readUint32(validity.buffer)).toEqual(expected.map(row => row.validity));
      expect(await readFloat32(gatheredColors.buffer)).toEqual(expected.flatMap(row => row.color));
      expectFloats(
        await readFloat32(gatheredNormals.buffer),
        expected.flatMap(row => row.normal),
        2e-6
      );
      expect(await readUint32(colorValidity.buffer)).toEqual(
        expected.map(row => row.colorValidity)
      );
      expect(await readUint32(normalValidity.buffer)).toEqual(
        expected.map(row => row.normalValidity)
      );
      expect(await readFloat32(horizontal.buffer)).toEqual(
        expected.flatMap((row, index) =>
          row.validity ? pointWords.slice(3 * index, 3 * index + 2) : [NaN, NaN]
        )
      );
      expect(await readFloat32(elevations.buffer)).toEqual(
        expected.map((row, index) => (row.validity ? pointWords[3 * index + 2] : NaN))
      );
      expect(await readUint32(pointRows.buffer)).toEqual([0, 1, 2, 3, 4, 5]);
      expect(await readUint32(horizontalValidity.buffer)).toEqual(
        expected.map(row => row.validity)
      );
      expect(await readUint32(elevationValidity.buffer)).toEqual(expected.map(row => row.validity));
      expect(await readUint32(pointViewsComplete.buffer)).toEqual([1]);
      expect((await readUint32(positions.buffer))[completeWord]).toBe(complete);
      expect(await readUint32(status.approximation.buffer)).toEqual([approximation]);
      expect(await readUint32(status.converged.buffer)).toEqual([complete]);
      expect(await readUint32(status.iterationLimitReached.buffer)).toEqual([
        iterationLimitReached
      ]);
    }

    submitGraph(device, compiled);
    const axialRows = unprojectDepthReference(fixture);
    await expectFrame(axialRows, 1);

    // This packed pose previously exposed a difference between host and GPU rounding.
    const offDiagonal = Math.fround(0.01);
    const nearLimitPose = {
      ...fixture.parameters,
      cameraToWorld: [1, offDiagonal, 0, 0, -offDiagonal, 1, 0, 0, 0, 0, 1, 0]
    };
    parameters.buffer.write(getGPUDepthUnprojectionParameterValues(nearLimitPose));
    submitGraph(device, compiled);
    await expectFrame(unprojectDepthReference({...fixture, parameters: nearLimitPose}), 1);

    // At zero updates this lens accepts the (0, 0) seed only. Replaying a failed
    // certificate next must also clear the distortion and iteration-limit status.
    parameters.buffer.write(
      getGPUDepthUnprojectionParameterValues({
        ...fixture.parameters,
        distortion: {radial: [0.25, 0, 0]}
      })
    );
    const centerOnly = new Uint32Array(pixelCount);
    centerOnly[0] = 1;
    submitGraph(device, compiled);
    const partial = unprojectDepthReference({...fixture, mask: centerOnly}).map((row, index) => ({
      ...row,
      // The zero-update estimate uses the observed normalized coordinate as in the pinhole lift.
      position: axialRows[index].position
    }));
    await expectFrame(partial, 0, 1, 1);

    inputComplete.buffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    const suppressed = unprojectDepthReference({...fixture, inputComplete: 0});
    await expectFrame(suppressed, 0);

    inputComplete.buffer.write(Uint32Array.of(1));
    const malformed = parameterValues.slice();
    malformed[13] = 1; // The first rotation row would have squared length two.
    parameters.buffer.write(malformed);
    submitGraph(device, compiled);
    await expectFrame(suppressed, 0);

    const random = createSeededRandom(0x921571);
    for (let frame = 0; frame < 4; frame++) {
      const values = Float32Array.from({length: pixelCount}, () => 0.125 + 4 * random());
      depth.buffer.write(values);
      depthValidity.buffer.write(new Uint32Array(pixelCount).fill(1));
      parameters.buffer.write(parameterValues);
      submitGraph(device, compiled);
      const expected = unprojectDepthReference({...fixture, depth: values, mask: undefined});
      // Dyadic ray coefficients are exact. Each component has one product and
      // at most one addition, both below 16 m, with at most 2 * 16 * 2^-24 m of error.
      await expectFrame(expected, 1);
    }
    depthValidity.buffer.write(fixture.mask);

    const moved = {...fixture.parameters, cameraToWorld: [0, 0, 1, 20, 1, 0, 0, 2, 0, 1, 0, 4]};
    const changedDepth = fixture.depth.slice();
    changedDepth[0] = NaN;
    changedDepth[12] = -2;
    changedDepth[14] = 7;
    depth.buffer.write(changedDepth);
    parameters.buffer.write(getGPUDepthUnprojectionParameterValues(moved));
    submitGraph(device, compiled);
    await expectFrame(
      unprojectDepthReference({...fixture, depth: changedDepth, parameters: moved}),
      1
    );
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

const NAMED_OUTPUTS = {
  positions: 'positions',
  pixelRows: 'pixelRows',
  validity: 'validity',
  status: {
    complete: 'complete',
    approximation: 'approximation',
    converged: 'converged',
    iterationLimitReached: 'iterationLimitReached'
  }
};

function getNamedStatus(rows: Awaited<ReturnType<typeof runOperationGraph>>) {
  return STATUS_NAMES.map(name => rows[name][0]);
}

it.each([
  'ray-distance',
  'relative'
] as const)('accepts the shared camera ports with %s through the named graph form', async depthKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeDistortedDepthFixture();
  const colors = Float32Array.of(1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1);
  const normals = Float32Array.of(0, 0, 1, 0, 1, 0, 1, 0, 0, NaN, 0, 1);
  const matrix = fixture.parameters.intrinsics;
  const [radialFirst, radialSecond, radialThird] = fixture.parameters.distortion.radial;
  const [tangentialFirst, tangentialSecond] = fixture.parameters.distortion.tangential;
  // The shared record admits small rotation drift within its rigidity tolerance.
  const cameraToWorld = packGPUPoseRecord([0, 0, 1, 5, 1, 0.02, 0, -2, -0.02, 1, 0, 3]);
  const expected = unprojectDepthReference({
    ...fixture,
    depthKind,
    colors,
    normals,
    parameters: {...fixture.parameters, cameraToWorld}
  });
  const sourcePort = depthKind === 'relative' ? 'relativeDepth' : 'range';
  const operation = new GPUDepthUnprojectionOperation({
    grid: {width: fixture.width, height: fixture.height},
    depthKind,
    [sourcePort]: {values: 'samples'},
    intrinsics: 'pinhole',
    distortion: 'brownConrady',
    cameraToWorld: 'cameraToWorld',
    unprojectionParameters: 'options',
    inputComplete: 'inputComplete',
    colors: 'rgbaInput',
    normals: 'normalsInput',
    output: {
      ...NAMED_OUTPUTS,
      colors: 'rgba',
      normals: 'normals',
      normalValidity: 'normalValidity'
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      samples: {format: 'float32', values: fixture.depth},
      pinhole: {
        format: 'float32',
        values: packGPUPinholeRecord({fx: matrix[0], fy: matrix[4], cx: matrix[2], cy: matrix[5]})
      },
      brownConrady: {
        format: 'float32',
        values: packGPUBrownConradyRecord({
          k1: radialFirst,
          k2: radialSecond,
          p1: tangentialFirst,
          p2: tangentialSecond,
          k3: radialThird
        })
      },
      cameraToWorld: {format: 'float32', values: cameraToWorld},
      options: {
        format: 'float32',
        values: getGPUDepthUnprojectionOptionsValues({
          skew: matrix[1],
          depthScale: fixture.parameters.depthScale,
          depthShift: fixture.parameters.depthShift
        })
      },
      inputComplete: {format: 'uint32', values: Uint32Array.of(1)},
      rgbaInput: {format: 'float32x4', values: colors},
      normalsInput: {format: 'float32x3', values: normals}
    },
    operations: [operation],
    outputs: [
      'positions',
      'pixelRows',
      'validity',
      'rgba',
      'normals',
      'normalValidity',
      ...STATUS_NAMES
    ]
  });
  // Normalized reprojection tolerance is 1e-5. The largest axial depth is 11.
  expectFloats(
    result['positions'],
    expected.flatMap(row => row.position),
    1.3e-4
  );
  expect(Array.from(result['pixelRows'])).toEqual([0, 1, 2, 3]);
  expect(Array.from(result['validity'])).toEqual(expected.map(row => row.validity));
  expectFloats(
    result['rgba'],
    expected.flatMap(row => row.color),
    0
  );
  expectFloats(
    result['normals'],
    expected.flatMap(row => row.normal),
    2e-6
  );
  expect(Array.from(result['normalValidity'])).toEqual(expected.map(row => row.normalValidity));
  expect(getNamedStatus(result)).toEqual([1, 1, 1, 0]);
});

it('consumes a pure tangential Brown-Conrady view from a resident camera buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, buffers, attach, makeScalar} = createTestGraph(device);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    // For (x, y) = (1/2, 1/4) and p1 = 1/8, the tangential offset is (1/32, 7/128).
    // Observe that ray at pixel (0, 0) by setting the principal point to minus the result.
    const pinhole = packGPUPinholeRecord({fx: 1, fy: 1, cx: -17 / 32, cy: -39 / 128});
    const lens = packGPUBrownConradyRecord({k1: 0, k2: 0, p1: 1 / 8, p2: 0, k3: 0});
    const camera = attach(
      createInputBuffer(device, Float32Array.of(91, ...pinhole, ...lens)),
      'float32',
      pinhole.length,
      Float32Array.BYTES_PER_ELEMENT
    );
    const distortion = graph.createDataView(camera.view.buffer, {
      format: 'float32',
      length: lens.length,
      byteOffset: (1 + pinhole.length) * Float32Array.BYTES_PER_ELEMENT
    });
    const depth = attach(createInputBuffer(device, Float32Array.of(2)), 'float32', 1);
    const positions = attach(createOutputBuffer(device, 3), 'float32x3', 1);
    const pixelRows = makeScalar();
    const validity = makeScalar();
    const complete = makeScalar();
    const approximation = makeScalar();
    const converged = makeScalar();
    const iterationLimitReached = makeScalar();
    graph.add(
      new GPUDepthUnprojection({
        grid: {width: 1, height: 1},
        depth: {
          id: 'depth',
          format: 'float32',
          storage: {kind: 'buffer', values: depth.view}
        },
        intrinsics: camera.view,
        distortion,
        output: {
          positions: positions.view,
          pixelRows: pixelRows.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            approximation: approximation.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expectFloats(await readFloat32(positions.buffer), [1, 0.5, 2], 5e-5);
    expect(await readUint32(pixelRows.buffer)).toEqual([0]);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(await readUint32(approximation.buffer)).toEqual([1]);
    expect(await readUint32(converged.buffer)).toEqual([1]);
    expect(await readUint32(iterationLimitReached.buffer)).toEqual([0]);

    camera.buffer.write(new Float32Array(lens.length), distortion.byteOffset);
    submitGraph(device, compiled);
    expectFloats(await readFloat32(positions.buffer), [17 / 16, 39 / 64, 2], 2e-6);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(await readUint32(approximation.buffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('lifts integer-centred depth with the shared pose converter output in the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, buffers, attach, makeScalar} = createTestGraph(device);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    // This quaternion rotates (x, y, z) into (z, x, y).
    const sourcePose = packGPUQuaternionPoseRecord([0.5, 0.5, 0.5, 0.5, 10, 20, 30]);
    const quaternion = attach(createInputBuffer(device, sourcePose), 'float32', sourcePose.length);
    const poseStatus = makeScalar();
    const cameraToWorld = createTransientView(
      graph,
      'shared-camera-to-world',
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount
    );
    graph.add(
      new GPUPoseRecordConvert({
        mode: 'quaternionToMatrix',
        poseCount: 1,
        records: quaternion.view,
        output: {records: cameraToWorld, rowStatus: poseStatus.view}
      })
    );
    // The source calibration comes from an edge-origin image boundary. Convert
    // only its principal point, so integer pixel (0, 0) lifts to (-1/4, 1/8, 2).
    const pinhole = packGPUPinholeRecord({
      fx: 2,
      fy: 4,
      cx: pixelEdgeToCentre(0.75),
      cy: pixelEdgeToCentre(0.25)
    });
    const intrinsics = attach(createInputBuffer(device, pinhole), 'float32', pinhole.length);
    const depth = attach(createInputBuffer(device, Float32Array.of(2)), 'float32', 1);
    const positions = attach(createOutputBuffer(device, 3), 'float32x3', 1);
    const pixelRows = makeScalar();
    const validity = makeScalar();
    const complete = makeScalar();
    graph.add(
      new GPUDepthUnprojection({
        grid: {width: 1, height: 1},
        depth: {id: 'depth', format: 'float32', storage: {kind: 'buffer', values: depth.view}},
        intrinsics: intrinsics.view,
        cameraToWorld,
        output: {
          positions: positions.view,
          pixelRows: pixelRows.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            approximation: makeScalar().view,
            converged: makeScalar().view,
            iterationLimitReached: makeScalar().view
          }
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(poseStatus.buffer)).toEqual([GPU_POSE_RECORD_CONVERT_ROW_STATUS.ok]);
    expectFloats(await readFloat32(positions.buffer), [12, 19.75, 30.125], 2e-6);
    expect(await readUint32(pixelRows.buffer)).toEqual([0]);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    quaternion.buffer.write(Float32Array.of(0, 0, 0, 0, 10, 20, 30));
    submitGraph(device, compiled);
    expect(await readUint32(poseStatus.buffer)).toEqual([
      GPU_POSE_RECORD_CONVERT_ROW_STATUS.invalidInput
    ]);
    expectFloats(await readFloat32(positions.buffer), [NaN, NaN, NaN], 0);
    expect(await readUint32(pixelRows.buffer)).toEqual([0]);
    expect(await readUint32(validity.buffer)).toEqual([0]);
    expect(await readUint32(complete.buffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

async function runCalibration(
  device: Device,
  depth: Float32Array,
  parameters: GPUDepthUnprojectionParameters,
  options: {depthKind?: GPUDepthUnprojectionDepthKind; maximumIterations?: number} = {}
) {
  const sourcePort = {
    relative: 'relativeDepth',
    'ray-distance': 'range',
    'z-depth': 'depth'
  } as const;
  const operation = new GPUDepthUnprojectionOperation({
    grid: {width: depth.length, height: 1},
    [sourcePort[options.depthKind ?? 'z-depth']]: {values: 'samples'},
    parameters: 'parameters',
    ...options,
    output: NAMED_OUTPUTS
  });
  return runOperationGraph(device, {
    inputs: {
      samples: {format: 'float32', values: depth},
      parameters: {
        format: 'float32',
        values: getGPUDepthUnprojectionParameterValues(parameters)
      }
    },
    operations: [operation],
    outputs: ['positions', 'pixelRows', 'validity', ...STATUS_NAMES]
  });
}

function runDistortionBudget(device: Device, focalColumn: number, maximumIterations: number) {
  return runCalibration(
    device,
    Float32Array.of(2, 2),
    {
      intrinsics: [focalColumn, 0, 0, 0, 1, 0, 0, 0, 1],
      distortion: {radial: [0.25, 0, 0], tolerance: 0.004}
    },
    {maximumIterations}
  );
}

it('checks the seed and the last allowed update and distinguishes unsafe rays from exhaustion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const exhausted = await runDistortionBudget(device, 2, 0);
  const finalUpdate = await runDistortionBudget(device, 2, 1);
  const unsafe = await runDistortionBudget(device, 1 / 16, 0);

  for (const result of [exhausted, finalUpdate, unsafe]) {
    expect(Array.from(result['pixelRows'])).toEqual([0, 1]);
  }
  for (const result of [exhausted, unsafe]) {
    expect(Array.from(result['validity'])).toEqual([1, 0]);
  }
  expectFloats(exhausted['positions'], [0, 0, 2, 1, 0, 2], 0);
  expectFloats(unsafe['positions'], [0, 0, 2, NaN, NaN, NaN], 0);
  expect(getNamedStatus(exhausted)).toEqual([0, 1, 0, 1]);
  expect(getNamedStatus(unsafe)).toEqual([0, 1, 0, 0]);

  // x_observed = 1/2. The first update is (1/2) / (1 + (1/4)(1/2)^2) = 8/17.
  // It reprojects within 0.004. The seed alone differs by 1/32.
  expect(Array.from(finalUpdate['validity'])).toEqual([1, 1]);
  expectFloats(finalUpdate['positions'], [0, 0, 2, 16 / 17, 0, 2], 2e-6);
  expect(getNamedStatus(finalUpdate)).toEqual([1, 1, 1, 0]);
});

it('rejects a folded zero-residual seed with a second, independently bracketed inverse', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bracket = bracketFoldedLensRoot();
  expect(bracket.lowerResidual).toBeLessThan(0);
  expect(bracket.upperResidual).toBeGreaterThan(0);
  expect(bracket.upper).toBeLessThan(0.7);
  expect(bracket.foldedRootResidual).toBe(0);
  const result = await runCalibration(device, Float32Array.of(1, 1), {
    intrinsics: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    distortion: {radial: [2, -2, 0]}
  });
  expect(Array.from(result['validity'])).toEqual([1, 0]);
  expectFloats(result['positions'], [0, 0, 1, NaN, NaN, NaN], 0);
  expect(getNamedStatus(result)).toEqual([0, 1, 0, 0]);
});

it('retains the exact quarter unit after relative-depth and pinhole-skew cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // 4095.5 * 4096.5 = (4096 - 0.5) * (4096 + 0.5) = 2^24 - 0.25.
  const relative = await runCalibration(
    device,
    Float32Array.of(4095.5),
    {
      intrinsics: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      depthScale: -4096.5,
      depthShift: 2 ** 24
    },
    {depthKind: 'relative'}
  );
  const skew = await runCalibration(device, Float32Array.of(4096), {
    intrinsics: [1, 4096.5, -4096, 0, 4096, -4095.5, 0, 0, 1]
  });
  expectFloats(relative['positions'], [0, 0, 0.25], 0);
  expectFloats(skew['positions'], [0.25, 4095.5, 4096], 0);
  for (const result of [relative, skew]) {
    expect(Array.from(result['validity'])).toEqual([1]);
    expect(getNamedStatus(result)).toEqual([1, 0, 1, 0]);
  }
});

it('marks a ray incomplete when shared scaling would discard a nonzero axis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runCalibration(device, Float32Array.of(2 ** 48), {
    intrinsics: [2 ** -16, 0, -(2 ** 20), 0, 1, -(2 ** -100), 0, 0, 1]
  });
  // The true camera Y is 2^-52. A zero Y with validity one would hide the precision loss.
  expect(Array.from(result['validity'])).toEqual([0]);
  expectFloats(result['positions'], [NaN, NaN, NaN], 0);
  expect(getNamedStatus(result)).toEqual([0, 0, 0, 0]);
});

it('retains a small principal offset when skew cancels the integer pixel coordinate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runCalibration(device, Float32Array.of(0, 1), {
    intrinsics: [2 ** -16, 1, 2 ** -25, 0, 1, -1, 0, 0, 1]
  });
  // ((1 - 2^-25) - 1) / 2^-16 is exactly -2^-9.
  expectFloats(result['positions'], [NaN, NaN, NaN, -(2 ** -9), 1, 1], 0);
  expect(Array.from(result['validity'])).toEqual([0, 1]);
  expect(Array.from(result['pixelRows'])).toEqual([0, 1]);
  expect(getNamedStatus(result)).toEqual([1, 0, 1, 0]);
});

it.each([
  'z-depth',
  'ray-distance',
  'relative'
] as const)('lifts seeded %s with asymmetric pinholes and a rotated world frame', async depthKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const random = createSeededRandom(0xabc745);
  const depth = Float32Array.from({length: 29}, () => 0.5 + 3 * random());
  depth.set(depthKind === 'relative' ? [4, 10, Infinity, NaN] : [0, -1, Infinity, NaN], 25);
  const parameters = {
    intrinsics: [9.5, 0.75, 3.125, 0, 4, -2.5, 0, 0, 1],
    cameraToWorld: [0, 0, 1, -1, -1, 0, 0, 3, 0, -1, 0, 0.5],
    depthScale: -0.5,
    depthShift: 2
  };
  const expected = unprojectDepthReference({
    width: depth.length,
    height: 1,
    depth,
    depthKind,
    parameters
  });
  const result = await runCalibration(device, depth, parameters, {depthKind});
  // |XYZ| <= 13 m here. Twenty float32 roundoffs cover the scaled ray, inverse square
  // root for range, depth multiplication and rigid transformation.
  expectFloats(
    result['positions'],
    expected.flatMap(row => row.position),
    13 * 20 * 2 ** -24
  );
  expect(Array.from(result['validity'])).toEqual(expected.map(row => row.validity));
  expect(Array.from(result['pixelRows'])).toEqual(expected.map(row => row.pixelRow));
  expect(getNamedStatus(result)).toEqual([1, 0, 1, 0]);
});

it('lifts the first and last pixels at the maximum raster width and clears rejected attributes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 16384;
  const depth = new Float32Array(width);
  depth[0] = 2 ** -126;
  depth[width - 1] = 2 ** 48;
  const normals = new Float32Array(3 * width);
  normals.set([0, -(2 ** -60), 0]);
  normals.set([2 ** 61, 0, 0], 3 * (width - 1));
  const operation = new GPUDepthUnprojectionOperation({
    grid: {width, height: 1},
    stride: width - 1,
    depth: {values: 'samples'},
    parameters: 'parameters',
    normals: 'normalInput',
    output: {...NAMED_OUTPUTS, normals: 'normals', normalValidity: 'normalValidity'}
  });
  const result = await runOperationGraph(device, {
    operations: [operation],
    inputs: {
      samples: {format: 'float32', values: depth},
      parameters: {
        format: 'float32',
        values: getGPUDepthUnprojectionParameterValues({
          intrinsics: [1, 1, 0, 0]
        })
      },
      normalInput: {format: 'float32x3', values: normals}
    },
    outputs: ['positions', 'pixelRows', 'validity', 'normals', 'normalValidity', ...STATUS_NAMES]
  });
  // All chosen coordinates, depths and their products are exact dyadics.
  expectFloats(result['positions'], [0, 0, 2 ** -126, (width - 1) * 2 ** 48, 0, 2 ** 48], 0);
  // Rescaling and inverse square root each have a float32 division error allowance.
  expectFloats(result['normals'], [0, -1, 0, 0, 0, 0], 8 * 2 ** -24);
  expect(Array.from(result['pixelRows'])).toEqual([0, width - 1]);
  expect(Array.from(result['validity'])).toEqual([1, 1]);
  expect(Array.from(result['normalValidity'])).toEqual([1, 0]);
  expect(getNamedStatus(result)).toEqual([1, 0, 1, 0]);
});

it('retains a normal principal word more than 121 bits below the cancelled pixel term', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runCalibration(device, Float32Array.of(0, 1), {
    intrinsics: [2 ** -16, 1, 2 ** -123, 0, 1, -1, 0, 0, 1]
  });
  // Cancel the unit terms before dividing the remaining -2^-123 by fx=2^-16.
  expectFloats(result['positions'], [NaN, NaN, NaN, -(2 ** -107), 1, 1], 0);
  expect(Array.from(result['validity'])).toEqual([0, 1]);
  expect(getNamedStatus(result)).toEqual([1, 0, 1, 0]);
});
