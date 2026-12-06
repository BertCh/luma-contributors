// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {Function as WgslFunction, Struct, WgslExec, WgslParser} from 'wgsl_reflect';
import {CROSS_VIEW_PREPARE_DECLARATIONS} from '../../../src/raster-analysis/cross-view-point-query/cross-view-point-query-kernels';
import {getDepthReprojectionClearWGSL} from '../../../src/raster-analysis/depth-reprojection/depth-reprojection-kernels';
import {RIG_POSE_WGSL} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-pose-wgsl';
import {DEPTH_SCALE_DRIFT_DECLARATIONS} from '../../../src/raster-analysis/depth-scale-consistency/depth-scale-consistency-kernels';
import {OBJECT_TRACKS_POSE_VALIDATION_WGSL} from '../../../src/pointcloud-analysis/object-tracks-3d/object-tracks-3d-kernels';
import {
  ASSOCIATION_DECLARATIONS,
  CAMERA_DECLARATIONS
} from '../../../src/pointcloud-analysis/multi-camera-association/multi-camera-association-kernels';

import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../../src/analysis-core/contracts/pose-record-convert-kernels';
import {DEPTH_TSDF_CAMERA_LIMITS_WGSL} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/depth-tsdf-fusion-parameters';
import {SPLAT_FRAME_CAMERA_WGSL} from '../../../src/splat-analysis/operations/splat-frame-projection-wgsl';
import {
  composePoseRecords,
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  invertPoseRecord,
  packGPUBrownConradyRecord,
  packGPUCameraAvailability,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  packGPUQuaternionPoseRecord,
  pixelCentreToEdge,
  pixelEdgeToCentre,
  projectPinhole,
  quaternionToRotation,
  rotationToQuaternion,
  transformPosePoint,
  unprojectPinhole,
  validateGPUBrownConradyRecord,
  validateGPUFrameGap,
  validateGPUPinholeRecord,
  validateGPUPoseRecord,
  validateGPUQuaternionPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT,
  type GPUPoseRecordConvertProps
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  COMPOSED_POSE,
  DETERMINANT_ONE_SHEAR,
  getSeededCameraCases,
  IDENTITY_POSE,
  NEAR_RIGID_POSE,
  ONE_SIDED_POSE,
  ONE_SIDED_POSE_TRANSPOSE,
  POSE_RECORD_CASES,
  QUATERNION_NORM_BOUNDARY_CASES,
  ROUNDED_GRAM_BOUNDARY_POSE,
  SECOND_POSE
} from './camera-geometry-oracle';

function expectWords(actual: ArrayLike<number>, expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (const [index, word] of expected.entries()) {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - word)).toBeLessThanOrEqual(1e-14);
  }
}

describe('camera geometry layouts and construction packers', () => {
  it('encodes layouts in canonical order, with object slot zero available for use', () => {
    const pose = POSE_RECORD_CASES[0];
    expect(GPU_POSE_RECORD_LAYOUT).toEqual({
      wordCount: 12,
      rowStride: 4,
      translationX: 3,
      translationY: 7,
      translationZ: 11
    });
    expect(GPU_QUATERNION_POSE_RECORD_LAYOUT).toEqual({wordCount: 7, rotation: 0, translation: 4});
    expect(packGPUPoseRecord(pose.matrix)).toEqual(Float32Array.from(pose.matrix));
    expect(packGPUQuaternionPoseRecord(pose.quaternion)).toEqual(
      Float32Array.from(pose.quaternion)
    );
    expect(GPU_PINHOLE_RECORD_LAYOUT).toEqual({wordCount: 4, fx: 0, fy: 1, cx: 2, cy: 3});
    expect(packGPUPinholeRecord({fx: 8, fy: 16, cx: 1.25, cy: -2.5})).toEqual(
      Float32Array.of(8, 16, 1.25, -2.5)
    );
    expect(GPU_BROWN_CONRADY_RECORD_LAYOUT).toEqual({
      wordCount: 5,
      k1: 0,
      k2: 1,
      p1: 2,
      p2: 3,
      k3: 4
    });
    expect(packGPUBrownConradyRecord({k1: 0.125, k2: -0.25, p1: 0.5, p2: -1, k3: 2})).toEqual(
      Float32Array.of(0.125, -0.25, 0.5, -1, 2)
    );
    expect(GPU_BACKGROUND_LABEL).toBe(0xffffffff);
    expect(packGPUCameraAvailability(GPU_CAMERA_AVAILABILITY.available)).toEqual(Uint32Array.of(1));
    expect(packGPUCameraAvailability(GPU_CAMERA_AVAILABILITY.unavailable)).toEqual(
      Uint32Array.of(0)
    );
    expect(() => packGPUCameraAvailability(2)).toThrow(
      'camera-geometry availability must be an integer in [0, 1]'
    );
    expect(() => validateGPUFrameGap('tracker', 1)).not.toThrow();
    expect(() => validateGPUFrameGap('tracker', 0)).toThrow(
      'tracker frameGap must be an integer in [1, 4294967295]'
    );
  });

  it('encodes low/high video stamp words, including signed and large exact microsecond times', () => {
    expect(GPU_FRAME_STAMP_LAYOUT).toEqual({
      wordCount: 4,
      frameIndexLow: 0,
      frameIndexHigh: 1,
      timestampMicrosecondsLow: 2,
      timestampMicrosecondsHigh: 3
    });
    expect(packGPUFrameStamp({frameIndex: 2 ** 32 + 3, timestampMicroseconds: -2})).toEqual(
      Uint32Array.of(3, 1, 0xfffffffe, 0xffffffff)
    );
    expect(
      packGPUFrameStamp({frameIndex: 0xffffffffffffffffn, timestampMicroseconds: -(1n << 63n)})
    ).toEqual(Uint32Array.of(0xffffffff, 0xffffffff, 0, 0x80000000));
    expect(packGPUFrameStamp({frameIndex: 1, timestampMicroseconds: 0x20000000000001n})).toEqual(
      Uint32Array.of(1, 0, 1, 0x00200000)
    );
    expect(() => packGPUFrameStamp({frameIndex: -1, timestampMicroseconds: 0})).toThrow(
      'camera-geometry frameIndex must be an integer in [0, 9007199254740991]'
    );
    expect(() => packGPUFrameStamp({frameIndex: 1n << 64n, timestampMicroseconds: 0})).toThrow(
      'camera-geometry frameIndex must be an integer in [0, 18446744073709551615]'
    );
    expect(() => packGPUFrameStamp({frameIndex: 0, timestampMicroseconds: 2 ** 53})).toThrow(
      'camera-geometry timestampMicroseconds must be an integer in [-9007199254740991, 9007199254740991]'
    );
    for (const timestampMicroseconds of [1n << 63n, -(1n << 63n) - 1n]) {
      expect(() => packGPUFrameStamp({frameIndex: 0, timestampMicroseconds})).toThrow(
        'camera-geometry timestampMicroseconds must be an integer in [-9223372036854775808, 9223372036854775807]'
      );
    }
  });

  it('rejects wrong lengths, nonfinite float32 words, reflections, shear and zero quaternions', () => {
    expect(() =>
      validateGPUPoseRecord('rig', 'cameraToRig', POSE_RECORD_CASES[0].matrix)
    ).not.toThrow();
    expect(() =>
      validateGPUQuaternionPoseRecord('rig', 'quaternionPose', POSE_RECORD_CASES[0].quaternion)
    ).not.toThrow();
    expect(() => validateGPUPinholeRecord('rig', 'intrinsics', [4, 5, 0, 0])).not.toThrow();
    expect(() => validateGPUBrownConradyRecord('rig', 'distortion', [0, 0, 0, 0, 0])).not.toThrow();
    expect(() => validateGPUPoseRecord('rig', 'cameraToRig', [])).toThrow(
      'rig cameraToRig must have 12 rows'
    );
    const reflection = Array.from<number>(IDENTITY_POSE);
    reflection[0] = -1;
    expect(() => packGPUPoseRecord(reflection)).toThrow(
      'camera-geometry pose rotation must have determinant +1'
    );
    expect(() => packGPUPoseRecord(DETERMINANT_ONE_SHEAR)).toThrow(
      'orthonormal rows and columns within 0.002'
    );
    const nonfinitePose = Array.from<number>(IDENTITY_POSE);
    nonfinitePose[11] = 1e40;
    expect(() => packGPUPoseRecord(nonfinitePose)).toThrow(
      'camera-geometry pose[11] must be a finite number'
    );
    expect(() => validateGPUQuaternionPoseRecord('rig', 'quaternionPose', [0, 0, 0, 1])).toThrow(
      'rig quaternionPose must have 7 rows'
    );
    expect(() => packGPUQuaternionPoseRecord([0, 0, 0, 0, 0, 0, 0])).toThrow(
      'camera-geometry quaternionPose quaternion squared norm must be within 0.002 of 1'
    );
    expect(() => packGPUQuaternionPoseRecord([0, 0, 0, 1, 0, NaN, 0])).toThrow(
      'camera-geometry quaternionPose[5] must be a finite number'
    );
    expect(() => validateGPUPinholeRecord('rig', 'intrinsics', [1, 1])).toThrow(
      'rig intrinsics must have 4 rows'
    );
    expect(() => packGPUPinholeRecord({fx: 0, fy: 1, cx: 0, cy: 0})).toThrow(
      'camera-geometry intrinsics.fx'
    );
    expect(() => packGPUPinholeRecord({fx: 1, fy: 2 ** -140, cx: 0, cy: 0})).toThrow(
      'camera-geometry intrinsics.fy'
    );
    expect(() => packGPUPinholeRecord({fx: 1, fy: 1, cx: NaN, cy: 0})).toThrow(
      'camera-geometry intrinsics.cx'
    );
    expect(() => packGPUPinholeRecord({fx: 1, fy: 1, cx: 0, cy: Infinity})).toThrow(
      'camera-geometry intrinsics.cy'
    );
    expect(() => validateGPUBrownConradyRecord('rig', 'distortion', [0, 0, 0, 0])).toThrow(
      'rig distortion must have 5 rows'
    );
    expect(() => packGPUBrownConradyRecord({k1: 0, k2: 0, p1: 0, p2: NaN, k3: 0})).toThrow(
      'camera-geometry distortion[3] must be a finite number'
    );
  });

  it('applies the matrix criterion to both directions of the record', () => {
    const acceptedPose = packGPUPoseRecord(NEAR_RIGID_POSE);
    const inverse = packGPUPoseRecord(invertPoseRecord(acceptedPose));
    expectWords(invertPoseRecord(inverse), Array.from(acceptedPose));
    for (const pose of [ONE_SIDED_POSE, ONE_SIDED_POSE_TRANSPOSE]) {
      expect(() => packGPUPoseRecord(pose)).toThrow('orthonormal rows and columns within 0.002');
    }
  });

  it('classifies both sides of the quaternion boundary on the encoded float32 words', () => {
    const [inside, outside] = QUATERNION_NORM_BOUNDARY_CASES;
    expect(packGPUQuaternionPoseRecord(inside.words)).toEqual(inside.words);
    expect(() => packGPUQuaternionPoseRecord(outside.words)).toThrow(
      'quaternion squared norm must be within 0.002 of 1 after quantizing magnitudes'
    );
  });
});

describe('camera geometry float64 helpers', () => {
  it('applies, inverts and composes noncommuting source-to-target transforms', () => {
    const pose = POSE_RECORD_CASES[0];
    expectWords(transformPosePoint(pose.matrix, [2, -3, 7]), [6, 0, 12]);
    expectWords(invertPoseRecord(pose.matrix), pose.inverse);
    expectWords(transformPosePoint(pose.inverse, [6, 0, 12]), [2, -3, 7]);
    const composed = composePoseRecords(pose.matrix, SECOND_POSE);
    expect(composed).toBeInstanceOf(Float64Array);
    expectWords(composed, COMPOSED_POSE);
    expectWords(transformPosePoint(composed, [2, -3, 7]), [13, -1, -13]);
    expectWords(composePoseRecords(pose.matrix, pose.inverse), IDENTITY_POSE);
  });

  it('uses xyzw handed rotations and preserves term signs through exact half turns', () => {
    for (const {matrix, quaternion} of POSE_RECORD_CASES) {
      const [x, y, z, w] = quaternion;
      const rotation = matrix.filter((_, index) => index % 4 !== 3);
      expectWords(quaternionToRotation([x, y, z, w]), rotation);
      expectWords(quaternionToRotation([-x, -y, -z, -w]), rotation);
      expectWords(rotationToQuaternion(rotation), [x, y, z, w]);
    }
    expectWords(quaternionToRotation([0, 0, 0, 3]), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  });

  it('normalizes extreme finite quaternions before constructing a rotation', () => {
    for (const magnitude of [Number.MIN_VALUE, Number.MAX_VALUE]) {
      // A half turn about (1,1,0)/sqrt(2) exchanges X and Y and reverses Z.
      expectWords(quaternionToRotation([magnitude, magnitude, 0, 0]), [0, 1, 0, 1, 0, 0, 0, 0, -1]);
    }
  });

  it('projects fractional off-axis points and unprojects using axial Z in the integer-centre convention', () => {
    const intrinsics = [8, 12, 1.25, -2.5];
    expectWords(projectPinhole([0, 0, 9], intrinsics), [1.25, -2.5]);
    expectWords(projectPinhole([2, -1, 4], intrinsics), [5.25, -5.5]);
    expectWords(unprojectPinhole([5.25, -5.5], 4, intrinsics), [2, -1, 4]);
    expect(pixelCentreToEdge(0)).toBe(0.5);
    expect(pixelEdgeToCentre(0)).toBe(-0.5);
    expect(pixelEdgeToCentre(pixelCentreToEdge(-0.25))).toBe(-0.25);
  });

  it('emits offset-based WGSL loaders and reusable struct-free geometry functions', () => {
    for (const [layout, wordCount] of [
      ['pose', 12],
      ['quaternionPose', 7],
      ['pinhole', 4],
      ['brownConrady', 5]
    ] as const) {
      const loader = getGPUCameraRecordLoadWGSL('poses', layout, 'loadCamera');
      expect(loader).toContain(`fn loadCamera(wordOffset: u32) -> array<f32, ${wordCount}>`);
      expect(loader).toContain(`poses[wordOffset + ${wordCount - 1}u]`);
      expect(loader).not.toContain(`poses[wordOffset + ${wordCount}u]`);
      expect(loader).not.toContain('ptr<storage');
    }
    expect(getGPUCameraRecordLoadWGSL('poses', 'pose')).toContain('fn load_poses(');
    expect(GPU_CAMERA_GEOMETRY_WGSL).not.toMatch(/\bstruct\b/);
    for (const name of [
      'applyPoseRecord',
      'invertPoseRecord',
      'composePoseRecords',
      'quaternionToRotation',
      'rotationToQuaternion',
      'projectPinhole',
      'unprojectPinhole',
      'pixelCentreToEdge',
      'pixelEdgeToCentre'
    ]) {
      expect(GPU_CAMERA_GEOMETRY_WGSL).toContain(`fn ${name}(`);
    }
  });
});

function makeProps(graph: GPUCommandGraph): GPUPoseRecordConvertProps {
  return {
    id: 'test-poses',
    mode: 'matrixToQuaternion',
    poseCount: 2,
    records: createTransientView(graph, 'records', 'float32', 24),
    output: {
      records: createTransientView(graph, 'converted', 'float32', 14),
      rowStatus: createTransientView(graph, 'status', 'uint32', 2)
    }
  };
}

describe('GPUPoseRecordConvert construction and declaration', () => {
  it('names each invalid mode, capacity, view, length and unsafe binding', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props = makeProps(graph);
      const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 24);
      const wrongStatus = createTransientView(graph, 'wrong-status', 'float32', 2);
      const shortRecords = createTransientView(graph, 'short-records', 'float32', 23);
      const sharedStatus = graph.createDataView(props.output.records.buffer, {
        format: 'uint32',
        length: 2
      });
      const reject = (overrides: Partial<GPUPoseRecordConvertProps>, message: string) =>
        expect(() => new GPUPoseRecordConvert({...props, ...overrides})).toThrow(
          `test-poses ${message}`
        );
      reject(
        {mode: 'transpose' as never},
        'mode must be matrixToQuaternion or quaternionToMatrix or invert'
      );
      for (const poseCount of [-1, 1.5, MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT + 1]) {
        reject({poseCount}, 'poseCount must be an integer in [0, 2796202]');
      }
      reject({output: undefined as never}, 'output must supply records and rowStatus');
      reject({records: wrongFormat as never}, 'records must be packed, uint32-aligned float32');
      reject(
        {output: {...props.output, records: wrongFormat as never}},
        'output.records must be packed, uint32-aligned float32'
      );
      reject(
        {output: {...props.output, rowStatus: wrongStatus as never}},
        'output.rowStatus must be packed, uint32-aligned uint32'
      );
      reject({records: shortRecords}, 'records must have 24 rows');
      reject({mode: 'invert'}, 'output.records must have 24 rows');
      const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 1);
      reject(
        {output: {...props.output, rowStatus: wrongLength}},
        'output.rowStatus must have 2 rows'
      );
      reject(
        {mode: 'invert', output: {...props.output, records: props.records}},
        'outputs must not share buffers with inputs'
      );
      reject(
        {output: {...props.output, rowStatus: sharedStatus}},
        'output.records chunk 0 and output.rowStatus chunk 0 aligned binding byte ranges must not overlap'
      );
    } finally {
      device.destroy();
    }
  });

  it('retains the declared views and mode after caller mutation and dispatches one invocation per pose', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props = makeProps(graph);
      const output = {...props.output};
      const conversion = new GPUPoseRecordConvert(props);
      props.poseCount = 1;
      props.mode = 'invert';
      props.output.records = props.records;
      const nodes = conversion.getCommandNodes(graph);
      expect(nodes).toHaveLength(1);
      expect(nodes[0].workload).toMatchObject({maximumInvocationCount: 2});
      expect(conversion.props.output).toEqual(output);
      const [{source}] = getGPUCommandNodeKernelSources(nodes);
      expect(source).toContain('inputRecordsOffset + index * 12u');
      expect(source).toContain('convertedRecordsOffset + index * 7u');
      expect(source).toContain('rowStatus[rowStatusOffset + index]');
      expect(source).toContain('fn getNaN() -> f32');
      expect(source).toContain('select(getNaN(), result[word], valid)');
      expect(source).not.toMatch(/bitcast<f32>\s*\(\s*0x7fc00000u\s*\)/);
    } finally {
      device.destroy();
    }
  });

  it('checks extreme inverse translation before performing the dot products', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props = makeProps(graph);
      const conversion = new GPUPoseRecordConvert({
        ...props,
        mode: 'invert',
        output: {...props.output, records: createTransientView(graph, 'inverse', 'float32', 24)}
      });
      const [{source}] = getGPUCommandNodeKernelSources(conversion.getCommandNodes(graph));
      const guard = source.indexOf('if (valid && poseConvertHasBoundedTranslation(sourcePose)');
      const operation = source.indexOf('result = invertPoseRecord(sourcePose)');
      const outputCheck = source.indexOf('valid = poseConvertHasBoundedTranslation(result)');
      expect(guard).toBeGreaterThanOrEqual(0);
      expect(operation).toBeGreaterThan(guard);
      expect(outputCheck).toBeGreaterThan(operation);
    } finally {
      device.destroy();
    }
  });

  it('declares no kernel for a zero-pose batch', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const records = createTransientView(graph, 'empty-records', 'float32', 0);
      const rowStatus = createTransientView(graph, 'empty-status', 'uint32', 0);
      const conversion = new GPUPoseRecordConvert({
        records,
        mode: 'invert',
        poseCount: 0,
        output: {records, rowStatus}
      });
      expect(conversion.getCommandNodes(graph)).toEqual([]);
    } finally {
      device.destroy();
    }
  });

  it('preflights the actual device binding size before building a kernel', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const conversion = new GPUPoseRecordConvert(makeProps(graph));
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 92});
      expect(() => conversion.getCommandNodes(graph)).toThrow(
        'test-poses records chunk 0 needs 96 bytes in one binding (limit 92)'
      );
    } finally {
      device.destroy();
    }
  });
});

it('emits a matrix tolerance that rejects the first float32 shear beyond 0.002', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const converter = new GPUPoseRecordConvert(makeProps(graph));
    const [{source}] = getGPUCommandNodeKernelSources(converter.getCommandNodes(graph));
    const encodedTolerance = 1 / Number(source.match(/const denominator: u32 = (\d+)u;/)?.[1]);
    const above = Math.fround(0.002);
    const below = above - 2 ** -32;
    for (const [shear, valid] of [
      [below, true],
      [above, false]
    ] as const) {
      const pose = Float32Array.from(IDENTITY_POSE);
      pose[1] = shear;
      // An identity shear has determinant 1 and an off-diagonal Gram entry exactly equal to shear.
      expect(shear <= encodedTolerance).toBe(valid);
      if (valid) expect(packGPUPoseRecord(pose)).toEqual(pose);
      else expect(() => packGPUPoseRecord(pose)).toThrow('within 0.002');
    }
  } finally {
    device.destroy();
  }
});

it('matches independent float64 rotations, translations and pinhole arithmetic across a seeded batch', () => {
  for (const row of getSeededCameraCases()) {
    const {
      matrix,
      inverse,
      quaternion,
      rotation,
      point,
      worldPoint,
      twicePoint,
      intrinsics,
      pixel
    } = row;
    const compare = (actual: ArrayLike<number>, expected: ArrayLike<number>) => {
      expect(actual.length).toBe(expected.length);
      for (let word = 0; word < actual.length; word++) {
        // The seeded angles avoid singular quaternion branches. Budget 64 binary64
        // roundoff contributions with input/intermediate magnitudes below 128.
        expect(Math.abs(actual[word] - expected[word])).toBeLessThanOrEqual(64 * 2 ** -53 * 128);
      }
    };
    const [x, y, z, w] = quaternion;
    compare(quaternionToRotation([x, y, z, w]), rotation);
    compare(rotationToQuaternion(rotation), [x, y, z, w]);
    compare(transformPosePoint(matrix, point), worldPoint);
    compare(invertPoseRecord(matrix), inverse);
    compare(transformPosePoint(composePoseRecords(matrix, matrix), point), twicePoint);
    compare(projectPinhole(point, intrinsics), pixel);
    compare(unprojectPinhole(pixel, point[2], intrinsics), point);
    expect(packGPUPoseRecord(matrix)).toEqual(Float32Array.from(matrix));
    expect(packGPUQuaternionPoseRecord(quaternion)).toEqual(Float32Array.from(quaternion));
    const [fx, fy, cx, cy] = intrinsics;
    expect(packGPUPinholeRecord({fx, fy, cx, cy})).toEqual(Float32Array.from(intrinsics));
    const [horizontal, vertical] = pixel;
    expect(pixelCentreToEdge(horizontal)).toBe(horizontal + 0.5);
    expect(pixelEdgeToCentre(vertical)).toBe(vertical - 0.5);
  }
});

it('emits scale-before-normalize for quaternions whose binary32 squared norm overflows or underflows', () => {
  const [large, small] = [2 ** 80, 2 ** -80];
  expect(Math.fround(large * large)).toBe(Infinity);
  expect(Math.fround(small * small)).toBe(0);
  expect(GPU_CAMERA_GEOMETRY_WGSL).toMatch(
    /ldexp\(quaternion,[^\n]+\);\s*}\s*let unit = normalize\(scaled\)/
  );
});

it('accepts exactly the largest declared pose batch without allocating a device buffer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const poseCount = MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT;
    const conversion = new GPUPoseRecordConvert({
      mode: 'invert',
      poseCount,
      records: createTransientView(graph, 'maximum-input', 'float32', poseCount * 12),
      output: {
        records: createTransientView(graph, 'maximum-output', 'float32', poseCount * 12),
        rowStatus: createTransientView(graph, 'maximum-status', 'uint32', poseCount)
      }
    });
    const [node] = conversion.getCommandNodes(graph);
    expect(node.workload?.maximumInvocationCount).toBe(poseCount);
  } finally {
    device.destroy();
  }
});

it.each([
  ['conversion', VALID_MATRIX_POSE_BASIS_WGSL, 'poseConvertIsRigid(rotation)'],
  [
    'reprojection',
    getDepthReprojectionClearWGSL(false, false).declarations,
    'isProperRotation(rotation)'
  ],
  ['cross-view', CROSS_VIEW_PREPARE_DECLARATIONS, 'acceptsRotation(rotation)'],
  ['rig calibration', RIG_POSE_WGSL, 'rigRotationIsProper(rotation)'],
  ['scale drift', DEPTH_SCALE_DRIFT_DECLARATIONS, 'usableDriftPose(pose)'],
  [
    'object trajectory',
    `${OBJECT_TRACKS_POSE_VALIDATION_WGSL}
    ${GPU_CAMERA_GEOMETRY_WGSL}
    fn isFinitePosition(value: vec3f) -> bool { return all(abs(value) <= vec3f(2.0)); }`,
    'validPose(pose)'
  ],
  [
    'association',
    ASSOCIATION_DECLARATIONS +
      CAMERA_DECLARATIONS.replace(
        /fn validCamera\(camera: RigCamera\) -> bool \{[\s\S]*?let rotation = camera.cameraToOutput;/,
        'fn validCamera(rotation: mat3x3f) -> bool {'
      ),
    'validCamera(rotation)'
  ]
])('matches the host on the same boundary pose words in %s', (_name, declarations, predicate) => {
  const packed = ROUNDED_GRAM_BOUNDARY_POSE;
  const product = packed[0] * packed[1];
  expect(product).toBeLessThan(0.002);
  expect(Math.fround(product)).toBe(Math.fround(0.002));
  expect(packGPUPoseRecord(packed)).toEqual(packed);
  const above = Float32Array.from(IDENTITY_POSE);
  above[1] = Math.fround(0.002);
  const below = above.slice();
  below[1] -= 2 ** -32;
  const diagonal = Float32Array.from(IDENTITY_POSE);
  diagonal[4] = Math.fround(Math.sqrt(0.002));
  diagonal[1] = -diagonal[4];
  expect(diagonal[4] ** 2).toBeGreaterThan(0.002);
  expect(() => packGPUPoseRecord(diagonal)).toThrow('within 0.002');
  const input = Float32Array.of(...packed, ...IDENTITY_POSE, ...below, ...above, ...diagonal);
  const output = new Uint32Array(5).fill(0xdeadbeef);
  const source = /* wgsl */ `
    @group(0) @binding(0) var<storage, read> records: array<f32>;
    @group(0) @binding(1) var<storage, read_write> usable: array<u32>;
    ${declarations}
    @compute @workgroup_size(1)
    fn main(@builtin(global_invocation_id) index: vec3u) {
      let start = 12u * index.x;
      var pose: array<f32, 12>;
      for (var word = 0u; word < 12u; word++) { pose[word] = records[start + word]; }
      let rotation = mat3x3f(vec3f(records[start], records[start + 4u], 0.0),
        vec3f(records[start + 1u], records[start + 5u], 0.0), vec3f(0.0, 0.0, 1.0));
      usable[index.x] = u32(${predicate});
    }`;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', [5, 1, 1], {
    0: {0: input, 1: output}
  });
  expect([...output]).toEqual([1, 1, 1, 0, 0]);
});

it('composes the TSDF pose validator and camera projection without redeclaring WGSL names', () => {
  // The prepare kernel concatenates these fragments into one module. WgslParser
  // retains repeated declarations, so check the module namespace explicitly.
  const source = DEPTH_TSDF_CAMERA_LIMITS_WGSL + SPLAT_FRAME_CAMERA_WGSL;
  const declarations = new WgslParser()
    .parse(source)
    .flatMap(statement =>
      statement instanceof WgslFunction || statement instanceof Struct ? [statement.name] : []
    );
  expect(declarations).toContain('hasUsableTSDFRotation');
  expect(declarations).toContain('getFrameCameraCoordinate');
  const names = new Set<string>();
  const duplicates = declarations.filter(name => {
    if (names.has(name)) return true;
    names.add(name);
    return false;
  });
  expect(duplicates).toEqual([]);
});
