// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  packGPUPoseRecord,
  packGPUQuaternionPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  type GPUPoseRecordConvertMode
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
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
  SECOND_POSE
} from './camera-geometry-oracle';

function expectWords(actual: readonly number[], expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (const [index, word] of expected.entries()) {
    expect(Number.isFinite(actual[index]), `word ${index}`).toBe(true);
    expect(Math.abs(actual[index] - word), `word ${index}`).toBeLessThanOrEqual(2e-6);
  }
}

function getConversionCase(mode: GPUPoseRecordConvertMode) {
  if (mode === 'quaternionToMatrix') {
    return {
      // The negated xyzw components have the same rotation. Keep translation unchanged.
      input: POSE_RECORD_CASES.map(({quaternion: [x, y, z, w, horizontal, vertical, depth]}) => [
        -x,
        -y,
        -z,
        -w,
        horizontal,
        vertical,
        depth
      ]),
      expected: POSE_RECORD_CASES.map(({matrix}) => matrix),
      invalid: [[0, 0, 0, 0, 101, 102, 103]]
    };
  }
  const reflection = Array.from<number>(IDENTITY_POSE);
  reflection[0] = -1;
  return {
    input: POSE_RECORD_CASES.map(({matrix}) => matrix),
    expected: POSE_RECORD_CASES.map(row => (mode === 'invert' ? row.inverse : row.quaternion)),
    // Reflection tests determinant independently of the Gram check. Shear tests the converse.
    invalid: [reflection, DETERMINANT_ONE_SHEAR]
  };
}

describe('GPUPoseRecordConvert on WebGPU', () => {
  for (const mode of ['matrixToQuaternion', 'quaternionToMatrix', 'invert'] as const) {
    it(`matches independent rotations for ${mode} and overwrites status on replay`, async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const graph = new GPUCommandGraph(device, {
        id: `pose-record-convert-${mode}`
      });
      const fixtures = getConversionCase(mode);
      const seeded = getSeededCameraCases();
      const input = [
        ...fixtures.input,
        ...seeded.map(row => (mode === 'quaternionToMatrix' ? row.quaternion : row.matrix))
      ];
      const expected = [
        ...fixtures.expected,
        ...seeded.map(row =>
          mode === 'quaternionToMatrix'
            ? row.matrix
            : mode === 'invert'
              ? row.inverse
              : row.quaternion
        )
      ];
      const invalid = [
        ...fixtures.invalid,
        ...fixtures.invalid.map(row => [Infinity, ...row.slice(1)])
      ];
      const poseCount = input.length + invalid.length;
      const inputWordCount = invalid[0].length;
      const outputWordCount = expected[0].length;
      const inputLength = poseCount * inputWordCount;
      const outputLength = poseCount * outputWordCount;
      const sentinel = 9876;
      // Prefix/suffix guards also force different per-binding word offsets in the shader.
      const inputWords = Float32Array.from([
        sentinel,
        ...input.flat(),
        ...invalid.flat(),
        sentinel
      ]);
      const source = createInputBuffer(device, inputWords);
      const destination = createOutputBuffer(device, outputLength + 3);
      const status = createOutputBuffer(device, poseCount + 4);
      try {
        destination.write(new Float32Array(outputLength + 3).fill(sentinel));
        status.write(new Uint32Array(poseCount + 4).fill(sentinel));
        const sourceView = importGraphBuffer(graph, 'source', source, 'float32');
        const destinationView = importGraphBuffer(graph, 'destination', destination, 'float32');
        const statusView = importGraphBuffer(graph, 'status', status, 'uint32');
        graph.add(
          new GPUPoseRecordConvert({
            records: graph.createDataView(sourceView.buffer, {
              format: 'float32',
              length: inputLength,
              byteOffset: 4
            }),
            mode,
            poseCount,
            output: {
              records: graph.createDataView(destinationView.buffer, {
                format: 'float32',
                length: outputLength,
                byteOffset: 8
              }),
              rowStatus: graph.createDataView(statusView.buffer, {
                format: 'uint32',
                length: poseCount,
                byteOffset: 12
              })
            }
          })
        );
        const compiled = graph.compile();
        try {
          const assertResult = async (replay: boolean) => {
            const words = await readFloat32(destination);
            const codes = await readUint32(status);
            expect(words.slice(0, 2)).toEqual([sentinel, sentinel]);
            expect(words[words.length - 1]).toBe(sentinel);
            expect(codes.slice(0, 3)).toEqual([sentinel, sentinel, sentinel]);
            expect(codes[codes.length - 1]).toBe(sentinel);
            for (let row = 0; row < poseCount; row++) {
              const firstWord = 2 + row * outputWordCount;
              const wordsForPose = words.slice(firstWord, firstWord + outputWordCount);
              const replaced = replay && row === input.length;
              const invalidRow = (replay && row === 0) || (row >= input.length && !replaced);
              expect(codes[3 + row]).toBe(invalidRow ? 1 : 0);
              if (invalidRow) {
                expect(wordsForPose.every(Number.isNaN)).toBe(true);
              } else {
                const expectedRow = replaced ? 0 : row;
                if (expectedRow < fixtures.input.length) {
                  expectWords(wordsForPose, expected[expectedRow]);
                } else {
                  // Unit roundoff is 2^-24. Allow 32 such rounding contributions for
                  // packing, norm, sqrt and matrix terms, scaled by the translation L1 norm.
                  // The seeded angles keep canonical |w| > 0.38 (no singular sign decision).
                  const scale =
                    1 +
                    seeded[expectedRow - fixtures.input.length].translation.reduce(
                      (sum, value) => sum + Math.abs(value),
                      0
                    );
                  const tolerance = ((32 * 2 ** -24) / (1 - 32 * 2 ** -24)) * scale;
                  expect(wordsForPose.every(Number.isFinite)).toBe(true);
                  for (const [word, value] of wordsForPose.entries()) {
                    expect(Math.abs(value - expected[expectedRow][word])).toBeLessThanOrEqual(
                      tolerance
                    );
                  }
                }
              }
            }
          };
          submitGraph(device, compiled, undefined);
          await assertResult(false);
          const initialWords = await readUint32(destination);
          const initialCodes = await readUint32(status);
          const originalInput = inputWords.slice();
          inputWords[1] = NaN;
          inputWords.set(input[0], 1 + input.length * inputWordCount);
          source.write(inputWords);
          submitGraph(device, compiled, undefined);
          await assertResult(true);
          source.write(originalInput);
          submitGraph(device, compiled, undefined);
          expect(await readUint32(destination)).toEqual(initialWords);
          expect(await readUint32(status)).toEqual(initialCodes);
        } finally {
          compiled.destroy();
        }
      } finally {
        source.destroy();
        destination.destroy();
        status.destroy();
      }
    });
  }

  it('applies the same quaternion norm boundary to the exact float32 words on host and GPU', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const graph = new GPUCommandGraph(device, {id: 'pose-quaternion-norm-boundary'});
    const [inside, outside] = QUATERNION_NORM_BOUNDARY_CASES;
    expect(packGPUQuaternionPoseRecord(inside.words)).toEqual(inside.words);
    expect(() => packGPUQuaternionPoseRecord(outside.words)).toThrow('quaternion squared norm');
    const input = createInputBuffer(device, Float32Array.of(...inside.words, ...outside.words));
    const records = createOutputBuffer(device, 24);
    const codes = createOutputBuffer(device, 2);
    try {
      graph.add(
        new GPUPoseRecordConvert({
          mode: 'quaternionToMatrix',
          poseCount: 2,
          records: importGraphBuffer(graph, 'input', input, 'float32'),
          output: {
            records: importGraphBuffer(graph, 'records', records, 'float32'),
            rowStatus: importGraphBuffer(graph, 'codes', codes, 'uint32')
          }
        })
      );
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled, undefined);
        expect(await readUint32(codes)).toEqual([0, 1]);
        const words = await readFloat32(records);
        expect(words.slice(0, 12).every(Number.isFinite)).toBe(true);
        expect(words.slice(12).every(Number.isNaN)).toBe(true);
      } finally {
        compiled.destroy();
      }
    } finally {
      input.destroy();
      records.destroy();
      codes.destroy();
    }
  });

  it('sustains matrix validation across two inversions and refuses out-of-range translations', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const graph = new GPUCommandGraph(device, {id: 'pose-matrix-inversion-chain'});
    const cosine = Math.SQRT1_2;
    const translationLimit = 2 ** 125;
    // A 45 degree rotation about Z gives an inverse translation with X = -sqrt(2) * translation.
    const rotateLargeTranslation = (translation: number) => [
      cosine,
      -cosine,
      0,
      translation,
      cosine,
      cosine,
      0,
      translation,
      0,
      0,
      1,
      0
    ];
    const translationAtLimit = [1, 0, 0, translationLimit, 0, 1, 0, 0, 0, 0, 1, 0];
    const poses = [
      NEAR_RIGID_POSE,
      ONE_SIDED_POSE,
      ONE_SIDED_POSE_TRANSPOSE,
      rotateLargeTranslation(3e38),
      rotateLargeTranslation(translationLimit),
      translationAtLimit
    ];
    const poseCount = poses.length;
    const input = createInputBuffer(device, Float32Array.from(poses.flat()));
    const inverted = createOutputBuffer(device, poseCount * 12);
    const restored = createOutputBuffer(device, poseCount * 12);
    const invertedCodes = createOutputBuffer(device, poseCount);
    const restoredCodes = createOutputBuffer(device, poseCount);
    try {
      const inputView = importGraphBuffer(graph, 'input', input, 'float32');
      const invertedView = importGraphBuffer(graph, 'inverted', inverted, 'float32');
      graph.add(
        new GPUPoseRecordConvert({
          id: 'first-inversion',
          mode: 'invert',
          records: inputView,
          poseCount,
          output: {
            records: invertedView,
            rowStatus: importGraphBuffer(graph, 'inverted-codes', invertedCodes, 'uint32')
          }
        })
      );
      graph.add(
        new GPUPoseRecordConvert({
          id: 'second-inversion',
          mode: 'invert',
          records: invertedView,
          poseCount,
          output: {
            records: importGraphBuffer(graph, 'restored', restored, 'float32'),
            rowStatus: importGraphBuffer(graph, 'restored-codes', restoredCodes, 'uint32')
          }
        })
      );
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled, undefined);
        const expectedCodes = [0, 1, 1, 1, 1, 0];
        expect(await readUint32(invertedCodes)).toEqual(expectedCodes);
        expect(await readUint32(restoredCodes)).toEqual(expectedCodes);
        const invertedWords = await readFloat32(inverted);
        const restoredWords = await readFloat32(restored);
        expectWords(invertedWords.slice(0, 12), [0.8, 0.6005, 0, 0, -0.6, 0.8, 0, 0, 0, 0, 1, 0]);
        expectWords(restoredWords.slice(0, 12), NEAR_RIGID_POSE);
        expect(invertedWords.slice(12, 60).every(Number.isNaN)).toBe(true);
        expect(restoredWords.slice(12, 60).every(Number.isNaN)).toBe(true);
        expect(invertedWords[63]).toBe(-translationLimit);
        expectWords(restoredWords.slice(60), translationAtLimit);
      } finally {
        compiled.destroy();
      }
    } finally {
      input.destroy();
      inverted.destroy();
      restored.destroy();
      invertedCodes.destroy();
      restoredCodes.destroy();
    }
  });

  it('composes, transforms, projects and lifts through the reusable WGSL in a second kernel', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const graph = new GPUCommandGraph(device, {id: 'camera-geometry-wgsl'});
    const camera = createInputBuffer(
      device,
      Float32Array.from([...POSE_RECORD_CASES[0].matrix, ...SECOND_POSE, 8, 12, 1.25, -2.5])
    );
    const destination = createOutputBuffer(device, 22);
    try {
      const cameraView = importGraphBuffer(graph, 'camera', camera, 'float32');
      const destinationView = importGraphBuffer(graph, 'destination', destination, 'float32');
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'exercise-shared-camera-geometry',
          operation: 'CameraGeometryContractTest',
          invocationCount: 1,
          bindings: [
            {name: 'cameraWords', view: cameraView, type: 'f32', access: 'read'},
            {name: 'resultWords', view: destinationView, type: 'f32', access: 'read_write'}
          ],
          declarations: `
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('cameraWords', 'pose', 'loadPose')}
${getGPUCameraRecordLoadWGSL('cameraWords', 'pinhole', 'loadIntrinsics')}`,
          body: /* wgsl */ `
  let first = loadPose(cameraWordsOffset);
  let second = loadPose(cameraWordsOffset + 12u);
  let composed = composePoseRecords(first, second);
  let point = applyPoseRecord(composed, vec3f(2.0, -3.0, 7.0));
  let intrinsics = loadIntrinsics(cameraWordsOffset + 24u);
  let pixel = projectPinhole(vec3f(2.0, -1.0, 4.0), intrinsics);
  let lifted = unprojectPinhole(pixel, 4.0, intrinsics);
  for (var word = 0u; word < 12u; word += 1u) {
    resultWords[resultWordsOffset + word] = composed[word];
  }
  resultWords[resultWordsOffset + 12u] = point.x;
  resultWords[resultWordsOffset + 13u] = point.y;
  resultWords[resultWordsOffset + 14u] = point.z;
  resultWords[resultWordsOffset + 15u] = pixel.x;
  resultWords[resultWordsOffset + 16u] = pixel.y;
  resultWords[resultWordsOffset + 17u] = lifted.x;
  resultWords[resultWordsOffset + 18u] = lifted.y;
  resultWords[resultWordsOffset + 19u] = lifted.z;
  resultWords[resultWordsOffset + 20u] = pixelCentreToEdge(pixel.x);
  resultWords[resultWordsOffset + 21u] = pixelEdgeToCentre(pixel.y);`
        })
      );
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled, undefined);
        expectWords(await readFloat32(destination), [
          ...COMPOSED_POSE,
          13,
          -1,
          -13,
          5.25,
          -5.5,
          2,
          -1,
          4,
          5.75,
          -6
        ]);
      } finally {
        compiled.destroy();
      }
    } finally {
      camera.destroy();
      destination.destroy();
    }
  });
});

it('loads five Brown–Conrady words at a nonzero offset and normalizes extreme runtime quaternions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'camera-record-offsets'});
  const coefficients = [0.125, -0.25, 0.75, -1.5, 2.5];
  const source = createInputBuffer(
    device,
    Float32Array.of(71, -29, ...coefficients, 2 ** 80, 2 ** -80, 83)
  );
  const destination = createOutputBuffer(device, 11);
  try {
    const input = importGraphBuffer(graph, 'source', source, 'float32');
    const view = graph.createDataView(input.buffer, {
      format: 'float32',
      byteOffset: 8,
      length: 7
    });
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'load-distortion-and-rotate',
        operation: 'CameraGeometryContractTest',
        invocationCount: 1,
        bindings: [
          {name: 'inputWords', view, type: 'f32', access: 'read'},
          {
            name: 'outputWords',
            view: importGraphBuffer(graph, 'output', destination, 'float32'),
            type: 'f32',
            access: 'read_write'
          }
        ],
        declarations: `
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('inputWords', 'brownConrady', 'loadDistortion')}`,
        body: /* wgsl */ `
        let coefficients = loadDistortion(inputWordsOffset);
        for (var word = 0u; word < 5u; word++) {
          outputWords[outputWordsOffset + word] = coefficients[word];
        }
        for (var row = 0u; row < 2u; row++) {
          let magnitude = inputWords[inputWordsOffset + 5u + row];
          let rotated = quaternionToRotation(vec4f(magnitude, magnitude, 0.0, 0.0)) * vec3f(2.0, -3.0, 7.0);
          let offset = outputWordsOffset + 5u + 3u * row;
          outputWords[offset] = rotated.x;
          outputWords[offset + 1u] = rotated.y;
          outputWords[offset + 2u] = rotated.z;
        }
      `
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const words = await readFloat32(destination);
      expect(words.slice(0, 5)).toEqual(coefficients);
      // Half turn about (1,1,0) exchanges x/y and reverses z. Allow 16 roundoff
      // contributions through normalization and rotation, scaled by the largest input (7).
      const tolerance = 16 * 2 ** -24 * 7;
      for (const [index, expected] of [-3, 2, -7, -3, 2, -7].entries()) {
        expect(Math.abs(words[5 + index] - expected)).toBeLessThanOrEqual(tolerance);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    source.destroy();
    destination.destroy();
  }
});

it('uses the host shear threshold for both adjacent encoded matrix records', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {
    id: 'pose-matrix-shear-boundary'
  });
  const above = Float32Array.from(IDENTITY_POSE);
  above[1] = Math.fround(0.002);
  const below = above.slice();
  below[1] -= 2 ** -32;
  expect(packGPUPoseRecord(below)).toEqual(below);
  expect(() => packGPUPoseRecord(above)).toThrow('orthonormal rows and columns within 0.002');
  const input = createInputBuffer(device, Float32Array.of(...below, ...above));
  const output = createOutputBuffer(device, 24);
  const status = createOutputBuffer(device, 2);
  try {
    graph.add(
      new GPUPoseRecordConvert({
        mode: 'invert',
        poseCount: 2,
        records: importGraphBuffer(graph, 'input', input, 'float32'),
        output: {
          records: importGraphBuffer(graph, 'output', output, 'float32'),
          rowStatus: importGraphBuffer(graph, 'status', status, 'uint32')
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(status)).toEqual([0, 1]);
      const words = await readFloat32(output);
      expect(words.slice(0, 12).map(value => (value === 0 ? 0 : value))).toEqual([
        1,
        0,
        0,
        0,
        below[1],
        1,
        0,
        0,
        0,
        0,
        1,
        0
      ]);
      expect(words.slice(12).every(Number.isNaN)).toBe(true);
    } finally {
      compiled.destroy();
    }
  } finally {
    input.destroy();
    output.destroy();
    status.destroy();
  }
});
