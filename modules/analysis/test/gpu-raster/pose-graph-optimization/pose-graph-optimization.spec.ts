// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {fp64arithmetic} from '@luma.gl/shaders';
import {expect, it} from 'vitest';
import {
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  invertPoseRecord,
  quaternionToRotation,
  rotationToQuaternion
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPU_POSE_RECORD_CONVERT_ROW_STATUS,
  GPUPoseRecordConvert
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUPoseGraphOptimizationParameterValues,
  GPUPoseGraphOptimization,
  POSE_GRAPH_TERMINATION
} from '../../../src/raster-analysis/pose-graph-optimization/index';
import {
  EDGE_BLOCK_WORDS,
  EDGE_TERM_WORDS,
  POSE_GRAPH_TRIAL_LOSS_BODY,
  POSE_GRAPH_TRIAL_LOSS_WGSL
} from '../../../src/raster-analysis/pose-graph-optimization/pose-graph-optimization-kernels';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createSeededPosePairs,
  createSquareLoopFixture,
  createTranslationFixture,
  evaluatePoseGraphObjective,
  getPoseGraphIncidences,
  optimizePoseGraphOnCPU,
  type PoseGraphFixture
} from './pose-graph-optimization-oracle';

const GUARD = 712;

const MATRIX_WORDS = GPU_POSE_RECORD_LAYOUT.wordCount;
const QUATERNION_WORDS = GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount;

/** Pack the oracle's local-to-world quaternions as the optimizer's world-to-local matrices. */
function packMatrixRecords(poses: ArrayLike<number>, invert: boolean): Float32Array {
  const records = new Float32Array((poses.length / QUATERNION_WORDS) * MATRIX_WORDS);
  for (let pose = 0; pose < poses.length / QUATERNION_WORDS; pose++) {
    const first = pose * QUATERNION_WORDS;
    const rotation = quaternionToRotation([
      poses[first],
      poses[first + 1],
      poses[first + 2],
      poses[first + 3]
    ]);
    const matrix = Float64Array.of(
      rotation[0],
      rotation[1],
      rotation[2],
      poses[first + 4],
      rotation[3],
      rotation[4],
      rotation[5],
      poses[first + 5],
      rotation[6],
      rotation[7],
      rotation[8],
      poses[first + 6]
    );
    records.set(invert ? invertPoseRecord(matrix) : matrix, pose * MATRIX_WORDS);
  }
  return records;
}

function getOraclePoseWords(records: number[]): number[] {
  const poses: number[] = [];
  for (let first = 0; first < records.length; first += MATRIX_WORDS) {
    const localToWorld = invertPoseRecord(records.slice(first, first + MATRIX_WORDS));
    const rotation = rotationToQuaternion([
      localToWorld[0],
      localToWorld[1],
      localToWorld[2],
      localToWorld[4],
      localToWorld[5],
      localToWorld[6],
      localToWorld[8],
      localToWorld[9],
      localToWorld[10]
    ]);
    poses.push(...rotation, localToWorld[3], localToWorld[7], localToWorld[11]);
  }
  return poses;
}

function createReplay(
  device: Device,
  fixture: PoseGraphFixture,
  maximumIterations: number,
  maximumLinearIterations: number,
  measurementPort: 'destinationToSource' | 'sourceToDestination' = 'destinationToSource',
  invertForConsumer = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const nodeCount = fixture.initialPoses.length / QUATERNION_WORDS;
  const edgeCount = fixture.edgeNodes.length / 2;
  function bind<Format extends 'float32' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    words: number
  ) {
    const buffer = createOutputBuffer(device, words + 2);
    buffers.push(buffer);
    const values = format === 'float32' ? new Float32Array(words + 2) : new Uint32Array(words + 2);
    buffer.write(values.fill(GUARD));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format,
      length: words / (format === 'uint32x2' ? 2 : 1),
      byteOffset: 4
    });
    return {buffer, view};
  }
  try {
    const initialWorldToCamera = bind(
      'initial-world-to-camera',
      'float32',
      MATRIX_WORDS * nodeCount
    );
    const edgeNodes = bind('edge-nodes', 'uint32x2', 2 * edgeCount);
    const measurements = bind('measurements', 'float32', MATRIX_WORDS * edgeCount);
    const information = bind('information', 'float32', 21 * edgeCount);
    const rowOffsets = bind('row-offsets', 'uint32', nodeCount + 1);
    const incidences = bind('incidences', 'uint32', 2 * edgeCount);
    const parameters = bind('parameters', 'float32', 5);
    const worldToCamera = bind('world-to-camera', 'float32', MATRIX_WORDS * nodeCount);
    const objective = bind('objective', 'float32', 1);
    const code = bind('code', 'uint32', 1);
    const validity = bind('validity', 'uint32', 1);
    const iterationCount = bind('iteration-count', 'uint32', 1);
    const converged = bind('converged', 'uint32', 1);
    const iterationLimitReached = bind('iteration-limit-reached', 'uint32', 1);
    const edgeTransforms =
      measurementPort === 'sourceToDestination'
        ? {sourceToDestination: measurements.view}
        : {destinationToSource: measurements.view};
    graph.add(
      new GPUPoseGraphOptimization({
        nodeCount,
        edgeCount,
        maximumIterations,
        maximumLinearIterations,
        initialWorldToCamera: initialWorldToCamera.view,
        edgeNodes: edgeNodes.view,
        ...edgeTransforms,
        information: information.view,
        rowOffsets: rowOffsets.view,
        incidences: incidences.view,
        parameters: parameters.view,
        output: {
          worldToCamera: worldToCamera.view,
          objective: objective.view,
          status: {
            code: code.view,
            validity: validity.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    const downstream = invertForConsumer
      ? {
          records: bind('camera-to-world', 'float32', MATRIX_WORDS * nodeCount),
          rowStatus: bind('camera-to-world-status', 'uint32', nodeCount)
        }
      : undefined;
    if (downstream) {
      graph.add(
        new GPUPoseRecordConvert({
          id: 'camera-to-world-for-consumer',
          mode: 'invert',
          records: worldToCamera.view,
          poseCount: nodeCount,
          output: {
            records: downstream.records.view,
            rowStatus: downstream.rowStatus.view
          }
        })
      );
    }
    const compiled = graph.compile();
    return {
      async run(
        current: PoseGraphFixture,
        currentParameters: Float32Array,
        topology = getPoseGraphIncidences(nodeCount, current.edgeNodes),
        matrixRecords = {
          initialPoses: packMatrixRecords(current.initialPoses, true),
          relativePoses: packMatrixRecords(
            current.relativePoses,
            measurementPort === 'sourceToDestination'
          )
        }
      ) {
        initialWorldToCamera.buffer.write(matrixRecords.initialPoses, 4);
        edgeNodes.buffer.write(current.edgeNodes, 4);
        measurements.buffer.write(matrixRecords.relativePoses, 4);
        information.buffer.write(current.information, 4);
        rowOffsets.buffer.write(topology.rowOffsets, 4);
        incidences.buffer.write(topology.incidences, 4);
        parameters.buffer.write(currentParameters, 4);
        submitGraph(device, compiled, undefined);
        const [
          poseWords,
          objectives,
          codes,
          validities,
          iterations,
          convergences,
          limits,
          consumerWords,
          consumerStatus
        ] = await Promise.all([
          readFloat32(worldToCamera.buffer),
          readFloat32(objective.buffer),
          readUint32(code.buffer),
          readUint32(validity.buffer),
          readUint32(iterationCount.buffer),
          readUint32(converged.buffer),
          readUint32(iterationLimitReached.buffer),
          downstream ? readFloat32(downstream.records.buffer) : undefined,
          downstream ? readUint32(downstream.rowStatus.buffer) : undefined
        ]);
        for (const values of [
          poseWords,
          objectives,
          codes,
          validities,
          iterations,
          convergences,
          limits
        ]) {
          expect(values[0]).toBe(GUARD);
          expect(values.at(-1)).toBe(GUARD);
        }
        const matrixPoses = poseWords.slice(1, -1);
        return {
          matrixPoses,
          get poses() {
            return getOraclePoseWords(matrixPoses);
          },
          cameraToWorld: consumerWords?.slice(1, -1),
          cameraToWorldStatus: consumerStatus?.slice(1, -1),
          objective: objectives[1],
          code: codes[1],
          validity: validities[1],
          iterationCount: iterations[1],
          converged: convergences[1],
          iterationLimitReached: limits[1]
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) {
          buffer.destroy();
        }
      }
    };
  } catch (error) {
    for (const buffer of buffers) {
      buffer.destroy();
    }
    throw error;
  }
}

function expectClose(actual: number, wanted: number, tolerance: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - wanted)).toBeLessThanOrEqual(tolerance * Math.max(1, Math.abs(wanted)));
}

function expectPosesClose(actual: number[], wanted: ArrayLike<number>, tolerance: number): void {
  expect(actual).toHaveLength(wanted.length);
  for (let index = 0; index < actual.length; index++) {
    expectClose(actual[index], wanted[index], tolerance);
  }
}

it('passes named odometry transforms through the pose graph and GPU inversion for downstream cameras', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);

  // Odometry publishes an origin-to-camera path and a first-camera-to-second-camera edge.
  // The two rotations are about different axes, so the composition also tests frame order.
  const firstPath = Float32Array.of(-0, -1, 0, 1, 1, 0, 0, -2, 0, 0, 1, 3);
  const firstToSecond = Float32Array.of(1, 0, 0, 2, 0, 0, -1, 3, 0, 1, 0, 4);
  // firstToSecond * firstPath rotates [1, -2, 3] to [1, -3, -2] before adding [2, 3, 4].
  const expectedPath = Float32Array.of(0, -1, 0, 3, 0, 0, -1, 0, 1, 0, 0, 2);
  const expectedCameraToWorld = Float32Array.of(
    0,
    1,
    0,
    2,
    -1,
    0,
    0,
    1,
    0,
    0,
    1,
    -3,
    0,
    0,
    1,
    -2,
    -1,
    0,
    0,
    3,
    0,
    -1,
    0,
    0
  );
  const noisyPath = expectedPath.slice();
  noisyPath[3] += 0.25;
  noisyPath[7] -= 0.25;
  noisyPath[11] += 0.125;
  const initialPoses = Float32Array.of(...firstPath, ...noisyPath);
  const fixture = createTranslationFixture([0], 0);
  const topology = getPoseGraphIncidences(2, fixture.edgeNodes);
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0});

  for (const [direction, relativePoses] of [
    ['sourceToDestination', firstToSecond],
    ['destinationToSource', Float32Array.from(invertPoseRecord(firstToSecond))]
  ] as const) {
    const replay = createReplay(device, fixture, 4, 8, direction, true);
    try {
      const result = await replay.run(fixture, parameters, topology, {initialPoses, relativePoses});
      expect(result.code).toBe(POSE_GRAPH_TERMINATION.ok);
      expect(result.validity).toBe(1);
      expectClose(result.objective, 0, 1e-9);
      expect(result.matrixPoses).toHaveLength(24);
      expect(result.matrixPoses.slice(0, MATRIX_WORDS)).toEqual([...firstPath]);
      expectPosesClose(result.matrixPoses.slice(MATRIX_WORDS), expectedPath, 5e-5);
      expectPosesClose(result.cameraToWorld ?? [], expectedCameraToWorld, 5e-5);
      expect(result.cameraToWorldStatus).toEqual([
        GPU_POSE_RECORD_CONVERT_ROW_STATUS.ok,
        GPU_POSE_RECORD_CONVERT_ROW_STATUS.ok
      ]);

      const invalidMeasurement = relativePoses.slice();
      invalidMeasurement[0] = 2;
      const invalid = await replay.run(fixture, parameters, topology, {
        initialPoses,
        relativePoses: invalidMeasurement
      });
      expect(invalid.code).toBe(POSE_GRAPH_TERMINATION.invalidInput);
      expect(invalid.validity).toBe(0);
      expect(invalid.iterationCount).toBe(0);
      expect(invalid.objective).toBeNaN();
      expect(invalid.matrixPoses).toEqual([...initialPoses]);
    } finally {
      replay.destroy();
    }
  }
}, 60_000);

it('matches a float64 central-difference step on a noncommuting noisy square', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSquareLoopFixture();
  // A finite GN update isolates the Jacobians, off-diagonal transposes and PCG accuracy.
  const parameters = getGPUPoseGraphOptimizationParameterValues({
    damping: 0,
    loss: 'huber',
    lossScale: 0.32,
    linearTolerance: 1e-6
  });
  const replay = createReplay(device, fixture, 1, 32);
  try {
    const expected = optimizePoseGraphOnCPU(fixture, parameters, 1);
    const result = await replay.run(fixture, parameters);
    expectPosesClose(result.poses, expected.poses, 4e-4);
    expectClose(result.objective, expected.objective, 4e-5);
    expect(result.matrixPoses.slice(0, MATRIX_WORDS)).toEqual([
      ...packMatrixRecords(fixture.initialPoses, true).slice(0, MATRIX_WORDS)
    ]);
    expect(result.code).toBe(POSE_GRAPH_TERMINATION.notConverged);
    expect(result.iterationCount).toBe(1);
    expect(result.validity).toBe(1);
    expect(result.converged).toBe(0);
    expect(result.iterationLimitReached).toBe(1);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('solves one coupled pose in one PCG step with its full diagonal block', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const square = createSquareLoopFixture();
  const fixture = {
    initialPoses: square.initialPoses.slice(0, 14),
    edgeNodes: square.edgeNodes.slice(0, 2),
    relativePoses: square.relativePoses.slice(0, 7),
    information: square.information.slice(0, 21)
  };
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0.04});
  const replay = createReplay(device, fixture, 1, 1);
  try {
    // The anchored system has exactly one dense 6x6 block. Its block-Jacobi inverse
    // solves this damped system in one direction even with coupled tangent components.
    const expected = optimizePoseGraphOnCPU(fixture, parameters, 1);
    const result = await replay.run(fixture, parameters);
    expect(result.code).toBe(POSE_GRAPH_TERMINATION.notConverged);
    expect(result.validity).toBe(1);
    expectPosesClose(result.poses, expected.poses, 2e-5);
    expectClose(result.objective, expected.objective, 2e-6);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('relinearizes a noisy square under adaptive damping and improves beyond its first step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSquareLoopFixture();
  const parameters = getGPUPoseGraphOptimizationParameterValues({
    loss: 'cauchy',
    lossScale: 0.35,
    damping: 0.03,
    gradientTolerance: 3e-5
  });
  const replay = createReplay(device, fixture, 10, 22);
  try {
    const first = optimizePoseGraphOnCPU(fixture, parameters, 1);
    const expected = optimizePoseGraphOnCPU(fixture, parameters, 10);
    const result = await replay.run(fixture, parameters);
    expect(result.validity).toBe(1);
    expect(result.iterationCount).toBeGreaterThan(1);
    expect(result.objective).toBeGreaterThan(0);
    expect(result.objective).toBeLessThan(first.objective);
    expectClose(result.objective, expected.objective, 1e-5);
    expectPosesClose(result.poses, expected.poses, 5e-4);
    expectClose(
      result.objective,
      evaluatePoseGraphObjective(fixture, result.poses, parameters),
      1e-5
    );
  } finally {
    replay.destroy();
  }
}, 60_000);

it('distinguishes quadratic, Huber and Cauchy reweighting when parameters change on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTranslationFixture([0, 0, 8], 0);
  const replay = createReplay(device, fixture, 12, 3);
  try {
    for (const [loss, expectedPosition] of [
      ['quadratic', 8 / 3],
      ['huber', 0.5],
      ['cauchy', 0.0623]
    ] as const) {
      const parameters = getGPUPoseGraphOptimizationParameterValues({
        loss,
        gradientTolerance: 5e-4
      });
      const expected = optimizePoseGraphOnCPU(fixture, parameters, 12);
      const result = await replay.run(fixture, parameters);
      expect(result.code).toBe(POSE_GRAPH_TERMINATION.ok);
      expect(result.validity).toBe(1);
      expect(result.converged).toBe(1);
      expect(result.iterationLimitReached).toBe(0);
      expect(result.matrixPoses.slice(0, MATRIX_WORDS)).toEqual([
        ...packMatrixRecords(fixture.initialPoses, true).slice(0, MATRIX_WORDS)
      ]);
      expectClose(result.poses[11], expectedPosition, 4e-4);
      expectPosesClose(result.poses, expected.poses, 4e-4);
      expectClose(result.objective, expected.objective, 1e-5);
    }
  } finally {
    replay.destroy();
  }
}, 60_000);

it('clears replayed state for disconnected graphs, malformed incidence lists and the Log cut', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: PoseGraphFixture = {
    initialPoses: Float32Array.of(
      0,
      0,
      0,
      1,
      0,
      0,
      0,
      0,
      0,
      0,
      1,
      1.2,
      0,
      0,
      0,
      0,
      0,
      1,
      2.3,
      0,
      0,
      0,
      0,
      0,
      1,
      3.4,
      0,
      0
    ),
    edgeNodes: Uint32Array.of(0, 1, 1, 2, 2, 3),
    relativePoses: createTranslationFixture([1, 1, 1], 0).relativePoses,
    information: createTranslationFixture([1, 1, 1], 0).information
  };
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0.01});
  const replay = createReplay(device, fixture, 6, 10);
  try {
    const valid = await replay.run(fixture, parameters);
    expect(valid.code).toBe(POSE_GRAPH_TERMINATION.ok);
    expectClose(valid.poses[25], 3, 1e-4);
    const disconnected = {...fixture, edgeNodes: Uint32Array.of(0, 1, 2, 3, 3, 2)};
    const singular = await replay.run(disconnected, parameters);
    expect(singular.code).toBe(POSE_GRAPH_TERMINATION.singular);
    expect(singular.validity).toBe(0);
    expect(singular.converged).toBe(0);
    expect(singular.iterationLimitReached).toBe(0);
    expect(singular.iterationCount).toBe(0);
    expect(singular.matrixPoses).toEqual([...packMatrixRecords(fixture.initialPoses, true)]);

    const topology = getPoseGraphIncidences(4, fixture.edgeNodes);
    topology.incidences[2] = topology.incidences[1];
    const invalid = await replay.run(fixture, parameters, topology);
    expect(invalid.code).toBe(POSE_GRAPH_TERMINATION.invalidInput);
    expect(invalid.objective).toBeNaN();
    expect(invalid.validity).toBe(0);
    expect(invalid.iterationCount).toBe(0);

    const indefiniteInformation = fixture.information.slice();
    indefiniteInformation[0] = -1;
    expect(
      (await replay.run({...fixture, information: indefiniteInformation}, parameters)).code
    ).toBe(POSE_GRAPH_TERMINATION.invalidInput);

    const cut = {...fixture, relativePoses: fixture.relativePoses.slice()};
    cut.relativePoses.set([1, 0, 0, 0]);
    const diverged = await replay.run(cut, parameters);
    expect(diverged.code).toBe(POSE_GRAPH_TERMINATION.diverged);
    expect(diverged.validity).toBe(0);
    // The principal Log has a usable objective at the cut, but no Jacobian there.
    expectClose(
      diverged.objective,
      evaluatePoseGraphObjective(cut, cut.initialPoses, parameters),
      1e-5
    );
    expect(diverged.iterationCount).toBe(1);
    expect(diverged.matrixPoses).toEqual([...packMatrixRecords(fixture.initialPoses, true)]);
    expect(await replay.run(fixture, parameters)).toEqual(valid);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('converges at a stationary reverse edge despite ill-conditioned or rounded-away pivots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {...createTranslationFixture([-512], 512), edgeNodes: Uint32Array.of(1, 0)};
  const replay = createReplay(device, fixture, 3, 4);
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0});
  try {
    for (const distance of [512, 8192]) {
      const stationary = {
        ...createTranslationFixture([-distance], distance),
        edgeNodes: fixture.edgeNodes
      };
      const result = await replay.run(stationary, parameters);
      expect(result.code).toBe(POSE_GRAPH_TERMINATION.ok);
      expect(result.iterationCount).toBe(1);
      expect(result.converged).toBe(1);
      expect(result.validity).toBe(1);
      expect(result.objective).toBe(0);
      expect(result.matrixPoses).toEqual([...packMatrixRecords(stationary.initialPoses, true)]);
    }
    // At 512 the positive pivot remains usable when a solve is actually needed.
    const shifted = {...createTranslationFixture([-511], 512), edgeNodes: fixture.edgeNodes};
    const solved = await replay.run(shifted, parameters);
    expect(solved.code).toBe(POSE_GRAPH_TERMINATION.ok);
    expect(Math.abs(solved.poses[11] - 511)).toBeLessThanOrEqual(2 ** -15);
    expect(solved.iterationCount).toBe(2);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('retains the small gradient in both edge orders and stops at the quadratic minimizer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const small = 2 ** -15;
  const ordered = createTranslationFixture([1024, -1024, small], 0);
  const permuted = createTranslationFixture([1024, small, -1024], 0);
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0});
  // Starting gradient is -small. The unique minimizer is the mean, small / 3.
  for (const maximumIterations of [1, 2]) {
    const replay = createReplay(device, ordered, maximumIterations, 4);
    try {
      for (const fixture of [ordered, permuted]) {
        const result = await replay.run(fixture, parameters);
        expect(Number.isFinite(result.poses[11])).toBe(true);
        expect(Math.abs(result.poses[11] - small / 3)).toBeLessThan(5e-10);
        expect(result.iterationCount).toBe(maximumIterations);
        expect(result.validity).toBe(1);
        expect(result.converged).toBe(maximumIterations - 1);
        expect(result.iterationLimitReached).toBe(2 - maximumIterations);
        expect(result.code).toBe(
          maximumIterations === 1 ? POSE_GRAPH_TERMINATION.notConverged : POSE_GRAPH_TERMINATION.ok
        );
      }
    } finally {
      replay.destroy();
    }
  }
}, 60_000);

it('keeps low residual words when a trial increases the loss while rounded totals tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const small = 2 ** -15;
  const before = Math.fround(small / 3);
  const after = Math.fround((5 * small) / 9);
  const measurements = [1024, -1024, small];
  const fixture = createTranslationFixture(measurements, after);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const inputs = new Map<string, Buffer>();
  const bind = <Format extends 'float32' | 'uint32x2'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    inputs.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  try {
    const edgeBlocks = new Float32Array(EDGE_BLOCK_WORDS * measurements.length);
    const factors = new Float32Array(36 * measurements.length);
    for (const [edge, measurement] of measurements.entries()) {
      const residual = before - measurement;
      const high = Math.fround(residual);
      edgeBlocks[edge * EDGE_BLOCK_WORDS + 120] = 0.5 * residual ** 2;
      edgeBlocks[edge * EDGE_BLOCK_WORDS + 124] = high;
      edgeBlocks[edge * EDGE_BLOCK_WORDS + 142] = residual - high;
      for (let component = 0; component < 6; component++) {
        factors[edge * 36 + component * 7] = 1;
      }
    }
    const terms = createOutputBuffer(device, EDGE_TERM_WORDS * measurements.length);
    buffers.push(terms);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'evaluate-pose-graph-trial-loss',
        operation: 'GPUPoseGraphOptimization',
        bindings: [
          {
            name: 'edgeNodes',
            view: bind('nodes', 'uint32x2', fixture.edgeNodes),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'trialPoses',
            view: bind('trial', 'float32', fixture.initialPoses),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'relativePoses',
            view: bind('relative', 'float32', fixture.relativePoses),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'parameters',
            view: bind('parameters', 'float32', getGPUPoseGraphOptimizationParameterValues()),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'informationFactors',
            view: bind('factors', 'float32', factors),
            type: 'f32',
            access: 'read'
          },
          {
            name: 'edgeBlocks',
            view: bind('current', 'float32', edgeBlocks),
            type: 'f32',
            access: 'read'
          },
          {
            name: 'edgeTerms',
            view: importGraphBuffer(graph, 'terms', terms, 'float32'),
            type: 'f32',
            access: 'read_write'
          }
        ],
        invocationCount: measurements.length,
        declarations: POSE_GRAPH_TRIAL_LOSS_WGSL,
        body: POSE_GRAPH_TRIAL_LOSS_BODY,
        modules: [fp64arithmetic]
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const words = await readFloat32(terms);
      let change = 0;
      for (let edge = 0; edge < measurements.length; edge++) {
        expect(words[edge * EDGE_TERM_WORDS + 3]).toBe(0);
        change += words[edge * EDGE_TERM_WORDS + 1];
        change += words[edge * EDGE_TERM_WORDS + 2];
      }
      const exactChange = 1.5 * (after - before) * (after + before - (2 * small) / 3);
      expect(change).toBeGreaterThan(0);
      expect(Math.abs(change - exactChange)).toBeLessThan(1e-13);

      // Reuse the same pipeline and keep the other two edges at zero residual.
      const huber = createTranslationFixture([0, 0, 0], 0);
      const scale = 2 ** -19;
      edgeBlocks.fill(0);
      edgeBlocks[120] = scale * (128 - scale / 2);
      edgeBlocks[124] = 128;
      inputs.get('trial')!.write(huber.initialPoses);
      inputs.get('relative')!.write(huber.relativePoses);
      inputs.get('current')!.write(edgeBlocks);
      inputs.get('parameters')!.write(
        getGPUPoseGraphOptimizationParameterValues({
          loss: 'huber',
          lossScale: scale
        })
      );
      submitGraph(device, compiled, undefined);
      const huberWords = await readFloat32(terms);
      expect(huberWords[3]).toBe(0);
      const huberChange = huberWords[1] + huberWords[2];
      expect(huberChange).toBeLessThan(0);
      const exactHuberChange = -(2 ** -12) + 2 ** -39;
      // The products and high/low sum are dyadic. Allow four f32 ulps in the
      // radius at 128, scaled by the Huber slope, for the GPU square root.
      expect(Math.abs(huberChange - exactHuberChange)).toBeLessThanOrEqual(4 * 2 ** -16 * scale);

      // Two opposing saturated contributions expose a lost low word in an outer radius.
      // The third edge starts and finishes with zero residual to reuse this pipeline.
      const originOffset = 2 ** -19;
      const opposing = createTranslationFixture([0, 128, 128], 128);
      edgeBlocks.fill(0);
      edgeBlocks[120] = originOffset ** 2 / 2;
      edgeBlocks[124] = originOffset;
      edgeBlocks[EDGE_BLOCK_WORDS + 120] = 127.5 - originOffset;
      edgeBlocks[EDGE_BLOCK_WORDS + 124] = -128;
      edgeBlocks[EDGE_BLOCK_WORDS + 142] = originOffset;
      inputs.get('trial')!.write(opposing.initialPoses);
      inputs.get('relative')!.write(opposing.relativePoses);
      inputs.get('current')!.write(edgeBlocks);
      inputs.get('parameters')!.write(getGPUPoseGraphOptimizationParameterValues({loss: 'huber'}));
      submitGraph(device, compiled, undefined);
      const opposingWords = await readFloat32(terms);
      let opposingChange = 0;
      for (let edge = 0; edge < 3; edge++) {
        expect(opposingWords[edge * EDGE_TERM_WORDS + 3]).toBe(0);
        opposingChange += opposingWords[edge * EDGE_TERM_WORDS + 1];
        opposingChange += opposingWords[edge * EDGE_TERM_WORDS + 2];
      }
      expect(opposingChange).toBeGreaterThan(0);
      // A paired f32 sum has about 48 significant bits. Eight units at scale 128
      // cover forming and summing the two nearly equal edge losses.
      expect(Math.abs(opposingChange - (originOffset - originOffset ** 2 / 2))).toBeLessThanOrEqual(
        8 * 128 * 2 ** -48
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) {
      buffer.destroy();
    }
  }
}, 60_000);

it('includes edge 259 in the sparse solve and the hierarchical loss decision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements = Array<number>(260).fill(0);
  measurements[259] = -1;
  const fixture = {
    ...createTranslationFixture(measurements, 0),
    initialPoses: Float32Array.from(Array.from({length: 10}, () => [0, 0, 0, 1, 0, 0, 0]).flat()),
    edgeNodes: Uint32Array.from(
      measurements.flatMap((_, edge) => {
        const source = Math.floor(edge / 26);
        return [source, (source + 1) % 10];
      })
    )
  };
  const parameters = getGPUPoseGraphOptimizationParameterValues({
    damping: 0,
    linearTolerance: 1e-6
  });
  const replay = createReplay(device, fixture, 1, 20);
  try {
    const result = await replay.run(fixture, parameters);
    expect(result.code).toBe(POSE_GRAPH_TERMINATION.notConverged);
    expect(result.validity).toBe(1);
    // The bundle means sum to -1/26, so each of the ten relative differences
    // receives the same +1/260 closure correction. Only the last edge has nonzero data.
    for (let node = 0; node < 10; node++) {
      expectClose(result.poses[node * 7 + 4], node / 260, 2e-6);
    }
    expectClose(result.objective, 0.5 - 9 / 520, 2e-6);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('keeps the last finite objective after a rejected ceiling-damped step and can replay successfully', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTranslationFixture([1.001], 1);
  const replay = createReplay(device, fixture, 3, 4);
  try {
    const rejected = await replay.run(
      fixture,
      getGPUPoseGraphOptimizationParameterValues({damping: 1e6})
    );
    const initialLoss = 0.5 * (fixture.relativePoses[4] - 1) ** 2;
    expect(rejected.code).toBe(POSE_GRAPH_TERMINATION.diverged);
    expect(rejected.validity).toBe(0);
    expect(rejected.converged).toBe(0);
    expect(rejected.iterationLimitReached).toBe(0);
    expect(rejected.iterationCount).toBe(1);
    expect(rejected.matrixPoses).toEqual([...packMatrixRecords(fixture.initialPoses, true)]);
    expect(rejected.objective).toBeGreaterThan(0);
    expectClose(rejected.objective, initialLoss, 1e-12);

    const success = await replay.run(
      fixture,
      getGPUPoseGraphOptimizationParameterValues({damping: 0})
    );
    expect(success.code).toBe(POSE_GRAPH_TERMINATION.ok);
    expect(success.poses[11]).toBe(fixture.relativePoses[4]);
    expect(success.objective).toBe(0);
    expect(success.iterationCount).toBe(2);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('publishes the initial objective, untouched poses and a budget exit for zero rounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTranslationFixture([2], 0);
  const parameters = getGPUPoseGraphOptimizationParameterValues({damping: 0});
  const replay = createReplay(device, fixture, 0, 1);
  try {
    const result = await replay.run(fixture, parameters);
    expect(result).toMatchObject({
      matrixPoses: [...packMatrixRecords(fixture.initialPoses, true)],
      objective: 2,
      code: POSE_GRAPH_TERMINATION.notConverged,
      validity: 1,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });
    const halfTurn = createTranslationFixture([0], 0);
    halfTurn.relativePoses.set([1, 0, 0, 0]);
    const cut = await replay.run(halfTurn, parameters);
    expect(cut.code).toBe(POSE_GRAPH_TERMINATION.notConverged);
    expect(cut.validity).toBe(1);
    expect(cut.iterationCount).toBe(0);
    expectClose(cut.objective, Math.PI ** 2 / 2, 2e-6);

    for (const axis of [1, -1]) {
      const coupledCut = createTranslationFixture([0], 1);
      coupledCut.initialPoses.set([axis, 0, 0, 0], 7);
      coupledCut.information[6] = 0.5;
      const coupled = await replay.run(coupledCut, parameters);
      expect(coupled.validity).toBe(1);
      expect(coupled.iterationCount).toBe(0);
      // Atan2, Cholesky and the six-word norm contribute fewer than 32 f32 roundoff units.
      const expected = (Math.PI ** 2 + Math.PI + 1) / 2;
      expectClose(coupled.objective, expected, 32 * 2 ** -24 * expected);
    }

    const cancelled = createTranslationFixture([8192], 8192);
    cancelled.initialPoses[4] = 2 ** -12;
    cancelled.information[9] = 2 ** 24;
    const residual = await replay.run(cancelled, parameters);
    expect(residual).toMatchObject({
      matrixPoses: [...packMatrixRecords(cancelled.initialPoses, true)],
      objective: 0.5,
      code: POSE_GRAPH_TERMINATION.notConverged,
      validity: 1,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });

    const encoded = createTranslationFixture([0], 0);
    encoded.information[14] = 2 ** 32;
    const cosine = Math.fround(0.6);
    const sine = Math.fround(0.8);
    const first = [cosine, -sine, 0, 8192, sine, cosine, 0, 0, 0, 0, 1, 0];
    const second = first.slice();
    second[7] = 2 ** -16;
    const records = Float32Array.from([...first, ...second]);
    const closeCentres = await replay.run(encoded, parameters, undefined, {
      initialPoses: records,
      relativePoses: Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    });
    expect(closeCentres).toMatchObject({
      matrixPoses: [...records],
      code: POSE_GRAPH_TERMINATION.notConverged,
      validity: 1,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });
    // The identical rotations cancel. Translation-Y whitening is exactly 2^16.
    expect(closeCentres.objective).toBe(0.5);

    // The supported objective domain requires a finite squared whitened radius.
    const extreme = createTranslationFixture([1e20], 0);
    const unsupported = await replay.run(
      extreme,
      getGPUPoseGraphOptimizationParameterValues({loss: 'cauchy'})
    );
    expect(unsupported.code).toBe(POSE_GRAPH_TERMINATION.diverged);
    expect(unsupported.objective).toBeNaN();
    expect(unsupported.validity).toBe(0);
    expect(unsupported.iterationCount).toBe(0);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('preserves finite input matrices when a trial would exceed the public inversion bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const limit = 2 ** 125;
  const fixture = createTranslationFixture([0], limit);
  fixture.initialPoses.set([limit, limit], 4);
  fixture.initialPoses[12] = limit;
  fixture.relativePoses.set([0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)]);
  const matrices = packMatrixRecords(fixture.initialPoses, true);
  const replay = createReplay(device, fixture, 1, 1);
  try {
    const result = await replay.run(
      fixture,
      getGPUPoseGraphOptimizationParameterValues({damping: 0})
    );
    // The 45-degree local rotation keeps the centre fixed and would make inverse X = -sqrt(2) L.
    expect(result.matrixPoses.every(Number.isFinite)).toBe(true);
    expect(result.matrixPoses).toEqual([...matrices]);
    expect(result).toMatchObject({
      code: POSE_GRAPH_TERMINATION.diverged,
      validity: 0,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 0
    });
  } finally {
    replay.destroy();
  }
}, 60_000);

it('accepts the undamped Huber step from a large residual to the translation minimizer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTranslationFixture([0], 128);
  const parameters = getGPUPoseGraphOptimizationParameterValues({
    damping: 0,
    loss: 'huber',
    lossScale: 2 ** -19,
    gradientTolerance: 1e-8
  });
  const replay = createReplay(device, fixture, 1, 1);
  try {
    const result = await replay.run(fixture, parameters);
    const wanted = packMatrixRecords(createTranslationFixture([0], 0).initialPoses, true);
    // The diagonal solve, updates and inverse use fewer than 32 f32 roundoff units at scale 128.
    expectPosesClose(result.matrixPoses, wanted, 32 * 2 ** -24 * 128);
    expect(result).toMatchObject({
      code: POSE_GRAPH_TERMINATION.notConverged,
      validity: 1,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    // The residual is bounded by the position tolerance above. Huber's slope is
    // at most 2^-19, so the translation contributes at most 2^-31.
    expect(result.objective).toBeLessThan(2 ** -28);
  } finally {
    replay.destroy();
  }
}, 60_000);

it('solves 24 closed-form pose pairs in each measurement direction with cached pipelines', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = createSeededPosePairs();
  for (const port of ['destinationToSource', 'sourceToDestination'] as const) {
    const replay = createReplay(device, cases[0].fixture, 1, 1, port);
    try {
      let last: Awaited<ReturnType<typeof replay.run>> | undefined;
      for (const testCase of cases) {
        const {fixture, initialMatrices, wantedMatrices, loss, lossScale} = testCase;
        const parameters = getGPUPoseGraphOptimizationParameterValues({
          loss,
          lossScale,
          damping: 0
        });
        const result = await replay.run(fixture, parameters, undefined, {
          initialPoses: initialMatrices,
          relativePoses: testCase[port]
        });
        expect(result).toMatchObject({
          code: POSE_GRAPH_TERMINATION.notConverged,
          validity: 1,
          iterationCount: 1,
          converged: 0,
          iterationLimitReached: 1
        });
        expect(result.matrixPoses.slice(0, MATRIX_WORDS)).toEqual([
          ...initialMatrices.slice(0, MATRIX_WORDS)
        ]);
        // Allow 1024 binary32 roundoff units for the conditioned six-component
        // Cholesky, PCG, and SE(3) operations with asymmetric translations below 4 m.
        const tolerance = 1024 * 2 ** -24;
        expectPosesClose(result.matrixPoses, wantedMatrices, tolerance);
        // Six residual components, eigenvalues bounded by 4.25, and translations
        // below 4 m give this conservative quadratic bound for any of the three losses.
        expect(result.objective).toBeGreaterThanOrEqual(0);
        expect(result.objective).toBeLessThan(3 * 4.25 * (4 * tolerance) ** 2);
        last = result;
      }
      const testCase = cases[cases.length - 1];
      expect(
        await replay.run(
          testCase.fixture,
          getGPUPoseGraphOptimizationParameterValues({
            loss: testCase.loss,
            lossScale: testCase.lossScale,
            damping: 0
          }),
          undefined,
          {
            initialPoses: testCase.initialMatrices,
            relativePoses: testCase[port]
          }
        )
      ).toEqual(last);
    } finally {
      replay.destroy();
    }
  }
}, 60_000);
