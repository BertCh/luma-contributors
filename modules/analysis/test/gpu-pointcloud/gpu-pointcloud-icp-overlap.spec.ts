// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getPointCloudICPCoarseScoreSource} from '../../src/pointcloud-analysis/operations/pointcloud-icp-coarse-wgsl';
import {POINT_CLOUD_ICP_CORRESPONDENCE_WGSL} from '../../src/pointcloud-analysis/operations/pointcloud-icp-correspondence-wgsl';
import {getPointCloudKernelNodes} from '../../src/pointcloud-analysis/operations/pointcloud-kernel-nodes';
import {
  getGPUPointCloudICPParameterValues,
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_STATUS_CONVERGED,
  GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE,
  GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES,
  GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  applyOraclePose,
  type CloudPoint,
  findOracleFourPointPose,
  getFourPointFixtureTarget,
  getOracleTrimmedPairs,
  GLOBAL_POSE,
  GLOBAL_SOURCE,
  IDENTITY_POSE,
  TRIM_CHECKPOINT_SOURCE,
  TRIMMED_POSE,
  TRIMMED_SOURCE,
  TRIMMED_TARGET
} from './pointcloud-icp-overlap-oracle';

function packPoints(points: readonly CloudPoint[]): Float32Array {
  return Float32Array.from(points.flat());
}

function makeOutputs(
  fixture: ReturnType<typeof makeSpatialFixture>,
  sourceCount: number,
  maximumIterations: number
) {
  const transform = fixture.view('float32', new Float32Array(16).fill(NaN));
  const history = fixture.view('float32x3', new Float32Array(maximumIterations * 3).fill(NaN));
  const mask = fixture.view('uint32', new Uint32Array(sourceCount).fill(99));
  const status = fixture.view('uint32', new Uint32Array([99]));
  return {
    transform,
    history,
    mask,
    status,
    output: {
      transform: transform.view,
      history: history.view,
      inlierMask: mask.view,
      status: status.view
    }
  };
}

function expectNear(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value), `nonfinite result at ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `result at ${index}`).toBeLessThanOrEqual(tolerance);
  }
}

it.each([
  1, 4
])('fits the trimmed objective with a %i-round budget and handles replay', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const maximumDistance = 6;
    const overlapRatio = 0.49;
    const source = fixture.view('float32x3', packPoints(TRIMMED_SOURCE));
    const target = fixture.view('float32x3', packPoints(TRIMMED_TARGET));
    const {output, transform, history, mask, status} = makeOutputs(
      fixture,
      source.view.length,
      maximumIterations
    );
    fixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        maximumIterations,
        maximumDistance,
        overlapRatio,
        translationTolerance: 1e-4,
        rotationTolerance: 1e-4,
        output
      })
    );
    await fixture.run();
    const initial = getOracleTrimmedPairs(
      TRIMMED_SOURCE,
      TRIMMED_TARGET,
      IDENTITY_POSE,
      maximumDistance,
      overlapRatio
    );
    const final = getOracleTrimmedPairs(
      TRIMMED_SOURCE,
      TRIMMED_TARGET,
      TRIMMED_POSE,
      maximumDistance,
      overlapRatio
    );
    expectNear(await readFloats(transform.buffer), TRIMMED_POSE, 2e-5);
    const expectedHistory = [initial.count, initial.residual, 1];
    for (let iteration = 1; iteration < maximumIterations; iteration++) {
      expectedHistory.push(final.count, final.residual, 0);
    }
    expectNear(await readFloats(history.buffer), expectedHistory, 2e-5);
    expect(await readIntegers(mask.buffer)).toEqual(final.mask);
    expect(await readIntegers(status.buffer)).toEqual([
      maximumIterations === 1
        ? GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT
        : GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);

    const invalid: CloudPoint = [NaN, NaN, NaN];
    const sparseTarget = [invalid, TRIMMED_TARGET[1], TRIMMED_TARGET[2], invalid, invalid, invalid];
    const sparse = getOracleTrimmedPairs(
      TRIMMED_SOURCE,
      sparseTarget,
      IDENTITY_POSE,
      maximumDistance,
      overlapRatio
    );
    target.buffer.write(packPoints(sparseTarget));
    await fixture.run();
    expect(await readFloats(transform.buffer)).toEqual(IDENTITY_POSE);
    expectNear(
      await readFloats(history.buffer),
      Array.from({length: maximumIterations}, () => [sparse.count, sparse.residual, 0]).flat(),
      1e-6
    );
    expect(await readIntegers(mask.buffer)).toEqual(sparse.mask);
    expect(await readIntegers(status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
  } finally {
    fixture.destroy();
  }
});

it('sorts mixed residual keys and breaks a rounded tie across radix workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Collinearity forces a degenerate solve and keeps the exact identity pose for the final tie.
    const points: CloudPoint[] = Array.from({length: 257}, (_, row) => [row * 4, 0, 0]);
    const targetPoints = points
      .map<CloudPoint>(([first], row) => {
        if (row === 3) return [first, 0, 0];
        if (row === 129) return [first, 0.5, 0];
        if (row === 255) return [first, 1, 2 ** -13];
        if (row === 256) return [first, 1, 0];
        return [first, 1.5, 0];
      })
      .reverse();
    const overlapRatio = 0.011;
    const reference = getOracleTrimmedPairs(points, targetPoints, IDENTITY_POSE, 2, overlapRatio);
    const source = fixture.view('float32x3', packPoints(points));
    const target = fixture.view('float32x3', packPoints(targetPoints));
    const {output, transform, history, mask, status} = makeOutputs(fixture, points.length, 1);
    fixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        maximumIterations: 1,
        maximumDistance: 2,
        overlapRatio,
        output
      })
    );
    await fixture.run();
    expectNear(await readFloats(transform.buffer), IDENTITY_POSE, 1e-6);
    expectNear(await readFloats(history.buffer), [3, reference.residual, 0], 1e-6);
    const expectedMask = points.map((_point, row) => Number([3, 129, 255].includes(row)));
    expect(reference.mask).toEqual(expectedMask);
    expect(await readIntegers(mask.buffer)).toEqual(expectedMask);
    expect(await readIntegers(status.buffer)).toEqual([GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'rolls back a proposal that loses one of four required pairs',
    offsets: [0.75, 0.75, 0.75, -1],
    sourceCount: 4,
    overlapRatio: 1,
    translation: 0,
    expectedMask: [1, 1, 1, 1],
    expectedStatus: GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES,
    expectedHistory: [4, Math.sqrt(43 / 64), 0]
  },
  {
    name: 'publishes the new prefix when an accepted update changes the retained rows',
    offsets: [0.75, 0.75, 0.75, -0.25, 0.875],
    sourceCount: 5,
    overlapRatio: 0.8,
    translation: 0.5,
    expectedMask: [1, 1, 1, 0, 1],
    expectedStatus: GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT,
    expectedHistory: [4, Math.sqrt(7 / 16), 0.5]
  },
  {
    name: 'refuses to update with three noncollinear pairs when four are required',
    offsets: [0.75, 0.75, 0.75],
    sourceCount: 4,
    overlapRatio: 1,
    translation: 0,
    expectedMask: [1, 1, 1, 0],
    expectedStatus: GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES,
    expectedHistory: [3, 0.75, 0]
  }
])('$name', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points = TRIM_CHECKPOINT_SOURCE.slice(0, scene.sourceCount);
    const targetPoints: CloudPoint[] = scene.offsets.map((offset, row) => [
      points[row][0],
      points[row][1],
      offset
    ]);
    const source = fixture.view('float32x3', packPoints(points));
    const target = fixture.view('float32x3', packPoints(targetPoints));
    const {output, transform, history, mask, status} = makeOutputs(fixture, points.length, 1);
    fixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        maximumIterations: 1,
        maximumDistance: 1,
        overlapRatio: scene.overlapRatio,
        output
      })
    );
    await fixture.run();
    const pose = IDENTITY_POSE.map((value, index) => (index === 14 ? scene.translation : value));
    expectNear(await readFloats(transform.buffer), pose, 2e-5);
    expectNear(await readFloats(history.buffer), scene.expectedHistory, 2e-5);
    expect(await readIntegers(mask.buffer)).toEqual(scene.expectedMask);
    expect(await readIntegers(status.buffer)).toEqual([scene.expectedStatus]);
  } finally {
    fixture.destroy();
  }
});

it('does not award a coarse vote when the squared distance only rounds to the cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points = GLOBAL_SOURCE.slice(0, 3);
    const source = fixture.view('float32x3', packPoints(points));
    const target = fixture.view(
      'float32x3',
      packPoints([points[0], points[1], [1, 6 + 2 ** -13, 0]])
    );
    const rows = fixture.view('uint32', Uint32Array.of(0, 1, 2));
    const scores = fixture.view('uint32', Uint32Array.of(0));
    for (const node of getPointCloudKernelNodes(fixture.graph, {
      id: 'coarse-cutoff-fixture',
      length: 1,
      inputs: {sourceSamples: source.view, targetSamples: target.view, targetSampleRows: rows.view},
      outputs: {scores: scores.view},
      declarations:
        POINT_CLOUD_ICP_CORRESPONDENCE_WGSL +
        `
struct CoarsePose { rotation: mat3x3f, translation: vec3f, valid: bool, }
fn isFiniteCoarsePoint(point: vec3f) -> bool {
  return all((bitcast<vec3u>(point) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}
fn getCoarsePose(hypothesis: u32, maximumDistance: f32) -> CoarsePose {
  return CoarsePose(mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1)), vec3f(0.0), true);
}
fn isFiniteValue(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
`,
      body: getPointCloudICPCoarseScoreSource(3, 3, '1.0', '1.0', '1.0', false)
    })) {
      fixture.graph.add(node);
    }
    await fixture.run();
    expect(await readIntegers(scores.buffer)).toEqual([0xffffffff]);

    target.buffer.write(packPoints([points[0], points[1], [1, 6, 0]]));
    await fixture.run();
    const [inclusiveScore] = await readIntegers(scores.buffer);
    expect(inclusiveScore >>> 27).toBe(16 - 3);

    // A missing row must stay excluded even if its coordinates would pass the cutoff.
    rows.buffer.write(Uint32Array.of(0, 1, 0xffffffff));
    await fixture.run();
    expect(await readIntegers(scores.buffer)).toEqual([0xffffffff]);
  } finally {
    fixture.destroy();
  }
});

it('uses PCA on three noncollinear points beyond the initialized correspondence radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points = GLOBAL_SOURCE.slice(0, 3);
    const targetPoints = [points[2], points[0], points[1]].map(point =>
      applyOraclePose(GLOBAL_POSE, point)
    );
    const source = fixture.view('float32x3', packPoints(points));
    const target = fixture.view('float32x3', packPoints(targetPoints));
    const shared = {
      source: source.view,
      target: target.view,
      maximumIterations: 2,
      maximumDistance: 0.25,
      translationTolerance: 1e-4,
      rotationTolerance: 1e-4
    };
    const baseline = makeOutputs(fixture, points.length, shared.maximumIterations);
    const baselineApproximation = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudICP({
        id: 'pca-disabled',
        ...shared,
        output: {
          ...baseline.output,
          globalAlignment: {status: {approximation: baselineApproximation.view}}
        }
      })
    );
    const {output, transform, history, mask, status} = makeOutputs(
      fixture,
      points.length,
      shared.maximumIterations
    );
    const approximation = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudICP({
        ...shared,
        globalAlignment: true,
        output: {...output, globalAlignment: {status: {approximation: approximation.view}}}
      })
    );
    await fixture.run();
    expect(await readIntegers(baseline.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readFloats(baseline.transform.buffer)).toEqual(IDENTITY_POSE);
    expect(await readIntegers(baselineApproximation.buffer)).toEqual([0]);
    const expected = getOracleTrimmedPairs(points, targetPoints, GLOBAL_POSE, 0.25, 1);
    expectNear(await readFloats(transform.buffer), GLOBAL_POSE, 2e-4);
    expectNear(
      await readFloats(history.buffer),
      [expected.count, 0, 0, expected.count, 0, 0],
      2e-4
    );
    expect(await readIntegers(mask.buffer)).toEqual(expected.mask);
    expect(await readIntegers(status.buffer)).toEqual([GPU_POINT_CLOUD_ICP_STATUS_CONVERGED]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('retains a usable point-to-plane seed over an exact copy with zero normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points: CloudPoint[] = [
      [0, 0, 0],
      [0, 8, 0],
      [8, 0, 8],
      [8, 0, 16],
      [16, 0, 0],
      [24, 0, 0]
    ];
    // Within each normal pair, subtracting the Jacobian rows isolates a different rotation
    // component. The three normal axes then constrain all three translations.
    const normals: CloudPoint[] = [
      [1, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 1]
    ];
    const expectedPose = IDENTITY_POSE.map((value, index) =>
      index >= 12 && index <= 14 ? [0.125, -0.125, 0.125][index - 12] : value
    );
    const near = points.map(point => applyOraclePose(expectedPose, point));
    // Tangential noise keeps the six normal residuals consistent with expectedPose but
    // makes this copy score worse than the invalid exact copy on Euclidean residual alone.
    near[0] = [near[0][0], near[0][1] + 0.0625, near[0][2]];
    const distant = points.map<CloudPoint>(([first, second, third]) => [
      first + 100,
      second,
      third
    ]);
    const absentNormals = points.map<CloudPoint>(() => [0, 0, 0]);
    const source = fixture.view('float32x3', packPoints(points));
    const target = fixture.view('float32x3', packPoints([...near, ...distant]));
    const targetNormals = fixture.view('float32x3', packPoints([...normals, ...absentNormals]));
    const approximation = fixture.view('uint32', Uint32Array.of(99));
    const {output, transform, history, mask, status} = makeOutputs(fixture, points.length, 3);
    fixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        targetNormals: targetNormals.view,
        metric: 'point-to-plane',
        maximumIterations: 3,
        maximumDistance: 0.5,
        translationTolerance: 1e-4,
        rotationTolerance: 1e-4,
        globalAlignment: true,
        output: {...output, globalAlignment: {status: {approximation: approximation.view}}}
      })
    );
    await fixture.run();
    expectNear(await readFloats(transform.buffer), expectedPose, 2e-4);
    const diagnostics = await readFloats(history.buffer);
    expect(diagnostics.every(Number.isFinite)).toBe(true);
    expect([diagnostics[0], diagnostics[3], diagnostics[6]]).toEqual([6, 6, 6]);
    expect(await readIntegers(mask.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    expect(await readIntegers(status.buffer)).toEqual([GPU_POINT_CLOUD_ICP_STATUS_CONVERGED]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('falls back at the documented PCA scatter floor for a large shared coordinate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const common = 2 ** 60;
    const points: CloudPoint[] = [
      [common, 0, 0],
      [common, 4, 0],
      [common, 0, 6]
    ];
    const shifted = points.map<CloudPoint>(([first, second, third]) => [first, second + 20, third]);
    const approximation = fixture.view('uint32', Uint32Array.of(99));
    const {output, transform, mask, status} = makeOutputs(fixture, points.length, 1);
    fixture.graph.add(
      new GPUPointCloudICP({
        source: fixture.view('float32x3', packPoints(points)).view,
        target: fixture.view('float32x3', packPoints(shifted)).view,
        maximumIterations: 1,
        maximumDistance: 0.25,
        globalAlignment: true,
        output: {...output, globalAlignment: {status: {approximation: approximation.view}}}
      })
    );
    await fixture.run();
    expect(await readFloats(transform.buffer)).toEqual(IDENTITY_POSE);
    expect(await readIntegers(mask.buffer)).toEqual([0, 0, 0]);
    expect(await readIntegers(status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('finds a four-point pose with biased PCA and rebuilds the indexed initializer on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const eligible = getFourPointFixtureTarget();
    const callerPose = IDENTITY_POSE.map((value, index) => (index === 12 ? 2 : value));
    // The caller pose has exact matches outside the grid. Including those rows would make it
    // win the score tie, leaving the first local ICP pass without a correspondence.
    const excluded = GLOBAL_SOURCE.map(point => applyOraclePose(callerPose, point));
    const targetPoints = [...eligible, ...excluded];
    const source = fixture.view('float32x3', packPoints(GLOBAL_SOURCE));
    const target = fixture.view('float32x3', packPoints(targetPoints));
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudICPParameterValues({
        maximumDistance: 0.25,
        translationTolerance: 1e-4,
        rotationTolerance: 1e-4,
        initialTransform: callerPose
      })
    );
    const {output, transform, history, mask, status} = makeOutputs(
      fixture,
      GLOBAL_SOURCE.length,
      2
    );
    const approximation = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        targetGrid: {origin: [20, -30, -32], cellSize: 4, dimensions: [24, 24, 16]},
        maximumIterations: 2,
        maximumDistance: 0.01,
        parameters: parameters.view,
        globalAlignment: true,
        overlapRatio: 1,
        output: {...output, globalAlignment: {status: {approximation: approximation.view}}}
      })
    );
    const reference = findOracleFourPointPose(GLOBAL_SOURCE, eligible);
    expect(reference).toBeDefined();
    const pairs = getOracleTrimmedPairs(GLOBAL_SOURCE, eligible, reference!, 0.25, 1);
    await fixture.run();
    expectNear(await readFloats(transform.buffer), reference!, 2e-4);
    expectNear(await readFloats(history.buffer), [pairs.count, 0, 0, pairs.count, 0, 0], 2e-4);
    expect(await readIntegers(mask.buffer)).toEqual(pairs.mask);
    expect(await readIntegers(status.buffer)).toEqual([GPU_POINT_CLOUD_ICP_STATUS_CONVERGED]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);

    // The last four target rows still match the caller pose, but none belongs to the grid.
    const replay = packPoints(targetPoints);
    replay.fill(NaN, 0, eligible.length * 3);
    target.buffer.write(replay);
    approximation.buffer.write(Uint32Array.of(99));
    await fixture.run();
    expect(await readFloats(transform.buffer)).toEqual(callerPose);
    expect(await readFloats(history.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readIntegers(mask.buffer)).toEqual([0, 0, 0, 0]);
    expect(await readIntegers(status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
