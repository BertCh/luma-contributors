// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUFeatureDisplacement,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  getGPUFeatureDisplacementParameterValues,
  type GPUFeatureDisplacementParameters,
  type GPUFeatureDisplacementProps
} from '../../../src/gpu-spatial-analysis/feature-displacement';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  countConflicts,
  getPairDistance,
  getPoint,
  solveDenseDisplacement
} from './displacement-oracle';

type Frame = {
  positions: readonly number[];
  settings: GPUFeatureDisplacementParameters | Float32Array;
};

async function runFrames(
  frames: readonly Frame[],
  options: Pick<
    GPUFeatureDisplacementProps,
    'maximumIterations' | 'candidateCapacity' | 'gridSide'
  > & {traceIterations?: boolean} = {}
) {
  const {traceIterations, ...contributorOptions} = options;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const rowCount = frames[0].positions.length / 2;
  const buffers: Buffer[] = [];
  const positions = device.createBuffer({
    byteLength: Math.max(8, rowCount * 8),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  buffers.push(positions);
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'displacement-parameters',
    format: 'float32',
    length: GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH
  });
  const makeOutput = <Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(
      device,
      Math.max(1, length) * (format === 'float32x2' ? 2 : 1)
    );
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const published = makeOutput('result-positions', 'float32x2', rowCount);
    const movement = makeOutput('result-movement', 'float32', rowCount);
    const validity = makeOutput('result-validity', 'uint32', rowCount);
    const status = {
      candidateOverflow: makeOutput('candidate-overflow', 'uint32', 1),
      unresolvedCount: makeOutput('unresolved-count', 'uint32', 1),
      invalidCount: makeOutput('invalid-count', 'uint32', 1),
      iterationCount: makeOutput('iteration-count', 'uint32', 1),
      converged: makeOutput('converged', 'uint32', 1),
      iterationLimitReached: makeOutput('iteration-limit-reached', 'uint32', 1),
      approximation: makeOutput('approximation', 'uint32', 1)
    };
    const contributor = new GPUFeatureDisplacement({
      ...contributorOptions,
      positions: importGraphBuffer(graph, 'original-positions', positions, 'float32x2', rowCount),
      parameters: parameterBuffer.importToGraph(graph),
      output: {
        positions: published.view,
        displacementMagnitude: movement.view,
        validity: validity.view,
        status: {
          candidateOverflow: status.candidateOverflow.view,
          unresolvedCount: status.unresolvedCount.view,
          invalidCount: status.invalidCount.view,
          iterationCount: status.iterationCount.view,
          converged: status.converged.view,
          iterationLimitReached: status.iterationLimitReached.view,
          approximation: status.approximation.view
        }
      }
    });
    const iterationTrace = traceIterations ? makeOutput('iteration-trace', 'uint32', 1) : undefined;
    if (iterationTrace) {
      const nodes = contributor.getCommandNodes(graph);
      const condition = nodes.find(node => node.condition?.source === 'gpu')?.condition;
      if (condition?.source !== 'gpu') throw new Error('expected an indirect iteration gate');
      graph.add(nodes);
      const dispatch = graph.createDataView(condition.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: condition.byteOffset
      });
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'trace-iteration-dispatch',
          operation: 'FeatureDisplacementTest',
          invocationCount: 1,
          bindings: [
            {name: 'dispatch', view: dispatch, type: 'u32', access: 'read'},
            {name: 'trace', view: iterationTrace.view, type: 'u32', access: 'read_write'}
          ],
          body: 'trace[traceOffset] = dispatch[dispatchOffset];'
        })
      );
    } else {
      graph.add(contributor);
    }
    const compiled = graph.compile();
    try {
      const outputs = [];
      const readStatus = async (field: keyof typeof status) =>
        (await readUint32(status[field].buffer, 1))[0];
      for (const frame of frames) {
        expect(frame.positions).toHaveLength(rowCount * 2);
        if (rowCount) positions.write(new Float32Array(frame.positions));
        parameterBuffer.write(
          frame.settings instanceof Float32Array
            ? frame.settings
            : getGPUFeatureDisplacementParameterValues(frame.settings)
        );
        submitGraph(device, compiled, undefined);
        outputs.push({
          positions: rowCount ? await readFloat32(published.buffer, rowCount * 2) : [],
          movement: rowCount ? await readFloat32(movement.buffer, rowCount) : [],
          validity: rowCount ? await readUint32(validity.buffer, rowCount) : [],
          iterationWorkgroupsX: iterationTrace
            ? (await readUint32(iterationTrace.buffer, 1))[0]
            : undefined,
          status: {
            candidateOverflow: await readStatus('candidateOverflow'),
            unresolvedCount: await readStatus('unresolvedCount'),
            invalidCount: await readStatus('invalidCount'),
            iterationCount: await readStatus('iterationCount'),
            converged: await readStatus('converged'),
            iterationLimitReached: await readStatus('iterationLimitReached'),
            approximation: await readStatus('approximation')
          }
        });
      }
      return outputs;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameterBuffer.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

type Result = Awaited<ReturnType<typeof runFrames>>[number];

// Absolute tolerance in position units for these small float32 layouts.
const TOLERANCE = 2e-5;
const settings = {minimumSeparation: 1, maximumDisplacement: 0.5};

function expectPositionArray(actual: readonly number[], expected: ArrayLike<number>): void {
  expect(actual).toHaveLength(expected.length);
  for (const [component, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[component])).toBeLessThanOrEqual(TOLERANCE);
  }
}

function expectInvariants(
  original: readonly number[],
  result: Result,
  parameters: GPUFeatureDisplacementParameters
): void {
  const {minimumSeparation, maximumDisplacement} = parameters;
  for (let row = 0; row < original.length / 2; row++) {
    const [oldX, oldY] = getPoint(original, row);
    const [newX, newY] = getPoint(result.positions, row);
    const movement = Math.hypot(newX - oldX, newY - oldY);
    expect(Math.abs(result.movement[row] - movement)).toBeLessThanOrEqual(TOLERANCE);
    expect(movement).toBeLessThanOrEqual(Math.fround(maximumDisplacement));
    for (let other = row + 1; other < original.length / 2; other++) {
      const before = getPairDistance(original, row, other);
      const after = getPairDistance(result.positions, row, other);
      expect(after + TOLERANCE).toBeGreaterThanOrEqual(Math.min(minimumSeparation, before));
    }
  }
  expect(result.status.unresolvedCount).toBe(countConflicts(result.positions, minimumSeparation));
}

it('matches the dense coupled solve and replays mutable positions and thresholds', async () => {
  const positions = Array.from(new Float32Array([-0.45, 0, 0.45, 0, 0.25, 0.75, 20, -20]));
  const weights = {...settings, anchorWeight: 0.5, separationPaddingRatio: 0.25};
  const relaxedThreshold = {...weights, minimumSeparation: 0.5};
  const invalidPositions = [...positions.slice(0, 6), NaN, 20];
  const frames = [
    {positions, settings: weights},
    {positions, settings: relaxedThreshold},
    {positions: invalidPositions, settings: weights},
    {positions, settings: new Float32Array([1, 0.5, 0, 2 ** -16, 0.25])},
    {positions, settings: weights}
  ];
  const [solved, identity, excluded, badSettings, replayed] = await runFrames(frames, {
    maximumIterations: 65,
    gridSide: 7
  });
  expectPositionArray(solved.positions, solveDenseDisplacement(positions, 1, 0.5, 0.25));
  expectInvariants(positions, solved, weights);
  expect(solved.validity).toEqual([1, 1, 1, 1]);
  expect(solved.status.iterationCount).toBeGreaterThan(1);
  expect(solved.status.iterationCount).toBeLessThanOrEqual(65);
  expect(solved.status).toMatchObject({
    candidateOverflow: 0,
    unresolvedCount: 0,
    invalidCount: 0,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 1
  });
  expect(identity.positions).toEqual(positions);
  expectInvariants(positions, identity, relaxedThreshold);
  expect(identity.movement).toEqual([0, 0, 0, 0]);
  expect(identity.status).toEqual({...solved.status, iterationCount: 0});
  expect(excluded.validity).toEqual([1, 1, 1, 0]);
  expect(Number.isNaN(excluded.positions[6])).toBe(true);
  expect(Number.isNaN(excluded.movement[3])).toBe(true);
  expect(excluded.status).toEqual({...solved.status, invalidCount: 1});
  expect(badSettings.positions).toEqual(positions);
  expect(badSettings.validity).toEqual([0, 0, 0, 0]);
  expect(badSettings.movement.every(Number.isNaN)).toBe(true);
  expect(badSettings.status).toEqual({...identity.status, invalidCount: 4, converged: 0});
  expect(replayed).toEqual(solved);
});

it('projects onto the per-feature cap and counts each still-unresolved pair once', async () => {
  const positions = [0, 0, 0.5, 0, 5, 1, 5, 1];
  const parameters = {...settings, maximumDisplacement: 0.125};
  const [result] = await runFrames([{positions, settings: parameters}]);
  // Each pair can move symmetrically by the full cap but has a gap greater than twice the cap.
  expectPositionArray(result.positions, [-0.125, 0, 0.625, 0, 4.875, 1, 5.125, 1]);
  expectPositionArray(result.movement, [0.125, 0.125, 0.125, 0.125]);
  expect(Math.max(...result.movement)).toBeLessThanOrEqual(0.125);
  expectInvariants(positions, result, parameters);
  expect(result.status).toEqual({
    candidateOverflow: 0,
    unresolvedCount: 2,
    invalidCount: 0,
    iterationCount: 2,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 1
  });
});

it('checks nonconflicting neighbors before accepting the proposal', async () => {
  const positions = Array.from(new Float32Array([0, 0, 0.75, 0, 1.76, 0]));
  const parameters = {...settings, anchorWeight: 2, separationPaddingRatio: 0.5};
  const neighboring = solveDenseDisplacement(positions, 1, 2, 0.5);
  expect(getPairDistance(neighboring, 1, 2)).toBeLessThan(1);
  const separated = [0, 0, 0.75, 0, 3, 0];
  const [guarded, accepted] = await runFrames([
    {positions, settings: parameters},
    {positions: separated, settings: parameters}
  ]);
  expect(guarded.positions).toEqual(positions);
  expect(guarded.movement).toEqual([0, 0, 0]);
  expect(guarded.status).toEqual({
    candidateOverflow: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationCount: 2,
    converged: 0,
    iterationLimitReached: 0,
    approximation: 1
  });
  expectPositionArray(accepted.positions, solveDenseDisplacement(separated, 1, 2, 0.5));
  expectInvariants(separated, accepted, parameters);
  expect(accepted.status).toEqual({
    ...guarded.status,
    unresolvedCount: 0,
    converged: 1,
    iterationLimitReached: 0
  });
});

it('returns identity and a lower bound when buckets exceed capacity, then clears overflow on replay', async () => {
  const positions = [0, 0, 0.25, 0, 0.5, 0];
  const sparse = [0, 0, 0.25, 0, 40, 0];
  const [overflowed, recovered, overflowedAgain] = await runFrames(
    [
      {positions, settings},
      {positions: sparse, settings},
      {positions, settings}
    ],
    {gridSide: 16, candidateCapacity: 1, maximumIterations: 3}
  );
  expect(overflowed.positions).toEqual(positions);
  expect(overflowed.movement).toEqual([0, 0, 0]);
  expect(overflowed.status).toEqual({
    candidateOverflow: 1,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 0,
    approximation: 1
  });
  expect(overflowedAgain).toEqual(overflowed);
  expect(countConflicts(positions, 1)).toBe(3);
  expectPositionArray(recovered.positions, solveDenseDisplacement(sparse, 1, 1 / 16, 1 / 16));
  expectInvariants(sparse, recovered, settings);
  expect(recovered.status.iterationCount).toBeGreaterThan(1);
  expect(recovered.status.iterationCount).toBeLessThanOrEqual(3);
  expect(recovered.status).toMatchObject({
    candidateOverflow: 0,
    unresolvedCount: 0,
    invalidCount: 0,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 1
  });
});

it('distinguishes a zero-budget conflict from empty input', async () => {
  const positions = [0, 0, 0.75, 0];
  const [zero] = await runFrames([{positions, settings}], {maximumIterations: 0});
  expect(zero.positions).toEqual(positions);
  expect(zero.movement).toEqual([0, 0]);
  expect(zero.status).toEqual({
    candidateOverflow: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 1,
    approximation: 1
  });
  const [empty] = await runFrames([{positions: [], settings}]);
  expect(empty.positions).toEqual([]);
  expect(empty.status).toEqual({
    ...zero.status,
    unresolvedCount: 0,
    converged: 1,
    iterationLimitReached: 0
  });
});

it('keeps cap retreat invariant under translation along the unchanged axis', async () => {
  const positions = [0, 128.25, 0, 128.75];
  const translated = [262144, 128.25, 262144, 128.75];
  const parameters = {
    minimumSeparation: 0.625,
    maximumDisplacement: 0.1,
    anchorWeight: 2,
    separationPaddingRatio: 1
  };
  const [original, shifted] = await runFrames(
    [
      {positions, settings: parameters},
      {positions: translated, settings: parameters}
    ],
    {maximumIterations: 3}
  );
  expectInvariants(positions, original, parameters);
  expectInvariants(translated, shifted, parameters);
  expect(shifted.positions).toEqual([
    translated[0],
    original.positions[1],
    translated[2],
    original.positions[3]
  ]);
  expect(shifted.movement).toEqual(original.movement);
  expect(shifted.status.unresolvedCount).toBe(0);
  expect(Math.min(...shifted.movement)).toBeGreaterThan(0.0999);
});

it('distinguishes strict conflicts from exact and rounded ties at large separation', async () => {
  const separation = 2 ** 26;
  const parameters = {...settings, minimumSeparation: separation};
  const [inside, equal, outside, diagonalEqual] = await runFrames(
    [
      {positions: [1, 0, separation, 0], settings: parameters},
      {positions: [0, 0, separation, 0], settings: parameters},
      {positions: [-1, 0, separation, 0], settings: parameters},
      {positions: [-3, -4, 0, 0], settings: {...parameters, minimumSeparation: 5}}
    ],
    {maximumIterations: 0}
  );
  expect(inside.status).toEqual({
    candidateOverflow: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 1,
    approximation: 1
  });
  for (const result of [equal, outside, diagonalEqual]) {
    expect(result.status).toEqual({
      ...inside.status,
      unresolvedCount: 0,
      converged: 1,
      iterationLimitReached: 0
    });
  }
});

it('adjusts a conflicting pair when its distance rounds to the requested separation', async () => {
  const separation = 2 ** 26;
  const positions = [1, 0, separation, 0];
  const parameters = {
    minimumSeparation: separation,
    maximumDisplacement: 1,
    anchorWeight: 2,
    separationPaddingRatio: 0
  };
  const [result] = await runFrames([{positions, settings: parameters}], {maximumIterations: 1});
  expectPositionArray(
    result.positions,
    solveDenseDisplacement(positions, separation, 2, 0).map(Math.fround)
  );
  expect(result.positions[0]).toBeCloseTo(0.75, 6);
  expect(result.positions[2]).toBe(separation);
  expect(result.status).toMatchObject({
    unresolvedCount: 1,
    iterationCount: 1,
    iterationLimitReached: 1
  });
});

it('certifies the cap on the represented position rather than a rounded float32 subtraction', async () => {
  const cap = 2 ** 26;
  const positions = [1, 0, 2 * cap, 0];
  const parameters = {
    minimumSeparation: 10 * cap,
    maximumDisplacement: cap,
    anchorWeight: 2,
    separationPaddingRatio: 0
  };
  const [result] = await runFrames([{positions, settings: parameters}], {maximumIterations: 1});
  for (const row of [0, 1]) {
    // Double-precision subtraction of the represented coordinate, with no tolerance on the cap.
    const represented = Math.abs(result.positions[2 * row] - positions[2 * row]);
    expect(represented).toBeLessThanOrEqual(cap);
    expect(represented).toBeGreaterThan(cap - 128);
    expect(result.positions[2 * row + 1]).toBe(0);
  }
  expect(result.status.unresolvedCount).toBe(1);
});

it('uses the actual axis of tiny nonzero differences', async () => {
  const positions = [0, 0, 0, 2 ** -80];
  const parameters = {
    minimumSeparation: 1,
    maximumDisplacement: 1,
    anchorWeight: 2,
    separationPaddingRatio: 0
  };
  const [result] = await runFrames([{positions, settings: parameters}], {maximumIterations: 3});
  expectPositionArray(result.positions, solveDenseDisplacement(positions, 1, 2, 0));
  expect(result.positions[0]).toBe(0);
  expect(result.positions[2]).toBe(0);
  expectInvariants(positions, result, parameters);
});

it('reports tiny movement when only the y coordinate changes after rounding', async () => {
  const tiny = 2 ** -80;
  const positions = [2 ** 23, 0, 2 ** 23 + 1, tiny];
  const parameters = {
    minimumSeparation: 2,
    maximumDisplacement: 16,
    anchorWeight: 4,
    separationPaddingRatio: 0
  };
  const [result] = await runFrames([{positions, settings: parameters}], {maximumIterations: 1});
  expect(result.positions[0]).toBe(positions[0]);
  expect(result.positions[1] / tiny).toBeCloseTo(-1 / 6, 6);
  expect(result.movement[0]).toBe(Math.abs(result.positions[1]));
});

it('disarms the row dispatch at a fixed point and rearms on replay', async () => {
  const positions = [2, 3, 2, 3];
  const fixed = {positions, settings: {...settings, maximumDisplacement: 0}};
  const movable = {positions, settings: {...settings, maximumDisplacement: 0.125}};
  const [zero, settled, zeroAgain, settledAgain] = await runFrames(
    [fixed, movable, fixed, movable],
    {
      maximumIterations: 256,
      traceIterations: true
    }
  );
  expect(zero.positions).toEqual(positions);
  expect(zero.status).toEqual({
    candidateOverflow: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationCount: 0,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 1
  });
  expect(zero.iterationWorkgroupsX).toBe(0);
  expect(settled.iterationWorkgroupsX).toBe(0);
  expect(settled.status).toEqual({...zero.status, iterationCount: 2});
  expect(settled.positions).toEqual([1.875, 3, 2.125, 3]);
  expect(settled.movement).toEqual([0.125, 0.125]);
  expect(zeroAgain).toEqual(zero);
  expect(settledAgain).toEqual(settled);
});

it('includes the last workgroup and uses the indexed route for more than 256 rows', async () => {
  const positions = new Array<number>(257 * 2).fill(0);
  for (let row = 1; row < 256; row++) positions[row * 2] = row * 8;
  positions[512] = 0.75;
  expect(countConflicts(positions, settings.minimumSeparation)).toBe(1);
  const [result] = await runFrames([{positions, settings}], {
    gridSide: 512,
    maximumIterations: 3
  });
  expect(result.status.candidateOverflow).toBe(0);
  expect(result.status.unresolvedCount).toBe(0);
  expect(result.validity).toEqual(new Array<number>(257).fill(1));
  expect(result.positions.slice(2, 512)).toEqual(positions.slice(2, 512));
  expectPositionArray(
    [...result.positions.slice(0, 2), ...result.positions.slice(512)],
    solveDenseDisplacement([0, 0, 0.75, 0], 1, 1 / 16, 1 / 16)
  );
});
