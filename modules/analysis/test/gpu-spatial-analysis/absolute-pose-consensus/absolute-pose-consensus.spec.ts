// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  POSE_MODEL_WORDS,
  POSE_STATE_WORDS
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-kernels';
import {
  ABSOLUTE_POSE_TRANSFORM_LENGTH,
  getGPUAbsolutePoseConsensusMaximumInlierThreshold,
  getGPUAbsolutePoseConsensusParameterValues
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters';
import {GPUAbsolutePoseConsensus} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/gpu-absolute-pose-consensus';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  IDENTITY_POSE,
  makeAnisotropicPoseFixture,
  makeCloseRayP3PFixture,
  makeCompetingRigidConsensuses,
  makeFixedFocalDltFixture,
  makeFourSolutionP3P,
  makePoseFixture,
  makeRemoteRigidSample,
  makeSingularP3PFixture,
  RIGI_ANISOTROPIC_LOCAL_STEP,
  TRIANGLE_DRAW_PERMUTATIONS
} from './absolute-pose-fixtures';
import {
  drawOraclePoseSample,
  fitOraclePose,
  getOraclePoseCandidates,
  scoreOraclePose,
  type OracleInput
} from './absolute-pose-oracle';

type InjectedFinalTrial = {current: readonly number[]; proposal: readonly number[]};

function createPoseRun(
  device: Device,
  input: OracleInput,
  hypothesisCount: number,
  maximumIterations: number,
  options: {hypothesisBatchSize?: number; finalTrial?: InjectedFinalTrial} = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const inputBuffer = (data: Float32Array | Uint32Array) => track(createInputBuffer(device, data));
  const outputBuffer = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = 1
  ) => {
    const buffer = track(createOutputBuffer(device, length));
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => (format === 'float32' ? readFloat32(buffer) : readUint32(buffer))
    };
  };
  const rowCount = input.source.length / 3;
  const slotCount = hypothesisCount * (input.mode === 'p3p' ? 4 : 1);
  const poseLength = ABSOLUTE_POSE_TRANSFORM_LENGTH;
  const sourceBuffer = inputBuffer(input.source);
  const targetBuffer = inputBuffer(input.target);
  const maskBuffer = input.mask && inputBuffer(input.mask);
  const packParameters = (frame: OracleInput) =>
    getGPUAbsolutePoseConsensusParameterValues(frame.mode, {
      ...frame.parameters,
      correspondenceCount: rowCount
    });
  const parameters = packParameters(input);
  const parametersBuffer = inputBuffer(parameters);
  const transform = outputBuffer('transform', 'float32', poseLength);
  const inliers = outputBuffer('inliers', 'uint32', rowCount);
  const inlierCount = outputBuffer('inlier-count', 'uint32');
  const truncatedCost = outputBuffer('truncated-cost', 'float32');
  const validity = outputBuffer('validity', 'uint32');
  const iterationCount = outputBuffer('iteration-count', 'uint32');
  const converged = outputBuffer('converged', 'uint32');
  const iterationLimitReached = outputBuffer('iteration-limit-reached', 'uint32');
  const candidateTransforms = outputBuffer(
    'hypothesis-transforms',
    'float32',
    poseLength * slotCount
  );
  const candidateInlierCount = outputBuffer('hypothesis-inlier-count', 'uint32', slotCount);
  const candidateCost = outputBuffer('hypothesis-truncated-cost', 'float32', slotCount);
  const sampleRows = outputBuffer(
    'sample-rows',
    'uint32',
    hypothesisCount * (input.mode === 'dlt' ? 6 : 3)
  );
  const contributor = new GPUAbsolutePoseConsensus({
    mode: input.mode,
    hypothesisCount,
    hypothesisBatchSize: options.hypothesisBatchSize,
    maximumIterations,
    source: importGraphBuffer(graph, 'source', sourceBuffer, 'float32x3', rowCount),
    target:
      input.mode === 'rigid'
        ? importGraphBuffer(graph, 'target', targetBuffer, 'float32x3', rowCount)
        : importGraphBuffer(graph, 'target', targetBuffer, 'float32x2', rowCount),
    mask: maskBuffer && importGraphBuffer(graph, 'mask', maskBuffer, 'uint32', rowCount),
    parameters: importGraphBuffer(
      graph,
      'parameters',
      parametersBuffer,
      'uint32',
      parameters.length
    ),
    output: {
      transform: transform.view,
      inliers: inliers.view,
      inlierCount: inlierCount.view,
      truncatedCost: truncatedCost.view,
      validity: validity.view,
      status: {
        iterationCount: iterationCount.view,
        converged: converged.view,
        iterationLimitReached: iterationLimitReached.view
      },
      hypotheses: {
        transforms: candidateTransforms.view,
        inlierCount: candidateInlierCount.view,
        truncatedCost: candidateCost.view,
        sampleRows: sampleRows.view
      }
    }
  });
  if (options.finalTrial) {
    // Exercise the production score, reduction and commit with a forced final-LM proposal.
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    const finalNodes = nodes.filter(node =>
      /final-refine-0-(?:score|fold-score-\d+|commit)$/.test(node.id)
    );
    const commit = getWGSLKernelNodeRecord(graph, finalNodes[finalNodes.length - 1].id)!;
    const modelScratch = commit.bindings.find(binding => binding.name === 'models')!.view;
    const stateScratch = commit.bindings.find(binding => binding.name === 'state')!.view;
    const dispatchScratch = commit.bindings.find(binding => binding.name === 'dispatch')!.view;
    const begin = nodes.find(node => node.id.endsWith('-begin-final'))!;
    const commitDispatch = getWGSLKernelNodeRecord(graph, begin.id)!.bindings.find(
      binding => binding.name === 'commitDispatch'
    )!.view;
    const commitCondition = finalNodes.at(-1)!.condition;
    if (commitCondition?.source !== 'gpu' || commitCondition.mode !== 'indirect') {
      throw new Error('Expected an indirect final commit');
    }
    const commitStart = ((commitCondition.byteOffset ?? 0) - commitDispatch.byteOffset) / 4;
    const injectedModels = new Float32Array(modelScratch.length);
    injectedModels.set(options.finalTrial.current);
    injectedModels.set(options.finalTrial.proposal, POSE_MODEL_WORDS);
    injectedModels.set(options.finalTrial.current, 2 * POSE_MODEL_WORDS);
    const initial = scoreOraclePose(input, options.finalTrial.current);
    const floatWord = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
    const injectedState = Uint32Array.of(
      0,
      1,
      initial.inlierCount,
      floatWord(initial.truncatedCost),
      floatWord(0.001),
      floatWord(1),
      0,
      0xffffffff,
      1 // With a two-attempt budget the first final round follows the one local round.
    );
    const injectedDispatch = new Uint32Array(dispatchScratch.length);
    for (const node of finalNodes) {
      const condition = node.condition;
      if (
        condition?.source === 'gpu' &&
        condition.mode === 'indirect' &&
        condition.buffer === dispatchScratch.buffer
      ) {
        const record = getWGSLKernelNodeRecord(graph, node.id)!;
        injectedDispatch.set(
          record.workgroups,
          ((condition.byteOffset ?? 0) - dispatchScratch.byteOffset) / 4
        );
      }
    }
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'inject-final-trial',
        operation: 'absolute-pose-test',
        invocationCount: Math.max(
          injectedModels.length,
          injectedState.length,
          injectedDispatch.length
        ),
        bindings: [
          getWGSLKernelBinding(
            'initialModels',
            importGraphBuffer(graph, 'seed-models', inputBuffer(injectedModels), 'float32')
          ),
          getWGSLKernelBinding(
            'initialState',
            importGraphBuffer(graph, 'seed-state', inputBuffer(injectedState), 'uint32')
          ),
          getWGSLKernelBinding(
            'initialDispatch',
            importGraphBuffer(graph, 'seed-dispatch', inputBuffer(injectedDispatch), 'uint32')
          ),
          getWGSLKernelBinding('models', modelScratch, 'read_write'),
          getWGSLKernelBinding('state', stateScratch, 'read_write'),
          getWGSLKernelBinding('dispatch', dispatchScratch, 'read_write'),
          getWGSLKernelBinding('commitDispatch', commitDispatch, 'read_write')
        ],
        body: `
if (index < ${injectedModels.length}u) { models[modelsOffset + index] = initialModels[initialModelsOffset + index]; }
if (index < ${POSE_STATE_WORDS}u) { state[stateOffset + index] = initialState[initialStateOffset + index]; }
if (index < ${injectedDispatch.length}u) { dispatch[dispatchOffset + index] = initialDispatch[initialDispatchOffset + index]; }
if (index < 3u) { commitDispatch[commitDispatchOffset + ${commitStart}u + index] = 1u; }`
      })
    );
    graph.add([
      ...finalNodes,
      ...nodes.filter(node => /publish-(?:summary|transform-mask)$/.test(node.id))
    ]);
  } else {
    graph.add(contributor);
  }
  const compiled = graph.compile();
  return {
    async run(frame = input, parameterWords?: Uint32Array) {
      sourceBuffer.write(frame.source);
      targetBuffer.write(frame.target);
      if (maskBuffer && frame.mask) maskBuffer.write(frame.mask);
      parametersBuffer.write(parameterWords ?? packParameters(frame));
      submitGraph(device, compiled);
      const [
        pose,
        mask,
        [count],
        [cost],
        [valid],
        [iterations],
        [didConverge],
        [limitReached],
        hypotheses,
        counts,
        costs,
        samples
      ] = await Promise.all([
        transform.read(),
        inliers.read(),
        inlierCount.read(),
        truncatedCost.read(),
        validity.read(),
        iterationCount.read(),
        converged.read(),
        iterationLimitReached.read(),
        candidateTransforms.read(),
        candidateInlierCount.read(),
        candidateCost.read(),
        sampleRows.read()
      ]);
      return {
        pose,
        mask,
        count,
        cost,
        valid,
        iterations,
        didConverge,
        limitReached,
        hypotheses,
        counts,
        costs,
        samples
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectCostClose(actual: number, reference: number, mode: OracleInput['mode']) {
  const minimumAbsoluteTolerance = mode === 'rigid' ? 0.00002 : 0.02;
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - reference)).toBeLessThan(minimumAbsoluteTolerance + 0.00008 * reference);
}

for (const mode of ['p3p', 'dlt', 'rigid'] as const) {
  it.each([
    0, 0.3, 0.6
  ])(`fits ${mode} at outlier fraction %s and scores every slot like Rigi's float64 oracle`, async fraction => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const input = makePoseFixture(mode, fraction, mode === 'p3p' && fraction === 0.3 ? 271 : 137);
    const hypothesisCount = mode === 'dlt' ? 768 : 96;
    const maximumIterations = 22;
    const run = createPoseRun(device, input, hypothesisCount, maximumIterations);
    try {
      const reference = fitOraclePose(input, hypothesisCount);
      expect(reference).not.toBeNull();
      const actual = await run.run();
      expect(actual.valid).toBe(1);
      expect(actual.iterations).toBeGreaterThan(0);
      expect(actual.iterations).toBeLessThanOrEqual(maximumIterations);
      expect(actual.didConverge + actual.limitReached).toBe(1);
      if (actual.limitReached) expect(actual.iterations).toBe(maximumIterations);
      expect(actual.mask).toEqual(input.expectedInliers);
      expect(actual.mask).toEqual(Array.from(reference!.inliers));
      expect(actual.count).toBe(reference!.inlierCount);
      for (const [component, expected] of reference!.transform.entries()) {
        expect(Number.isFinite(actual.pose[component]), `pose component ${component}`).toBe(true);
        expect(Math.abs(actual.pose[component] - expected)).toBeLessThan(0.015);
        expect(Math.abs(actual.pose[component] - input.transform[component])).toBeLessThan(0.015);
      }
      const finalScore = scoreOraclePose(input, actual.pose);
      expect(actual.mask).toEqual(Array.from(finalScore.inliers));
      expectCostClose(actual.cost, finalScore.truncatedCost, mode);
      let generatedCount = 0;
      let bestCost = Infinity;
      for (let slot = 0; slot < actual.counts.length; slot++) {
        const hypothesis = actual.hypotheses.slice(slot * 13, slot * 13 + 13);
        if (Number.isNaN(hypothesis[12])) {
          expect(hypothesis.every(Number.isNaN)).toBe(true);
          expect(actual.counts[slot]).toBe(0);
          expect(actual.costs[slot]).toBeNaN();
        } else {
          generatedCount++;
          expect(hypothesis.every(Number.isFinite)).toBe(true);
          const score = scoreOraclePose(input, hypothesis);
          expect(actual.counts[slot], `slot ${slot}`).toBe(score.inlierCount);
          expectCostClose(actual.costs[slot], score.truncatedCost, mode);
          if (actual.counts[slot] >= (mode === 'dlt' ? 6 : 3))
            bestCost = Math.min(bestCost, actual.costs[slot]);
        }
      }
      expect(generatedCount).toBeGreaterThan(1);
      expect(Number.isFinite(bestCost)).toBe(true);
      if (fraction === 0) expect(actual.cost).toBeLessThan(bestCost);
    } finally {
      run.destroy();
    }
  });
}

it('publishes the first lowest-cost slot at zero budget, then clears stale results on degenerate and invalid replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makePoseFixture('p3p', 0.3, 73, false);
  fixture.expectedInliers[70] = 0;
  fixture.expectedInliers[71] = 0;
  fixture.expectedInliers[72] = 0;
  fixture.source.set([0, 0, -10, NaN, 0, 1], 70 * 3);
  const input = {...fixture, mask: new Uint32Array(73).fill(1)};
  input.mask[72] = 0;
  const run = createPoseRun(device, input, 65, 0, {hypothesisBatchSize: 17});
  try {
    const first = await run.run();
    expect(first.valid).toBe(1);
    expect(first.mask).toEqual(input.expectedInliers);
    expect([first.iterations, first.didConverge, first.limitReached]).toEqual([0, 0, 1]);
    const ordered = first.costs
      .map((_, index) => index)
      .filter(index => first.counts[index] >= 3)
      .sort(
        (left, right) =>
          first.costs[left] - first.costs[right] ||
          first.counts[right] - first.counts[left] ||
          left - right
      );
    const best = ordered[0];
    expect(first.pose).toEqual(first.hypotheses.slice(best * 13, best * 13 + 13));
    expect(first.count).toBe(first.counts[best]);
    expect(first.cost).toBe(first.costs[best]);
    const degenerate = {...input, source: new Float32Array(input.source.length)};
    for (let row = 0; row < 73; row++) degenerate.source.set([row, 2, 3], row * 3);
    const invalid = [await run.run(degenerate), await run.run(input, new Uint32Array(11))];
    for (const frame of invalid) {
      expect([
        frame.valid,
        frame.count,
        frame.iterations,
        frame.didConverge,
        frame.limitReached
      ]).toEqual([0, 0, 0, 0, 0]);
      expect(frame.pose.every(Number.isNaN)).toBe(true);
      expect(frame.mask.every(value => value === 0)).toBe(true);
      expect(frame.cost).toBeNaN();
      expect(frame.hypotheses.every(Number.isNaN)).toBe(true);
      expect(frame.counts.every(value => value === 0)).toBe(true);
      expect(frame.costs.every(Number.isNaN)).toBe(true);
    }
    expect((await run.run()).pose).toEqual(first.pose);
  } finally {
    run.destroy();
  }
});

it.each([
  'dlt',
  'rigid'
] as const)('flags rank-deficient %s data with minimum sample sizes', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makePoseFixture(mode, 0, mode === 'dlt' ? 6 : 3, false);
  for (let row = 0; row < input.source.length / 3; row++) {
    input.source.set(mode === 'dlt' ? [row % 2, Math.floor(row / 2), 4] : [row, row, row], row * 3);
  }
  const run = createPoseRun(device, input, 1, 1);
  try {
    const result = await run.run();
    expect([result.valid, result.iterations, result.didConverge, result.limitReached]).toEqual([
      0, 0, 0, 0
    ]);
    expect(result.pose.every(Number.isNaN)).toBe(true);
  } finally {
    run.destroy();
  }
});

it('publishes both positive-depth solutions of a single ambiguous Grunert sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: OracleInput = {
    mode: 'p3p',
    source: Float32Array.of(0, 0, 4, 2, 0, 5, 0, 2, 6),
    target: Float32Array.of(0, 0, 6, 0, 0, 5),
    parameters: {
      inlierThreshold: 0.01,
      camera: {focalLengthX: 15, focalLengthY: 15, principalPointX: 0, principalPointY: 0}
    }
  };
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1];
  const run = createPoseRun(device, input, 1, 0);
  try {
    const result = await run.run();
    expect(result.valid).toBe(1);
    const supporting = result.counts.flatMap((count, slot) =>
      count === 3 ? [result.hypotheses.slice(slot * 13, slot * 13 + 13)] : []
    );
    expect(supporting).toHaveLength(2);
    const discrepancies = supporting.map(pose =>
      Math.max(...pose.map((value, component) => Math.abs(value - identity[component])))
    );
    expect(Math.min(...discrepancies)).toBeLessThan(0.002);
    expect(Math.max(...discrepancies)).toBeGreaterThan(0.2);
    for (const pose of supporting) {
      expect(scoreOraclePose(input, pose).inlierCount).toBe(3);
    }
  } finally {
    run.destroy();
  }
});

it('keeps an early refined consensus when a later raw hypothesis ranks higher than the first raw pose', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeCompetingRigidConsensuses();
  const run = createPoseRun(device, input, 2, 6, {hypothesisBatchSize: 1});
  try {
    const result = await run.run();
    expect(result.samples).toEqual([17, 1, 16, 9, 5, 11]);
    expect(result.costs[0]).toBeGreaterThan(result.costs[1]);
    expect(result.hypotheses[13 + 3]).toBeCloseTo(-10, 3);
    expect(result.pose[3]).toBeCloseTo(10.1764, 3);
    expect(result.count).toBe(15);
    expect(result.cost).toBeLessThan(result.costs[1]);
    expect(result.cost).toBeCloseTo(12.1347, 3);
  } finally {
    run.destroy();
  }
});

it('uses the current rigid consensus centroid even if all sampled rows are remote outliers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeRemoteRigidSample();
  const run = createPoseRun(device, input, 1, 4);
  try {
    const result = await run.run();
    expect(result.samples).toEqual([10, 1, 9]);
    expect(result.samples.map(row => result.mask[row])).toEqual([0, 0, 0]);
    expect(result.count).toBe(12);
    expect(result.costs[0]).toBeGreaterThan(4);
    expect(result.cost).toBeCloseTo(3, 4);
    expect(result.pose[2]).toBeCloseTo(Math.sin(0.2), 4);
    expect(result.pose[8]).toBeCloseTo(-Math.sin(0.2), 4);
    expect(result.pose[3]).toBeCloseTo(0, 4);
  } finally {
    run.destroy();
  }
});

it.each([
  1,
  2 ** -60
])('matches the original anisotropic LM step at world scale %s', async worldScale => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeAnisotropicPoseFixture();
  input.source = input.source.map(value => value * worldScale);
  const run = createPoseRun(device, input, 1, 1);
  try {
    const result = await run.run();
    expect(result.samples).toEqual([0, 1, 2]);
    expect(Math.max(...result.counts)).toBe(5);
    expect(result.iterations).toBe(1);
    expect(result.count).toBe(9);
    expect(result.cost).toBeCloseTo(247.78177563883148, 1);
    result.pose.forEach((value, component) => {
      const unscaled = component < 12 && component % 4 === 3 ? value / worldScale : value;
      expect(Math.abs(unscaled - RIGI_ANISOTROPIC_LOCAL_STEP[component])).toBeLessThan(0.002);
    });
  } finally {
    run.destroy();
  }
});

it('rejects a final proposal that hides a shallow frozen inlier even when many deep pixels improve', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 130;
  const shallow = 100; // Put the veto in a later tile, with improvements in every tile.
  const current = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1];
  const proposal = [1, 0, 0, 0.036, 0, 1, 0, 0, 0, 0, 1, -0.02, 1].map(Math.fround);
  const source = new Float32Array(rowCount * 3);
  const target = new Float32Array(rowCount * 2);
  let improvement = 0;
  for (let row = 0; row < rowCount; row++) {
    if (row === shallow) {
      source[row * 3 + 2] = 0.01;
      continue;
    }
    const sourceX = ((row % 11) - 5) * 0.02;
    const sourceY = ((row % 7) - 3) * 0.02;
    source.set([sourceX, sourceY, 2], 3 * row);
    target.set(
      [(100 * (sourceX + proposal[3])) / (2 + proposal[11]), (100 * sourceY) / (2 + proposal[11])],
      2 * row
    );
    improvement += Math.log1p(((100 * sourceX) / 2 - target[2 * row]) ** 2);
  }
  expect(improvement).toBeGreaterThan(126 * Math.log(2));
  const input: OracleInput = {
    mode: 'p3p',
    source,
    target,
    parameters: {
      inlierThreshold: 2,
      camera: {focalLengthX: 100, focalLengthY: 100, principalPointX: 0, principalPointY: 0}
    }
  };
  const run = createPoseRun(device, input, 1, 2, {finalTrial: {current, proposal}});
  try {
    const refused = await run.run();
    expect(refused.iterations).toBe(1);
    expect(refused.count).toBe(rowCount);
    expect(refused.pose).toEqual(current);
    expect(refused.mask[shallow]).toBe(1);

    const nonFrozen = {...input, target: input.target.slice()};
    nonFrozen.target[2 * shallow] = 10;
    const accepted = await run.run(nonFrozen);
    expect(accepted.iterations).toBe(1);
    expect(accepted.count).toBe(rowCount - 1);
    expect(accepted.pose).toEqual(proposal);
    expect(accepted.mask[shallow]).toBe(0);
  } finally {
    run.destroy();
  }
});

it('audits every DLT draw and preserves the physical pose across nominal focal lengths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makePoseFixture('dlt', 0, 23, false);
  const cameras = input.parameters.camera!;
  const multiplier = 1e5;
  const farNominal = {
    ...input,
    parameters: {
      ...input.parameters,
      focalScaleRange: [0.000005, 0.00002] as const,
      camera: {
        ...cameras,
        focalLengthX: cameras.focalLengthX * multiplier,
        focalLengthY: cameras.focalLengthY * multiplier
      }
    }
  };
  const expectedRows = [
    19, 21, 18, 8, 10, 14, 21, 2, 18, 8, 11, 19, 0, 11, 8, 20, 1, 10, 17, 21, 20, 3, 18, 1, 19, 20,
    21, 11, 2, 13
  ];
  const hypothesisCount = 5;
  const run = createPoseRun(device, input, hypothesisCount, 0, {hypothesisBatchSize: 2});
  try {
    const nominal = await run.run();
    const distant = await run.run(farNominal);
    expect(nominal.samples).toEqual(expectedRows);
    expect(distant.samples).toEqual(expectedRows);
    for (let slot = 0; slot < hypothesisCount; slot++) {
      const start = slot * 13;
      const reference = getOraclePoseCandidates(input, slot);
      expect(reference).toHaveLength(1);
      expect(nominal.counts[slot]).toBe(23);
      expect(distant.counts[slot]).toBe(23);
      const first = nominal.hypotheses.slice(start, start + 13);
      const second = distant.hypotheses.slice(start, start + 13);
      first.forEach((value, field) => {
        expect(Math.abs(value - reference[0][field])).toBeLessThan(0.02);
        expect(Math.abs(value - second[field] * (field === 12 ? multiplier : 1))).toBeLessThan(
          0.02
        );
      });
      expect(Math.abs(nominal.costs[slot] - distant.costs[slot])).toBeLessThan(0.001);
    }
    expect(nominal.mask).toEqual(input.expectedInliers);
    expect(distant.mask).toEqual(input.expectedInliers);
    const project = (pose: number[], row: number, axis: 0 | 1, nominalFocal: number) => {
      const point = input.source.subarray(3 * row, 3 * row + 3);
      const transformComponent = (offset: number) =>
        pose[offset] * point[0] +
        pose[offset + 1] * point[1] +
        pose[offset + 2] * point[2] +
        pose[offset + 3];
      return (
        (nominalFocal * pose[12] * transformComponent(axis * 4)) / transformComponent(8) +
        (axis === 0 ? cameras.principalPointX : cameras.principalPointY)
      );
    };
    for (let row = 0; row < 23; row++) {
      for (const axis of [0, 1] as const) {
        const focal = axis === 0 ? cameras.focalLengthX : cameras.focalLengthY;
        const first = project(nominal.pose, row, axis, focal);
        const second = project(distant.pose, row, axis, focal * multiplier);
        expect(Math.abs(first - second)).toBeLessThan(0.02);
        expect(Math.abs(first - input.target[2 * row + axis])).toBeLessThan(0.02);
      }
    }
  } finally {
    run.destroy();
  }
});

it('audits all four unordered solutions of a fixed Grunert draw', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeFourSolutionP3P();
  const run = createPoseRun(device, input, 1, 0);
  try {
    const result = await run.run();
    expect(result.samples).toEqual([2, 0, 1]);
    expect(result.samples).toEqual(drawOraclePoseSample(input, 0));
    const expected = getOraclePoseCandidates(input, 0);
    expect(expected).toHaveLength(4);
    expect(result.counts).toEqual([3, 3, 3, 3]);
    const observed = result.counts.map((_, slot) =>
      result.hypotheses.slice(slot * 13, slot * 13 + 13)
    );
    const matches = observed.map(model =>
      expected.findIndex(candidate =>
        candidate.every((value, component) => Math.abs(value - model[component]) < 0.003)
      )
    );
    expect(matches.sort((first, second) => first - second)).toEqual([0, 1, 2, 3]);
  } finally {
    run.destroy();
  }
});

it.each([
  3, 5
])('replays the packer threshold endpoints on a valid %s-row rigid frame', async rowCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = Float32Array.of(0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 1, 2, 2).slice(
    0,
    rowCount * 3
  );
  const input: OracleInput = {
    mode: 'rigid',
    source,
    target: source,
    parameters: {inlierThreshold: 2 ** -62}
  };
  const run = createPoseRun(device, input, 3, 0);
  try {
    const maximum = getGPUAbsolutePoseConsensusMaximumInlierThreshold(rowCount);
    if (rowCount === 3) {
      expect(maximum).toBe(2 ** 63);
    } else {
      expect(maximum).toBeLessThan(2 ** 63);
      const raw = getGPUAbsolutePoseConsensusParameterValues('rigid', {
        inlierThreshold: maximum,
        correspondenceCount: rowCount
      });
      raw[0]++;
      const invalid = await run.run(input, raw);
      expect(invalid.valid).toBe(0);
      expect(invalid.cost).toBeNaN();
    }
    for (const inlierThreshold of [2 ** -62, maximum, 2 ** -62]) {
      const frame = {...input, parameters: {inlierThreshold}};
      const result = await run.run(frame);
      expect([result.valid, result.count, result.cost]).toEqual([1, rowCount, 0]);
    }
  } finally {
    run.destroy();
  }
});

it('disarms and rearms refinement across valid, invalid and valid submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makePoseFixture('p3p', 0.3, 73);
  const run = createPoseRun(device, input, 65, 8, {hypothesisBatchSize: 33});
  try {
    const first = await run.run();
    expect(first.valid).toBe(1);
    expect(first.iterations).toBeGreaterThan(0);
    const invalid = await run.run(input, new Uint32Array(11));
    expect([invalid.valid, invalid.iterations, invalid.didConverge, invalid.limitReached]).toEqual([
      0, 0, 0, 0
    ]);
    expect(invalid.pose.every(Number.isNaN)).toBe(true);
    const final = await run.run();
    expect(final).toEqual(first);
  } finally {
    run.destroy();
  }
});

it('recovers the same two P3P solutions in all six draw orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const original = makeCloseRayP3PFixture(TRIANGLE_DRAW_PERMUTATIONS[0]);
  const expected = getOraclePoseCandidates(original, 0);
  expect(expected).toHaveLength(2);
  const run = createPoseRun(device, original, 1, 0);
  try {
    for (const order of TRIANGLE_DRAW_PERMUTATIONS) {
      const frame = makeCloseRayP3PFixture(order);
      const result = await run.run(frame);
      expect(result.valid, order.join(',')).toBe(1);
      const observed = result.counts.flatMap((count, slot) =>
        count === 3 ? [result.hypotheses.slice(slot * 13, slot * 13 + 13)] : []
      );
      const matches = observed.map(model =>
        expected.findIndex(candidate =>
          candidate.every((value, index) => Math.abs(value - model[index]) < 0.015)
        )
      );
      expect(matches.sort(), order.join(',')).toEqual([0, 1]);
    }
  } finally {
    run.destroy();
  }
});

it('includes the identity in the audited P3P solutions at a singular denominator', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeSingularP3PFixture();
  const run = createPoseRun(device, input, 1, 0);
  try {
    const result = await run.run();
    expect(
      result.counts.some(
        (count, slot) =>
          count === 3 &&
          IDENTITY_POSE.every(
            (value, component) => Math.abs(result.hypotheses[slot * 13 + component] - value) < 1e-4
          )
      )
    ).toBe(true);
  } finally {
    run.destroy();
  }
});

it('accepts a rigid improvement smaller than the float32 spacing of the total cost', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: OracleInput = {
    mode: 'rigid',
    source: new Float32Array(21),
    target: new Float32Array(21),
    parameters: {inlierThreshold: 1, tolerance: 1e-9}
  };
  const triangle = [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
  const draw = drawOraclePoseSample(input, 0);
  const remaining = [0, 1, 2, 3, 4, 5, 6].filter(row => !draw.includes(row));
  for (const [point, position] of triangle.entries()) {
    input.source.set(position, draw[point] * 3);
    input.source.set(position, remaining[point] * 3);
    input.target.set(position, draw[point] * 3);
    input.target.set([0.0001, position[1], position[2]], remaining[point] * 3);
  }
  input.target.set([2, 0, 0], remaining[3] * 3);
  const run = createPoseRun(device, input, 1, 4);
  try {
    const result = await run.run();
    expect([result.count, result.cost, result.costs[0]]).toEqual([6, 1, 1]);
    expect(Math.abs(result.pose[3] - 0.00005)).toBeLessThan(4e-8);
    expect(result.iterations).toBe(3);
    expect(result.didConverge).toBe(1);
  } finally {
    run.destroy();
  }
});

it('fits and refits a rigid triangle whose unscaled covariance would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = Float32Array.of(0, 0, 0, 2 ** 65, 0, 0, 0, 2 ** 65, 0);
  const input: OracleInput = {
    mode: 'rigid',
    source,
    target: source,
    parameters: {inlierThreshold: 1}
  };
  const run = createPoseRun(device, input, 1, 8);
  try {
    const result = await run.run();
    expect([
      result.valid,
      result.count,
      result.cost,
      result.iterations,
      result.didConverge
    ]).toEqual([1, 3, 0, 2, 1]);
    result.pose.forEach((value, component) =>
      expect(value === IDENTITY_POSE[component]).toBe(true)
    );
  } finally {
    run.destroy();
  }
});

it('recovers the six exact DLT projections at a fixed focal scale and scores constrained bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeFixedFocalDltFixture();
  const run = createPoseRun(device, input, 1, 0);
  try {
    const fixed = await run.run();
    expect([fixed.valid, fixed.count, fixed.pose[12]]).toEqual([1, 6, 1]);
    fixed.pose.forEach((value, component) => {
      expect(Math.abs(value - IDENTITY_POSE[component])).toBeLessThan(0.001);
    });
    for (const [focalScaleRange, constrained] of [
      [[1.0001, 2], 1.0001],
      [[0.5, 0.9999], 0.9999]
    ] as const) {
      const result = await run.run({
        ...input,
        parameters: {...input.parameters, focalScaleRange, inlierThreshold: 0.05}
      });
      expect([result.valid, result.count, result.pose[12]]).toEqual([
        1,
        6,
        Math.fround(constrained)
      ]);
    }
  } finally {
    run.destroy();
  }
});
