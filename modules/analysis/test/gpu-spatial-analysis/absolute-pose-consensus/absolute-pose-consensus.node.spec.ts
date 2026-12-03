// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  ABSOLUTE_POSE_PARAMETER_LENGTH,
  getGPUAbsolutePoseConsensusMaximumInlierThreshold,
  getGPUAbsolutePoseConsensusParameterValues,
  type GPUAbsolutePoseConsensusMode
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters';
import {
  GPUAbsolutePoseConsensus,
  type GPUAbsolutePoseConsensusProps
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/gpu-absolute-pose-consensus';
import {createNullWebGPUDevice, createOutputBuffer} from '../../utils/gpu-contributor-test-utils';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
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
  getOraclePixelCost,
  getOraclePoseCandidates,
  scoreOraclePose
} from './absolute-pose-oracle';

it('recovers the identity on a singular Grunert sample', () => {
  const fixture = makeSingularP3PFixture();
  expect(drawOraclePoseSample(fixture, 0)).toEqual([2, 0, 1]);
  const candidates = getOraclePoseCandidates(fixture, 0);
  expect(candidates.length).toBeGreaterThan(0);
  for (const candidate of candidates)
    expect(scoreOraclePose(fixture, candidate).inlierCount).toBe(3);
  expect(
    candidates.some(candidate =>
      candidate.every((value, component) => Math.abs(value - IDENTITY_POSE[component]) < 1e-7)
    )
  ).toBe(true);
});

it('finds the same two supporting oracle poses for all six close-ray P3P orders', () => {
  const reference = getOraclePoseCandidates(
    makeCloseRayP3PFixture(TRIANGLE_DRAW_PERMUTATIONS[0]),
    0
  );
  expect(reference).toHaveLength(2);
  for (const order of TRIANGLE_DRAW_PERMUTATIONS) {
    const fixture = makeCloseRayP3PFixture(order);
    const supporting = getOraclePoseCandidates(fixture, 0);
    expect(supporting.every(pose => scoreOraclePose(fixture, pose).inlierCount === 3)).toBe(true);
    const matches = supporting.map(pose =>
      reference.findIndex(candidate =>
        candidate.every((value, component) => Math.abs(value - pose[component]) < 1e-6)
      )
    );
    expect(matches.sort(), order.join(',')).toEqual([0, 1]);
  }
});

it('fits an exact camera at a fixed focal scale', () => {
  const fixture = makeFixedFocalDltFixture();
  const candidates = getOraclePoseCandidates(fixture, 0);
  expect(candidates).toHaveLength(1);
  expect(candidates[0][12]).toBe(1);
  expect(scoreOraclePose(fixture, candidates[0]).inlierCount).toBe(6);
});

function makeGraphFixture(
  mode: GPUAbsolutePoseConsensusMode = 'p3p',
  rowCount = 137,
  hypothesisCount = 33
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x3'>(
    format: Format,
    length = 1
  ) => createTransientView(graph, `view-${serial++}`, format, length);
  const slots = hypothesisCount * (mode === 'p3p' ? 4 : 1);
  const props: GPUAbsolutePoseConsensusProps = {
    mode,
    hypothesisCount,
    maximumIterations: 3,
    source: view('float32x3', rowCount),
    target: mode === 'rigid' ? view('float32x3', rowCount) : view('float32x2', rowCount),
    parameters: view('uint32', ABSOLUTE_POSE_PARAMETER_LENGTH),
    output: {
      transform: view('float32', 13),
      inliers: view('uint32', rowCount),
      inlierCount: view('uint32'),
      truncatedCost: view('float32'),
      validity: view('uint32'),
      status: {
        iterationCount: view('uint32'),
        converged: view('uint32'),
        iterationLimitReached: view('uint32')
      },
      hypotheses: {
        transforms: view('float32', slots * 13),
        inlierCount: view('uint32', slots),
        truncatedCost: view('float32', slots)
      }
    }
  };
  return {device, graph, props, view};
}

describe('GPUAbsolutePoseConsensus construction', () => {
  it('names each unsupported mode, count, context, view and alias', () => {
    const {device, graph, props, view} = makeGraphFixture();
    try {
      const id = 'absolute-pose-consensus';
      const check = (change: Partial<GPUAbsolutePoseConsensusProps>, message: string) => {
        expect(() => new GPUAbsolutePoseConsensus({...props, ...change})).toThrow(
          new RegExp(`^${id}.*${message}`)
        );
      };
      check(
        {mode: 'unsupported' as GPUAbsolutePoseConsensusMode},
        'mode must be p3p, dlt or rigid'
      );
      check({source: view('float32x3', 2)}, 'source.length.*3');
      check({hypothesisCount: 0}, 'hypothesisCount.*1');
      check({hypothesisCount: 2 ** 32}, 'hypothesisCount.*1');
      check({hypothesisBatchSize: 0}, 'hypothesisBatchSize.*1');
      check({hypothesisBatchSize: 34}, 'hypothesisBatchSize.*33');
      check({maximumIterations: -1}, 'maximumIterations.*0');
      check({maximumIterations: 100_000}, 'maximumIterations.*estimated command node count');
      check(
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        'spatialContext'
      );
      check({mask: view('uint32', 1)}, 'mask.length.*137');
      check({target: view('float32x3', 137)}, 'target must be packed');
      check({target: view('float32x2', 136)}, 'target.length.*137');
      check(
        {parameters: view('uint32', ABSOLUTE_POSE_PARAMETER_LENGTH - 1)},
        'parameters.length.*11'
      );
      check(
        {output: {...props.output, transform: view('float32', 12)}},
        'output.transform.length.*13'
      );
      check(
        {output: {...props.output, inliers: view('uint32', 136)}},
        'output.inliers.length.*137'
      );
      check(
        {output: {...props.output, inlierCount: view('uint32', 2)}},
        'output.inlierCount.length.*1'
      );
      check(
        {output: {...props.output, truncatedCost: view('float32', 2)}},
        'output.truncatedCost.length.*1'
      );
      check({output: {...props.output, validity: view('uint32', 2)}}, 'output.validity.length.*1');
      for (const field of ['converged', 'iterationCount', 'iterationLimitReached'] as const) {
        check(
          {output: {...props.output, status: {...props.output.status, [field]: view('uint32', 2)}}},
          `output.status.${field}.length.*1`
        );
      }
      const unsupportedStatus = {...props.output.status, complete: view('uint32')};
      check({output: {...props.output, status: unsupportedStatus}}, 'output.status.complete');
      const hypotheses = props.output.hypotheses!;
      check(
        {output: {...props.output, hypotheses: {...hypotheses, transforms: view('float32', 13)}}},
        'output.hypotheses.transforms.length.*1716'
      );
      check(
        {output: {...props.output, hypotheses: {...hypotheses, inlierCount: view('uint32', 131)}}},
        'output.hypotheses.inlierCount.length.*132'
      );
      check(
        {
          output: {
            ...props.output,
            hypotheses: {...hypotheses, truncatedCost: view('float32', 131)}
          }
        },
        'output.hypotheses.truncatedCost.length.*132'
      );
      check(
        {output: {...props.output, validity: props.output.inlierCount}},
        'output views must use distinct buffers'
      );
      check(
        {output: {...props.output, hypotheses: {...hypotheses, sampleRows: view('uint32', 98)}}},
        'output.hypotheses.sampleRows.length.*99'
      );
      check({mask: props.output.inliers}, 'outputs must not share buffers with inputs');
      const otherGraph = new GPUCommandGraph(device);
      const poses = new GPUAbsolutePoseConsensus(props);
      expect(() => poses.getCommandNodes(otherGraph)).toThrow(/^absolute-pose-consensus.*graph/i);
      expect(poses.getCommandNodes(graph).length).toBeLessThanOrEqual(
        poses.estimatedCommandNodeCount
      );
    } finally {
      device.destroy();
    }
  });

  it('rejects separately imported aliases and names both writable ports', () => {
    const {device, graph, props} = makeGraphFixture();
    const buffer = createOutputBuffer(device, 1);
    try {
      const inlierCount = importGraphBuffer(graph, 'count-alias', buffer, 'uint32');
      const validity = importGraphBuffer(graph, 'validity-alias', buffer, 'uint32');
      expect(inlierCount.buffer).not.toBe(validity.buffer);
      expect(
        () =>
          new GPUAbsolutePoseConsensus({...props, output: {...props.output, inlierCount, validity}})
      ).toThrow(/^absolute-pose-consensus.*output.inlierCount and output.validity share storage/);
    } finally {
      buffer.destroy();
      device.destroy();
    }
  });

  it.each([
    {rowCount: 137, byteLimit: 7000, scratch: 'transform slots'},
    {rowCount: 577, byteLimit: 9450, scratch: 'score tiles'}
  ])('preflights $scratch before emitting a kernel', ({rowCount, byteLimit, scratch}) => {
    const {device, graph, props} = makeGraphFixture('p3p', rowCount, 33);
    try {
      Object.defineProperty(device, 'limits', {
        value: {...device.limits, maxStorageBufferBindingSize: byteLimit}
      });
      const output = {...props.output, hypotheses: undefined};
      const contributor = new GPUAbsolutePoseConsensus({...props, output});
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        new RegExp(`^absolute-pose-consensus.*hypothesisBatchSize ${scratch}.*limit ${byteLimit}`)
      );
    } finally {
      device.destroy();
    }
  });

  it('reuses eight MiB of score scratch for 8192 P3P draws with no refinement or audit', () => {
    const {device, graph, props} = makeGraphFixture('p3p', 65_536, 8_192);
    try {
      Object.defineProperty(device, 'limits', {
        value: {...device.limits, maxStorageBufferBindingSize: 128 * 1024 ** 2}
      });
      const contributor = new GPUAbsolutePoseConsensus({
        ...props,
        hypothesisBatchSize: 256,
        maximumIterations: 0,
        output: {...props.output, hypotheses: undefined}
      });
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      const scores = nodes.flatMap(node =>
        /-batch-\d+-score$/.test(node.id) ? [getWGSLKernelNodeRecord(graph, node.id)!] : []
      );
      expect(scores).toHaveLength(32);
      const scratch = scores.map(
        score => score.bindings.find(binding => binding.name === 'partialScores')!.view
      );
      expect(new Set(scratch).size).toBe(1);
      expect(scratch[0].length * Uint32Array.BYTES_PER_ELEMENT).toBe(8 * 1024 ** 2);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    } finally {
      device.destroy();
    }
  });

  it('gives each commit its own indirect slot and only writes a different dispatch buffer', () => {
    const {device, graph, props, view} = makeGraphFixture('rigid', 3, 1);
    try {
      recordWGSLKernelNodes(graph);
      const contributor = new GPUAbsolutePoseConsensus({
        ...props,
        mask: view('uint32', 3),
        maximumIterations: 6
      });
      const nodes = contributor.getCommandNodes(graph);
      const commits = nodes.filter(node => node.id.endsWith('-commit'));
      expect(commits).toHaveLength(9);
      const slots = commits.map(node => {
        const record = getWGSLKernelNodeRecord(graph, node.id)!;
        const condition = node.condition;
        if (condition?.source !== 'gpu' || condition.mode !== 'indirect') {
          throw new Error(`${node.id} must dispatch indirectly`);
        }
        expect(record.bindings.every(binding => binding.view.buffer !== condition.buffer)).toBe(
          true
        );
        return [condition.id, condition.buffer] as const;
      });
      expect(new Set(slots.map(([id]) => id)).size).toBe(commits.length);
      expect(new Set(slots.map(([, buffer]) => buffer)).size).toBe(2);
      const initialize = nodes.find(node => node.id.endsWith('-initialize-incumbent'))!;
      const initialization = getWGSLKernelNodeRecord(graph, initialize.id)!;
      expect(initialization.invocationCount).toBe(5);
      expect(initialization.body).toContain('index * 3u] = 0u');
      graph.add(nodes);
      Object.defineProperty(device, 'props', {
        value: {...device.props, _cacheShaders: false, _cachePipelines: false}
      });
      vi.spyOn(device, 'createComputePipeline').mockImplementation(
        ({id}) => ({id, hash: '', destroy() {}}) as ComputePipeline
      );
      const compiled = graph.compile();
      try {
        const schedule = compiled.preflight.nodes.map(node => node.id);
        expect(schedule.filter(id => id.endsWith('-commit'))).toEqual(commits.map(node => node.id));
        expect(schedule.indexOf(initialize.id)).toBeLessThan(schedule.indexOf(commits[0].id));
      } finally {
        compiled.destroy();
      }
    } finally {
      device.destroy();
    }
  });

  it('builds the typed rigid entry point with XYZ target rows', () => {
    const {device, graph, props, view} = makeGraphFixture('rigid');
    try {
      const {mode, target: originalTarget, ...common} = props;
      const target = view('float32x3', originalTarget.length);
      const contributor = GPUAbsolutePoseConsensus.fromRigidCorrespondences({...common, target});
      expect(contributor.props.mode).toBe(mode);
      expect(contributor.props.target).toBe(target);
      expect(contributor.hypothesisSlotCount).toBe(props.hypothesisCount);
      expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
        contributor.estimatedCommandNodeCount
      );
    } finally {
      device.destroy();
    }
  });

  it.each([
    'p3p',
    'dlt',
    'rigid'
  ] as const)('records bounded %s kernels and snapshots options and views', mode => {
    const {device, graph, props} = makeGraphFixture(mode, mode === 'dlt' ? 273 : 137, 67);
    try {
      const contributor = new GPUAbsolutePoseConsensus(props);
      const expectedIteration = props.output.status.iterationCount;
      props.maximumIterations = 0;
      props.hypothesisCount = 1;
      props.output.status.iterationCount = props.output.status.converged;
      expect(contributor.props.output.status.iterationCount).toBe(expectedIteration);
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      const records = nodes.flatMap(node => getWGSLKernelNodeRecord(graph, node.id) ?? []);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const refinement = records.filter(record => record.id.includes('-refine-'));
      expect(refinement.length).toBeGreaterThan(0);
      expect(refinement.every(record => record.indirect)).toBe(true);
      expect(records.some(record => record.id.endsWith('-fold-scores-1'))).toBe(true);
      expect(nodes.some(node => node.id.includes('-rank-first-slot'))).toBe(true);
      const generation = records.find(record => record.id.endsWith('-generate'))!;
      expect(generation.invocationCount).toBe(67);
      expect(generation.declarations).toContain('counterRandomUint32(CounterRandomKey');
      expect(generation.body).toContain(
        mode === 'rigid' ? 'fitRigidSample' : mode === 'p3p' ? 'fitGrunert' : 'fitNormalizedDLT'
      );
      for (const source of new Set(records.map(record => record.source))) {
        expect(findReservedIdentifiers(stripWGSLComments(source))).toEqual([]);
        expect(new WgslReflect(source).entry.compute.map(entry => entry.name)).toEqual(['main']);
      }
    } finally {
      device.destroy();
    }
  });
});

it('packs parameters atomically and retains every bit of the integer stream keys', () => {
  const target = new Uint32Array(12).fill(0xdeadbeef);
  const parameters = makePoseFixture('dlt', 0).parameters;
  const pack = (change: Partial<typeof parameters>, words = target) =>
    getGPUAbsolutePoseConsensusParameterValues('dlt', {...parameters, ...change}, words);
  expect(() => pack({camera: undefined})).toThrow(/^absolute-pose-consensus.*camera/);
  expect(() => pack({seed: 2 ** 32})).toThrow(/^absolute-pose-consensus.*seed/);
  expect(() => pack({scenario: -1})).toThrow(/^absolute-pose-consensus.*scenario/);
  expect(() => pack({inlierThreshold: NaN})).toThrow(/^absolute-pose-consensus.*inlierThreshold/);
  expect(() => pack({tolerance: 0})).toThrow(/^absolute-pose-consensus.*tolerance/);
  expect(() => pack({focalScaleRange: [2, 1]})).toThrow(
    /^absolute-pose-consensus.*focalScaleRange/
  );
  expect(() => pack({focalScaleRange: [0, 3]})).toThrow(
    /^absolute-pose-consensus.*focalScaleRange\[0\]/
  );
  expect(() => pack({focalScaleRange: [1, Infinity]})).toThrow(
    /^absolute-pose-consensus.*focalScaleRange\[1\]/
  );
  for (const field of [
    'focalLengthX',
    'focalLengthY',
    'principalPointX',
    'principalPointY'
  ] as const) {
    expect(() => pack({camera: {...parameters.camera!, [field]: NaN}})).toThrow(
      new RegExp(`^absolute-pose-consensus.*camera.${field}`)
    );
  }
  expect(() => pack({}, new Uint32Array(10))).toThrow(/^absolute-pose-consensus.*target.length/);
  expect(Array.from(target)).toEqual(Array(12).fill(0xdeadbeef));
  expect(pack({seed: 0xffffffff, scenario: 0x7fc00000})).toBe(target);
  expect(Array.from(target.subarray(8))).toEqual([0xffffffff, 0x7fc00000, 2, 0xdeadbeef]);
});

it('scores a strict cutoff and penalizes a point behind the camera while skipping masked and nonfinite rows', () => {
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1];
  const results = scoreOraclePose(
    {
      mode: 'p3p',
      source: new Float32Array([1, 1, 1, 1, 0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 1, NaN, 0, 1]),
      target: new Float32Array([1, 1, 0, 0, 0, 0, 0.5, 0, 5, 5, 0, 0]),
      parameters: {
        inlierThreshold: 1,
        camera: {focalLengthX: 1, focalLengthY: 1, principalPointX: 0, principalPointY: 0}
      },
      mask: Uint32Array.of(1, 1, 1, 1, 0, 1)
    },
    identity
  );
  expect(Array.from(results.inliers)).toEqual([1, 0, 0, 1, 0, 0]);
  expect(results.inlierCount).toBe(2);
  expect(results.truncatedCost).toBe(2.25);
});

it('recovers a hand-checkable 90-degree rigid motion on a planar triangle', () => {
  const result = fitOraclePose(
    {
      mode: 'rigid',
      source: Float32Array.of(0, 0, 0, 2, 0, 0, 0, 1, 0),
      target: Float32Array.of(3, 4, 5, 3, 6, 5, 2, 4, 5),
      parameters: {inlierThreshold: 0.01}
    },
    1
  );
  expect(result?.inlierCount).toBe(3);
  expect(result?.truncatedCost).toBeCloseTo(0, 12);
  const expected = [0, -1, 0, 3, 1, 0, 0, 4, 0, 0, 1, 5, 1];
  result?.transform.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 9));
});

for (const mode of ['p3p', 'dlt', 'rigid'] as const) {
  it.each([0, 0.3, 0.6])('oracle recovers the %s outlier fixture in ' + mode, fraction => {
    const fixture = makePoseFixture(mode, fraction);
    const result = fitOraclePose(fixture, mode === 'dlt' ? 768 : 96);
    expect(result).not.toBeNull();
    expect(Array.from(result!.inliers)).toEqual(fixture.expectedInliers);
    for (const [component, expected] of fixture.transform.entries()) {
      expect(result!.transform[component]).toBeCloseTo(expected, 2);
    }
  });
}

it.each(['p3p', 'dlt', 'rigid'] as const)('oracle rejects collinear %s data', mode => {
  const fixture = makePoseFixture(mode, 0, 8, false);
  for (let row = 0; row < 8; row++) fixture.source.set([row, 0, 3], row * 3);
  expect(fitOraclePose(fixture, 12)).toBeNull();
});

it('checks both componentwise losses and the single-step pose against the original Rigi LM', () => {
  // Generated by Rigi refinePoseLm with one observation at (8,8) and an identity camera pose.
  expect(getOraclePixelCost([8, 8], 10, false)).toBe(128);
  expect(getOraclePixelCost([8, 8], 10, true)).toBeCloseTo(63.48802724319695, 10);
  expect(getOraclePixelCost([Infinity, Infinity], 10, true)).toBe(Infinity);
  const fixture = makeAnisotropicPoseFixture();
  const result = fitOraclePose(fixture, 1, true, 1, 1)!;
  expect(result.inlierCount).toBe(9);
  result.transform.forEach((value, component) => {
    expect(value).toBeCloseTo(RIGI_ANISOTROPIC_LOCAL_STEP[component], 5);
  });
});

it('checks a reversed batch ordering and a rigid fit whose sampled rows miss its consensus', () => {
  const competing = makeCompetingRigidConsensuses();
  const raw = fitOraclePose(competing, 2, false)!;
  const refined = fitOraclePose(competing, 2, true, 1, 6)!;
  expect(raw.transform[3]).toBeCloseTo(-10, 7);
  expect(raw.truncatedCost).toBe(15);
  expect(refined.transform[3]).toBeCloseTo(10.17641246005, 7);
  expect(refined.truncatedCost).toBeCloseTo(12.13470061426, 7);
  const remote = makeRemoteRigidSample();
  const remoteFit = fitOraclePose(remote, 1, true, 1, 4)!;
  expect(drawOraclePoseSample(remote, 0).map(row => remoteFit.inliers[row])).toEqual([0, 0, 0]);
  expect(remoteFit.inlierCount).toBe(12);
  expect(remoteFit.truncatedCost).toBeCloseTo(3, 8);
  expect(remoteFit.transform[2]).toBeCloseTo(Math.sin(0.2), 7);
});

it('pins the four-solution P3P input and disambiguates distinct poses', () => {
  const fixture = makeFourSolutionP3P();
  expect(drawOraclePoseSample(fixture, 0)).toEqual([2, 0, 1]);
  const candidates = getOraclePoseCandidates(fixture, 0);
  expect(candidates).toHaveLength(4);
  for (const candidate of candidates)
    expect(scoreOraclePose(fixture, candidate).inlierCount).toBe(3);
  const xTranslations = candidates
    .map(candidate => candidate[3])
    .sort((first, second) => first - second);
  xTranslations.forEach((translation, index) => {
    expect(translation).toBeCloseTo([-0.50087337, 0, 1.57189018, 1.79646171][index], 4);
  });
});

it('packs the last finite aggregate threshold for an explicit correspondence count', () => {
  const validateThreshold = (correspondenceCount: number, inlierThreshold: number) =>
    getGPUAbsolutePoseConsensusParameterValues('rigid', {inlierThreshold, correspondenceCount});
  const three = getGPUAbsolutePoseConsensusMaximumInlierThreshold(3);
  const five = getGPUAbsolutePoseConsensusMaximumInlierThreshold(5);
  expect(three).toBe(2 ** 63);
  expect(five).toBeLessThan(three);
  expect(validateThreshold(3, three)[0]).toBe(new Uint32Array(Float32Array.of(three).buffer)[0]);
  const accepted = validateThreshold(5, five);
  const higher = new Float32Array(Uint32Array.of(accepted[0] + 1).buffer)[0];
  expect(() => validateThreshold(5, higher)).toThrow(/^absolute-pose-consensus.*inlierThreshold/);
  expect(() => validateThreshold(5, 2 ** -63)).toThrow(/^absolute-pose-consensus.*inlierThreshold/);
  expect(() => validateThreshold(0, 1)).toThrow(/^absolute-pose-consensus.*correspondenceCount/);
});
