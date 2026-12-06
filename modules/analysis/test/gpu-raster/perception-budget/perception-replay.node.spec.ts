// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createReplayPipeline} from './replay-pipeline';
import {
  GPU_BACKGROUND_LABEL,
  transformPosePoint,
  unprojectPinhole
} from '../../../src/analysis-core/contracts/camera-geometry';
import {getReplayCameraToWorld, getReplayPinholeRecord} from './replay-production-stages';
import {
  ANALYSIS_SIZE,
  createReplaySchedule,
  getReplayFocalTranslation,
  getReplayMaskBox,
  getScheduledStageCounts,
  getScheduledStages,
  renderReplayFrame,
  renderReplayMask,
  reprojectDepthOnCPU,
  REPLAY_WIDTH
} from './perception-replay';
import {getReplayDepthByBruteForce, getSeededReplayDepthCases} from './replay-depth-oracle';
import {
  decodeReplayOutputSummary,
  getReplayTimingCoverage,
  REPLAY_STAGE_COUNTER_NODE,
  requireReplayOutputEvidence,
  requireReplayStageCounts,
  requireReplayTimingCoverage
} from './replay-evidence';
import {
  CONTENTION_REPLAY_PLAN,
  getPerceptionReportPath,
  getResidentMemoryEvidence,
  REPLAY_STAGE_CONTRIBUTORS
} from './replay-report';
import {createProductionReplayScheduler} from './replay-scheduler';
import {retainInferredReplayDepth} from './replay-depth';

it('seeds the caches, skips the first flow, and preserves source identity through propagation', () => {
  const schedule = createReplaySchedule(64, 4);
  expect(schedule.slice(0, 4).map(frame => frame.timestampMicroseconds)).toEqual([
    0, 33_333, 66_667, 100_000
  ]);
  expect(getScheduledStages(schedule[0])).toEqual([
    'preprocessing',
    'depth',
    'unprojection',
    'fusion'
  ]);
  expect(getScheduledStages(schedule[1])).toEqual([
    'preprocessing',
    'opticalFlow',
    'maskPropagation',
    'depthReprojection',
    'unprojection',
    'fusion'
  ]);
  expect(getScheduledStages(schedule[6])).toEqual([
    'preprocessing',
    'opticalFlow',
    'depthReprojection',
    'unprojection',
    'fusion'
  ]);
  expect(schedule[7]).toMatchObject({
    depthSourceFrame: 4,
    depthAge: 3,
    maskSourceFrame: 6,
    maskAge: 1
  });
  expect(schedule.filter(step => step.refreshDepth)).toHaveLength(16);
  expect(schedule.filter(step => step.refreshMask)).toHaveLength(11);
  expect(schedule.filter(step => step.estimateFlow)).toHaveLength(63);
  expect(createReplaySchedule(64, 2).filter(step => step.refreshDepth)).toHaveLength(32);
  expect(getScheduledStageCounts(schedule)).toEqual([64, 16, 63, 53, 48, 64, 64]);
});

it('moves the near layer one analysis pixel left when the camera advances one frame', () => {
  const first = renderReplayMask(0);
  const second = renderReplayMask(1);
  const centerRow = 32 * ANALYSIS_SIZE;
  expect([first[centerRow + 15], first[centerRow + 16]]).toEqual([GPU_BACKGROUND_LABEL, 0]);
  expect([second[centerRow + 14], second[centerRow + 15]]).toEqual([GPU_BACKGROUND_LABEL, 0]);
  // At the original frame, the left background and the image centre have different blue ranges.
  const rgba = renderReplayFrame(0);
  expect(rgba[(120 * REPLAY_WIDTH + 160) * 4 + 2]).toBe(32);
  expect(rgba[120 * REPLAY_WIDTH * 4 + 2]).toBeGreaterThanOrEqual(160);
});

it('resolves a depth-dependent collision, ignores invalid input, and keeps uncovered cells invalid', () => {
  const result = reprojectDepthOnCPU(
    4,
    2,
    -1,
    [1, 2, 1, 4, Infinity, 2, 0.25, NaN],
    [1, 1, 1, 1, 1, 0, 1, 1]
  );
  expect([...result.depth]).toEqual([NaN, 1, NaN, 4, NaN, NaN, NaN, NaN]);
  expect([...result.validity]).toEqual([0, 1, 0, 1, 0, 0, 0, 0]);
});

it('reprojects from the inference frame and rounds each side of a half-pixel boundary', () => {
  const schedule = createReplaySchedule(3, 4);
  expect(schedule.slice(1).map(getReplayFocalTranslation)).toEqual([-1, -2]);
  const depth = [0, 0, 0, 2];
  const validity = [0, 0, 0, 1];
  expect([...reprojectDepthOnCPU(4, 1, -1, depth, validity).depth]).toEqual([NaN, NaN, NaN, 2]);
  expect([...reprojectDepthOnCPU(4, 1, -2, depth, validity).depth]).toEqual([NaN, NaN, 2, NaN]);

  const nearer = 2 - 2 ** -23;
  const farther = 2 + 2 ** -22;
  expect([...reprojectDepthOnCPU(4, 1, -1, [0, 0, 0, nearer], validity).depth]).toEqual([
    NaN,
    NaN,
    nearer,
    NaN
  ]);
  expect([...reprojectDepthOnCPU(4, 1, -1, [0, 0, 0, farther], validity).depth]).toEqual([
    NaN,
    NaN,
    NaN,
    farther
  ]);
});

it('requires GPU executions and output evidence in each replay', () => {
  const schedule = createReplaySchedule(4, 4);
  const scheduled = getScheduledStageCounts(schedule);
  expect(() => requireReplayStageCounts('fixture', scheduled, [4, 1, 3, 3, 3, 4, 0])).toThrow(
    'fixture fusion: expected 4 GPU executions, got 0'
  );
  expect(() => requireReplayStageCounts('fixture', scheduled, scheduled)).not.toThrow();
  const evidence = decodeReplayOutputSummary([2, 3, 0x40000000]);
  expect(evidence).toEqual({
    coveredMaskPixels: 2,
    finiteValidPoints: 3,
    maximumVoxelWeight: 2
  });
  expect(() =>
    requireReplayOutputEvidence('fixture', {
      ...evidence,
      coveredMaskPixels: 0
    })
  ).toThrow('propagated mask has no covered pixels');
  expect(() =>
    requireReplayOutputEvidence('fixture', {
      ...evidence,
      finiteValidPoints: 0
    })
  ).toThrow('unprojection has no finite valid points');
  expect(() =>
    requireReplayOutputEvidence('fixture', {
      ...evidence,
      maximumVoxelWeight: 1
    })
  ).toThrow('no voxel accumulated weight across frames');
  expect(() => requireReplayOutputEvidence('fixture', evidence)).not.toThrow();
});

it('withholds a stage cost for untimed copy nodes and records partial coverage', () => {
  const encoded = [
    {id: 'copy'},
    {id: 'compute'},
    {id: REPLAY_STAGE_COUNTER_NODE},
    {id: 'skipped', condition: {id: 'gate', source: 'cpu', outcome: 'skipped'}}
  ] as const;
  const partial = getReplayTimingCoverage(encoded, [
    {id: 'copy'},
    {id: 'compute', gpuTimeMilliseconds: 0.5},
    {id: REPLAY_STAGE_COUNTER_NODE, gpuTimeMilliseconds: 7},
    {id: 'skipped', gpuTimeMilliseconds: 9}
  ]);
  expect(partial).toEqual({
    executedNodeCount: 2,
    timedNodeCount: 1,
    untimedNodeIds: ['copy'],
    timedPassSubtotalMilliseconds: 0.5,
    gpuMilliseconds: null
  });
  expect(() => requireReplayTimingCoverage('depth', 1, true, [partial])).not.toThrow();
  const complete = getReplayTimingCoverage(encoded, [
    {id: 'copy', gpuTimeMilliseconds: 0},
    {id: 'compute', gpuTimeMilliseconds: 0.5}
  ]);
  expect(complete.gpuMilliseconds).toBe(0.5);
  const unavailable = getReplayTimingCoverage(encoded);
  expect(unavailable.gpuMilliseconds).toBeNull();
  expect(() => requireReplayTimingCoverage('depth', 1, true, [unavailable])).toThrow(
    'depth: expected 1 runs with 1 GPU timing reports'
  );
  expect(() => requireReplayTimingCoverage('depth', 1, false, [unavailable])).not.toThrow();
  for (const invalid of [NaN, Infinity, -1]) {
    expect(
      getReplayTimingCoverage([{id: 'compute'}], [{id: 'compute', gpuTimeMilliseconds: invalid}])
        .gpuMilliseconds
    ).toBeNull();
  }
});

it('takes integrated admissions and cached source IDs from the scheduler clock', () => {
  const schedule = createReplaySchedule(4, 4);
  const admit = createProductionReplayScheduler();
  const timestamps = [0, 133_333, 160_000, 190_000];
  const frames = schedule.map((frame, index) => {
    const submitted: string[] = [];
    const result = admit({...frame, timestampMicroseconds: timestamps[index]}, stage => {
      submitted.push(stage);
    });
    expect(result.stages).toEqual(submitted);
    return result;
  });
  expect(getScheduledStages(schedule[1])).not.toContain('depth');
  expect(frames[1].stages).toContain('depth');
  expect(frames[1].stages).not.toContain('depthReprojection');
  expect(frames[2].stages).toContain('depthReprojection');
  expect(frames[2].stages.indexOf('depthReprojection')).toBeLessThan(
    frames[2].stages.indexOf('unprojection')
  );
  expect(frames[2].admissions.outputs['depthReprojection']).toMatchObject({
    submittedFrameId: 2,
    sourceFrameId: 1,
    ageFrames: 1
  });
  expect(frames[2].admissions.outputs['fusion'].sourceFrameId).toBe(1);
});

it('keeps matched contention pairs, route provenance, and unique per-run capture paths', () => {
  expect(CONTENTION_REPLAY_PLAN.map(run => run.depthInterval)).toEqual([4, 4, 4, 4]);
  const order = CONTENTION_REPLAY_PLAN.map(run => run.separateCopy);
  expect(order.slice(0, 2)).toEqual([false, true]);
  expect(order.slice(2)).toEqual([true, false]);
  expect(REPLAY_STAGE_CONTRIBUTORS).toMatchObject({
    preprocessing: 'GPUVideoFrameTensor',
    depthReprojection: 'GPUDepthReprojection',
    maskPropagation: 'GPUObjectPropagation',
    unprojection: 'GPUDepthUnprojection',
    fusion: 'GPUDepthTSDFFusion'
  });
  const timestamp = '2026-12-05T20:00:00.000Z';
  const firstPath = getPerceptionReportPath(timestamp, 'Apple/Metal', 'a61bd373b', 'first');
  expect(firstPath).toContain('apple-metal_a61bd373b_first.json');
  expect(firstPath).toBe(
    '.typecheck/perception-budget/perception-budget-2026-12-05t20-00-00-000z_apple-metal_a61bd373b_first.json'
  );
  expect(firstPath).not.toBe(
    getPerceptionReportPath(timestamp, 'Apple/Metal', 'a61bd373b', 'second')
  );
  expect(firstPath).not.toBe(getPerceptionReportPath(timestamp, 'Intel', 'a61bd373b', 'first'));
  expect(getResidentMemoryEvidence(12, 32, 64)).toMatchObject({
    knownResidentLowerBoundBytes: 108,
    peakResidentBytes: null
  });
});

it('packs replay observations with the shared pinhole, pose, and label conventions', () => {
  const pinhole = getReplayPinholeRecord({width: 64, height: 64});
  expect([...pinhole]).toEqual([64, 64, 31.5, 31.5]);
  const worldPoint = transformPosePoint(
    getReplayCameraToWorld(2),
    unprojectPinhole([31.5, 31.5], 2, pinhole)
  );
  expect(worldPoint).toEqual([1 / 32, 0, 2]);
  expect([...getReplayMaskBox(renderReplayMask(0))]).toEqual([15.5, 15.5, 63.5, 44.5]);
});

it.each([
  [4, [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]],
  [
    2,
    [
      0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48,
      50, 52, 54, 56, 58, 60, 62
    ]
  ]
] as const)('admits each intended depth publication at 30 Hz with setting %s', (setting, depthFrames) => {
  const admit = createProductionReplayScheduler(setting);
  const frames = createReplaySchedule(64, 4).map(frame => admit(frame, () => {}));
  const expectedDepth = new Set<number>(depthFrames);
  const reprojectionFrames = Array.from({length: 64}, (_, frame) => frame).filter(
    frame => !expectedDepth.has(frame)
  );
  expect(
    frames.filter(frame => frame.stages.includes('depth')).map(frame => frame.step.frameIndex)
  ).toEqual(depthFrames);
  expect(
    frames
      .filter(frame => frame.stages.includes('depthReprojection'))
      .map(frame => frame.step.frameIndex)
  ).toEqual(reprojectionFrames);
  let source = 0;
  for (const [frameIndex, {step, admissions}] of frames.entries()) {
    if (expectedDepth.has(frameIndex)) source = frameIndex;
    expect(step).toMatchObject({
      depthSourceFrame: source,
      depthAge: frameIndex - source
    });
    const writer = expectedDepth.has(frameIndex) ? 'depth' : 'depthReprojection';
    expect(admissions.outputs[writer]).toMatchObject({
      submittedFrameId: frameIndex,
      sourceFrameId: source
    });
  }
});

it('records the mask publication separately from its detection source', () => {
  const admit = createProductionReplayScheduler();
  const results = createReplaySchedule(8, 4).map(frame => admit(frame, () => {}));
  for (const [frameIndex, sourceFrameId, ageFrames] of [
    [1, 0, 1],
    [2, 0, 2],
    [7, 6, 1]
  ]) {
    const result = results[frameIndex];
    expect(result.admissions.outputs['maskPropagation']).toMatchObject({
      submittedFrameId: frameIndex,
      sourceFrameId,
      ageFrames,
      sourceTimestampMicroseconds: sourceFrameId === 0 ? 0 : 200_000
    });
  }
});

it('retains the exact source clock near the safe integer boundary', () => {
  const admit = createProductionReplayScheduler();
  const [frame] = createReplaySchedule(1, 4);
  const timestampMicroseconds = 9_007_199_254_740_892;
  const {admissions} = admit({...frame, timestampMicroseconds}, () => {});
  expect(admissions.outputs['depth']).toMatchObject({
    submittedTimestampMicroseconds: timestampMicroseconds,
    sourceTimestampMicroseconds: timestampMicroseconds
  });
});

it('distinguishes a strictly sub-half projected coordinate from a tie', () => {
  const axialDepth = 1 + 2 ** -23;
  const result = reprojectDepthOnCPU(3, 1, -(1.5 + 2 ** -22), [0, 0, axialDepth], [0, 0, 1]);
  expect([...result.validity]).toEqual([1, 0, 0]);
  expect(result.depth[0]).toBe(axialDepth);
});

it('uses inclusive production depth bounds and publishes NaN for every hole', () => {
  const minimum = 2 ** -32;
  const maximum = 2 ** 32;
  const result = reprojectDepthOnCPU(
    10,
    1,
    0,
    [minimum, minimum - 2 ** -56, maximum, maximum + 2 ** 9, 2 ** 33, 3, NaN, Infinity, -1, 0],
    [1, 1, 1, 1, 1, 0, 1, 1, 1, 1]
  );
  expect([...result.validity]).toEqual([1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
  expect([...result.depth]).toEqual([minimum, NaN, maximum, NaN, NaN, NaN, NaN, NaN, NaN, NaN]);
  expect([...reprojectDepthOnCPU(1, 1, Infinity, [1], [1]).depth]).toEqual([NaN]);
});

it.each([
  [6.25, true],
  [9, false]
] as const)('admits the higher-load replay under delayed device-like costs (depth %s ms)', (depthCost, refresh) => {
  const admit = createProductionReplayScheduler(2);
  const schedule = createReplaySchedule(4, 4);
  // The benchmark does not feed measured times back into admission. Exercise that
  // input here with asymmetric synthetic samples and the same 16 ms allowance.
  const flows = ['opticalFlow', 'maskPropagation', 'depthReprojection'] as const;
  const firstTimings = [
    {stageId: 'preprocessing', gpuTimeMilliseconds: 1.25},
    {stageId: 'depth', gpuTimeMilliseconds: depthCost},
    {stageId: 'unprojection', gpuTimeMilliseconds: 1.25},
    {stageId: 'fusion', gpuTimeMilliseconds: 2.25}
  ].map(timing => ({
    ...timing,
    submittedFrameId: 0,
    resolutionIndex: 0,
    source: 'gpu' as const
  }));
  const laterTimings = flows.map((stageId, index) => ({
    stageId,
    gpuTimeMilliseconds: [2.5, 1, 1.5][index],
    submittedFrameId: 1,
    resolutionIndex: 0,
    source: 'gpu' as const
  }));
  const expectedStages = [
    ['preprocessing', 'depth', 'unprojection', 'fusion'],
    [
      'preprocessing',
      'opticalFlow',
      'maskPropagation',
      'depthReprojection',
      'unprojection',
      'fusion'
    ],
    ['preprocessing', 'depth', 'opticalFlow', 'maskPropagation', 'unprojection', 'fusion'],
    [
      'preprocessing',
      'opticalFlow',
      'maskPropagation',
      'depthReprojection',
      'unprojection',
      'fusion'
    ]
  ];
  const expectedStatuses = [
    [
      'submitted',
      'submitted',
      'skipped',
      'dependency-unavailable',
      'skipped',
      'submitted',
      'submitted'
    ],
    ['submitted', 'not-due', 'submitted', 'submitted', 'submitted', 'submitted', 'submitted'],
    ['submitted', 'submitted', 'submitted', 'submitted', 'skipped', 'submitted', 'submitted'],
    ['submitted', 'not-due', 'submitted', 'submitted', 'submitted', 'submitted', 'submitted']
  ];
  const statusOrder = [
    'preprocessing',
    'depth',
    'opticalFlow',
    'maskPropagation',
    'depthReprojection',
    'unprojection',
    'fusion'
  ];
  for (const [index, frame] of schedule.entries()) {
    const {stages, admissions} = admit(
      frame,
      () => {},
      [undefined, firstTimings, laterTimings][index]
    );
    const takesDepth = refresh && index === 2;
    expect(stages).toEqual(!refresh && index === 2 ? expectedStages[3] : expectedStages[index]);
    const statuses =
      !refresh && index >= 2
        ? ['submitted', 'budget', 'submitted', 'submitted', 'submitted', 'submitted', 'submitted']
        : expectedStatuses[index];
    expect(statusOrder.map(stage => admissions.status[stage])).toEqual(statuses);
    // Required stages cost 8.25 ms. A 6.25 ms inference fits without reserving
    // reprojection. A 9 ms inference is genuinely over budget.
    expect(admissions.estimatedGPUTimeMilliseconds).toBe(
      index === 0 ? 4 : index === 1 ? 7.75 : takesDepth ? 14.5 : 9.75
    );
    expect(admissions.outputs['fusion']?.sourceFrameId).toBe(refresh && index >= 2 ? 2 : 0);
  }
});

it('traces the production float32 false tie separately from the geometric boundary', () => {
  const axialDepth = 2 - 2 ** -23;
  const exact = 4 - 1 / axialDepth;
  // fx=64, cx=2, source column 4, translation=-1/64. Both shader comparisons
  // round to the same numerator even if the ray multiply-and-add is fused.
  const roundedNumerator = Math.fround(2 * axialDepth - 1);
  const roundedHalfBoundary = Math.fround(1.5 * axialDepth);
  expect(exact).toBeLessThan(3.5);
  expect(roundedNumerator).toBe(roundedHalfBoundary);
  // The current shader subtracts a separately rounded ray term from the
  // already rounded boundary product. The subtraction is exact, but its
  // operands have already discarded the sign of the geometric residual.
  const roundedRayTerm = Math.fround(2 * axialDepth);
  const roundedBoundaryResidual = Math.fround(roundedHalfBoundary - roundedRayTerm);
  expect(roundedRayTerm).toBe(4 - 2 ** -22);
  expect(roundedHalfBoundary).toBe(3 - 2 ** -22);
  expect(roundedBoundaryResidual).toBe(-1);
  expect(-1 >= roundedBoundaryResidual).toBe(true);

  // Subtract in ray space before depth multiplication; the correctly fused
  // residual has a negative sign for this sample and is zero at the exact tie.
  expect(Math.fround((2 - 1.5) * axialDepth - 1)).toBe(-(2 ** -24));
  expect(Math.fround((2 - 1.5) * 2 - 1)).toBe(0);
  // The exact residual (Z / 2 - 1) expressed in units of 2^-24 is an
  // integer for these neighboring float32 depths. Exact ties round upward.
  for (const [depth, residualUnits, column] of [
    [axialDepth, -1, 3],
    [2, 0, 4],
    [2 + 2 ** -22, 2, 4]
  ] as const) {
    expect(depth * 2 ** 23 - 2 ** 24).toBe(residualUnits);
    expect(reprojectDepthOnCPU(5, 1, -1, [0, 0, 0, 0, depth], [0, 0, 0, 0, 1]).validity).toEqual(
      Uint32Array.from({length: 5}, (_, index) => Number(index === column))
    );
  }
});

it('matches a brute-force nearest-depth search across 24 seeded non-square frames', () => {
  for (const frame of getSeededReplayDepthCases()) {
    const expected = getReplayDepthByBruteForce(frame);
    const {depth, validity} = reprojectDepthOnCPU(
      frame.width,
      frame.height,
      -frame.advance,
      frame.depth,
      frame.validity
    );
    // Pure X translation leaves axial depth unchanged. The oracle selects an encoded
    // input word, so no numerical tolerance is needed for depth or discrete validity.
    expect([...depth]).toEqual(expected.depths);
    expect([...validity]).toEqual(expected.usable);
  }
});

it('keeps detection provenance through a dropped refresh and restarts it after a seek', () => {
  const admit = createProductionReplayScheduler();
  const schedule = createReplaySchedule(10, 4);
  const first = admit(schedule[0], () => {});
  const afterDrop = admit(schedule[7], () => {});
  expect(afterDrop.step).toMatchObject({maskSourceFrame: 0, maskAge: 7});
  expect(afterDrop.admissions.outputs['maskPropagation']).toMatchObject({
    submittedFrameId: 7,
    sourceFrameId: 0,
    ageFrames: 7,
    ageMicroseconds: 233_333
  });
  const replay = admit(schedule[0], () => {});
  expect(replay.stages).toEqual(first.stages);
  expect(replay.admissions.outputs).toEqual(first.admissions.outputs);
  expect(admit(schedule[1], () => {}).admissions.outputs['maskPropagation']).toMatchObject({
    submittedFrameId: 1,
    sourceFrameId: 0,
    ageFrames: 1,
    ageMicroseconds: 33_333
  });
});

it('copies both fresh bands and retains the inference cache across a reprojection', () => {
  const current = {
    depth: {id: 'current-depth', byteLength: 28},
    validity: {id: 'current-validity', byteLength: 44}
  } as {
    depth: Buffer;
    validity: Buffer;
  };
  const inferred = {
    depth: {id: 'inferred-depth', byteLength: 28},
    validity: {id: 'inferred-validity', byteLength: 44}
  } as {
    depth: Buffer;
    validity: Buffer;
  };
  const copyBufferToBuffer = vi.fn();
  const encoder = {copyBufferToBuffer} as unknown as CommandEncoder;
  const [fresh, propagated] = createReplaySchedule(2, 4);
  retainInferredReplayDepth(encoder, fresh, current, inferred);
  retainInferredReplayDepth(encoder, propagated, current, inferred);
  expect(copyBufferToBuffer.mock.calls).toEqual([
    [{sourceBuffer: current.depth, destinationBuffer: inferred.depth, size: 28}],
    [{sourceBuffer: current.validity, destinationBuffer: inferred.validity, size: 44}]
  ]);
});

it('handles empty grids and a translated sample beyond the short replay cadence', () => {
  const empty = reprojectDepthOnCPU(0, 1, 0, [], []);
  expect(empty.depth).toHaveLength(0);
  expect(empty.validity).toHaveLength(0);
  const result = reprojectDepthOnCPU(
    8,
    1,
    -6,
    [0, 0, 0, 0, 0, 0, 0, 1.5],
    [0, 0, 0, 0, 0, 0, 0, 1]
  );
  // Moving six nominal pixels at Z=1.5 shifts the encoded sample four columns.
  expect([...result.validity]).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
  expect([...result.depth]).toEqual([NaN, NaN, NaN, 1.5, NaN, NaN, NaN, NaN]);
});

it.each([
  7.75, 9
])('reserves a single depth writer over 64 frames at %s ms inference cost', depthCost => {
  const admit = createProductionReplayScheduler(2);
  const firstTimings = [
    ['preprocessing', 1.25],
    ['depth', depthCost],
    ['unprojection', 1.25],
    ['fusion', 2.25]
  ] as const;
  const secondTimings = [
    ['opticalFlow', 2.5],
    ['maskPropagation', 1],
    ['depthReprojection', 1.5]
  ] as const;
  const depthFrames: number[] = [];
  const reprojectionFrames: number[] = [];
  const expectInference = depthCost === 7.75;
  for (const frame of createReplaySchedule(64, 4)) {
    const index = frame.frameIndex;
    const samples = index === 1 ? firstTimings : index === 2 ? secondTimings : [];
    const result = admit(
      frame,
      () => {},
      samples.map(([stageId, gpuTimeMilliseconds]) => ({
        stageId,
        gpuTimeMilliseconds,
        submittedFrameId: index - 1,
        resolutionIndex: 0
      }))
    );
    if (result.stages.includes('depth')) depthFrames.push(index);
    if (result.stages.includes('depthReprojection')) reprojectionFrames.push(index);
    const infer = index === 0 || (expectInference && index % 2 === 0);
    const sourceFrameId = expectInference ? index - (index % 2) : 0;
    const charge =
      index === 0 ? 4 : index === 1 ? 7.75 : (infer ? 16 : 9.75) - Number(index % 6 === 0);
    expect(result.admissions.estimatedGPUTimeMilliseconds, `frame ${index}`).toBe(charge);
    expect(result.admissions.outputs['fusion']).toMatchObject({
      sourceFrameId,
      ageFrames: index - sourceFrameId
    });
  }
  expect(depthFrames).toEqual(
    expectInference ? Array.from({length: 32}, (_, index) => 2 * index) : [0]
  );
  expect(reprojectionFrames).toEqual(
    expectInference
      ? Array.from({length: 32}, (_, index) => 2 * index + 1)
      : Array.from({length: 63}, (_, index) => index + 1)
  );
});

it('seeds flow after a nonzero seek and withholds mask provenance until a fresh detection', () => {
  const admit = createProductionReplayScheduler();
  const frames = createReplaySchedule(9, 4);
  for (const index of [0, 1, 8]) admit(frames[index], () => {});
  const seek = admit(frames[3], () => {});
  expect(seek.stages).toEqual(['preprocessing', 'depth', 'unprojection', 'fusion']);
  expect(seek.admissions.outputs['opticalFlow']).toBeUndefined();
  expect(seek.admissions.outputs['maskPropagation']).toBeUndefined();
  expect(seek.step).toMatchObject({estimateFlow: false, maskSourceFrame: null, maskAge: null});
  for (const index of [4, 5]) {
    const result = admit(frames[index], () => {});
    expect(result.admissions.outputs['opticalFlow']?.submittedFrameId).toBe(index);
    expect(result.admissions.outputs['maskPropagation']).toBeUndefined();
    expect(result.step).toMatchObject({maskSourceFrame: null, maskAge: null});
  }
  expect(admit(frames[6], () => {}).step).toMatchObject({maskSourceFrame: 6, maskAge: 0});
  expect(admit(frames[7], () => {}).admissions.outputs['maskPropagation']).toMatchObject({
    sourceFrameId: 6,
    ageFrames: 1
  });
});

it('does not copy stale propagation output over a newly refreshed detection when admission skips', () => {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {
    maxBindingsPerBindGroup: 1000,
    maxBindGroups: 4,
    maxBufferSize: 268435456
  });
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue({
    destroy() {},
    stats: {
      nodeOrder: [],
      physicalTransientBytes: 0,
      physicalTransientTextureBytes: 0,
      physicalTransientResourceBytes: 0
    }
  } as unknown as ReturnType<GPUCommandGraph['compile']>);
  try {
    const pipeline = createReplayPipeline(device);
    try {
      const admit = createProductionReplayScheduler();
      const copyBufferToBuffer = vi.fn<CommandEncoder['copyBufferToBuffer']>();
      const encoder = {copyBufferToBuffer} as unknown as CommandEncoder;
      for (const frame of createReplaySchedule(9, 4)) {
        const index = frame.frameIndex;
        const {step, stages, admissions} = admit(
          frame,
          () => {},
          index === 7 || index === 8
            ? [
                {
                  stageId: 'maskPropagation',
                  submittedFrameId: index === 7 ? 4 : 5,
                  resolutionIndex: 0,
                  gpuTimeMilliseconds: index === 7 ? 17 : 1
                }
              ]
            : undefined
        );
        copyBufferToBuffer.mockClear();
        pipeline.endFrame(encoder, step, stages);
        if (index === 7) {
          expect(admissions.status['maskPropagation']).toBe('budget');
          expect(
            copyBufferToBuffer.mock.calls.filter(
              ([copy]) => copy.destinationBuffer === pipeline.objectAge
            )
          ).toEqual([]);
        }
        if (index === 8) {
          expect(admissions.outputs['maskPropagation']).toMatchObject({
            sourceFrameId: 6,
            ageFrames: 2
          });
          expect(
            copyBufferToBuffer.mock.calls.filter(
              ([copy]) => copy.destinationBuffer === pipeline.objectAge
            )
          ).toHaveLength(1);
        }
      }
    } finally {
      pipeline.destroy();
    }
  } finally {
    compile.mockRestore();
    device.destroy();
  }
});

it.each([
  [14, 3, 1, 8],
  [13.5, 4, 1.25, 9.25],
  [14.5, 2.5, 0.75, 7.25]
])('runs the complete reprojection route when depth costs %s ms', (depthCost, unprojectionCost, reprojectionCost, expectedCharge) => {
  const admit = createProductionReplayScheduler(2);
  const schedule = createReplaySchedule(6, 2);
  admit(schedule[0], () => {});
  admit(schedule[1], () => {});
  const timings = [
    {stageId: 'depth', gpuTimeMilliseconds: depthCost, submittedFrameId: 0, resolutionIndex: 0},
    {
      stageId: 'unprojection',
      gpuTimeMilliseconds: unprojectionCost,
      submittedFrameId: 1,
      resolutionIndex: 0
    },
    {
      stageId: 'depthReprojection',
      gpuTimeMilliseconds: reprojectionCost,
      submittedFrameId: 1,
      resolutionIndex: 0
    }
  ];
  for (const frame of schedule.slice(2)) {
    const result = admit(frame, () => {}, frame.frameIndex === 2 ? timings : undefined);
    expect(result.stages).toEqual([
      'preprocessing',
      'opticalFlow',
      'maskPropagation',
      'depthReprojection',
      'unprojection',
      'fusion'
    ]);
    // Preprocessing, optical flow, mask propagation, and fusion each cost 1 ms.
    expect(result.admissions.estimatedGPUTimeMilliseconds).toBe(expectedCharge);
    expect(result.admissions.outputs['fusion']).toMatchObject({
      submittedFrameId: frame.frameIndex,
      sourceFrameId: 0,
      ageFrames: frame.frameIndex
    });
  }
});
