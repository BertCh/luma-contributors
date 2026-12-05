// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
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
  expect([...result.depth]).toEqual([0, 1, 0, 4, 0, 0, 0, 0]);
  expect([...result.validity]).toEqual([0, 1, 0, 1, 0, 0, 0, 0]);
});

it('reprojects from the inference frame and rounds each side of a half-pixel boundary', () => {
  const schedule = createReplaySchedule(3, 4);
  expect(schedule.slice(1).map(getReplayFocalTranslation)).toEqual([-1, -2]);
  const depth = [0, 0, 0, 2];
  const validity = [0, 0, 0, 1];
  expect([...reprojectDepthOnCPU(4, 1, -1, depth, validity).depth]).toEqual([0, 0, 0, 2]);
  expect([...reprojectDepthOnCPU(4, 1, -2, depth, validity).depth]).toEqual([0, 0, 2, 0]);

  const nearer = 2 - 2 ** -23;
  const farther = 2 + 2 ** -22;
  expect([...reprojectDepthOnCPU(4, 1, -1, [0, 0, 0, nearer], validity).depth]).toEqual([
    0,
    0,
    nearer,
    0
  ]);
  expect([...reprojectDepthOnCPU(4, 1, -1, [0, 0, 0, farther], validity).depth]).toEqual([
    0,
    0,
    0,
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
  expect(evidence).toEqual({coveredMaskPixels: 2, finiteValidPoints: 3, maximumVoxelWeight: 2});
  expect(() => requireReplayOutputEvidence('fixture', {...evidence, coveredMaskPixels: 0})).toThrow(
    'propagated mask has no covered pixels'
  );
  expect(() => requireReplayOutputEvidence('fixture', {...evidence, finiteValidPoints: 0})).toThrow(
    'unprojection has no finite valid points'
  );
  expect(() =>
    requireReplayOutputEvidence('fixture', {...evidence, maximumVoxelWeight: 1})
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
  const timestamps = [0, 130_000, 160_000, 190_000];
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
