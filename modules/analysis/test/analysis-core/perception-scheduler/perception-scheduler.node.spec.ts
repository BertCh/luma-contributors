// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  PerceptionScheduler,
  type PerceptionSchedulerProps,
  type PerceptionStage,
  type PerceptionTiming
} from '../../../src/analysis-core/perception-scheduler/index';
import {
  REPLAY_FRAMES,
  REPLAY_ORACLE,
  REPLAY_ORDER,
  REPLAY_SCHEDULER
} from './perception-replay-oracle';

const STAGE: PerceptionStage = {
  id: 'depth',
  outputSlot: 'depth-result',
  targetRate: 10,
  resolutions: [
    {width: 2, height: 1, estimatedGPUTimeMilliseconds: 2},
    {width: 4, height: 1, estimatedGPUTimeMilliseconds: 6}
  ]
};
const ACCEPT = () => true;

it('refuses invalid construction budgets, IDs, cadence, shapes and dependency graphs', () => {
  const second = {...STAGE, id: 'second', outputSlot: 'second-output'};
  const resolution = STAGE.resolutions[0];
  const cases: [Partial<PerceptionSchedulerProps>, string][] = [
    [{gpuTimeBudgetMilliseconds: NaN}, 'gpuTimeBudgetMilliseconds must be finite and non-negative'],
    [{gpuTimeBudgetMilliseconds: -1}, 'gpuTimeBudgetMilliseconds must be finite and non-negative'],
    [
      {gpuTimeBudgetMilliseconds: 9_007_199_255},
      'gpuTimeBudgetMilliseconds must be finite and non-negative, at most 9007199254'
    ],
    [{stages: undefined as never}, 'stages must be an array of 1 to 64 stages'],
    [{stages: []}, 'stages.length must be an integer in [1, 64]'],
    [
      {stages: Array.from({length: 65}, () => STAGE)},
      'stages.length must be an integer in [1, 64]'
    ],
    [{stages: [null as never]}, 'stages[0] must describe a stage'],
    [{stages: [{...STAGE, id: ''}]}, 'stages[0].id must be a unique non-empty stage ID'],
    [
      {stages: [STAGE, {...second, id: STAGE.id}]},
      'stages[1].id must be a unique non-empty stage ID'
    ],
    [
      {stages: [STAGE, {...second, outputSlot: STAGE.outputSlot}]},
      'stages[1].outputSlot must be a unique non-empty output slot'
    ],
    [{stages: [{...STAGE, targetRate: Infinity}]}, 'stages[0].targetRate must be'],
    [{stages: [{...STAGE, targetRate: 0}]}, 'stages[0].targetRate must be'],
    [{stages: [{...STAGE, targetRate: Number.MIN_VALUE}]}, 'stages[0].targetRate must be'],
    [
      {stages: [{...STAGE, resolutions: undefined as never}]},
      'stages[0].resolutions must be an array of 1 to 8 resolutions'
    ],
    [
      {stages: [{...STAGE, resolutions: []}]},
      'stages[0].resolutions.length must be an integer in [1, 8]'
    ],
    [
      {stages: [{...STAGE, resolutions: Array.from({length: 9}, () => resolution)}]},
      'stages[0].resolutions.length must be an integer in [1, 8]'
    ],
    [
      {stages: [{...STAGE, resolutions: [{...resolution, width: 0}]}]},
      'stages[0].resolutions[0].width must be an integer'
    ],
    [
      {stages: [{...STAGE, resolutions: [{...resolution, height: 1.5}]}]},
      'stages[0].resolutions[0].height must be an integer'
    ],
    [
      {stages: [{...STAGE, resolutions: [{...resolution, estimatedGPUTimeMilliseconds: 0}]}]},
      'stages[0].resolutions[0].estimatedGPUTimeMilliseconds must be positive and finite'
    ],
    [
      {stages: [{...STAGE, resolutions: [resolution, resolution]}]},
      'stages[0].resolutions must increase in size'
    ],
    [{stages: [{...STAGE, dependencies: {} as never}]}, 'stages[0].dependencies must be an array'],
    [
      {stages: [{...STAGE, dependencies: [{stageId: 'other'}]}]},
      'stages[0].dependencies.length must be an integer in [0, 0]'
    ],
    [
      {stages: [{...STAGE, dependencies: [{stageId: STAGE.id}]}, second]},
      'stages[0].dependencies[0].stageId must name a unique other stage'
    ],
    [
      {stages: [{...STAGE, dependencies: [{stageId: 'missing'}]}, second]},
      'stages.dependencies must name declared stages'
    ],
    [
      {
        stages: [
          {...STAGE, dependencies: [{stageId: second.id, freshness: 'old' as 'cached'}]},
          second
        ]
      },
      "stages[0].dependencies[0].freshness must be 'cached' or 'current-frame'"
    ],
    [
      {stages: [{...STAGE, sourceFrameDependency: second.id}, second]},
      'stages[0].sourceFrameDependency must name a declared dependency'
    ],
    [
      {
        stages: [
          {...STAGE, dependencies: [{stageId: second.id}]},
          {...second, dependencies: [{stageId: STAGE.id}]}
        ]
      },
      'stages.dependencies must be acyclic'
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(
      () =>
        new PerceptionScheduler({
          id: 'replay-policy',
          gpuTimeBudgetMilliseconds: 8,
          stages: [STAGE],
          ...overrides
        })
    ).toThrow(`replay-policy ${message}`);
  }
});

it('replays a multi-rate clock and ages cached results across dropped and busy frames', () => {
  const replay = () => {
    const scheduler = new PerceptionScheduler(REPLAY_SCHEDULER);
    return REPLAY_FRAMES.map(frame => scheduler.runFrame(frame, ACCEPT));
  };
  const frames = replay();
  expect(frames).toEqual(replay());
  expect(frames.map(frame => frame.estimatedGPUTimeMilliseconds)).toEqual([5.5, 4, 3.5, 5, 0, 4]);
  for (const [index, result] of frames.entries()) {
    const expected = REPLAY_ORACLE[index];
    expect(result.submissions.map(run => run.stageId)).toEqual(expected.submissions);
    expect(
      REPLAY_ORDER.map(stageId => result.outputs.get(`${stageId}-output`)?.sourceFrameId)
    ).toEqual(expected.sourceFrames);
    expect(result.estimatedGPUTimeMilliseconds).toBeLessThanOrEqual(8);
  }
  expect(frames[1].submissions[1].dependencies[0]).toMatchObject({
    stageId: 'depth',
    sourceFrameId: 10,
    ageFrames: 1,
    ageMilliseconds: 100
  });
  expect(frames[2].outputs.get('mask-output')).toMatchObject({ageFrames: 3, ageMilliseconds: 200});
  expect(frames[3].submissions[2].dependencies[0]).toMatchObject({sourceFrameId: 14, ageFrames: 0});
  expect(frames[4].status.get('language')).toBe('queue-busy');
  expect(frames[5].submissions[1].dependencies[0]).toMatchObject({
    sourceFrameId: 14,
    ageFrames: 2,
    ageMilliseconds: 110
  });
  expect(frames[5].outputs.get('language-output')).toMatchObject({
    submittedFrameId: 16,
    submittedTimestampMicroseconds: 430_000,
    sourceFrameId: 14,
    sourceTimestampMicroseconds: 320_000,
    ageFrames: 2,
    ageMicroseconds: 110_000,
    ageMilliseconds: 110
  });
});

it('uses motion, interaction and timing feedback to select resolution at the declared cadence', () => {
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 8, stages: [STAGE]});
  const run = (frameId: number, timeMilliseconds: number, timings?: PerceptionTiming[]) =>
    scheduler.runFrame({frameId, timeMilliseconds, timings}, ACCEPT);

  expect(run(0, 0).submissions[0].resolution.width).toBe(4);
  expect(run(1, 90).submissions).toHaveLength(0);
  const moving = scheduler.runFrame(
    {frameId: 2, timeMilliseconds: 100, motionMagnitude: 1},
    ACCEPT
  );
  expect(moving.ratesHz.get('depth')).toBe(10);
  expect(moving.submissions[0].resolution.width).toBe(2);
  const interacting = scheduler.runFrame(
    {frameId: 3, timeMilliseconds: 200, interacting: true},
    ACCEPT
  );
  expect(interacting.submissions[0].resolution.width).toBe(2);

  const highTiming = {stageId: 'depth', submittedFrameId: 0, resolutionIndex: 1};
  const timestampWins = run(4, 400, [
    {...highTiming, gpuTimeMilliseconds: 9},
    {...highTiming, gpuTimeMilliseconds: 5, source: 'gpu'}
  ]);
  expect(timestampWins.submissions[0]).toMatchObject({
    resolutionIndex: 1,
    estimatedGPUTimeMilliseconds: 5
  });
  const callerFallback = run(5, 600, [
    {...highTiming, submittedFrameId: 4, gpuTimeMilliseconds: 12},
    {...highTiming, gpuTimeMilliseconds: 1, source: 'gpu'},
    {...highTiming, submittedFrameId: 5, gpuTimeMilliseconds: 1},
    {...highTiming, submittedFrameId: 4, gpuTimeMilliseconds: 0, source: 'gpu'}
  ]);
  expect(callerFallback.submissions[0].resolutionIndex).toBe(0);
  expect(callerFallback.estimatedGPUTimeMilliseconds).toBe(2);
});

it('runs a quiet 10 Hz stage 30 times in three seconds when the frame budget admits it', () => {
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 8,
    stages: [
      {...STAGE, resolutions: [STAGE.resolutions[1]]},
      {
        ...STAGE,
        id: 'preprocessing',
        outputSlot: 'preprocessed',
        targetRate: 'every-frame',
        resolutions: [STAGE.resolutions[0]]
      }
    ]
  });
  const submittedFrames: number[] = [];
  for (let frameId = 0; frameId < 60; frameId++) {
    const result = scheduler.runFrame({frameId, timestampMicroseconds: frameId * 50_000}, ACCEPT);
    expect(result.ratesHz.get('depth')).toBe(10);
    if (result.status.get('depth') === 'submitted') submittedFrames.push(frameId);
  }
  expect(submittedFrames).toEqual(Array.from({length: 30}, (_, index) => 2 * index));
});

it('starts a new epoch when media time seeks backward while frame IDs keep rising', () => {
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 8, stages: [STAGE]});
  scheduler.runFrame({frameId: 20, timestampMicroseconds: 60_000_000}, ACCEPT);
  const restarted = scheduler.runFrame(
    {
      frameId: 21,
      timestampMicroseconds: -20_000,
      timings: [
        {stageId: 'depth', resolutionIndex: 1, submittedFrameId: 20, gpuTimeMilliseconds: 20}
      ]
    },
    ACCEPT
  );
  expect(restarted.clockStatus).toBe('reset');
  expect(restarted.clockEpoch).toBe(1);
  expect(restarted.submissions[0]).toMatchObject({clockEpoch: 1, resolutionIndex: 1});
  expect(restarted.outputs.get('depth-result')).toMatchObject({
    sourceFrameId: 21,
    sourceTimestampMicroseconds: -20_000,
    ageFrames: 0,
    ageMicroseconds: 0
  });
  const early = scheduler.runFrame({frameId: 25, timestampMicroseconds: 79_999}, ACCEPT);
  expect(early.status.get('depth')).toBe('not-due');
  expect(early.outputs.get('depth-result')).toMatchObject({ageFrames: 4, ageMicroseconds: 99_999});
  const due = scheduler.runFrame(
    {
      frameId: 26,
      timestampMicroseconds: 80_000,
      timings: [
        {
          stageId: 'depth',
          resolutionIndex: 1,
          submittedFrameId: 20,
          clockEpoch: 0,
          gpuTimeMilliseconds: 20
        }
      ]
    },
    ACCEPT
  );
  expect(due.submissions[0].resolutionIndex).toBe(1);
});

it('restarts periodic work after a nonfinite clock without publishing an invalid age', () => {
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 8, stages: [STAGE]});
  scheduler.runFrame({frameId: 0, timeMilliseconds: 0}, ACCEPT);
  const invalid = scheduler.runFrame({frameId: 1, timeMilliseconds: NaN}, () => {
    throw new Error('invalid clocks cannot submit');
  });
  expect(invalid.clockStatus).toBe('invalidInput');
  expect(invalid.status.get('depth')).toBe('invalidInput');
  expect(invalid.errors.size).toBe(0);
  expect(invalid.outputs.size).toBe(0);
  const resumed = scheduler.runFrame({frameId: 2, timestampMicroseconds: 1000}, ACCEPT);
  expect(resumed.submissions[0]).toMatchObject({clockEpoch: 1, sourceTimestampMicroseconds: 1000});
  expect(resumed.outputs.get('depth-result')).toMatchObject({ageFrames: 0, ageMicroseconds: 0});
});

it.each([
  9, 10
])('discards cached prerequisites when the frame ID falls or repeats (%s)', frameId => {
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 8,
    stages: [
      STAGE,
      {
        ...STAGE,
        id: 'consumer',
        outputSlot: 'consumer',
        targetRate: 'on-demand',
        dependencies: [{stageId: STAGE.id, freshness: 'current-frame'}]
      }
    ]
  });
  scheduler.runFrame({frameId: 10, timestampMicroseconds: 0}, ACCEPT);
  const attempts: string[] = [];
  const reset = scheduler.runFrame(
    {
      frameId,
      timestampMicroseconds: 1000,
      requestedStageIds: ['consumer']
    },
    run => {
      attempts.push(run.stageId);
      return false;
    }
  );
  expect(reset.clockStatus).toBe('reset');
  expect(attempts).toEqual(['depth']);
  expect(reset.status.get('consumer')).toBe('dependency-unavailable');
  expect(reset.outputs.size).toBe(0);
});

it('computes exact ages from frame indices and integer timestamps beyond the safe number range', () => {
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 8, stages: [STAGE]});
  const timestamp = 9_007_199_254_740_992n;
  scheduler.runFrame({frameId: 4, timestampMicroseconds: timestamp}, ACCEPT);
  const next = scheduler.runFrame({frameId: 7, timestampMicroseconds: timestamp + 1n}, ACCEPT);
  expect(next.outputs.get('depth-result')).toMatchObject({
    sourceTimestampMicroseconds: timestamp,
    ageMicroseconds: 1,
    ageFrames: 3
  });
});

it('admits whole prerequisite bundles and rotates overdue peers within the remaining budget', () => {
  const prerequisite = {...STAGE, targetRate: 'on-demand' as const};
  const consumer: PerceptionStage = {
    ...STAGE,
    id: 'consumer',
    outputSlot: 'consumer-result',
    targetRate: 'on-demand',
    dependencies: [{stageId: 'depth', freshness: 'current-frame'}]
  };
  const peers = ['first', 'second'].map(id => ({...STAGE, id, outputSlot: id}));
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 3,
    stages: [prerequisite, consumer, ...peers]
  });
  const first = scheduler.runFrame(
    {frameId: 0, timeMilliseconds: 0, requestedStageIds: ['consumer']},
    ACCEPT
  );
  expect(first.submissions.map(run => run.stageId)).toEqual(['first']);
  expect(first.outputs.has('depth-result')).toBe(false);
  expect(first.status.get('consumer')).toBe('budget');
  const second = scheduler.runFrame({frameId: 1, timeMilliseconds: 2000}, ACCEPT);
  expect(second.submissions.map(run => run.stageId)).toEqual(['second']);
  expect(second.status.get('consumer')).toBe('budget');
});

it('reserves the minimum for all admitted work before upgrading an input resolution', () => {
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 8,
    stages: [
      {
        ...STAGE,
        resolutions: [
          STAGE.resolutions[0],
          {...STAGE.resolutions[1], estimatedGPUTimeMilliseconds: 4}
        ]
      },
      {
        id: 'features',
        outputSlot: 'features',
        targetRate: 10,
        resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 6}]
      }
    ]
  });
  const result = scheduler.runFrame({frameId: 0, timeMilliseconds: 0}, ACCEPT);
  expect(result.submissions.map(run => [run.stageId, run.resolution.width])).toEqual([
    ['depth', 2],
    ['features', 1]
  ]);
  expect(result.estimatedGPUTimeMilliseconds).toBe(8);
});

it('reuses a skipped stage’s allowance for an independent stage on the same frame', () => {
  const firstStage: PerceptionStage = {
    ...STAGE,
    targetRate: 'every-frame',
    resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 4}]
  };
  const secondStage = {...firstStage, id: 'second', outputSlot: 'second'};
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 4,
    stages: [firstStage, secondStage]
  });
  for (const frameId of [0, 1]) {
    const attempts: string[] = [];
    const result = scheduler.runFrame({frameId, timeMilliseconds: frameId * 16}, run => {
      attempts.push(run.stageId);
      return run.stageId === secondStage.id;
    });
    expect(attempts).toEqual([firstStage.id, secondStage.id]);
    expect(result.status.get(firstStage.id)).toBe('skipped');
    expect(result.submissions.map(run => run.stageId)).toEqual([secondStage.id]);
    expect(result.estimatedGPUTimeMilliseconds).toBe(4);
  }
});

it.each([false, true])('admits exact decimal costs with reversed declaration order %s', reverse => {
  for (const [secondCost, expectedCount] of [
    [0.1, 2],
    [0.100001, 1]
  ]) {
    const stages: PerceptionStage[] = [0.4, secondCost].map((cost, index) => ({
      id: `stage-${index}`,
      outputSlot: `output-${index}`,
      targetRate: 'every-frame',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: cost}]
    }));
    const scheduler = new PerceptionScheduler({
      gpuTimeBudgetMilliseconds: 0.5,
      stages: reverse ? stages.reverse() : stages
    });
    const result = scheduler.runFrame({frameId: 0, timeMilliseconds: 0}, ACCEPT);
    expect(result.submissions).toHaveLength(expectedCount);
    expect(result.estimatedGPUTimeMilliseconds).toBe(
      expectedCount === 2 ? 0.5 : reverse ? secondCost : 0.4
    );
  }
});

it('keeps frame state consistent when a submission callback attempts re-entry', () => {
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 8, stages: [STAGE]});
  const frame = {frameId: 0, timeMilliseconds: 0};
  const result = scheduler.runFrame(frame, () => {
    scheduler.runFrame(frame, ACCEPT);
    return true;
  });
  expect(result.errors.get('depth')).toMatchObject({
    message: 'perception-scheduler runFrame must be called outside a submission callback'
  });
  expect(result.outputs.size).toBe(0);
  expect(scheduler.runFrame({frameId: 1, timeMilliseconds: 1}, ACCEPT).submissions).toHaveLength(1);
});

it('keeps a cached result when a prerequisite fails and retries a current-frame demand', () => {
  const base = {...STAGE, targetRate: 'every-frame' as const};
  const consumers: PerceptionStage[] = ['cached', 'current-frame'].map(freshness => ({
    ...STAGE,
    id: freshness,
    outputSlot: freshness,
    targetRate: 'on-demand',
    dependencies: [{stageId: base.id, freshness: freshness as 'cached' | 'current-frame'}]
  }));
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 10,
    stages: [...consumers, base]
  });
  scheduler.runFrame({frameId: 0, timeMilliseconds: 0}, ACCEPT);
  const failure = new Error('input binding failed');
  const result = scheduler.runFrame(
    {frameId: 1, timeMilliseconds: 100, requestedStageIds: ['cached', 'current-frame']},
    run => {
      if (run.stageId === base.id) throw failure;
      return true;
    }
  );
  expect(result.errors.get('depth')).toBe(failure);
  expect(result.status.get('depth')).toBe('failed');
  expect(result.status.get('current-frame')).toBe('dependency-unavailable');
  expect(result.submissions[0].dependencies[0].sourceFrameId).toBe(0);
  expect(result.outputs.get('depth-result')?.ageMilliseconds).toBe(100);
  const skipped = scheduler.runFrame(
    {frameId: 2, timeMilliseconds: 200},
    run => run.stageId === base.id
  );
  expect(skipped.status.get('current-frame')).toBe('skipped');
  const retried = scheduler.runFrame({frameId: 3, timeMilliseconds: 300}, ACCEPT);
  expect(retried.submissions.map(run => run.stageId)).toEqual(['depth', 'current-frame']);
});

it('snapshots nested construction inputs and can preserve a zero submission budget', () => {
  const resolution = {...STAGE.resolutions[0]};
  const stages = [{...STAGE, resolutions: [resolution]}];
  const props = {gpuTimeBudgetMilliseconds: 2, stages};
  const scheduler = new PerceptionScheduler(props);
  resolution.width = 123;
  resolution.estimatedGPUTimeMilliseconds = 200;
  stages[0].outputSlot = 'other';
  props.gpuTimeBudgetMilliseconds = 0;
  const first = scheduler.runFrame({frameId: 0, timeMilliseconds: 0}, ACCEPT);
  expect(first.outputs.get('depth-result')?.resolution.width).toBe(2);
  expect(first.estimatedGPUTimeMilliseconds).toBe(2);
  const suspended = new PerceptionScheduler(props).runFrame(
    {frameId: 0, timeMilliseconds: 0},
    () => {
      throw new Error('zero budget should not submit');
    }
  );
  expect(suspended.status.get('depth')).toBe('budget');
  expect(suspended.outputs.size).toBe(0);
  expect(suspended.estimatedGPUTimeMilliseconds).toBe(0);
});

it.each([
  false,
  true
])('refreshes a consumer across five empty reservations (skipper declared last: %s)', skipperLast => {
  const producer: PerceptionStage = {
    id: 'producer',
    outputSlot: 'producer',
    targetRate: 10,
    resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 2}]
  };
  const skipper: PerceptionStage = {
    ...producer,
    id: 'skipper',
    outputSlot: 'skipper',
    targetRate: 'every-frame'
  };
  const consumer: PerceptionStage = {
    id: 'consumer',
    outputSlot: 'consumer',
    targetRate: 'every-frame',
    resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}],
    dependencies: [{stageId: 'producer', freshness: 'cached'}],
    sourceFrameDependency: 'producer'
  };
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 3,
    stages: skipperLast ? [producer, consumer, skipper] : [producer, skipper, consumer]
  });
  for (const frameId of [0, 1, 2, 3, 4]) {
    const result = scheduler.runFrame(
      {frameId, timestampMicroseconds: 100_000 * frameId},
      run => run.stageId !== 'skipper'
    );
    expect(result.submissions.map(run => run.stageId)).toEqual(['producer', 'consumer']);
    expect(result.submissions[1].dependencies[0].submittedFrameId).toBe(frameId);
    expect(result.outputs.get('consumer')).toMatchObject({
      sourceFrameId: frameId,
      ageFrames: 0
    });
    expect(result.estimatedGPUTimeMilliseconds).toBe(3);
    expect(result.status.get('skipper')).toBe(skipperLast && frameId === 0 ? 'budget' : 'skipped');
  }
});

it('uses the cached producer when an independent stage spends the available budget', () => {
  const cheap = [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}];
  const producer: PerceptionStage = {
    id: 'producer',
    outputSlot: 'producer',
    targetRate: 10,
    resolutions: [{...cheap[0], estimatedGPUTimeMilliseconds: 2}]
  };
  const consumer: PerceptionStage = {
    id: 'consumer',
    outputSlot: 'consumer',
    targetRate: 'every-frame',
    resolutions: cheap,
    dependencies: [{stageId: 'producer'}],
    sourceFrameDependency: 'producer'
  };
  const skipper: PerceptionStage = {
    id: 'skipper',
    outputSlot: 'skipper',
    targetRate: 'every-frame',
    resolutions: producer.resolutions
  };
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 3,
    stages: [producer, consumer, skipper]
  });
  scheduler.runFrame({frameId: 0, timestampMicroseconds: 0}, ACCEPT);
  const second = scheduler.runFrame({frameId: 1, timestampMicroseconds: 100_000}, ACCEPT);
  expect(second.submissions.map(run => run.stageId)).toEqual(['skipper', 'consumer']);
  expect(second.outputs.get('consumer')).toMatchObject({sourceFrameId: 0, ageFrames: 1});
  expect(second.status.get('producer')).toBe('budget');
  expect(second.status.get('skipper')).toBe('submitted');
  expect(second.estimatedGPUTimeMilliseconds).toBe(3);
});

it('admits exactly the declared maximum configuration with the matching integer charge', () => {
  const stages: PerceptionStage[] = Array.from({length: 64}, (_, index) => ({
    id: `stage-${index}`,
    outputSlot: `slot-${index}`,
    targetRate: 'every-frame',
    resolutions: Array.from({length: 8}, (_, shape) => ({
      width: 1 + shape,
      height: 1,
      estimatedGPUTimeMilliseconds: 1 + shape
    }))
  }));
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds: 64, stages});
  const result = scheduler.runFrame({frameId: 0, timestampMicroseconds: 0}, ACCEPT);
  expect(result.submissions.map(run => [run.stageId, run.resolution.width])).toEqual(
    Array.from({length: 64}, (_, index) => [`stage-${index}`, 1])
  );
  expect([...result.status.values()]).toEqual(Array.from({length: 64}, () => 'submitted'));
  expect(result.estimatedGPUTimeMilliseconds).toBe(64);
});

it('reconsiders an alternate writer after a primary enqueues without publishing', () => {
  const producer: PerceptionStage = {
    id: 'primary',
    outputSlot: 'primary',
    targetRate: 10,
    resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 2}]
  };
  const fallback: PerceptionStage = {
    id: 'fallback',
    outputSlot: 'fallback',
    targetRate: 'every-frame',
    fallbackFor: 'primary',
    dependencies: [{stageId: 'primary', freshness: 'cached'}],
    sourceFrameDependency: 'primary',
    resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
  };
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 3,
    stages: [producer, fallback]
  });
  const first = scheduler.runFrame({frameId: 0, timestampMicroseconds: 0}, ACCEPT);
  expect(first.submissions.map(run => run.stageId)).toEqual(['primary']);
  expect(first.status.get('fallback')).toBe('skipped');
  const second = scheduler.runFrame({frameId: 1, timestampMicroseconds: 100_000}, run =>
    run.stageId === 'primary' ? {enqueued: true} : true
  );
  expect(second.submissions.map(run => run.stageId)).toEqual(['fallback']);
  expect(second.status.get('primary')).toBe('skipped');
  expect(second.outputs.get('fallback')).toMatchObject({submittedFrameId: 1, sourceFrameId: 0});
  expect(second.estimatedGPUTimeMilliseconds).toBe(3);
});

it('validates fallback declarations before scheduling work', () => {
  const primary: PerceptionStage = {...STAGE, id: 'primary', outputSlot: 'primary'};
  const fallback: PerceptionStage = {
    ...STAGE,
    id: 'fallback',
    outputSlot: 'fallback',
    fallbackFor: 'primary',
    dependencies: [{stageId: 'primary', freshness: 'cached'}]
  };
  const consumer: PerceptionStage = {
    ...STAGE,
    id: 'consumer',
    outputSlot: 'consumer',
    dependencies: [{stageId: 'fallback'}]
  };
  const make = (stages: PerceptionStage[]) =>
    new PerceptionScheduler({id: 'routes', gpuTimeBudgetMilliseconds: 4, stages});
  expect(() =>
    make([primary, {...fallback, dependencies: [{stageId: 'primary', freshness: 'current-frame'}]}])
  ).toThrow(
    'routes stage "fallback" fallbackFor must name a cached dependency with no other fallback'
  );
  expect(() => make([primary, fallback, {...fallback, id: 'other', outputSlot: 'other'}])).toThrow(
    'routes stage "other" fallbackFor must name a cached dependency with no other fallback'
  );
  expect(() => make([primary, fallback, consumer])).toThrow(
    'routes stage "fallback" fallbackFor is supported on stages without dependents'
  );
});

it.each([
  5, 5.5, 5.75
])('refreshes depth while a display reads an old mesh at a %s ms allowance', gpuTimeBudgetMilliseconds => {
  const stages: PerceptionStage[] = [
    {
      id: 'depth',
      outputSlot: 'depth',
      targetRate: 10,
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 2.5}]
    },
    {
      id: 'mesh',
      outputSlot: 'mesh',
      targetRate: 'on-demand',
      dependencies: [{stageId: 'depth', freshness: 'cached'}],
      sourceFrameDependency: 'depth',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
    },
    {
      id: 'display',
      outputSlot: 'display',
      targetRate: 'every-frame',
      dependencies: [{stageId: 'mesh', freshness: 'cached'}],
      sourceFrameDependency: 'mesh',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
    },
    {
      id: 'optional',
      outputSlot: 'optional',
      targetRate: 'every-frame',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 3.5}]
    }
  ];
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds, stages});
  const seed = scheduler.runFrame(
    {frameId: 0, timestampMicroseconds: 0, requestedStageIds: ['mesh']},
    run => run.stageId !== 'optional'
  );
  expect(seed.submissions.map(run => run.stageId)).toEqual(['depth', 'mesh', 'display']);
  expect(seed.estimatedGPUTimeMilliseconds).toBe(4.5);
  for (const frameId of [1, 2, 3, 4, 5]) {
    const result = scheduler.runFrame(
      {frameId, timestampMicroseconds: frameId * 110_000},
      run => run.stageId !== 'optional'
    );
    expect(result.submissions.map(run => run.stageId)).toEqual(['display', 'depth']);
    expect(result.outputs.get('mesh')).toMatchObject({submittedFrameId: 0, ageFrames: frameId});
    expect(result.outputs.get('depth')).toMatchObject({submittedFrameId: frameId, ageFrames: 0});
    expect(result.submissions[0].dependencies[0]).toMatchObject({
      stageId: 'mesh',
      submittedFrameId: 0
    });
    expect(result.status.get('optional')).toBe('skipped');
    expect(result.estimatedGPUTimeMilliseconds).toBe(3.5);
  }
});

it.each([
  8, 12, 16
])('reports an unavailable cold fallback at a %s ms allowance', gpuTimeBudgetMilliseconds => {
  const stages: PerceptionStage[] = [
    {
      id: 'depth',
      outputSlot: 'depth',
      targetRate: 10,
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 2}]
    },
    {
      id: 'warp',
      outputSlot: 'warp',
      targetRate: 'every-frame',
      fallbackFor: 'depth',
      dependencies: [{stageId: 'depth', freshness: 'cached'}],
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
    }
  ];
  const scheduler = new PerceptionScheduler({gpuTimeBudgetMilliseconds, stages});
  const attempt = vi.fn(() => false);
  const result = scheduler.runFrame({frameId: 0, timestampMicroseconds: 0}, attempt);
  expect(attempt).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({stageId: 'depth'}));
  expect(result.status.get('depth')).toBe('skipped');
  expect(result.status.get('warp')).toBe('dependency-unavailable');
  expect(result.outputs.size).toBe(0);
  expect(result.estimatedGPUTimeMilliseconds).toBe(0);
});
