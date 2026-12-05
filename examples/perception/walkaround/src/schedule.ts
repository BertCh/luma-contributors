// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  PerceptionScheduler,
  type PerceptionFrame,
  type PerceptionStageRun
} from '../../../../modules/analysis/src/analysis-core/perception-scheduler/index';
import {DEPTH_INTERVAL, IMAGE, REPLAY_RATE} from './scene';

export const STAGE_LABELS = {
  ingest: 'Frame tensor',
  flow: 'Optical flow',
  reproject: 'Depth propagation',
  depth: 'Fresh depth',
  scale: 'Scale consistency',
  odometry: 'Keyframe odometry',
  objects: 'Mask propagation',
  fusion: 'TSDF fusion',
  occupancy: 'Occupancy',
  route: 'Route',
  history: 'History'
};

export type StageName = keyof typeof STAGE_LABELS;
export const FRAME_BUNDLES = {
  observe: ['ingest', 'flow', 'reproject'],
  keyframe: ['depth', 'scale', 'odometry'],
  objects: ['objects'],
  mapping: ['fusion', 'occupancy'],
  route: ['route'],
  history: ['history']
} as const satisfies Record<string, readonly StageName[]>;

export type FrameBundle = keyof typeof FRAME_BUNDLES;

/** Source frames are separate clocks for image transport, retained depth, and filter state. */
export function getWalkaroundFrameGaps(
  current: number,
  history: {previous?: number; reference?: number; scale?: number}
) {
  if (history.previous !== undefined && current <= history.previous) {
    throw new Error('walkaround source sequence must increase between analyzed frames');
  }
  const gap = (source?: number) =>
    source === undefined ? 1 : Math.min(0xffffffff, current - source);
  return {
    transport: gap(history.previous),
    reprojection: gap(history.reference),
    scale: gap(history.scale)
  };
}

/** The planner describes actual queue order, including history only after all consumers. */
export function planFrame(options: {
  frameIndex: number;
  fresh?: boolean;
  routeRequested: boolean;
}): readonly StageName[] {
  const {frameIndex, routeRequested} = options;
  const fresh = options.fresh ?? frameIndex % DEPTH_INTERVAL === 0;
  return [
    ...(frameIndex === 0 ? (['ingest'] as const) : FRAME_BUNDLES.observe),
    ...(fresh ? FRAME_BUNDLES.keyframe : []),
    ...FRAME_BUNDLES.objects,
    ...(fresh ? FRAME_BUNDLES.mapping : []),
    ...(fresh || routeRequested ? FRAME_BUNDLES.route : []),
    ...FRAME_BUNDLES.history
  ];
}

/** One long model pass may occupy the queue, but the app never queues a second analysis frame. */
export const VIDEO_GPU_BUDGET_MS = 1000;
export const VIDEO_TIMESTAMP_FEATURES = ['timestamp-query'] as const;
const ROUTE_ESTIMATE_MILLISECONDS = 3;

export function createWalkaroundScheduler(video: boolean): PerceptionScheduler {
  const estimates: Record<FrameBundle, number> = {
    observe: 4,
    keyframe: video ? 30 : 3,
    objects: 3,
    mapping: 4,
    route: ROUTE_ESTIMATE_MILLISECONDS,
    history: 1
  };
  return new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: video ? VIDEO_GPU_BUDGET_MS : 29,
    stages: (Object.keys(FRAME_BUNDLES) as FrameBundle[]).map(id => ({
      id,
      outputSlot: id,
      targetRate:
        video && id === 'keyframe'
          ? 10
          : ['observe', 'objects', 'history'].includes(id) || (video && id === 'mapping')
            ? 'every-frame'
            : 'on-demand',
      dependencies:
        id === 'observe'
          ? []
          : [
              {
                stageId: id === 'keyframe' || id === 'objects' ? 'observe' : 'objects',
                freshness: 'current-frame'
              }
            ],
      resolutions: [
        {width: IMAGE.width, height: IMAGE.height, estimatedGPUTimeMilliseconds: estimates[id]}
      ]
    }))
  });
}

/** Live routing uses the budget remaining after perception and its map consumers. */
export function submitWalkaroundFrame(
  scheduler: PerceptionScheduler,
  frame: PerceptionFrame,
  live: boolean,
  plan: readonly StageName[],
  routeRequested: boolean,
  submit: (
    name: StageName,
    run: Pick<PerceptionStageRun, 'sourceFrameId' | 'submittedFrameId' | 'clockEpoch'>,
    fresh: boolean
  ) => void
) {
  const requestedStageIds = live
    ? []
    : (Object.keys(FRAME_BUNDLES) as FrameBundle[]).filter(bundle =>
        FRAME_BUNDLES[bundle].some(stage => plan.includes(stage))
      );
  let publishedFresh = false;
  let keyframeDeferred = false;
  let failed = false;
  const submitted: StageName[] = [];
  const runStage = (name: StageName, run: Parameters<typeof submit>[1]) => {
    submit(name, run, publishedFresh);
    if (name === 'occupancy') routeRequested = true;
    if (name === 'route') routeRequested = false;
    submitted.push(name);
  };
  const result = scheduler.runFrame({...frame, requestedStageIds}, run => {
    if (failed) return false;
    const bundle = run.stageId as FrameBundle;
    if (bundle === 'keyframe' && submitted.includes('objects')) {
      keyframeDeferred = true;
      return false;
    }
    if (bundle === 'mapping' && !publishedFresh) return false;
    if (bundle === 'route' && !routeRequested) return false;
    const stages = FRAME_BUNDLES[bundle].filter(stage => plan.includes(stage));
    if (!stages.length) return false;
    try {
      for (const name of stages) runStage(name, run);
      if (bundle === 'keyframe') publishedFresh = true;
      return true;
    } catch (error) {
      failed = true;
      throw error;
    }
  });
  const routeCanRun =
    live &&
    routeRequested &&
    !result.errors.size &&
    submitted.includes('history') &&
    result.estimatedGPUTimeMilliseconds + ROUTE_ESTIMATE_MILLISECONDS <= VIDEO_GPU_BUDGET_MS;
  return {result, submitted, publishedFresh, keyframeDeferred, routeRequested, routeCanRun};
}

export class PresentedFrameClock {
  private lastSequence = -1;
  private lastAdmittedAt = -Infinity;

  constructor(private readonly cameraSource = false) {}

  take(
    now: number,
    metadata: Pick<VideoFrameCallbackMetadata, 'presentedFrames' | 'mediaTime'> &
      Partial<Pick<VideoFrameCallbackMetadata, 'presentationTime'>>,
    busy: boolean
  ) {
    if (metadata.presentedFrames <= this.lastSequence) return undefined;
    this.lastSequence = metadata.presentedFrames;
    if (busy || now - this.lastAdmittedAt < 1000 / REPLAY_RATE - 0.5) return undefined;
    this.lastAdmittedAt = now;
    return {
      sequence: metadata.presentedFrames,
      timestampMicroseconds: this.cameraSource
        ? Math.round((metadata.presentationTime ?? now) * 1000)
        : Math.round(metadata.mediaTime * 1e6)
    };
  }
}

export async function settleFrame(
  session: {busy: boolean},
  completion: Promise<void>,
  onComplete: () => void,
  onFailure: (reason: unknown) => void
): Promise<void> {
  try {
    await completion;
  } catch (reason) {
    session.busy = false;
    onFailure(reason);
    return;
  }
  session.busy = false;
  onComplete();
}
