// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core/api';
import {GPUImageGeometryEstimate} from '@luma-contributors/analysis/raster-analysis';
import {PerceptionScheduler} from '../../../../modules/analysis/src/analysis-core/perception-scheduler/index';
import {
  GPUCameraRigFrames,
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues,
  type GPUCameraRigFrameSet
} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {
  getGPUVideoFrameBatchCamera,
  getGPUVideoFrameRGBBands
} from '../../../../modules/analysis/src/raster-analysis/video-frame-tensor/index';
import {loadWeights as loadLiveWeights, type WalkaroundWeights} from '../../walkaround/src/weights';
import {
  GPU_CAMERA_AVAILABILITY,
  GPU_FRAME_STAMP_LAYOUT
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {depthUpdates, liveDepthDue, LiveFramePacing, type DepthSource} from './live-publication';
import {CAMERAS, IMAGE, PIXELS, STEP_MILLISECONDS} from './scene';
import {RigGraph, RigResources, submitRigGraph} from './resources';
import {makeSynchronizer} from './synchronization';
import {
  fileReplayClock,
  openMediaCaptures,
  restartFileCaptures,
  type MediaCapture,
  type MediaSource
} from './media';

const LIVE_TENSOR_PIXELS = CAMERAS.length * PIXELS;
const TEXTURE_USAGE = Texture.SAMPLE | Texture.COPY_DST | Texture.RENDER;
const LIVE_ALIGNMENT_MILLISECONDS = 40;
export {loadLiveWeights};

export type LiveFrame = Readonly<{
  selection: GPUCameraRigFrameSet<VideoFrame>;
  depthSources: readonly (DepthSource | undefined)[];
  showDepth: boolean;
}>;

/** Live inputs share the video tensor batch and weights. The example has no live extrinsics. */
export class LiveRig {
  private readonly resources: RigResources;
  private readonly textures: Texture[] = [];
  private readonly scheduler: PerceptionScheduler;
  private readonly pacing: LiveFramePacing;
  private readonly batchParameters;
  private readonly captureStamps;
  readonly frameStamps;
  private readonly batch;
  private readonly depths;
  private readonly validity;
  private readonly cameraRig;
  private readonly batchGraph;
  private readonly depthGraphs;
  private previous?: GPUCameraRigFrameSet<VideoFrame>;
  private currentFrame = 0;
  private lastDepthMilliseconds?: number;
  private readonly depthSources: (DepthSource | undefined)[] = CAMERAS.map(() => undefined);
  private rewinding = false;
  private rewindFailure?: {reason: unknown};
  private destroyed = false;

  static async open(
    device: Device,
    sources: MediaSource[],
    weights: WalkaroundWeights | undefined,
    signal: AbortSignal
  ) {
    if (sources.length !== CAMERAS.length) throw new Error('Choose four video sources');
    const kind = sources[0].kind;
    if (sources.some(source => source.kind !== kind))
      throw new Error('Choose one source type per camera rig');
    if (
      typeof VideoFrame === 'undefined' ||
      !('requestVideoFrameCallback' in HTMLVideoElement.prototype)
    ) {
      throw new Error('Live inputs require VideoFrame and requestVideoFrameCallback');
    }
    const captures = await openMediaCaptures(sources, signal);
    try {
      if (
        kind === 'file' &&
        captures.some(({video}) => !Number.isFinite(video.duration) || video.duration <= 0)
      ) {
        throw new Error('Recorded files must have finite, positive durations');
      }
      await Promise.all(captures.map(capture => capture.start()));
      signal.throwIfAborted();
      return new LiveRig(device, captures, kind, weights);
    } catch (reason) {
      captures.forEach(capture => capture.destroy());
      throw reason;
    }
  }

  private constructor(
    private readonly device: Device,
    private readonly captures: MediaCapture[],
    readonly sourceKind: MediaSource['kind'],
    weights: WalkaroundWeights | undefined
  ) {
    this.resources = new RigResources(device);
    this.pacing = new LiveFramePacing(device);
    try {
      const {resources} = this;
      const column = resources.column.bind(resources);
      this.batchParameters = column('live-batch-acceptance', 'uint32', CAMERAS.length);
      const stampWords = CAMERAS.length * GPU_FRAME_STAMP_LAYOUT.wordCount;
      this.captureStamps = column('live-capture-stamps', 'uint32', stampWords);
      this.frameStamps = column('live-batch-stamps', 'uint32', stampWords);
      this.batch = column('live-batch-rgb', 'float32', 3 * LIVE_TENSOR_PIXELS);
      const batchValidity = column('batch-validity', 'uint32', LIVE_TENSOR_PIXELS);
      const cameraValidity = column('camera-validity', 'uint32', CAMERAS.length);
      this.depths = column('native-depth', 'float32', LIVE_TENSOR_PIXELS);
      this.validity = column('native-depth-validity', 'uint32', LIVE_TENSOR_PIXELS);
      const graph = new RigGraph(device, {id: 'camera-rig-live-batch'});
      const sources = this.captures.map(({video}, index) => {
        const descriptor = {
          id: `video-camera-${index}`,
          width: video.videoWidth,
          height: video.videoHeight,
          format: 'rgba8unorm' as const,
          usage: TEXTURE_USAGE
        };
        const texture = device.createTexture(descriptor);
        this.textures.push(texture);
        return {
          kind: 'texture' as const,
          view: graph.createTextureView(graph.importTexture(descriptor, texture))
        };
      });
      const {cameras, toleranceMicroseconds} = makeSynchronizer(LIVE_ALIGNMENT_MILLISECONDS, true);
      this.cameraRig = new GPUCameraRigFrames({
        cameras,
        toleranceMicroseconds,
        device,
        sources,
        model: {
          preset: 'custom',
          layout: 'NCHW',
          dtype: 'float32',
          tensorSize: [IMAGE.width, IMAGE.height],
          resizeMode: 'center-crop'
        },
        parameters: graph.view(this.batchParameters),
        frameStamps: graph.view(this.captureStamps),
        output: {
          tensor: graph.view(this.batch),
          validity: graph.view(batchValidity),
          cameraValidity: graph.view(cameraValidity),
          frameStamps: graph.view(this.frameStamps),
          status: {complete: graph.view(column('batch-complete', 'uint32', 1))}
        }
      });
      graph.add(this.cameraRig);
      this.batchGraph = resources.compile(graph);
      const shards = weights?.shards.map((values, index) =>
        column(`moge-weights-${index}`, 'float32', values.length, values)
      );
      this.depthGraphs =
        weights && shards
          ? CAMERAS.map((_, cameraIndex) => {
              const depthGraph = new RigGraph(device, {id: `camera-rig-moge-${cameraIndex}`});
              const scalar = (name: string) => depthGraph.view(column(name, 'uint32', 1));
              const plan = this.cameraRig.cameraPlans[cameraIndex];
              const {image} = getGPUVideoFrameBatchCamera(
                depthGraph,
                {
                  tensor: depthGraph.view(this.batch),
                  validity: depthGraph.view(batchValidity),
                  cameraValidity: depthGraph.view(cameraValidity)
                },
                plan,
                cameraIndex
              );
              depthGraph.add(
                new GPUImageGeometryEstimate({
                  device,
                  grid: IMAGE,
                  image: getGPUVideoFrameRGBBands(depthGraph, image, plan),
                  tokenBudget: 96,
                  weights: {
                    buffers: shards.map(shard => depthGraph.view(shard)),
                    layout: weights.layout
                  },
                  output: {
                    depth: depthGraph.view(this.depths, PIXELS, cameraIndex * PIXELS),
                    validity: depthGraph.view(this.validity, PIXELS, cameraIndex * PIXELS),
                    pointMap: depthGraph.view(column('moge-point-map', 'float32x3', PIXELS)),
                    normals: depthGraph.view(column('moge-normals', 'float32x3', PIXELS)),
                    fieldOfView: depthGraph.view(column('moge-field-of-view', 'float32x2', 1)),
                    cameraBoundary: scalar('moge-camera-boundary'),
                    status: {
                      complete: scalar('moge-complete'),
                      approximation: scalar('moge-approximation'),
                      converged: scalar('moge-converged'),
                      iterationLimitReached: scalar('moge-iteration-limit'),
                      iterationCount: scalar('moge-iterations')
                    }
                  }
                })
              );
              return resources.compile(depthGraph);
            })
          : [];

      const resolutions = [
        {width: IMAGE.width, height: IMAGE.height, estimatedGPUTimeMilliseconds: 4}
      ];
      this.scheduler = new PerceptionScheduler({
        gpuTimeBudgetMilliseconds: 220,
        stages: [
          {id: 'batch', outputSlot: 'video', targetRate: 'every-frame', resolutions},
          {
            id: 'depth',
            outputSlot: 'depth',
            targetRate: 'on-demand',
            dependencies: [{stageId: 'batch', freshness: 'current-frame'}],
            resolutions: [{...resolutions[0], estimatedGPUTimeMilliseconds: 180}]
          }
        ]
      });
    } catch (reason) {
      this.resources.destroy();
      for (const texture of this.textures.splice(0)) texture.destroy();
      throw reason;
    }
  }

  get displayBuffers() {
    return [this.batch.buffer, this.depths.buffer, this.validity.buffer];
  }

  get hasModel(): boolean {
    return this.depthGraphs.length > 0;
  }

  latestSourceFrame(cameraIndex: number): number | undefined {
    return this.captures[cameraIndex].frames.at(-1)?.frameIndex;
  }

  step(now: number, showDepth: boolean, draw: () => void): Promise<LiveFrame> | undefined {
    if (this.destroyed) return undefined;
    return this.pacing.submit(() => {
      const selection = this.enqueue(now);
      draw();
      return {selection, depthSources: [...this.depthSources], showDepth};
    });
  }

  private enqueue(now: number): GPUCameraRigFrameSet<VideoFrame> {
    if (this.rewindFailure) throw this.rewindFailure.reason;
    const fileClock =
      this.sourceKind === 'file'
        ? fileReplayClock(this.captures.map(capture => capture.video))
        : undefined;
    if (fileClock?.restart && !this.rewinding) this.rewindFiles();
    const lookback = Math.round(
      1000 * Math.min(LIVE_ALIGNMENT_MILLISECONDS / 2, STEP_MILLISECONDS / 2)
    );
    const reference =
      fileClock?.timestampMicroseconds ?? Math.max(0, Math.round(now * 1000) - lookback);
    const windows = new Map(
      this.captures.map(({frames}, cameraIndex) => [
        CAMERAS[cameraIndex].name,
        this.rewinding ? [] : frames
      ])
    );
    const selection = this.cameraRig.synchronize(reference, windows, this.previous);
    const accepted = getGPUCameraRigFramesParameterValues(selection);
    let rejectedUpload = false;
    for (const [index, entry] of selection.cameras.entries()) {
      if (entry.status !== 'fresh') continue;
      const image = entry.frame.source;
      const texture = this.textures[index];
      if (image.displayWidth !== texture.width || image.displayHeight !== texture.height) {
        accepted[index] = GPU_CAMERA_AVAILABILITY.unavailable;
        rejectedUpload = true;
        continue;
      }
      texture.copyExternalImage({image, width: texture.width, height: texture.height});
    }
    const publication = rejectedUpload
      ? Object.freeze({
          ...selection,
          cameras: Object.freeze(
            selection.cameras.map((entry, index) =>
              entry.status === 'fresh' && accepted[index] !== GPU_CAMERA_AVAILABILITY.available
                ? Object.freeze({cameraId: entry.cameraId, status: 'dropped' as const})
                : entry
            )
          )
        })
      : selection;
    this.previous = publication;
    this.batchParameters.buffer.write(accepted);
    this.captureStamps.buffer.write(getGPUCameraRigFrameStampValues(publication));
    const requestedStageIds =
      this.hasModel && liveDepthDue(now, this.lastDepthMilliseconds) ? ['depth'] : [];
    const scheduled = this.scheduler.runFrame(
      {frameId: this.currentFrame++, timeMilliseconds: now, requestedStageIds},
      ({stageId}) => {
        if (stageId === 'batch') {
          submitRigGraph(this.device, this.batchGraph);
          return true;
        }
        if (!this.hasModel) return false;
        const updates = depthUpdates(publication, accepted, this.depthSources);
        if (!updates.some(Boolean)) return false;
        for (const [index, graph] of this.depthGraphs.entries()) {
          const source = updates[index];
          if (!source) continue;
          submitRigGraph(this.device, graph);
          this.depthSources[index] = source;
        }
        this.lastDepthMilliseconds = now;
        return true;
      }
    );
    if (scheduled.errors.size) throw scheduled.errors.values().next().value;
    return publication;
  }

  private rewindFiles(): void {
    this.rewinding = true;
    this.previous = undefined;
    this.validity.buffer.write(new Uint32Array(LIVE_TENSOR_PIXELS));
    this.depthSources.fill(undefined);
    void restartFileCaptures(this.captures)
      .then(() => {
        this.rewinding = false;
      })
      .catch(reason => {
        if (!this.destroyed) this.rewindFailure = {reason};
      });
  }

  destroy(): void {
    this.destroyed = true;
    for (const capture of this.captures) capture.destroy();
    this.resources.destroy();
    for (const texture of this.textures.splice(0)) texture.destroy();
  }
}
