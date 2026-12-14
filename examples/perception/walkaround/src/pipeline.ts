// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY,
  packGPUCameraAvailability,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  type GPUPinholeIntrinsics
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {getExternalImageSize, Texture, type Device} from '@luma.gl/core/api';
import {
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUCostDistance,
  GPUCostDistancePath,
  GPUImageGeometryEstimate,
  GPURasterDenseDisplacement,
  GPUVolumeOccupancyFusion,
  getGPUCostDistanceParameterValues,
  getGPUVolumeOccupancyFusionParameterValues,
  getGPUVolumeVoxelizationParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import type {
  PerceptionScheduler,
  PerceptionTiming
} from '../../../../modules/analysis/src/analysis-core/perception-scheduler/index';
import {
  GPUDepthReprojection,
  getGPUDepthReprojectionParameterValues
} from '../../../../modules/analysis/src/raster-analysis/depth-reprojection/index';
import {GPUVideoFrameTensor} from '../../../../modules/analysis/src/raster-analysis/video-frame-tensor/index';
import {GPUDepthUnprojection} from '../../../../modules/analysis/src/raster-analysis/depth-unprojection/index';
import {GPUDepthTSDFFusion} from '../../../../modules/analysis/src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {
  GPUObjectPropagation,
  getGPUObjectPropagationParameterValues
} from '../../../../modules/analysis/src/raster-analysis/object-propagation/index';
import {submitGPUCommandGraphWithTimings} from '@luma-contributors/analysis/computation-record';
import {
  addWalkaroundKernel,
  CAMERA_PACK,
  ANCHOR_FLOW,
  COLLAPSE_OCCUPANCY,
  CONNECTED_ROUTE_SEED,
  DERIVE_LUMINANCE,
  getBindings,
  getReplayFlow,
  IMAGE_WGSL,
  MAP_WGSL,
  packCameraBody,
  REPLAY_INGEST,
  SCENE_WGSL,
  TRAVERSABILITY,
  OCCUPANCY_RAY_ORIGINS,
  VIDEO_FLOW,
  VIDEO_TRANSPORT_DEPTH
} from './kernels';
import {addWalkaroundDepthScale, packWalkaroundScaleParameters} from './depth-scale';
import {addWalkaroundQuerySummary, QUERY_ANSWER_LAYOUT} from './queries';
import {addObservedObjectRecords} from './object-records';
import {
  ACCEPTED_OBJECT_OBSERVATION_WGSL,
  addReplayImageExtents,
  addWalkaroundImageBoxes,
  addWalkaroundLabelPublication,
  addWalkaroundLiveObjects
} from './object-masks';
import {
  allocateWalkaround,
  RAY_COUNT,
  WalkaroundBuffers,
  WalkaroundGraph,
  type Column
} from './resources';
import {
  DEPTH_INTERVAL,
  getReplayCamera,
  getScriptedRouteCell,
  getWalkaroundVideoIntrinsics,
  IMAGE,
  IMAGE_GRID,
  INTRINSICS,
  MAP,
  MAP_CELLS,
  NO_CELL,
  PIXELS,
  packReplayRelativeTransform,
  REPLAY_RATE,
  REPLAY_FRAMES,
  REPLAY_ROW_WORDS,
  VOLUME,
  WALKAROUND_ID,
  WALKAROUND_VIDEO_TENSOR_SETTINGS
} from './scene';
import {
  createWalkaroundScheduler,
  FRAME_BUNDLES,
  getWalkaroundFrameGaps,
  planFrame,
  submitWalkaroundFrame,
  type StageName
} from './schedule';
import type {WalkaroundWeights} from './weights';
import {addWalkaroundOdometryFit} from './tracking';

const MAP_GRID = {...MAP, pixelInterpretation: 'area' as const};
const VIDEO_USAGE = Texture.SAMPLE | Texture.COPY_DST | Texture.RENDER;
const CAMERA_UNAVAILABLE = packGPUCameraAvailability(GPU_CAMERA_AVAILABILITY.unavailable);
const CAMERA_AVAILABLE_WGSL = `cameraAvailability[0] == ${GPU_CAMERA_AVAILABILITY.available}u`;
const DEFAULT_GOAL = 16 * MAP.width + 16;
const POSE_CAMERA_CAPACITY = /* wgsl */ `const PATH_CAPACITY = ${REPLAY_FRAMES}u;`;
type Input =
  | {kind: 'replay'; mapWithEstimatedPose?: boolean}
  | {
      kind: 'video';
      width: number;
      height: number;
      weights: WalkaroundWeights;
      displayIntrinsics?: GPUPinholeIntrinsics;
    };
type Stage = CompiledGPUCommandGraph<undefined>;
type GraphStage = Exclude<StageName, 'history'> | 'answer' | 'invalidate-route' | 'fresh-objects';
export type SourceFrame = {sequence: number; timestampMicroseconds: number};
export type WalkaroundStageReading = {
  name: StageName;
  submissions: number;
  sourceFrameId: number;
  gpuMs?: number;
};

function band<Format extends 'float32' | 'uint32'>(
  id: string,
  values: GraphDataView<Format>,
  validity?: GraphDataView<'uint32'>
) {
  return {id, format: values.format, storage: {kind: 'buffer' as const, values}, validity};
}

export class WalkaroundPipeline {
  private readonly buffers: WalkaroundBuffers;
  private readonly intrinsics: GPUPinholeIntrinsics;
  readonly columns: ReturnType<typeof allocateWalkaround>;
  private readonly graphs = new Map<GraphStage, Stage>();
  private readonly sourceTexture?: Texture;
  private readonly pendingTimings = new Set<ReturnType<typeof submitGPUCommandGraphWithTimings>>();
  private readonly mode: Input['kind'];
  private readonly scriptedMapping: boolean;
  private goal = DEFAULT_GOAL;
  private readonly readings = new Map<StageName, WalkaroundStageReading>();
  private readonly lastTimedSource = new Map<StageName, number>();
  private readonly scheduler: PerceptionScheduler;
  private readonly timings: PerceptionTiming[] = [];
  private readonly measuredBundles = new Map<
    number,
    {count: number; total: number; clockEpoch: number}
  >();
  private previousSourceFrame = -1;
  private startedSourceFrame = -1;
  private keyframeBudgetLimited = false;
  private lastFreshFrame = -1;
  private lastFreshSourceFrame = -1;
  private lastFrame = -1;
  private routeRequested = true;
  private destroyed = false;

  constructor(
    readonly device: Device,
    input: Input = {kind: 'replay'}
  ) {
    this.mode = input.kind;
    this.scriptedMapping = input.kind === 'replay' && !input.mapWithEstimatedPose;
    this.scheduler = createWalkaroundScheduler(input.kind === 'video');
    this.intrinsics = input.kind === 'video' ? getWalkaroundVideoIntrinsics(input) : INTRINSICS;
    this.buffers = new WalkaroundBuffers(device);
    try {
      this.columns = allocateWalkaround(
        this.buffers,
        packGPUPinholeRecord(this.intrinsics, WALKAROUND_ID)
      );
      const size = input.kind === 'video' ? input : IMAGE;
      this.sourceTexture = device.createTexture({
        id: 'walkaround-frame',
        format: 'rgba8unorm',
        width: size.width,
        height: size.height,
        usage: VIDEO_USAGE
      });
      this.columns.goal.buffer.write(Uint32Array.of(DEFAULT_GOAL));
      this.buildGraphs(input);
    } catch (reason) {
      this.destroy();
      throw reason;
    }
  }

  get frameIndex(): number {
    return this.lastFrame;
  }

  get sourceFrameIndex(): number {
    return this.previousSourceFrame;
  }

  get isKeyframeBudgetLimited(): boolean {
    return this.keyframeBudgetLimited;
  }

  get isVideo(): boolean {
    return this.mode === 'video';
  }

  get hasQuerySnapshot(): boolean {
    return (
      !this.destroyed && this.lastFrame >= 0 && this.startedSourceFrame === this.previousSourceFrame
    );
  }

  get stageReadings(): readonly WalkaroundStageReading[] {
    return [...this.readings.values()];
  }

  get goalIndex(): number {
    return this.goal;
  }

  setGoal(index: number): void {
    const goal = Number.isInteger(index) && index >= 0 && index < MAP_CELLS ? index : NO_CELL;
    this.columns.goal.buffer.write(Uint32Array.of(goal));
    this.goal = goal;
    this.routeRequested = true;
    if (this.lastFrame >= 0)
      this.run('invalidate-route', this.previousSourceFrame, this.previousSourceFrame, false);
  }

  route(): void {
    if (!this.routeRequested || this.lastFrame < 0) return;
    this.run('route', this.previousSourceFrame, this.previousSourceFrame, false);
    this.routeRequested = false;
  }

  step(
    frameIndex: number,
    source?: VideoFrame | HTMLVideoElement,
    identity: SourceFrame = {
      sequence: frameIndex,
      timestampMicroseconds: Math.round((frameIndex * 1e6) / REPLAY_RATE)
    }
  ): readonly StageName[] {
    const live = this.isVideo;
    const stamp = packGPUFrameStamp(
      {frameIndex: identity.sequence, timestampMicroseconds: identity.timestampMicroseconds},
      WALKAROUND_ID
    );
    if (identity.sequence <= this.startedSourceFrame) {
      throw new Error('walkaround source sequence must increase after a frame starts submission');
    }
    const gaps = getWalkaroundFrameGaps(identity.sequence, {
      previous: this.previousSourceFrame < 0 ? undefined : this.previousSourceFrame,
      reference: this.lastFreshSourceFrame < 0 ? undefined : this.lastFreshSourceFrame,
      scale: this.readings.get('scale')?.sourceFrameId
    });
    const first = this.lastFrame < 0;
    // The live scheduler decides whether a keyframe is due using its source clock and budget.
    const fresh = live || first || frameIndex - this.lastFreshFrame >= DEPTH_INTERVAL;
    const current = live ? {position: [0, 0, 0] as const, yaw: 0} : getReplayCamera(frameIndex);
    const previous = live || first ? current : getReplayCamera(this.lastFrame);
    const routeRequested =
      this.routeRequested ||
      (this.scriptedMapping &&
        getScriptedRouteCell(current.position) !== getScriptedRouteCell(previous.position));
    const plan = planFrame({frameIndex, fresh, routeRequested});
    if (live) {
      if (!source || !this.sourceTexture)
        throw new Error('walkaround video must supply a ready frame');
      const {width, height} = getExternalImageSize(source);
      if (width !== this.sourceTexture.width || height !== this.sourceTexture.height) {
        throw new Error('walkaround video dimensions must match the source session calibration');
      }
    }
    // Once queue writes can begin, the identity is consumed even if a later stage throws.
    this.startedSourceFrame = identity.sequence;
    if (source && this.sourceTexture && live) {
      this.sourceTexture.copyExternalImage({
        image: source,
        width: this.sourceTexture.width,
        height: this.sourceTexture.height
      });
    }
    this.columns.cameraAvailability.buffer.write(CAMERA_UNAVAILABLE);
    this.columns.frameStamp.buffer.write(stamp);
    this.columns.frameGap.buffer.write(Uint32Array.of(gaps.transport));
    this.columns.reprojectionFrameGap.buffer.write(Uint32Array.of(gaps.reprojection));
    this.columns.frame.buffer.write(
      Float32Array.of(
        ...current.position,
        current.yaw,
        ...previous.position,
        previous.yaw,
        Number(fresh),
        frameIndex,
        1 + 0.15 * Math.sin(frameIndex / 24)
      )
    );
    if (!live && this.lastFreshFrame >= 0) {
      // Propagate directly from the pose paired with the retained fresh raster.
      const referenceCamera = getReplayCamera(this.lastFreshFrame);
      this.columns.previousToCurrent.buffer.write(
        packReplayRelativeTransform(referenceCamera, current)
      );
    }
    const timestamp = fresh && (live || frameIndex % 24 < DEPTH_INTERVAL);
    const admission = submitWalkaroundFrame(
      this.scheduler,
      {
        frameId: identity.sequence,
        timestampMicroseconds: identity.timestampMicroseconds,
        timings: this.timings.splice(0)
      },
      live,
      plan,
      routeRequested,
      (name, run, publishedFresh) => {
        if (name === 'scale') {
          this.columns.scaleParameters.buffer.write(packWalkaroundScaleParameters(gaps.scale));
        }
        if (name === 'objects')
          this.columns.frame.buffer.write(Float32Array.of(Number(publishedFresh)), 8 * 4);
        if (name === 'history') {
          this.saveHistory(run.sourceFrameId, publishedFresh);
        } else {
          this.run(
            name,
            run.submittedFrameId,
            run.sourceFrameId,
            timestamp,
            name === 'objects' && publishedFresh,
            run.clockEpoch
          );
        }
      }
    );
    const {result, submitted, publishedFresh, keyframeDeferred} = admission;
    this.routeRequested = admission.routeRequested;
    if (result.errors.size) throw result.errors.values().next().value;
    this.keyframeBudgetLimited =
      keyframeDeferred || (fresh && result.status.get('keyframe') === 'budget');
    if (publishedFresh) {
      this.lastFreshFrame = frameIndex;
      this.lastFreshSourceFrame = identity.sequence;
    }
    this.lastFrame = frameIndex;
    this.previousSourceFrame = identity.sequence;
    if (admission.routeCanRun) {
      this.route();
      submitted.push('route');
    }
    return submitted;
  }

  async query(): Promise<number[]> {
    if (!this.hasQuerySnapshot) return [];
    this.run('answer', this.previousSourceFrame, this.previousSourceFrame, false);
    const bytes = await this.columns.answer.buffer.readAsync();
    return Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, QUERY_ANSWER_LAYOUT.length));
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const timing of this.pendingTimings) timing.destroy();
    this.pendingTimings.clear();
    for (const compiled of Array.from(this.graphs.values()).reverse()) compiled.destroy();
    this.graphs.clear();
    this.sourceTexture?.destroy();
    this.buffers.destroy();
  }

  private stage(name: GraphStage, build: (graph: WalkaroundGraph) => void): void {
    const graph = new WalkaroundGraph(this.device);
    build(graph);
    this.graphs.set(name, graph.compile());
  }

  private run(
    name: Exclude<GraphStage, 'fresh-objects'>,
    submittedFrameId: number,
    sourceFrameId: number,
    timestamp: boolean,
    freshObjects = false,
    clockEpoch = 0
  ): void {
    const graphName = name === 'objects' && freshObjects && this.isVideo ? 'fresh-objects' : name;
    const stage = this.graphs.get(graphName);
    if (!stage) throw new Error(`walkaround stage ${name} is unavailable`);
    const submitted = submitGPUCommandGraphWithTimings(
      this.device,
      stage,
      {parameters: undefined},
      {timestamps: timestamp}
    );
    if (name === 'answer' || name === 'invalidate-route') {
      submitted.destroy();
      return;
    }
    const previous = this.readings.get(name);
    const reading = {
      name,
      sourceFrameId,
      submissions: (previous?.submissions ?? 0) + 1,
      gpuMs: previous?.gpuMs
    };
    this.readings.set(name, reading);
    if (!submitted.timestamped) {
      submitted.destroy();
      return;
    }
    this.pendingTimings.add(submitted);
    void submitted
      .readTimings()
      .then(report => {
        if (this.destroyed) return;
        const latest = this.readings.get(name);
        if (latest && report?.gpuTimeMilliseconds !== undefined) {
          const previousSample = this.lastTimedSource.get(name);
          if (previousSample === undefined || sourceFrameId >= previousSample) {
            this.lastTimedSource.set(name, sourceFrameId);
            latest.gpuMs = report.gpuTimeMilliseconds;
          }
          if (this.isVideo && (FRAME_BUNDLES.keyframe as readonly StageName[]).includes(name)) {
            const measured = this.measuredBundles.get(submittedFrameId) ?? {
              count: 0,
              total: 0,
              clockEpoch
            };
            measured.count++;
            measured.total += report.gpuTimeMilliseconds;
            if (measured.count === FRAME_BUNDLES.keyframe.length) {
              this.measuredBundles.delete(submittedFrameId);
              this.timings.push({
                stageId: 'keyframe',
                resolutionIndex: 0,
                submittedFrameId,
                clockEpoch: measured.clockEpoch,
                gpuTimeMilliseconds: measured.total,
                source: 'gpu'
              });
            } else {
              this.measuredBundles.set(submittedFrameId, measured);
              if (this.measuredBundles.size > 8) {
                const oldest = this.measuredBundles.keys().next().value;
                if (oldest !== undefined) this.measuredBundles.delete(oldest);
              }
            }
          }
        }
      })
      .catch(() => {
        // Timings are optional. A failed query leaves the last successful measurement visible.
      })
      .finally(() => this.pendingTimings.delete(submitted));
  }

  private saveHistory(sourceFrameId: number, fresh: boolean): void {
    const columns = this.columns;
    const copies = [
      [columns.boxAge, columns.previousBoxAge],
      [fresh ? columns.zeroFlow : columns.composedFlowU, columns.referenceFlowU],
      [fresh ? columns.zeroFlow : columns.composedFlowV, columns.referenceFlowV]
    ] as const;
    const freshReferences = [
      [columns.labels, columns.previousLabels],
      [columns.labelValidity, columns.previousLabelValidity],
      [columns.boxes, columns.previousBoxes]
    ] as const;
    const encoder = this.device.createCommandEncoder({id: 'walkaround-history'});
    try {
      this.copy(encoder, columns.gray, columns.previousGray);
      if (!this.isVideo) {
        for (const [source, destination] of copies) this.copy(encoder, source, destination);
      }
      // Replay keeps only measured depth here. Live display transport still needs the
      // previous frame because its optical flow is estimated between consecutive images.
      if (fresh || this.isVideo) {
        this.copy(encoder, columns.depth, columns.previousDepth);
        this.copy(encoder, columns.validity, columns.previousValidity);
      }
      if (this.isVideo) this.copy(encoder, columns.age, columns.previousAge);
      if (fresh && !this.isVideo) {
        for (const [source, destination] of freshReferences)
          this.copy(encoder, source, destination);
      }
      this.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
    this.readings.set('history', {
      name: 'history',
      sourceFrameId,
      submissions: (this.readings.get('history')?.submissions ?? 0) + 1
    });
  }

  private copy(
    encoder: ReturnType<Device['createCommandEncoder']>,
    source: Column,
    destination: Column
  ): void {
    encoder.copyBufferToBuffer({
      sourceBuffer: source.buffer,
      destinationBuffer: destination.buffer,
      size: source.buffer.byteLength
    });
  }

  private buildGraphs(input: Input): void {
    const columns = this.columns;
    const live = input.kind === 'video';
    const buffer = this.buffers.column.bind(this.buffers);
    const bind = getBindings.bind(null, columns);
    const add = addWalkaroundKernel;

    const useEstimatedPose = !this.scriptedMapping;
    this.stage('ingest', graph => {
      const sourceTexture = this.sourceTexture;
      if (!sourceTexture)
        throw new Error('walkaround sourceTexture is required before graph construction');
      const texture = graph.importTexture(
        {
          id: 'frame-source',
          format: 'rgba8unorm',
          width: sourceTexture.width,
          height: sourceTexture.height,
          usage: VIDEO_USAGE
        },
        sourceTexture
      );
      if (input.kind === 'replay') {
        if (!useEstimatedPose) {
          add(
            graph,
            'publish-scripted-route-source',
            1,
            bind(['frame'], ['source']),
            'source[0] = mapIndex(vec3f(frame[0], frame[1], frame[2]));',
            MAP_WGSL
          );
        }
        add(
          graph,
          'trace-replay-room',
          PIXELS,
          bind(['frame'], ['replayColor', 'exactDepth', 'exactLabels']),
          REPLAY_INGEST,
          IMAGE_WGSL + SCENE_WGSL
        );
        const packed = graph.view(columns.replayColor);
        graph.add({
          type: 'copy',
          id: 'copy-replay-rgba',
          resources: [
            {buffer: packed, usage: 'copy-source'},
            {texture, usage: 'copy-destination'}
          ],
          compile: () => ({
            encode: ({commandEncoder, getBuffer, getTexture}) =>
              commandEncoder.copyBufferToTexture({
                sourceBuffer: getBuffer(packed),
                destinationTexture: getTexture(texture),
                bytesPerRow: REPLAY_ROW_WORDS * 4,
                rowsPerImage: IMAGE.height,
                size: [IMAGE.width, IMAGE.height, 1]
              })
          })
        } satisfies GPUCommandGraphCopyNode<undefined>);
      }
      // MoGe's existing producer applies its own mean and standard deviation to encoded RGB.
      graph.add(
        new GPUVideoFrameTensor({
          device: this.device,
          source: {kind: 'texture', view: graph.createTextureView(texture)},
          ...WALKAROUND_VIDEO_TENSOR_SETTINGS,
          frameStamp: graph.view(columns.frameStamp),
          output: {
            tensor: graph.view(columns.rgb),
            validity: graph.view(columns.videoValidity),
            frameIdentity: graph.view(columns.frameIdentity),
            status: graph.status(this.buffers, 'complete')
          }
        })
      );
      add(graph, 'derive-luminance', PIXELS, bind(['rgb'], ['gray']), DERIVE_LUMINANCE, IMAGE_WGSL);
    });

    this.stage('flow', graph => {
      if (live) {
        this.addVideoFlow(graph, columns.previousGray);
        add(
          graph,
          'pack-lucas-kanade-flow',
          PIXELS,
          bind(
            ['displacement', 'displacementValidity', 'confidence'],
            ['flow', 'flowValidity', 'visibility']
          ),
          VIDEO_FLOW,
          IMAGE_WGSL
        );
      } else {
        add(
          graph,
          'replay-analytic-flow',
          PIXELS,
          bind(['exactDepth', 'frame'], ['flow', 'flowValidity', 'visibility']),
          getReplayFlow(),
          IMAGE_WGSL + SCENE_WGSL
        );
      }
    });

    this.stage('reproject', graph => {
      if (live) {
        add(
          graph,
          'transport-display-depth',
          PIXELS,
          bind(
            ['previousDepth', 'previousValidity', 'previousAge', 'flow', 'frameGap'],
            ['age', 'depth', 'validity']
          ),
          VIDEO_TRANSPORT_DEPTH,
          IMAGE_WGSL
        );
        return;
      }
      const values = getGPUDepthReprojectionParameterValues({
        previous: this.intrinsics,
        current: this.intrinsics
      });
      graph.add(
        new GPUDepthReprojection({
          grid: IMAGE_GRID,
          input: band(
            'retained-inference',
            graph.view(columns.previousDepth),
            graph.view(columns.previousValidity)
          ),
          frameGap: graph.view(columns.reprojectionFrameGap),
          previousToCurrent: graph.view(columns.previousToCurrent),
          parameters: graph.view(
            buffer('reprojection-parameters', 'float32', values.length, values)
          ),
          fillRadius: 1,
          output: {
            depth: graph.view(columns.depth),
            validity: graph.view(columns.validity),
            age: graph.view(columns.age),
            pixelStatus: graph.view(columns.reprojectionStatus),
            propagatedFraction: graph.view(buffer('reprojected-fraction', 'float32', PIXELS))
          }
        })
      );
    });

    this.stage('depth', graph => {
      if (input.kind === 'replay') {
        add(
          graph,
          'simulate-depth-scale-drift',
          PIXELS,
          bind(['exactDepth', 'frame'], ['rawDepth', 'rawValidity']),
          'rawDepth[index] = exactDepth[index] * frame[10]; rawValidity[index] = 1u;'
        );
      } else {
        const [red, green, blue] = [0, 1, 2].map(channel =>
          band(
            `rgb-${channel}`,
            graph.range(columns.rgb, 'float32', PIXELS, 4 * channel * PIXELS),
            graph.view(columns.videoValidity)
          )
        );
        graph.add(
          new GPUImageGeometryEstimate({
            device: this.device,
            grid: IMAGE_GRID,
            image: [red, green, blue],
            tokenBudget: 96,
            weights: {
              layout: input.weights.layout,
              buffers: input.weights.shards.map((values, index) =>
                graph.view(buffer(`moge-weights-${index}`, 'float32', values.length, values))
              )
            },
            output: {
              depth: graph.view(columns.rawDepth),
              validity: graph.view(columns.rawValidity),
              pointMap: graph.view(buffer('moge-points', 'float32x3', PIXELS)),
              normals: graph.view(buffer('moge-normals', 'float32x3', PIXELS)),
              fieldOfView: graph.view(buffer('moge-field-of-view', 'float32x2', 1)),
              cameraBoundary: graph.view(buffer('moge-camera-boundary', 'uint32', 1)),
              status: {
                ...graph.status(
                  this.buffers,
                  'approximation',
                  'converged',
                  'iterationLimitReached',
                  'iterationCount'
                ),
                complete: graph.view(columns.depthComplete)
              }
            }
          })
        );
      }
    });

    this.stage('scale', graph => addWalkaroundDepthScale(graph, this.buffers, columns, input.kind));

    this.addObjects(live);
    this.addOdometry(live);
    this.addMapping(useEstimatedPose);
    this.addRoute();
    this.stage('answer', graph => addWalkaroundQuerySummary(graph, columns, live));
  }

  private addVideoFlow(
    graph: WalkaroundGraph,
    reference: Column<'float32'>,
    forOdometry = false
  ): void {
    const {columns, buffers} = this;
    graph.add(
      new GPURasterDenseDisplacement({
        grid: IMAGE_GRID,
        reference: band('current', graph.view(columns.gray)),
        moving: band('reference', graph.view(reference)),
        radius: 3,
        maximumIterations: 3,
        maximumPyramidLevels: 3,
        output: {
          pixelDisplacement: graph.view(columns.displacement),
          worldDisplacement: graph.view(buffers.column('flow-world', 'float32x2', PIXELS)),
          confidence: graph.view(columns.confidence),
          validity: graph.view(columns.displacementValidity),
          status: {
            ...graph.status(buffers, 'iterationCount', 'iterationLimitReached'),
            converged: graph.view(
              forOdometry
                ? columns.anchorFlowConverged
                : buffers.column('display-flow-converged', 'uint32', 1)
            )
          }
        }
      })
    );
  }

  private addObjects(live: boolean): void {
    const {columns, buffers} = this;
    const buffer = buffers.column.bind(buffers);
    const build = (graph: WalkaroundGraph, detectFresh: boolean) => {
      if (detectFresh) this.addMapCameraAndValidity(graph, true, false);
      const detection = detectFresh ? addWalkaroundLiveObjects(graph, buffers, columns) : undefined;
      const freshLabels = detection?.stableLabels ?? columns.exactLabels;
      const extents = live ? detection?.extents : addReplayImageExtents(graph, buffers, columns);
      const freshnessInputs = detectFresh
        ? (['freshObjectObservation'] as const)
        : live
          ? []
          : (['frame'] as const);
      const freshCondition = detectFresh
        ? ACCEPTED_OBJECT_OBSERVATION_WGSL
        : live
          ? 'false'
          : 'frame[8] != 0.0';
      const ids = graph.view(buffer('instance-ids', 'uint32', 3, Uint32Array.of(0, 1, 2)));
      const parameters = getGPUObjectPropagationParameterValues({driftThreshold: 3});
      graph.add(
        new GPUObjectPropagation({
          grid: IMAGE_GRID,
          objectCount: 3,
          input: band(
            'reference-labels',
            graph.view(columns.previousLabels),
            graph.view(columns.previousLabelValidity)
          ),
          flow: {
            u: graph.range(columns.flow, 'float32', PIXELS),
            v: graph.range(columns.flow, 'float32', PIXELS, PIXELS * 4)
          },
          previousToReference: {
            u: graph.view(columns.referenceFlowU),
            v: graph.view(columns.referenceFlowV)
          },
          flowValidity: graph.view(columns.flowValidity),
          frameGap: graph.view(columns.frameGap),
          visibility: graph.view(columns.visibility),
          objects: {
            boxes: graph.view(columns.previousBoxes),
            objectIds: ids,
            age: graph.view(columns.previousBoxAge)
          },
          parameters: graph.view(
            buffer('propagation-parameters', 'float32', parameters.length, parameters)
          ),
          output: {
            boxes: graph.view(columns.warpedBoxes),
            objectIds: graph.view(buffer('propagated-object-ids', 'uint32', 3)),
            age: graph.view(columns.warpedBoxAge),
            validity: graph.view(columns.warpedBoxValidity),
            propagatedFraction: graph.view(buffer('propagated-object-fraction', 'float32', 3)),
            drift: graph.view(columns.boxDrift),
            mask: {
              values: graph.view(columns.warpedLabels),
              validity: graph.view(columns.warpedValidity),
              coverage: graph.view(buffer('mask-warp-coverage', 'uint32', PIXELS))
            },
            currentToReference: {
              u: graph.view(columns.composedFlowU),
              v: graph.view(columns.composedFlowV)
            },
            status: graph.status(buffers, 'complete', 'unresolvedCount')
          }
        })
      );
      addWalkaroundLabelPublication(
        graph,
        buffers,
        columns,
        freshLabels,
        freshnessInputs,
        freshCondition,
        live
      );
      addWalkaroundImageBoxes(graph, columns, extents, freshnessInputs, freshCondition);
      if (live) this.addLiveObjectHistory(graph, detectFresh);
    };
    this.stage('objects', graph => build(graph, false));
    if (live) this.stage('fresh-objects', graph => build(graph, true));
  }

  private addLiveObjectHistory(graph: WalkaroundGraph, detectFresh: boolean): void {
    const bind = getBindings.bind(null, this.columns);
    const freshnessInputs = detectFresh ? (['freshObjectObservation'] as const) : [];
    const freshCondition = detectFresh ? ACCEPTED_OBJECT_OBSERVATION_WGSL : 'false';
    addWalkaroundKernel(
      graph,
      'retain-live-mask-flow',
      PIXELS,
      bind(
        [...freshnessInputs, 'composedFlowU', 'composedFlowV'],
        ['referenceFlowU', 'referenceFlowV']
      ),
      /* wgsl */ `
  referenceFlowU[index] = select(composedFlowU[index], 0.0, ${freshCondition});
  referenceFlowV[index] = select(composedFlowV[index], 0.0, ${freshCondition});
`
    );
    addWalkaroundKernel(
      graph,
      'retain-live-box-age',
      3,
      bind(['boxAge'], ['previousBoxAge']),
      'previousBoxAge[index] = boxAge[index];'
    );
    if (detectFresh) {
      addWalkaroundKernel(
        graph,
        'retain-live-mask-reference',
        PIXELS,
        bind(
          ['freshObjectObservation', 'labels', 'labelValidity'],
          ['previousLabels', 'previousLabelValidity']
        ),
        /* wgsl */ `
  if (${freshCondition}) {
    previousLabels[index] = labels[index];
    previousLabelValidity[index] = labelValidity[index];
  }
`
      );
      addWalkaroundKernel(
        graph,
        'retain-live-box-reference',
        12,
        bind(['freshObjectObservation', 'boxes'], ['previousBoxes']),
        `if (${freshCondition}) { previousBoxes[index] = boxes[index]; }`
      );
    }
  }

  private addOdometry(live: boolean): void {
    const {columns, buffers} = this;
    const bind = getBindings.bind(null, columns);
    this.stage('odometry', graph => {
      if (live) {
        this.addVideoFlow(graph, columns.anchorGray, true);
        addWalkaroundKernel(
          graph,
          'pack-anchor-flow',
          PIXELS,
          bind(
            ['displacement', 'displacementValidity', 'confidence'],
            ['matchFlow', 'matchFlowValidity']
          ),
          ANCHOR_FLOW,
          IMAGE_WGSL
        );
      } else {
        addWalkaroundKernel(
          graph,
          'replay-anchor-flow',
          PIXELS,
          bind(['exactDepth', 'frame', 'anchorCamera'], ['matchFlow', 'matchFlowValidity']),
          getReplayFlow(true),
          IMAGE_WGSL + SCENE_WGSL
        );
      }
      addWalkaroundOdometryFit(graph, buffers, columns, this.intrinsics, live);
    });
  }

  private addMapCameraAndValidity(
    graph: WalkaroundGraph,
    useEstimatedPose: boolean,
    publishMapPose: boolean
  ): void {
    const mapOutputs = publishMapPose ? (['path', 'estimatedPath', 'source'] as const) : [];
    addWalkaroundKernel(
      graph,
      'prepare-camera',
      1,
      getBindings(
        this.columns,
        ['frame', 'pose', 'poseValidity'],
        ['cameraToWorld', 'cameraAvailability', ...mapOutputs]
      ),
      packCameraBody(useEstimatedPose, publishMapPose),
      IMAGE_WGSL + MAP_WGSL + CAMERA_PACK + POSE_CAMERA_CAPACITY
    );
    addWalkaroundKernel(
      graph,
      'gate-map-depth',
      PIXELS,
      getBindings(this.columns, ['cameraAvailability', 'validity'], ['mapDepthValidity']),
      `mapDepthValidity[index] = select(0u, validity[index], ${CAMERA_AVAILABLE_WGSL});`
    );
  }

  private addMapping(useEstimatedPose: boolean): void {
    const {columns, buffers} = this;
    const bind = getBindings.bind(null, columns);
    this.stage('fusion', graph => {
      this.addMapCameraAndValidity(graph, useEstimatedPose, true);
      if (!this.isVideo) addObservedObjectRecords(graph, buffers, columns);
      const placement = getGPUVolumeVoxelizationParameterValues({
        origin: VOLUME.origin,
        voxelSize: VOLUME.cellSize
      });
      graph.add(
        new GPUDepthTSDFFusion({
          image: IMAGE,
          depth: band(
            'fusion-depth',
            graph.view(columns.depth),
            graph.view(columns.mapDepthValidity)
          ),
          cameraToWorld: graph.view(columns.cameraToWorld),
          intrinsics: graph.view(columns.intrinsics),
          inputComplete: graph.view(columns.cameraAvailability),
          truncation: 0.38,
          maximumWeight: 16,
          grid: {
            dimensions: VOLUME.dimensions,
            parameters: graph.view(
              buffers.column('tsdf-placement', 'float32', placement.length, placement)
            )
          },
          output: {
            distances: graph.view(columns.tsdf),
            weights: graph.view(columns.tsdfWeights),
            validity: graph.view(columns.tsdfValidity),
            status: {
              ...graph.status(
                buffers,
                'invalidCount',
                'invalidParameters',
                'inputIncomplete',
                'complete'
              ),
              count: graph.view(columns.fusionCount)
            }
          }
        })
      );
    });
    this.stage('occupancy', graph => {
      graph.add(
        new GPUDepthUnprojection({
          id: 'walkaround-unproject-occupancy',
          grid: IMAGE,
          stride: 4,
          intrinsics: graph.view(columns.intrinsics),
          cameraToWorld: graph.view(columns.cameraToWorld),
          inputComplete: graph.view(columns.cameraAvailability),
          depth: band(
            'occupancy-depth',
            graph.view(columns.depth),
            graph.view(columns.mapDepthValidity)
          ),
          output: {
            positions: graph.view(columns.rayEnds),
            validity: graph.view(columns.rayMask),
            pixelRows: graph.view(buffers.column('occupancy-ray-pixel-rows', 'uint32', RAY_COUNT)),
            status: graph.status(
              buffers,
              'complete',
              'approximation',
              'converged',
              'iterationLimitReached'
            )
          }
        })
      );
      addWalkaroundKernel(
        graph,
        'publish-occupancy-ray-origins',
        RAY_COUNT,
        bind(['cameraToWorld'], ['rayOrigins']),
        OCCUPANCY_RAY_ORIGINS,
        IMAGE_WGSL + getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose')
      );
      const placement = getGPUVolumeVoxelizationParameterValues({
        origin: VOLUME.origin,
        voxelSize: VOLUME.cellSize
      });
      const settings = getGPUVolumeOccupancyFusionParameterValues();
      graph.add(
        new GPUVolumeOccupancyFusion({
          grid: {
            dimensions: VOLUME.dimensions,
            parameters: graph.view(
              buffers.column('occupancy-placement', 'float32', placement.length, placement)
            )
          },
          origins: graph.view(columns.rayOrigins),
          endpoints: graph.view(columns.rayEnds),
          mask: graph.view(columns.rayMask),
          parameters: graph.view(
            buffers.column('occupancy-settings', 'uint32', settings.length, settings)
          ),
          output: {
            logOdds: graph.view(columns.logOdds),
            validity: graph.view(columns.observed),
            status: graph.status(buffers, 'complete', 'invalidParameters', 'invalidCount')
          }
        })
      );
      addWalkaroundKernel(
        graph,
        'collapse-occupancy',
        MAP_CELLS,
        bind(['observed', 'logOdds'], ['map']),
        COLLAPSE_OCCUPANCY,
        MAP_WGSL
      );
      addWalkaroundKernel(
        graph,
        'conservative-traversability',
        MAP_CELLS,
        bind(['map'], ['traversable']),
        TRAVERSABILITY,
        MAP_WGSL
      );
      this.addRouteInvalidation(graph);
    });
  }

  private addRouteInvalidation(graph: WalkaroundGraph) {
    addWalkaroundKernel(
      graph,
      'clear-route-mask',
      MAP_CELLS,
      getBindings(this.columns, [], ['routeMask']),
      'routeMask[index] = 0u;'
    );
  }

  private addRoute(): void {
    const {columns, buffers} = this;
    this.stage('invalidate-route', graph => this.addRouteInvalidation(graph));
    this.stage('route', graph => {
      const settings = getGPUCostDistanceParameterValues({}, MAP_GRID);
      const friction = buffers.column(
        'unit-friction',
        'float32',
        MAP_CELLS,
        new Float32Array(MAP_CELLS).fill(1)
      );
      const backlinks = graph.view(buffers.column('route-backlinks', 'uint32', MAP_CELLS));
      addWalkaroundKernel(
        graph,
        'select-connected-start',
        1,
        getBindings(columns, ['source', 'map', 'traversable'], ['routeSeed']),
        CONNECTED_ROUTE_SEED,
        MAP_WGSL
      );
      graph.add(
        new GPUCostDistance({
          grid: MAP_GRID,
          friction: band('walkable', graph.view(friction), graph.view(columns.traversable)),
          sources: graph.view(columns.routeSeed),
          maximumIterations: 32,
          maximumTieIterations: 8,
          parameters: graph.view(
            buffers.column('cost-parameters', 'float32', settings.length, settings)
          ),
          output: {
            costs: graph.view(buffers.column('route-cost', 'float32', MAP_CELLS)),
            backLinks: backlinks
          }
        })
      );
      const path = buffers.column('route-cells', 'uint32', MAP_CELLS);
      const count = buffers.column('route-count', 'uint32', 1);
      const overflow = buffers.column('route-overflow', 'uint32', 1);
      graph.add(
        new GPUCostDistancePath({
          grid: MAP_GRID,
          backLinks: backlinks,
          target: graph.view(columns.goal),
          output: {
            path: {
              ids: graph.view(path),
              status: {
                count: graph.view(count),
                overflow: graph.view(overflow),
                ...graph.status(buffers, 'requiredCount')
              }
            }
          }
        })
      );
      this.addRouteInvalidation(graph);
      addWalkaroundKernel(
        graph,
        'draw-route-cells',
        MAP_CELLS,
        [
          ['routeCells', path],
          ['routeCount', count],
          ['routeOverflow', overflow],
          ...getBindings(columns, [], ['routeMask'])
        ],
        'if (routeOverflow[0] == 0u && index < routeCount[0]) { routeMask[routeCells[index]] = 1u; }'
      );
    });
  }
}
