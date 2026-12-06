// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {validateCapacity, validateViewLength} from '@luma-contributors/analysis/analysis-core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUCostDistance,
  GPUCostDistancePath,
  getGPUCostDistanceParameterValues,
  getGPUVolumeVoxelizationParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {PerceptionScheduler} from '../../../../modules/analysis/src/analysis-core/perception-scheduler/index';
import type {GPUCameraRigFrameSet} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {
  GPU_CAMERA_AVAILABILITY,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  composePoseRecords,
  invertPoseRecord,
  packGPUPoseRecord,
  transformPosePoint
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {GPUDepthTSDFFusion} from '../../../../modules/analysis/src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {
  GPUBirdsEyeViewFusion,
  GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH,
  getGPUBirdsEyeViewFusionParameterValues,
  getGPUBirdsEyeViewFusionRasterGrid
} from '../../../../modules/analysis/src/raster-analysis/birds-eye-view-fusion/index';
import {MAXIMUM_RIG_CAMERA_COUNT} from '../../../../modules/analysis/src/raster-analysis/rig-extrinsic-calibration/index';
import {
  GPUMultiCameraAssociation,
  GPU_MULTI_CAMERA_PARAMETER_LAYOUT,
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  getGPUMultiCameraAssociationParameterValues,
  getGPUMultiCameraAssociationTrackStateWordCount
} from '../../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  addCameraInputCertificates,
  calibrateReplayRig,
  type ReplayCalibration
} from './calibration';
import {
  CAMERA_DECLARATIONS,
  DETECTION_SUPPORT,
  SCENE_DECLARATIONS,
  RENDER,
  RIG_RECONSTRUCTION_POSE,
  RIG_RECONSTRUCTION_POSE_DECLARATIONS,
  detectionRecords
} from './kernels';
import {
  addRigKernel,
  rasterBand,
  readWords,
  RigGraph,
  RigResources,
  submitRigGraph
} from './resources';
import {
  BACKGROUND_LABEL,
  CAMERAS,
  CELL_COUNT,
  DEFAULT_GOAL,
  FLOOR_LABEL,
  FRAME_COUNT,
  IMAGE,
  MAP,
  PIXELS,
  RIG_SPATIAL_CONTEXT,
  ROUTE_SOURCE,
  STEP_MILLISECONDS,
  STRUCTURE_LABEL,
  TRACK_CAPACITY,
  VOLUME,
  cameraToWorld,
  viewAToViewB,
  type Camera,
  type Position
} from './scene';
import {getReplayFrameInputs, makeSynchronizer, replayAt} from './synchronization';

const ALL_PIXELS = CAMERAS.length * PIXELS;
const VOXEL_COUNT = VOLUME.width * VOLUME.height * VOLUME.levels;
const CLASS_COUNT = 3;
const MAP_FRAME_INTERVAL = 2;
const MAP_GRID = getGPUBirdsEyeViewFusionRasterGrid(MAP, {
  origin: [MAP.minimum, MAP.minimum],
  cellSize: MAP.cellSize
});
type Stage = 'observe' | 'track' | 'map' | 'route';

function makeScheduler() {
  const rates = {observe: 'every-frame', track: 'every-frame', map: 'on-demand'} as const;
  return new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 30,
    stages: (Object.keys(rates) as (keyof typeof rates)[]).map((id, index, order) => ({
      id,
      outputSlot: id,
      targetRate: rates[id],
      dependencies: index ? [{stageId: order[index - 1], freshness: 'current-frame'}] : [],
      resolutions: [
        {width: IMAGE.width, height: IMAGE.height, estimatedGPUTimeMilliseconds: [2, 3, 8][index]}
      ]
    }))
  });
}

export type Track = {
  id: number;
  position: Position;
  missedFrames: number;
  measured: boolean;
  views: number[];
};

export type Route = {
  cells: number[];
  status: 'found' | 'unreachable' | 'iteration-limit' | 'map-unavailable' | 'map-incomplete';
};

type MapPublication = {frame: number; complete: boolean; hasAvailableCamera: boolean};
type ResidentReplayCalibration = {resources: RigResources; calibration: ReplayCalibration};

export type RigSnapshot = {
  frame: number;
  replayGeneration: symbol;
  selection: GPUCameraRigFrameSet<number>;
  tracks: Track[];
  trackComplete: boolean;
  trackCount: number;
  centreDistance: number | null;
  route?: Route;
  mapFrame: number;
  mapComplete: boolean;
};

export class ReplayPipeline {
  private readonly resources: RigResources;
  private readonly rigToWorld: Float32Array;
  private readonly startupCameraToRig: Float32Array;
  private readonly graphs = new Map<Stage, CompiledGPUCommandGraph<undefined>>();
  private scheduler = makeScheduler();
  private readonly synchronizer = makeSynchronizer();
  private previous?: GPUCameraRigFrameSet<number>;
  private frameIndex = -1;
  private map?: MapPublication;
  private goal = DEFAULT_GOAL;
  private routedGoal?: number;
  private replayGeneration = Symbol();
  private residentSnapshot?: RigSnapshot;
  private busy = false;
  private destroyed = false;

  readonly columns: ReturnType<ReplayPipeline['makeColumns']>;

  static async createCalibrated(device: Device) {
    const resources = new RigResources(device);
    try {
      const {estimates, calibration} = await calibrateReplayRig(device, resources);
      const pipeline = new ReplayPipeline(
        device,
        estimates.map(estimate => estimate.camera),
        {resources, calibration}
      );
      return {pipeline, estimates, calibration};
    } catch (reason) {
      resources.destroy();
      throw reason;
    }
  }

  constructor(
    readonly device: Device,
    readonly cameras: readonly Camera[],
    resident?: ResidentReplayCalibration
  ) {
    validateCapacity('camera-rig', 'cameras.length', cameras.length, 2, MAXIMUM_RIG_CAMERA_COUNT);
    validateViewLength('camera-rig', 'cameras', cameras, CAMERAS.length);
    this.rigToWorld = cameraToWorld(cameras[0]);
    const worldToRig = invertPoseRecord(this.rigToWorld);
    this.startupCameraToRig =
      resident?.calibration.startupCameraToRig ??
      Float32Array.from(
        cameras.flatMap(camera => [
          ...packGPUPoseRecord(composePoseRecords(cameraToWorld(camera), worldToRig))
        ])
      );
    this.resources = resident?.resources ?? new RigResources(device);
    try {
      this.columns = this.makeColumns(resident?.calibration);
      this.buildObserve();
      this.buildTrack();
      this.buildMap();
      this.buildRoute();
    } catch (reason) {
      this.resources.destroy();
      throw reason;
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.residentSnapshot = undefined;
    this.resources.destroy();
  }

  reset(): void {
    this.requireIdle();
    this.scheduler = makeScheduler();
    this.previous = undefined;
    this.frameIndex = -1;
    this.map = undefined;
    this.routedGoal = undefined;
    this.replayGeneration = Symbol();
    this.residentSnapshot = undefined;
    const empty = new Uint32Array(VOXEL_COUNT);
    this.columns.tsdf.buffer.write(empty);
    this.columns.tsdfWeights.buffer.write(empty);
    this.columns.tsdfValidity.buffer.write(empty);
  }

  setGoal(goal: number): void {
    if (!Number.isInteger(goal) || goal < 0 || goal >= CELL_COUNT) return;
    this.goal = goal;
  }

  requireCurrentSnapshot(snapshot: RigSnapshot): void {
    if (this.residentSnapshot !== snapshot) throw new Error('Camera rig snapshot has expired');
  }

  /** Preserve the startup projection's encoded pose when both resident records still match it. */
  crossViewPose(first: number, second: number, records: DataView): Float32Array {
    const {wordCount} = GPU_POSE_RECORD_LAYOUT;
    const read = (index: number) =>
      packGPUPoseRecord(
        Float32Array.from({length: wordCount}, (_, word) =>
          records.getFloat32((index * wordCount + word) * 4, true)
        ),
        'camera-rig'
      );
    const source = read(first);
    const destination = read(second);
    const atStartup = (record: Float32Array, index: number) =>
      record.every((value, word) =>
        Object.is(value, this.startupCameraToRig[index * wordCount + word])
      );
    return atStartup(source, first) && atStartup(destination, second)
      ? viewAToViewB(this.cameras[first], this.cameras[second])
      : packGPUPoseRecord(composePoseRecords(source, invertPoseRecord(destination)), 'camera-rig');
  }

  private requireIdle(): void {
    if (this.destroyed || this.busy)
      throw new Error('Camera rig requires an idle, active pipeline');
  }

  async planLatestMap(): Promise<Route> {
    this.requireIdle();
    this.busy = true;
    try {
      return await this.routeOnMap();
    } finally {
      this.busy = false;
    }
  }

  private async routeOnMap(): Promise<Route> {
    const goal = this.goal;
    if (!this.map) return {cells: [], status: 'map-unavailable'};
    if (!this.map.complete) {
      this.routedGoal = goal;
      return {cells: [], status: 'map-incomplete'};
    }
    this.columns.goal.buffer.write(Uint32Array.of(goal));
    this.submit('route');
    const route = await this.readRoute();
    this.routedGoal = goal;
    return route;
  }

  async step(frameIndex: number): Promise<RigSnapshot> {
    this.requireIdle();
    this.busy = true;
    try {
      const snapshot = await this.stepFrame(frameIndex);
      if (!this.destroyed) this.residentSnapshot = snapshot;
      return snapshot;
    } finally {
      this.busy = false;
    }
  }

  private async stepFrame(frameIndex: number): Promise<RigSnapshot> {
    const selection = replayAt(this.synchronizer, frameIndex, this.previous);
    if (frameIndex <= this.frameIndex)
      throw new Error('Camera rig frame must increase until reset');
    this.residentSnapshot = undefined;
    const first = this.frameIndex < 0;
    const {availability, sourceStamps, frameStamp} = getReplayFrameInputs(frameIndex, selection);
    const hasAvailableCamera = availability.includes(GPU_CAMERA_AVAILABILITY.available);
    const mapDue =
      !this.map ||
      this.map.hasAvailableCamera !== hasAvailableCamera ||
      frameIndex - this.map.frame >= MAP_FRAME_INTERVAL;
    const phases = Float32Array.from(selection.cameras, entry =>
      entry.status === 'fresh'
        ? entry.frame.source * ((2 * Math.PI) / (1000 * FRAME_COUNT * STEP_MILLISECONDS))
        : 0
    );
    const columns = this.columns;
    columns.cameraValidity.buffer.write(availability);
    columns.frameStamps.buffer.write(sourceStamps);
    columns.frameStamp.buffer.write(frameStamp);
    columns.framePhases.buffer.write(phases);
    columns.trackParameters.buffer.write(
      getGPUMultiCameraAssociationParameterValues({
        maximumDistance: 0.9,
        maximumMissedFrames: 8,
        reset: first ? 1 : 0
      })
    );
    if (mapDue) {
      columns.mapParameters.buffer.write(
        getGPUBirdsEyeViewFusionParameterValues({
          grid: MAP_GRID,
          minimumHeight: 0.1,
          maximumHeight: 2.15,
          reset: !this.map
        })
      );
    }

    const result = this.scheduler.runFrame(
      {
        frameId: frameIndex,
        timeMilliseconds: frameIndex * STEP_MILLISECONDS,
        requestedStageIds: mapDue ? ['map'] : []
      },
      run => {
        this.submit(run.stageId as Stage);
        return true;
      }
    );
    if (result.status.get('track') === 'submitted') {
      this.frameIndex = frameIndex;
      this.previous = selection;
    }

    const mapped = result.status.get('map') === 'submitted';
    if (mapped || result.errors.has('map')) {
      // The single resident map buffer may have been overwritten. A new certificate must
      // accompany this frame before any downstream route can use it.
      this.map = {frame: frameIndex, complete: false, hasAvailableCamera};
      this.routedGoal = undefined;
    } else if (!hasAvailableCamera && this.map?.complete) {
      // Withhold a previous route even when the scheduler could not submit the empty map.
      this.map = {...this.map, complete: false};
      this.routedGoal = undefined;
    }
    if (result.errors.size > 0) throw result.errors.values().next().value;
    if (mapped) {
      const certificate = await readWords(columns.mapComplete);
      this.map = {
        frame: frameIndex,
        hasAvailableCamera,
        complete: hasAvailableCamera && certificate.getUint32(0, true) === 1
      };
    }

    const [trackWords, viewWords, complete, count, measurement, route] = await Promise.all([
      readWords(columns.tracks),
      readWords(columns.trackViews),
      readWords(columns.trackComplete),
      readWords(columns.trackCount),
      readWords(columns.distance),
      this.map && this.routedGoal !== this.goal ? this.routeOnMap() : undefined
    ]);
    const layout = GPU_MULTI_CAMERA_TRACK_LAYOUT;
    // ID zero is a valid track ID. A zero-initialized row only represents a track
    // when association published a count for it.
    const trackCount = count.getUint32(0, true);
    const tracks: Track[] = [];
    for (let slot = 0; slot < TRACK_CAPACITY && tracks.length < trackCount; slot++) {
      const start = 4 * slot * layout.strideWords;
      const id = trackWords.getUint32(start + 4 * layout.objectId, true);
      if (id === BACKGROUND_LABEL) continue;
      const rigPosition = [0, 1, 2].map(axis =>
        trackWords.getFloat32(start + 4 * (layout.center + axis), true)
      ) as Position;
      tracks.push({
        id,
        position: [...transformPosePoint(this.rigToWorld, rigPosition)],
        missedFrames: trackWords.getUint32(start + 4 * layout.missedFrames, true),
        measured: trackWords.getUint32(start + 4 * layout.centerUpdated, true) === 1,
        views: CAMERAS.map((_, cameraIndex) =>
          viewWords.getUint32(4 * (slot * CAMERAS.length + cameraIndex), true)
        )
      });
    }
    const centreDistance = measurement.getFloat32(0, true);
    return {
      frame: frameIndex,
      replayGeneration: this.replayGeneration,
      selection,
      tracks,
      route,
      mapFrame: this.map?.frame ?? -1,
      mapComplete: this.map?.complete ?? false,
      trackComplete: complete.getUint32(0, true) === 1,
      trackCount,
      centreDistance:
        tracks.length >= 2 &&
        measurement.getFloat32(4, true) === 1 &&
        Number.isFinite(centreDistance)
          ? centreDistance
          : null
    };
  }

  private async readRoute(): Promise<Route> {
    const {pathCount, pathLimit, routeComplete, path} = this.columns;
    const [count, limit, complete] = await Promise.all(
      [pathCount, pathLimit, routeComplete].map(readWords)
    );
    if (limit.getUint32(0, true) !== 0 || complete.getUint32(0, true) !== 1) {
      return {cells: [], status: 'iteration-limit'};
    }
    const length = count.getUint32(0, true);
    if (length === 0) return {cells: [], status: 'unreachable'};
    const bytes = await path.buffer.readAsync(0, length * 4);
    const words = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return {
      cells: Array.from({length}, (_, index) => words.getUint32(index * 4, true)),
      status: 'found'
    };
  }

  private submit(stage: Stage): void {
    const graph = this.graphs.get(stage);
    if (!graph) throw new Error(`Missing camera rig stage ${stage}`);
    submitRigGraph(this.device, graph);
  }

  private addStage(stage: Stage, build: (graph: RigGraph) => void): void {
    const graph = new RigGraph(this.device, {id: `camera-rig-${stage}`});
    build(graph);
    this.graphs.set(stage, this.resources.compile(graph));
  }

  private makeColumns(calibration?: ReplayCalibration) {
    const column = this.resources.column.bind(this.resources);
    const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
    const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;
    return {
      framePhases: column('cart-animation-phase', 'float32', CAMERAS.length),
      cameraValidity: column('camera-availability', 'uint32', CAMERAS.length),
      frameStamps: column(
        'source-frame-stamps',
        'uint32',
        CAMERAS.length * GPU_FRAME_STAMP_LAYOUT.wordCount
      ),
      frameStamp: column('rig-frame-stamp', 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
      depth: column('exact-axial-depth', 'float32', ALL_PIXELS),
      labels: column('exact-instance-slots', 'uint32', ALL_PIXELS),
      surfaces: column('scene-surfaces', 'uint32', ALL_PIXELS),
      detectionSupport: column('detection-support', 'uint32', CAMERAS.length * TRACK_CAPACITY),
      validity: column('depth-validity', 'uint32', ALL_PIXELS),
      staticValidity: column('static-depth-validity', 'uint32', ALL_PIXELS),
      semantic: column('pixel-class-probabilities', 'float32', CLASS_COUNT * ALL_PIXELS),
      detections: CAMERAS.map(camera =>
        column(
          `${camera.name}-box-records`,
          'uint32',
          TRACK_CAPACITY * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
        )
      ),
      cameraToRig:
        calibration?.cameraToRig ??
        column('camera-to-rig', 'float32', CAMERAS.length * poseWords, this.startupCameraToRig),
      intrinsics: column(
        'rectified-intrinsics',
        'float32',
        CAMERAS.length * pinholeWords,
        Float32Array.from(
          this.cameras.flatMap((_, index) => [...this.synchronizer.getPinholeIntrinsics(index)])
        )
      ),
      rigToWorld: column('rig-to-world', 'float32', poseWords, this.rigToWorld),
      // Per-camera geometric source evidence, independently of the frame admission mask.
      cameraInputComplete:
        calibration?.validity ??
        column(
          'camera-input-complete',
          'uint32',
          CAMERAS.length,
          new Uint32Array(CAMERAS.length).fill(1)
        ),
      calibrationComplete:
        calibration?.complete ?? column('calibration-complete', 'uint32', 1, Uint32Array.of(1)),
      trackParameters: column(
        'track-parameters',
        'uint32',
        GPU_MULTI_CAMERA_PARAMETER_LAYOUT.wordCount
      ),
      tracks: column(
        'global-tracks',
        'uint32',
        TRACK_CAPACITY * GPU_MULTI_CAMERA_TRACK_LAYOUT.strideWords
      ),
      trackViews: column('track-camera-visibility', 'uint32', TRACK_CAPACITY * CAMERAS.length),
      trackComplete: column('track-complete', 'uint32', 1),
      trackCount: column('track-count', 'uint32', 1),
      distance: column('centre-separation', 'float32x2', 1),
      mapParameters: column(
        'map-placement-and-frame',
        'uint32',
        GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH
      ),
      mapValidity: column('occupancy-validity', 'uint32', CELL_COUNT),
      mapComplete: column('map-complete', 'uint32', 1),
      mapInputIncomplete: column('map-input-incomplete', 'uint32', 1),
      mapCoverageMask: column('camera-coverage-mask', 'uint32', CELL_COUNT),
      mapCoverage: column('camera-coverage-count', 'uint32', CELL_COUNT),
      lastSeenFrameStamp: column(
        'map-last-seen-stamp',
        'uint32',
        CELL_COUNT * GPU_FRAME_STAMP_LAYOUT.wordCount
      ),
      lastSeenValidity: column('map-last-seen-validity', 'uint32', CELL_COUNT),
      classProbabilities: column('map-class-probabilities', 'float32', CLASS_COUNT * CELL_COUNT),
      logOdds: column('log-odds', 'sint32', CELL_COUNT),
      friction: column('route-friction', 'float32', CELL_COUNT),
      tsdf: column('signed-distance', 'float32', VOXEL_COUNT),
      tsdfWeights: column('fusion-weights', 'float32', VOXEL_COUNT),
      tsdfValidity: column('surface-validity', 'uint32', VOXEL_COUNT),
      goal: column('goal', 'uint32', 1),
      routeSource: column('route-start', 'uint32', 1, Uint32Array.of(ROUTE_SOURCE)),
      path: column('route-ids', 'uint32', CELL_COUNT),
      pathCount: column('route-count', 'uint32', 1),
      pathLimit: column('path-iteration-limit', 'uint32', 1),
      routeComplete: column('cost-distance-converged', 'uint32', 1)
    };
  }

  private buildObserve(): void {
    const columns = this.columns;
    this.addStage('observe', graph => {
      addRigKernel(
        graph,
        'render-rig',
        ALL_PIXELS,
        [
          ['framePhases', graph.view(columns.framePhases)],
          ['cameraValidity', graph.view(columns.cameraValidity)],
          ['depth', graph.view(columns.depth), 'write'],
          ['labels', graph.view(columns.labels), 'write'],
          ['surfaces', graph.view(columns.surfaces), 'write'],
          ['validity', graph.view(columns.validity), 'write'],
          ['staticValidity', graph.view(columns.staticValidity), 'write']
        ],
        CAMERA_DECLARATIONS + SCENE_DECLARATIONS,
        RENDER
      );
      addRigKernel(
        graph,
        'label-semantics',
        ALL_PIXELS,
        [
          ['surfaces', graph.view(columns.surfaces)],
          ['probabilities', graph.view(columns.semantic), 'write']
        ],
        '',
        /* wgsl */ `
        let label = surfaces[index];
        let base = index * 3u;
        probabilities[base] = select(0.0, 1.0, label == ${FLOOR_LABEL}u);
        probabilities[base + 1u] = select(0.0, 1.0, label == ${STRUCTURE_LABEL}u);
        probabilities[base + 2u] = select(0.0, 1.0, label < ${TRACK_CAPACITY}u);
      `
      );
    });
  }

  private buildTrack(): void {
    const columns = this.columns;
    const layout = GPU_MULTI_CAMERA_TRACK_LAYOUT;
    this.addStage('track', graph => {
      const certifiedAvailability = graph.view(
        this.resources.column('association-camera-availability', 'uint32', CAMERAS.length)
      );
      const associationComplete = graph.view(
        this.resources.column('association-input-complete', 'uint32', 1)
      );
      addRigKernel(
        graph,
        'gate-association-camera-availability',
        1,
        [
          ['availability', graph.view(columns.cameraValidity)],
          ['cameraCertificate', graph.view(columns.cameraInputComplete)],
          ['rigCertificate', graph.view(columns.calibrationComplete)],
          ['certified', certifiedAvailability, 'write'],
          ['inputComplete', associationComplete, 'write']
        ],
        '',
        /* wgsl */ `
        let rigReady = rigCertificate[0] == 1u;
        var complete = rigReady;
        for (var camera = 0u; camera < ${CAMERAS.length}u; camera++) {
          let fresh = availability[camera] == ${GPU_CAMERA_AVAILABILITY.available}u;
          let ready = cameraCertificate[camera] == 1u;
          certified[camera] = u32(fresh && ready && rigReady);
          complete = complete && (!fresh || ready);
        }
        inputComplete[0] = u32(complete);
      `
      );
      const support = graph.view(columns.detectionSupport);
      addRigKernel(
        graph,
        'clear-detection-support',
        columns.detectionSupport.length,
        [['support', support, 'write']],
        '',
        'support[index] = 0u;'
      );
      addRigKernel(
        graph,
        'count-detection-support',
        ALL_PIXELS,
        [
          ['labels', graph.view(columns.labels)],
          ['support', support, 'atomic']
        ],
        CAMERA_DECLARATIONS,
        DETECTION_SUPPORT
      );
      for (const [index, detections] of columns.detections.entries()) {
        addRigKernel(
          graph,
          `detect-${index}`,
          TRACK_CAPACITY,
          [
            ['framePhases', graph.view(columns.framePhases)],
            ['cameraValidity', certifiedAvailability],
            ['labels', graph.view(columns.labels)],
            ['support', support],
            ['boxes', graph.view(detections), 'write']
          ],
          CAMERA_DECLARATIONS + SCENE_DECLARATIONS,
          detectionRecords(index)
        );
      }
      const scalar = (name: string) => graph.view(this.resources.column(name, 'uint32', 1));
      graph.add(
        new GPUMultiCameraAssociation({
          spatialContext: RIG_SPATIAL_CONTEXT,
          cameras: columns.detections.map((boxes, index) => ({
            width: IMAGE.width,
            height: IMAGE.height,
            objectBoxes: graph.view(boxes),
            occlusionDepth: graph.view(columns.depth, PIXELS, index * PIXELS)
          })),
          cameraToRig: graph.view(columns.cameraToRig),
          intrinsics: graph.view(columns.intrinsics),
          cameraValidity: certifiedAvailability,
          frameStamp: graph.view(columns.frameStamp),
          inputComplete: associationComplete,
          trackCapacity: TRACK_CAPACITY,
          trackState: graph.view(
            this.resources.column(
              'track-state',
              'uint32',
              getGPUMultiCameraAssociationTrackStateWordCount(TRACK_CAPACITY)
            )
          ),
          parameters: graph.view(columns.trackParameters),
          output: {
            objectIds: graph.view(
              this.resources.column('detection-ids', 'uint32', CAMERAS.length * TRACK_CAPACITY)
            ),
            validity: graph.view(
              this.resources.column('detection-validity', 'uint32', CAMERAS.length * TRACK_CAPACITY)
            ),
            tracks: graph.view(columns.tracks),
            visibility: graph.view(columns.trackViews),
            membership: graph.view(
              this.resources.column('membership', 'uint32', TRACK_CAPACITY * CAMERAS.length)
            ),
            status: {
              count: graph.view(columns.trackCount),
              requiredCount: scalar('track-required-count'),
              overflow: scalar('track-overflow'),
              invalidCount: scalar('track-invalid-count'),
              unresolvedCount: scalar('track-unresolved-count'),
              iterationLimitReached: scalar('track-limit'),
              complete: graph.view(columns.trackComplete),
              converged: scalar('track-converged')
            }
          }
        })
      );
      addRigKernel(
        graph,
        'measure-cart-centres',
        1,
        [
          ['tracks', graph.view(columns.tracks)],
          ['distanceMeters', graph.view(columns.distance), 'write']
        ],
        /* wgsl */ `
        fn trackCentre(row: u32) -> vec3f {
          let start = row * ${layout.strideWords}u + ${layout.center}u;
          return bitcast<vec3f>(vec3u(tracks[start], tracks[start + 1u], tracks[start + 2u]));
        }
      `,
        /* wgsl */ `
        let valid = tracks[${layout.centerUpdated}u] != 0u &&
          tracks[${layout.strideWords + layout.centerUpdated}u] != 0u;
        distanceMeters[0] = 0.0;
        distanceMeters[1] = select(0.0, 1.0, valid);
        if (valid) {
          distanceMeters[0] = distance(trackCentre(0u), trackCentre(1u));
        }
      `
      );
    });
  }

  private buildMap(): void {
    const columns = this.columns;
    this.addStage('map', graph => {
      const scalar = (name: string) => graph.view(this.resources.column(name, 'uint32', 1));
      const cameraCertificates = this.resources.column(
        'camera-certificates',
        'uint32',
        CAMERAS.length
      );
      addCameraInputCertificates(
        graph,
        graph.view(columns.cameraInputComplete),
        graph.view(columns.calibrationComplete),
        graph.view(cameraCertificates)
      );
      const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
      const worldPoses = this.resources.column(
        'reconstruction-camera-to-world',
        'float32',
        CAMERAS.length * poseWords
      );
      const startupPoses = Float32Array.from([
        ...this.rigToWorld,
        ...this.startupCameraToRig,
        ...this.cameras.flatMap(camera => [...cameraToWorld(camera)])
      ]);
      const startup = this.resources.column(
        'reconstruction-startup-poses',
        'float32',
        startupPoses.length,
        startupPoses
      );
      addRigKernel(
        graph,
        'prepare-reconstruction-camera-poses',
        CAMERAS.length,
        [
          ['cameraToRig', graph.view(columns.cameraToRig)],
          ['rigToWorld', graph.view(columns.rigToWorld)],
          ['startup', graph.view(startup)],
          ['cameraToWorld', graph.view(worldPoses), 'write']
        ],
        RIG_RECONSTRUCTION_POSE_DECLARATIONS,
        RIG_RECONSTRUCTION_POSE
      );
      const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;
      const intrinsics = (index: number) =>
        graph.view(columns.intrinsics, pinholeWords, index * pinholeWords);
      const voxelSettings = getGPUVolumeVoxelizationParameterValues({
        origin: [VOLUME.minimum, VOLUME.minimum, -VOLUME.voxelSize],
        voxelSize: VOLUME.voxelSize
      });
      const voxelGrid = {
        dimensions: [VOLUME.width, VOLUME.height, VOLUME.levels] as const,
        parameters: graph.view(
          this.resources.column('volume-grid', 'float32', voxelSettings.length, voxelSettings)
        )
      };
      // luma.gl orders writers of each imported handle and orders readers after the latest writer.
      // Each camera therefore reads the retained distance and weights from the preceding update.
      const distances = graph.view(columns.tsdf);
      const weights = graph.view(columns.tsdfWeights);
      const validity = graph.view(columns.tsdfValidity);
      for (const [index, camera] of this.cameras.entries()) {
        graph.add(
          new GPUDepthTSDFFusion({
            id: `fuse-${camera.name.toLowerCase()}`,
            spatialContext: RIG_SPATIAL_CONTEXT,
            grid: voxelGrid,
            image: IMAGE,
            depth: rasterBand(
              'static-depth',
              graph.view(columns.depth, PIXELS, index * PIXELS),
              graph.view(columns.staticValidity, PIXELS, index * PIXELS)
            ),
            cameraToWorld: graph.view(worldPoses, poseWords, index * poseWords),
            intrinsics: intrinsics(index),
            inputComplete: graph.view(cameraCertificates, 1, index),
            truncation: 0.65,
            maximumWeight: 24,
            output: {
              distances,
              weights,
              validity,
              status: {
                count: scalar('voxel-count'),
                invalidCount: scalar('voxel-invalid-count'),
                invalidParameters: scalar('voxel-invalid-parameters'),
                inputIncomplete: scalar('voxel-input-incomplete'),
                complete: scalar('voxel-complete')
              }
            }
          })
        );
      }

      graph.add(
        new GPUBirdsEyeViewFusion({
          grid: MAP_GRID,
          classCount: CLASS_COUNT,
          spatialContext: RIG_SPATIAL_CONTEXT,
          parameters: graph.view(columns.mapParameters),
          rigToWorld: graph.view(columns.rigToWorld),
          frameStamp: graph.view(columns.frameStamp),
          cameras: this.cameras.map((_, index) => ({
            imageGrid: IMAGE,
            cameraToRig: graph.view(columns.cameraToRig, poseWords, index * poseWords),
            intrinsics: intrinsics(index),
            availability: graph.view(columns.cameraValidity, 1, index),
            inputComplete: graph.view(cameraCertificates, 1, index),
            depth: rasterBand(
              'metric-depth',
              graph.view(columns.depth, PIXELS, index * PIXELS),
              graph.view(columns.validity, PIXELS, index * PIXELS)
            ),
            classProbabilities: graph.view(
              columns.semantic,
              CLASS_COUNT * PIXELS,
              CLASS_COUNT * PIXELS * index
            )
          })),
          output: {
            logOdds: graph.view(columns.logOdds),
            validity: graph.view(columns.mapValidity),
            maximumHeight: graph.view(
              this.resources.column('maximum-height', 'float32', CELL_COUNT)
            ),
            coverageMask: graph.view(columns.mapCoverageMask),
            coverageCount: graph.view(columns.mapCoverage),
            lastSeenFrameStamp: graph.view(columns.lastSeenFrameStamp),
            lastSeenValidity: graph.view(columns.lastSeenValidity),
            classProbabilities: graph.view(columns.classProbabilities),
            friction: graph.view(columns.friction),
            status: {
              invalidCount: scalar('map-invalid-count'),
              invalidParameters: scalar('map-invalid-parameters'),
              inputIncomplete: graph.view(columns.mapInputIncomplete),
              complete: graph.view(columns.mapComplete),
              approximation: scalar('map-approximation')
            }
          }
        })
      );
    });
  }

  private buildRoute(): void {
    const columns = this.columns;
    this.addStage('route', graph => {
      const settings = getGPUCostDistanceParameterValues({}, MAP_GRID);
      const scalar = (name: string) => graph.view(this.resources.column(name, 'uint32', 1));
      const backLinks = graph.view(this.resources.column('back-links', 'uint32', CELL_COUNT));
      graph.add(
        new GPUCostDistance({
          grid: MAP_GRID,
          friction: rasterBand(
            'surveyed-free-space',
            graph.view(columns.friction),
            graph.view(columns.mapValidity)
          ),
          parameters: graph.view(
            this.resources.column('route-settings', 'float32', settings.length, settings)
          ),
          sources: graph.view(columns.routeSource),
          maximumIterations: 48,
          maximumTieIterations: 8,
          output: {
            costs: graph.view(this.resources.column('route-cost', 'float32', CELL_COUNT)),
            backLinks,
            status: {
              converged: graph.view(columns.routeComplete),
              iterationCount: scalar('route-iterations')
            }
          }
        })
      );
      graph.add(
        new GPUCostDistancePath({
          grid: MAP_GRID,
          backLinks,
          target: graph.view(columns.goal),
          output: {
            path: {
              ids: graph.view(columns.path),
              status: {
                count: graph.view(columns.pathCount),
                requiredCount: scalar('path-required-count'),
                overflow: scalar('path-overflow')
              }
            },
            status: {iterationLimitReached: graph.view(columns.pathLimit)}
          }
        })
      );
    });
  }
}
