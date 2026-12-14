// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPoseRecord
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {packWalkaroundScaleParameters} from './depth-scale';
import {QUERY_ANSWER_LAYOUT} from './queries';
import {initialObjectRecords} from './object-records';
import {IMAGE, MAP_CELLS, PIXELS, REPLAY_FRAMES, REPLAY_ROW_WORDS, PINHOLE, VOXELS} from './scene';

const COMPONENTS = {float32: 1, uint32: 1, sint32: 1, float32x2: 2, float32x3: 3, float32x4: 4};
type Format = keyof typeof COMPONENTS;
export type Column<DataFormat extends Format = Format> = {
  readonly buffer: Buffer;
  readonly format: DataFormat;
  readonly length: number;
};

export const MATCH_COLUMNS = 24;
export const MATCH_ROWS = 16;
export const MATCH_COUNT = MATCH_COLUMNS * MATCH_ROWS;
export const RAY_COUNT = PIXELS / 16;

export class WalkaroundBuffers {
  private readonly owned: Buffer[] = [];

  constructor(readonly device: Device) {}

  column<DataFormat extends Format>(
    id: string,
    format: DataFormat,
    length: number,
    initial?: Float32Array | Uint32Array
  ): Column<DataFormat> {
    const buffer = this.device.createBuffer({
      id,
      byteLength: length * COMPONENTS[format] * 4,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    this.owned.push(buffer);
    if (initial) buffer.write(initial);
    return {buffer, format, length};
  }

  destroy(): void {
    for (const buffer of this.owned.splice(0).reverse()) buffer.destroy();
  }
}

export class WalkaroundGraph extends GPUCommandGraph<undefined> {
  private readonly handles = new Map<Buffer, GraphBufferHandle>();

  view<DataFormat extends Format>(column: Column<DataFormat>) {
    return this.range(column, column.format, column.length);
  }

  range<DataFormat extends Format>(
    column: Column,
    format: DataFormat,
    length: number,
    byteOffset = 0
  ) {
    const {buffer} = column;
    let handle = this.handles.get(buffer);
    if (!handle) {
      handle = this.importBuffer(
        {
          id: `walkaround-column-${this.handles.size}`,
          byteLength: buffer.byteLength,
          usage: buffer.usage
        },
        buffer
      );
      this.handles.set(buffer, handle);
    }
    return this.createDataView(handle, {format, length, byteOffset});
  }

  status<const Name extends string>(buffers: WalkaroundBuffers, ...names: Name[]) {
    return Object.fromEntries(
      names.map(name => [name, this.view(buffers.column(name, 'uint32', 1))])
    ) as Record<Name, GraphDataView<'uint32'>>;
  }
}

const IDENTITY = packGPUPoseRecord([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);

export function allocateWalkaround(buffers: WalkaroundBuffers, intrinsics = PINHOLE) {
  const column = buffers.column.bind(buffers);
  const missingLabels = new Uint32Array(PIXELS).fill(GPU_BACKGROUND_LABEL);
  const scaleParameters = packWalkaroundScaleParameters();
  const matchingRows = Uint32Array.from({length: MATCH_COUNT}, (_, row) => row);
  return {
    frame: column('frame', 'float32', 11),
    replayColor: column('replay-rgba8', 'uint32', REPLAY_ROW_WORDS * IMAGE.height),
    rgb: column('rgb', 'float32', PIXELS * 3),
    gray: column('luminance', 'float32', PIXELS),
    previousGray: column('previous-luminance', 'float32', PIXELS),
    exactDepth: column('replay-depth', 'float32', PIXELS),
    exactLabels: column('replay-labels', 'uint32', PIXELS),
    rawDepth: column('fresh-depth', 'float32', PIXELS),
    rawValidity: column('fresh-validity', 'uint32', PIXELS),
    depthComplete: column('model-depth-complete', 'uint32', 1),
    previousToCurrent: column(
      'previous-to-current',
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount,
      IDENTITY
    ),
    frameGap: column('source-frame-gap', 'uint32', 1, Uint32Array.of(1)),
    reprojectionFrameGap: column('reprojection-source-gap', 'uint32', 1, Uint32Array.of(1)),
    scaleParameters: column('scale-parameters', 'float32', scaleParameters.length, scaleParameters),
    scaleVariance: column('scale-variance', 'float32', 1),
    anchorReady: column('keyframe-anchor-ready', 'uint32', 1),
    anchorFlowConverged: column('keyframe-anchor-flow-converged', 'uint32', 1),
    anchorGray: column('keyframe-gray', 'float32', PIXELS),
    anchorDepth: column('keyframe-depth', 'float32', PIXELS),
    anchorValidity: column('keyframe-depth-validity', 'uint32', PIXELS),
    anchorCamera: column('keyframe-script-camera', 'float32', 4),
    matchFlow: column('keyframe-backward-flow', 'float32', 2 * PIXELS),
    matchFlowValidity: column('keyframe-flow-validity', 'uint32', PIXELS),
    frameStamp: column('video-frame-stamp', 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    frameIdentity: column('video-frame-identity', 'uint32', 20),
    videoValidity: column('video-pixel-validity', 'uint32', PIXELS),
    age: column('depth-age', 'uint32', PIXELS),
    reprojectionStatus: column('reprojected-pixel-status', 'uint32', PIXELS),
    previousAge: column('previous-depth-age', 'uint32', PIXELS),
    depth: column('depth', 'float32', PIXELS),
    validity: column('depth-validity', 'uint32', PIXELS),
    previousDepth: column('previous-depth', 'float32', PIXELS),
    previousValidity: column('previous-validity', 'uint32', PIXELS),
    scale: column('depth-scale', 'float32', 1, Float32Array.of(1)),
    displacement: column('row-column-displacement', 'float32x2', PIXELS),
    confidence: column('flow-confidence', 'float32', PIXELS),
    displacementValidity: column('displacement-validity', 'uint32', PIXELS),
    flow: column('flow', 'float32', 2 * PIXELS),
    flowValidity: column('flow-validity', 'uint32', PIXELS),
    visibility: column('visibility', 'uint32', PIXELS),
    labels: column('labels', 'uint32', PIXELS, missingLabels),
    labelValidity: column('label-validity', 'uint32', PIXELS),
    previousLabels: column('previous-labels', 'uint32', PIXELS, missingLabels),
    referenceFlowU: column('previous-to-mask-reference-u', 'float32', PIXELS),
    referenceFlowV: column('previous-to-mask-reference-v', 'float32', PIXELS),
    composedFlowU: column('current-to-mask-reference-u', 'float32', PIXELS),
    composedFlowV: column('current-to-mask-reference-v', 'float32', PIXELS),
    zeroFlow: column('zero-flow', 'float32', PIXELS),
    previousLabelValidity: column('previous-label-validity', 'uint32', PIXELS),
    freshObjectObservation: column('fresh-object-observation', 'uint32', 1),
    warpedLabels: column('warped-labels', 'uint32', PIXELS),
    warpedValidity: column('warped-validity', 'uint32', PIXELS),
    boxes: column('image-instance-boxes', 'float32x4', 3),
    boxValidity: column('image-instance-box-validity', 'uint32', 3),
    boxAge: column('image-instance-box-age', 'uint32', 3),
    previousBoxes: column('previous-image-instance-boxes', 'float32x4', 3),
    previousBoxAge: column('previous-image-instance-box-age', 'uint32', 3),
    warpedBoxes: column('propagated-image-instance-boxes', 'float32x4', 3),
    warpedBoxAge: column('propagated-image-instance-age', 'uint32', 3),
    warpedBoxValidity: column('propagated-image-instance-validity', 'uint32', 3),
    boxDrift: column('propagated-image-instance-drift', 'uint32', 3),
    cameraBoxRecords: column(
      'camera-object-boxes',
      'uint32',
      3 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
    ),
    objectRecords: column(
      'map-object-records',
      'uint32',
      3 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords,
      initialObjectRecords()
    ),
    objectStamps: column(
      'map-object-source-stamps',
      'uint32',
      3 * GPU_FRAME_STAMP_LAYOUT.wordCount
    ),
    routeSeed: column('observed-connected-route-seed', 'uint32', 1, Uint32Array.of(0xffffffff)),
    fusionCount: column('tsdf-fused-voxel-count', 'uint32', 1),
    currentCoordinates: column('current-match-coordinates', 'float32', 2 * MATCH_COUNT),
    previousCoordinates: column('previous-match-coordinates', 'float32', 2 * MATCH_COUNT),
    matchRows: column('match-rows', 'uint32', MATCH_COUNT, matchingRows),
    matchCount: column('match-count', 'uint32', 1, Uint32Array.of(MATCH_COUNT)),
    pose: column('current-world-to-camera', 'float32', GPU_POSE_RECORD_LAYOUT.wordCount, IDENTITY),
    poseValidity: column('current-pose-validity', 'uint32', 1),
    priorPose: column(
      'last-world-to-camera',
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount,
      IDENTITY
    ),

    cameraToWorld: column(
      'map-camera-to-world',
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount,
      IDENTITY
    ),
    cameraAvailability: column('map-camera-availability', 'uint32', 1),
    intrinsics: column(
      'pinhole-intrinsics',
      'float32',
      GPU_PINHOLE_RECORD_LAYOUT.wordCount,
      intrinsics
    ),
    tsdfValidity: column('tsdf-validity', 'uint32', VOXELS),
    mapDepthValidity: column('map-depth-validity', 'uint32', PIXELS),
    path: column('camera-path', 'float32x4', REPLAY_FRAMES),
    estimatedPath: column('replay-estimated-path', 'float32x4', REPLAY_FRAMES),
    tsdf: column('tsdf', 'float32', VOXELS),
    tsdfWeights: column('tsdf-weights', 'float32', VOXELS),
    rayOrigins: column('ray-origins', 'float32x3', RAY_COUNT),
    rayEnds: column('ray-endpoints', 'float32x3', RAY_COUNT),
    rayMask: column('ray-mask', 'uint32', RAY_COUNT),
    logOdds: column('occupancy-log-odds', 'sint32', VOXELS),
    observed: column('occupancy-observed', 'uint32', VOXELS),
    map: column('occupancy-map', 'uint32', MAP_CELLS),
    traversable: column('traversable-map', 'uint32', MAP_CELLS),
    routeMask: column('route-mask', 'uint32', MAP_CELLS),
    source: column('route-source', 'uint32', 1, Uint32Array.of(0xffffffff)),
    goal: column('route-goal', 'uint32', 1, Uint32Array.of(0xffffffff)),
    // A handful of display-independent words for queries and diagnostics.
    answer: column('query-answer', 'float32', QUERY_ANSWER_LAYOUT.length)
  };
}

export type WalkaroundColumns = ReturnType<typeof allocateWalkaround>;
