// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createObjectTracks3DNodes} from './object-tracks-3d-nodes';
import {
  MAXIMUM_OBJECT_TRACKS_3D_LABEL_SLOT_WORD_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_SAMPLE_COUNT,
  OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT,
  OBJECT_TRACKS_3D_ID,
  OBJECT_TRACKS_3D_SCAN_NODE_ALLOWANCE,
  OBJECT_TRACKS_3D_SORT_NODE_ALLOWANCE,
  resolveObjectTracks3DGrid
} from './object-tracks-3d-parameters';

export type GPUObjectTracks3DGeometry = {
  /** Packed [frame, y, x]; zero excludes the pixel. */
  validity?: GraphDataView<'uint32'>;
} & (
  | {
      kind: 'depth';
      /** Packed [frame, y, x] positive axial camera Z in metres. */
      depth: GraphDataView<'float32'>;
      /**
       * One shared pinhole record (fx, fy, cx, cy) per frame in integer-centre pixels. Focal lengths must
       * be finite and at least 2^-32, and principal magnitudes must be at most 2^24.
       * Other calibrations produce a gap wherever no usable geometry remains.
       */
      intrinsics: GraphDataView<'float32x4'>;
    }
  | {
      kind: 'point-map';
      /** Packed [frame, y, x] camera XYZ in metres, X right, Y down, Z forward. */
      pointMap: GraphDataView<'float32x3'>;
    }
);

type GeometryViews = {
  kind: GPUObjectTracks3DGeometry['kind'];
  validity?: GraphDataView<'uint32'>;
  depth?: GraphDataView<'float32'>;
  intrinsics?: GraphDataView<'float32x4'>;
  pointMap?: GraphDataView<'float32x3'>;
};

export type GPUObjectTracks3DPointTracks = {
  queryCount: number;
  /** Packed [query, frame, 2] in integer-centre raster pixels, X then Y. */
  positions: GraphDataView<'float32'>;
  /** Packed [query, frame]. Finite logits above zero mark occlusion. */
  occlusion: GraphDataView<'float32'>;
  /** Packed [query, frame]. Nonzero permits using the prediction. */
  validity: GraphDataView<'uint32'>;
  /** One stable object ID per query, in query order. IDs outside objectIds are ignored. */
  objectIds: GraphDataView<'uint32'>;
};

export type GPUObjectTracks3DPoses = {
  /** One shared row-major pose record per frame, mapping camera to world. */
  transform: GraphDataView<'float32'>;
  /** One word per frame. Zero excludes all lifted geometry in that frame. */
  validity?: GraphDataView<'uint32'>;
};

export type GPUObjectTracks3DOutput = {
  /** Packed [object, frame, word] with one shared four-word video stamp per row. */
  frameStamps: GraphDataView<'uint32'>;
  /** Stable object ID for each row. 0xffffffff marks a malformed input ID table. */
  objectId: GraphDataView<'uint32'>;
  /** Coordinate-wise median in metres. Missing rows contain three NaNs. */
  xyz: GraphDataView<'float32x3'>;
  /** Backward difference from the most recent observed row of this object, in metres/second. */
  velocity: GraphDataView<'float32x3'>;
  /** One for a finite velocity. Undefined velocity contains three NaNs. */
  velocityValidity: GraphDataView<'uint32'>;
  /** One when at least one 3D observation contributes to xyz. */
  validity: GraphDataView<'uint32'>;
  /** One for every missing 3D observation row, including leading and trailing gaps. */
  gap: GraphDataView<'uint32'>;
  /** One on a gap with hidden-query evidence and no visible, in-frame query for this object. */
  occlusion: GraphDataView<'uint32'>;
  /** Number of lifted observations contributing to the median. */
  pointCount: GraphDataView<'uint32'>;
  /** complete certifies ordered IDs and frame stamps and any supplied inputComplete (exactly one). */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUObjectTracks3DProps = {
  id?: string;
  /** Aligned frame grids with integer pixel centres. The top-left centre is (0, 0). */
  grid: Readonly<{width: number; height: number}>;
  frameCount: number;
  /** Strictly ascending unique IDs in [0, 0xfffffffe], one per output slot. */
  objectIds: GraphDataView<'uint32'>;
  /** Packed [frame, word] shared four-word stamps. Frame indices and signed microsecond times increase strictly. */
  frameStamps: GraphDataView<'uint32'>;
  /** Local Cartesian metric in metres. Camera axes are used when cameraToWorld is omitted. */
  spatialContext?: GPUSpatialContext;
  geometry: GPUObjectTracks3DGeometry;
  /**
   * Packed [frame, y, x]. Zero-based slots index objectIds or the optional per-frame mapping.
   * Use labelEncoding 'object-id' for labels that already hold stable IDs.
   * 0xffffffff is background in either encoding.
   */
  labels?: GraphDataView<'uint32'>;
  /** Defaults to 'slot'. 'object-id' permits direct labels from stable-ID producers. */
  labelEncoding?: 'slot' | 'object-id';
  /**
   * Optional packed [frame, label slot] stable IDs for a zero-based label raster.
   * Each frame has the same positive slot count. Out-of-range labels and mappings to
   * 0xffffffff or unselected IDs contribute no samples. Zero is a valid ID.
   */
  labelSlotObjectIds?: GraphDataView<'uint32'>;
  pointTracks?: GPUObjectTracks3DPointTracks;
  cameraToWorld?: GPUObjectTracks3DPoses;
  /** Optional one-word upstream certificate for the whole clip. Partial rows remain readable. */
  inputComplete?: GPUStatusScalar;
  /** Caller-owned, packed destinations in [object, frame] order. */
  output: GPUObjectTracks3DOutput;
};

export const OBJECT_TRACKS_3D_OUTPUT_FIELDS = [
  'frameStamps',
  'objectId',
  'xyz',
  'velocity',
  'velocityValidity',
  'validity',
  'gap',
  'occlusion',
  'pointCount',
  'status'
] as const;
export const OBJECT_TRACKS_3D_STATUS_FIELDS = ['complete'] as const;

type TracksViewFormat = 'uint32' | 'float32' | 'float32x3' | 'float32x4';

/**
 * Lifts labeled pixels and/or point queries to fixed-length object trajectories. If both
 * sources are supplied, each valid labeled pixel and each valid query contributes one
 * sample, including repeated observations of the same pixel. A visible query uses its
 * containing pixel's geometry. Depth lifting retains the fractional query ray.
 * Frame poses rotate samples before taking the median in each world axis. Translation is
 * added when publishing XYZ and differenced separately for velocity.
 *
 * Compile-time: grid dimensions, counts, coordinate contexts and view topology.
 * Per-frame: contents of every input view, including intrinsics, identities and frame stamps.
 */
export class GPUObjectTracks3D implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ObjectTracks3DPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUObjectTracks3DProps) {
    this.plan = resolveObjectTracks3DProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, sampleCount, rowCount, frameCount, cameraToWorld, views} = this.plan;
    const {device} = graph;
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    for (const [name, view] of Object.entries(views)) {
      if (!view) continue;
      const prefix = 4 * getViewElementOffset(view);
      validateMaximumCount(
        id,
        `${name} buffer bytes`,
        view.buffer.byteLength,
        device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        prefix + view.length * view.rowByteLength,
        'use a smaller view'
      );
    }
    // These bound all graph-owned storage, including 32-bit sort and prefix-scan bindings.
    validateGPUStorageBindingByteLength(
      device,
      id,
      'lifted sample XYZ scratch',
      12 * sampleCount,
      'use a smaller clip'
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      'trajectory XYZ scratch',
      (cameraToWorld ? 24 : 12) * rowCount,
      'reduce the frame or object count'
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      'frame motion scratch',
      4 * OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT * frameCount,
      'use a smaller clip'
    );
    const nodes = createObjectTracks3DNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export type ObjectTracks3DPlan = ReturnType<typeof resolveObjectTracks3DProps>;

function resolveObjectTracks3DProps(props: GPUObjectTracks3DProps) {
  const {
    id = OBJECT_TRACKS_3D_ID,
    grid,
    frameCount,
    objectIds,
    frameStamps,
    spatialContext,
    geometry,
    labels,
    labelEncoding = 'slot',
    labelSlotObjectIds,
    pointTracks,
    cameraToWorld,
    inputComplete,
    output
  } = captureConstructionFields(props, [
    'id',
    'grid',
    'frameCount',
    'objectIds',
    'frameStamps',
    'spatialContext',
    'geometry',
    'labels',
    'labelEncoding',
    'labelSlotObjectIds',
    'pointTracks',
    'cameraToWorld',
    'inputComplete',
    'output'
  ]);
  const {width, height, pixelsPerFrame, pixelCount} = resolveObjectTracks3DGrid(
    id,
    grid,
    frameCount
  );

  validateTrackView(id, 'objectIds', objectIds, 'uint32');
  const objectCount = objectIds.length;
  validateCapacity(id, 'objectIds.length', objectCount, 1, MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT);
  validateTrackView(
    id,
    'frameStamps',
    frameStamps,
    'uint32',
    frameCount * GPU_FRAME_STAMP_LAYOUT.wordCount
  );
  const resolvedSpatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
  );
  validateRequirement(
    id,
    resolvedSpatialContext.units === 'meters',
    "spatialContext.units must be 'meters'"
  );

  validateRequirement(
    id,
    labels !== undefined || pointTracks !== undefined,
    'labels or pointTracks must be supplied'
  );
  validateOption(id, 'labelEncoding', labelEncoding, ['slot', 'object-id']);
  if (labels !== undefined) validateTrackView(id, 'labels', labels, 'uint32', pixelCount);
  let labelSlotCount = 0;
  if (labelSlotObjectIds !== undefined) {
    validateRequirement(id, labels !== undefined, 'labelSlotObjectIds requires labels');
    validateRequirement(
      id,
      labelEncoding === 'slot',
      "labelSlotObjectIds requires labelEncoding 'slot'"
    );
    validateTrackView(id, 'labelSlotObjectIds', labelSlotObjectIds, 'uint32');
    labelSlotCount = labelSlotObjectIds.length / frameCount;
    validateCapacity(
      id,
      'labelSlotObjectIds.length / frameCount',
      labelSlotCount,
      1,
      Math.floor(MAXIMUM_OBJECT_TRACKS_3D_LABEL_SLOT_WORD_COUNT / frameCount)
    );
  }
  const tracks =
    pointTracks === undefined ? undefined : snapshotPointTracks(id, pointTracks, frameCount);
  const maskSampleCount = labels === undefined ? 0 : pixelCount;
  const trackSampleCount = (tracks?.queryCount ?? 0) * frameCount;
  const sampleCount = maskSampleCount + trackSampleCount;
  validateMaximumCount(
    id,
    'labels.length + pointTracks.queryCount × frameCount',
    sampleCount,
    MAXIMUM_OBJECT_TRACKS_3D_SAMPLE_COUNT
  );

  const sourceGeometry = snapshotGeometry(id, geometry, pixelCount, frameCount);
  const poses =
    cameraToWorld === undefined ? undefined : snapshotPoses(id, cameraToWorld, frameCount);
  if (inputComplete !== undefined)
    validateTrackView(id, 'inputComplete', inputComplete, 'uint32', 1);
  const rowCount = objectCount * frameCount;
  const result = snapshotOutput(id, output, rowCount);
  const inputViews = {
    objectIds,
    frameStamps,
    labels,
    labelSlotObjectIds,
    'geometry.validity': sourceGeometry.validity,
    'geometry.depth': sourceGeometry.kind === 'depth' ? sourceGeometry.depth : undefined,
    'geometry.intrinsics': sourceGeometry.kind === 'depth' ? sourceGeometry.intrinsics : undefined,
    'geometry.pointMap': sourceGeometry.kind === 'point-map' ? sourceGeometry.pointMap : undefined,
    'pointTracks.positions': tracks?.positions,
    'pointTracks.occlusion': tracks?.occlusion,
    'pointTracks.validity': tracks?.validity,
    'pointTracks.objectIds': tracks?.objectIds,
    'cameraToWorld.transform': poses?.transform,
    'cameraToWorld.validity': poses?.validity,
    inputComplete
  };
  const outputViews = {
    'output.frameStamps': result.frameStamps,
    'output.objectId': result.objectId,
    'output.xyz': result.xyz,
    'output.velocity': result.velocity,
    'output.velocityValidity': result.velocityValidity,
    'output.validity': result.validity,
    'output.gap': result.gap,
    'output.occlusion': result.occlusion,
    'output.pointCount': result.pointCount,
    'output.status.complete': result.status.complete
  };
  validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.velocity': result.velocity, 'output.velocityValidity': result.velocityValidity},
    {'output.validity': result.validity}
  );

  // Two metadata, one lift, two commands per axis, one segment lookup and five publication commands.
  const localNodeCount = 15 + (labels ? 1 : 0) + (tracks ? 2 : 0) + (poses ? 1 : 0);
  const estimatedCommandNodeCount =
    localNodeCount +
    6 * OBJECT_TRACKS_3D_SORT_NODE_ALLOWANCE +
    OBJECT_TRACKS_3D_SCAN_NODE_ALLOWANCE;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    width,
    height,
    pixelsPerFrame,
    frameCount,
    objectCount,
    objectIds,
    frameStamps,
    labels,
    labelEncoding,
    labelSlotObjectIds,
    labelSlotCount,
    maskSampleCount,
    trackSampleCount,
    sampleCount,
    rowCount,
    geometry: sourceGeometry,
    pointTracks: tracks,
    cameraToWorld: poses,
    inputComplete,
    output: result,
    estimatedCommandNodeCount,
    views: {...inputViews, ...outputViews}
  };
}

function snapshotGeometry(
  id: string,
  geometry: GPUObjectTracks3DGeometry,
  pixelCount: number,
  frameCount: number
): GPUObjectTracks3DGeometry {
  const ports: GeometryViews = geometry;
  validateRequirement(
    id,
    typeof ports === 'object' && ports !== null,
    "geometry.kind must be 'depth' or 'point-map'"
  );
  const {kind, validity} = captureConstructionFields(ports, ['kind', 'validity']);
  validateRequirement(
    id,
    kind === 'depth' || kind === 'point-map',
    "geometry.kind must be 'depth' or 'point-map'"
  );
  if (validity !== undefined) {
    validateTrackView(id, 'geometry.validity', validity, 'uint32', pixelCount);
  }
  if (kind === 'depth') {
    const {depth, intrinsics} = captureConstructionFields(ports, ['depth', 'intrinsics']);
    validateTrackView(id, 'geometry.depth', depth, 'float32', pixelCount);
    validateTrackView(id, 'geometry.intrinsics', intrinsics, 'float32x4', frameCount);
    return {kind: 'depth', depth, intrinsics, validity};
  }
  const {pointMap} = captureConstructionFields(ports, ['pointMap']);
  validateTrackView(id, 'geometry.pointMap', pointMap, 'float32x3', pixelCount);
  return {kind: 'point-map', pointMap, validity};
}

function snapshotPointTracks(
  id: string,
  pointTracks: GPUObjectTracks3DPointTracks,
  frameCount: number
): GPUObjectTracks3DPointTracks {
  validateRequirement(
    id,
    typeof pointTracks === 'object' && pointTracks !== null,
    'pointTracks must supply queryCount, positions, occlusion, validity and objectIds'
  );
  const tracks = captureConstructionFields(pointTracks, [
    'queryCount',
    'positions',
    'occlusion',
    'validity',
    'objectIds'
  ]);
  validateCapacity(
    id,
    'pointTracks.queryCount',
    tracks.queryCount,
    1,
    MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT
  );
  const trackRows = tracks.queryCount * frameCount;
  validateTrackView(id, 'pointTracks.positions', tracks.positions, 'float32', 2 * trackRows);
  validateTrackView(id, 'pointTracks.occlusion', tracks.occlusion, 'float32', trackRows);
  validateTrackView(id, 'pointTracks.validity', tracks.validity, 'uint32', trackRows);
  validateTrackView(id, 'pointTracks.objectIds', tracks.objectIds, 'uint32', tracks.queryCount);
  return tracks;
}

function snapshotPoses(
  id: string,
  cameraToWorld: GPUObjectTracks3DPoses,
  frameCount: number
): GPUObjectTracks3DPoses {
  validateRequirement(
    id,
    typeof cameraToWorld === 'object' && cameraToWorld !== null,
    'cameraToWorld must supply a transform'
  );
  const poses = captureConstructionFields(cameraToWorld, ['transform', 'validity']);
  validateTrackView(
    id,
    'cameraToWorld.transform',
    poses.transform,
    'float32',
    frameCount * GPU_POSE_RECORD_LAYOUT.wordCount
  );
  if (poses.validity !== undefined) {
    validateTrackView(id, 'cameraToWorld.validity', poses.validity, 'uint32', frameCount);
  }
  return poses;
}

function snapshotOutput(
  id: string,
  output: GPUObjectTracks3DOutput,
  rowCount: number
): GPUObjectTracks3DOutput {
  validateRequirement(
    id,
    typeof output === 'object' && output !== null,
    'output must supply caller-owned trajectory views'
  );
  const result = captureConstructionFields(output, OBJECT_TRACKS_3D_OUTPUT_FIELDS);
  validateRequirement(
    id,
    typeof result.status === 'object' && result.status !== null,
    'output.status must supply a complete destination'
  );
  const status = captureWritableStatusFields(id, result.status, OBJECT_TRACKS_3D_STATUS_FIELDS);
  validateTrackView(
    id,
    'output.frameStamps',
    result.frameStamps,
    'uint32',
    rowCount * GPU_FRAME_STAMP_LAYOUT.wordCount
  );
  validateTrackView(id, 'output.xyz', result.xyz, 'float32x3', rowCount);
  validateTrackView(id, 'output.velocity', result.velocity, 'float32x3', rowCount);
  for (const name of [
    'objectId',
    'velocityValidity',
    'validity',
    'gap',
    'occlusion',
    'pointCount'
  ] as const) {
    validateTrackView(id, `output.${name}`, result[name], 'uint32', rowCount);
  }
  validateTrackView(id, 'output.status.complete', status.complete, 'uint32', 1);
  return {...result, status: {complete: status.complete}};
}

function validateTrackView<Format extends TracksViewFormat>(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  format: Format,
  length?: number
): asserts view is GraphDataView<Format> {
  validateRequirement(id, view != null, `${name} must supply a packed ${format} view`);
  validateSinglePackedView(view, [format], {id, contributor: 'GPUObjectTracks3D'}, name);
  if (length !== undefined) validateCapacity(id, `${name}.length`, view.length, length, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}
