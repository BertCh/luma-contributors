// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {GPUDepthUnprojection} from '../../../../modules/analysis/src/raster-analysis/depth-unprojection/index';
import {
  getGPUObjectBoxes3DParameterValues,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS,
  GPUObjectBoxes3D
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPU_OBJECT_BOX_TRANSFORM_FLAGS,
  GPUObjectBoxTransform
} from '../../../../modules/analysis/src/pointcloud-analysis/object-box-transform/index';
import {addWalkaroundKernel, getBindings} from './kernels';
import type {Column, WalkaroundBuffers, WalkaroundColumns, WalkaroundGraph} from './resources';
import {IMAGE, PIXELS} from './scene';

const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
export const OBJECT_COUNT = 3;
const LIVE_ASSOCIATION_RADIUS_METRES = 0.35;
const WITHHELD_GEOMETRY =
  GPU_OBJECT_BOX_FLAGS.uncertifiedGeometry |
  GPU_OBJECT_BOX_FLAGS.invalidParameters |
  GPU_OBJECT_BOX_TRANSFORM_FLAGS.invalidPose |
  GPU_OBJECT_BOX_TRANSFORM_FLAGS.nonRigidTransform;
export const OBJECT_RECORD_WGSL = /* wgsl */ `
const RECORD_STRIDE = ${layout.strideWords}u;
const RECORD_STATUS = ${layout.status}u;
const RECORD_CENTER = ${layout.center}u;
`;

export function initialObjectRecords(): Uint32Array {
  const records = new Uint32Array(OBJECT_COUNT * layout.strideWords);
  for (let row = 0; row < OBJECT_COUNT; row++) {
    const start = row * layout.strideWords;
    const missingFloat = 0x7fc00000;
    for (const vector of [layout.center, layout.size, layout.up]) {
      records.fill(missingFloat, start + vector, start + vector + 3);
    }
    records[start + layout.yaw] = missingFloat;
    records[start + layout.status] = GPU_OBJECT_BOX_STATUS.tooFewPoints;
    records[start + layout.classId] = GPU_BACKGROUND_LABEL;
    records[start + layout.objectId] = GPU_BACKGROUND_LABEL;
  }
  return records;
}

function addFittedMapBoxes(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns,
  labels: Column<'uint32'>,
  observationComplete = columns.cameraAvailability
) {
  const buffer = buffers.column.bind(buffers);
  const cameraBoxes = columns.cameraBoxRecords;
  const worldBoxes = buffer('new-map-object-boxes', 'uint32', OBJECT_COUNT * layout.strideWords);
  const points = graph.view(buffer('camera-object-points', 'float32x3', PIXELS));
  const pointValidity = graph.view(buffer('camera-object-point-validity', 'uint32', PIXELS));
  graph.add(
    new GPUDepthUnprojection({
      id: 'walkaround-unproject-box-points',
      grid: IMAGE,
      intrinsics: graph.view(columns.intrinsics),
      inputComplete: graph.view(observationComplete),
      depth: {
        id: 'object-depth',
        format: 'float32',
        storage: {kind: 'buffer', values: graph.view(columns.depth)},
        validity: graph.view(columns.mapDepthValidity)
      },
      output: {
        positions: points,
        validity: pointValidity,
        pixelRows: graph.view(buffer('object-pixel-rows', 'uint32', PIXELS)),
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
  const settings = getGPUObjectBoxes3DParameterValues({lowerPercentile: 0, upperPercentile: 1});
  const parameters = buffer('walkaround-box-fit-parameters', 'float32', settings.length, settings);
  addWalkaroundKernel(
    graph,
    'orient-box-fit-up-in-camera',
    1,
    [...getBindings(columns, ['cameraToWorld'], []), ['boxParameters', parameters, 'write']],
    /* wgsl */ `
  let up = transpose(poseRecordRotation(load_cameraToWorld(cameraToWorldOffset))) * vec3f(0.0, -1.0, 0.0);
  boxParameters[0] = up.x;
  boxParameters[1] = up.y;
  boxParameters[2] = up.z;
`,
    GPU_CAMERA_GEOMETRY_WGSL + getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose')
  );
  graph.add(
    new GPUObjectBoxes3D({
      grid: IMAGE,
      objectCount: OBJECT_COUNT,
      labels: graph.view(labels),
      pointMap: points,
      validity: pointValidity,
      parameters: graph.view(parameters),
      output: {boxes: graph.view(cameraBoxes)}
    })
  );
  graph.add(
    new GPUObjectBoxTransform({
      objectCount: OBJECT_COUNT,
      boxes: graph.view(cameraBoxes),
      sourceToTarget: graph.view(columns.cameraToWorld),
      output: {boxes: graph.view(worldBoxes)}
    })
  );
  return worldBoxes;
}

const OBSERVATION_WGSL =
  OBJECT_RECORD_WGSL +
  /* wgsl */ `
const OBJECT_COUNT = ${OBJECT_COUNT}u;
const MISSING_ID = ${GPU_BACKGROUND_LABEL}u;
const RECORD_ID = ${layout.objectId}u;
const CAMERA_AVAILABLE = ${GPU_CAMERA_AVAILABILITY.available}u;

fn usableObservation(record: u32) -> bool {
  return currentBoxes[record + RECORD_STATUS] <= ${GPU_OBJECT_BOX_STATUS.partial}u &&
    (currentBoxes[record + ${layout.flags}u] & ${WITHHELD_GEOMETRY}u) == 0u;
}

fn retainObservation(sourceWord: u32, slot: u32) {
  let destination = slot * RECORD_STRIDE;
  for (var word = 0u; word < RECORD_STRIDE; word++) {
    objectRecords[destination + word] = currentBoxes[sourceWord + word];
  }
  objectRecords[destination + RECORD_ID] = slot;
  // The visible fit remains a partial observation of the object.
  objectRecords[destination + RECORD_STATUS] = ${GPU_OBJECT_BOX_STATUS.partial}u;
  let stamp = slot * ${GPU_FRAME_STAMP_LAYOUT.wordCount}u;
  for (var word = 0u; word < ${GPU_FRAME_STAMP_LAYOUT.wordCount}u; word++) {
    objectStamps[stamp + word] = frameStamp[word];
  }
}
`;

/** Replay labels already designate stable fixture object slots. */
export function addObservedObjectRecords(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns
): void {
  const worldBoxes = addFittedMapBoxes(graph, buffers, columns, columns.labels);
  addWalkaroundKernel(
    graph,
    'publish-map-boxes',
    OBJECT_COUNT,
    [
      ['currentBoxes', worldBoxes],
      ...getBindings(
        columns,
        ['cameraAvailability', 'frameStamp'],
        ['objectRecords', 'objectStamps']
      )
    ],
    /* wgsl */ `
  let record = index * RECORD_STRIDE;
  if (cameraAvailability[0] == CAMERA_AVAILABLE && usableObservation(record)) {
    retainObservation(record, index);
  }
`,
    OBSERVATION_WGSL
  );
}

/** Turn ephemeral live component labels into bounded, persistent map slots on the GPU. */
export function addLiveObjectObservations(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns,
  componentLabels: Column<'uint32'>,
  observationComplete?: Column<'uint32'>
) {
  const worldBoxes = addFittedMapBoxes(
    graph,
    buffers,
    columns,
    componentLabels,
    observationComplete
  );
  const componentSlots = buffers.column('live-component-slots', 'uint32', OBJECT_COUNT);
  const stableLabels = buffers.column('fresh-live-stable-labels', 'uint32', PIXELS);
  addWalkaroundKernel(
    graph,
    'associate-observed-map-boxes',
    1,
    [
      ['currentBoxes', worldBoxes],
      ['componentSlots', componentSlots, 'write'],
      ...(observationComplete ? [['observationComplete', observationComplete] as const] : []),
      ...getBindings(
        columns,
        ['cameraAvailability', 'frameStamp'],
        ['objectRecords', 'objectStamps']
      )
    ],
    /* wgsl */ `
  for (var component = 0u; component < OBJECT_COUNT; component++) { componentSlots[component] = MISSING_ID; }
  if (cameraAvailability[0] != CAMERA_AVAILABLE ${observationComplete ? '|| observationComplete[0] != 1u' : ''}) { return; }

  var occupied: array<bool, ${OBJECT_COUNT}>;
  var candidateSlot: array<u32, ${OBJECT_COUNT}>;
  var candidateCount: array<u32, ${OBJECT_COUNT}>;
  var contenderCount: array<u32, ${OBJECT_COUNT}>;
  for (var slot = 0u; slot < OBJECT_COUNT; slot++) {
    occupied[slot] = objectRecords[slot * RECORD_STRIDE + RECORD_ID] == slot;
  }
  for (var component = 0u; component < OBJECT_COUNT; component++) {
    let sourceWord = component * RECORD_STRIDE;
    if (!usableObservation(sourceWord)) { continue; }
    let source = observationCenter(sourceWord);
    for (var slot = 0u; slot < OBJECT_COUNT; slot++) {
      if (!occupied[slot]) { continue; }
      let difference = source - retainedCenter(slot * RECORD_STRIDE);
      if (dot(difference, difference) <= ${LIVE_ASSOCIATION_RADIUS_METRES ** 2}) {
        candidateSlot[component] = slot;
        candidateCount[component]++;
        contenderCount[slot]++;
      }
    }
  }
  // Use the pre-update contenders for every existing slot, independent of publication order.
  for (var component = 0u; component < OBJECT_COUNT; component++) {
    let sourceWord = component * RECORD_STRIDE;
    if (!usableObservation(sourceWord)) { continue; }
    var slot = MISSING_ID;
    if (candidateCount[component] == 1u && contenderCount[candidateSlot[component]] == 1u) {
      slot = candidateSlot[component];
    } else if (candidateCount[component] == 0u) {
      for (var freeSlot = 0u; freeSlot < OBJECT_COUNT; freeSlot++) {
        if (!occupied[freeSlot]) { slot = freeSlot; break; }
      }
    }
    if (slot != MISSING_ID) {
      occupied[slot] = true;
      componentSlots[component] = slot;
      retainObservation(sourceWord, slot);
    }
  }
`,
    OBSERVATION_WGSL +
      /* wgsl */ `
fn observationCenter(record: u32) -> vec3f {
  let start = record + RECORD_CENTER;
  return bitcast<vec3f>(vec3u(currentBoxes[start], currentBoxes[start + 1u], currentBoxes[start + 2u]));
}
fn retainedCenter(record: u32) -> vec3f {
  let start = record + RECORD_CENTER;
  return bitcast<vec3f>(vec3u(objectRecords[start], objectRecords[start + 1u], objectRecords[start + 2u]));
}
`
  );
  addWalkaroundKernel(
    graph,
    'publish-stable-live-labels',
    PIXELS,
    [
      ['componentLabels', componentLabels],
      ['componentSlots', componentSlots],
      ['stableLabels', stableLabels, 'write']
    ],
    /* wgsl */ `
  let component = componentLabels[index];
  stableLabels[index] = ${GPU_BACKGROUND_LABEL}u;
  if (component < ${OBJECT_COUNT}u) { stableLabels[index] = componentSlots[component]; }
`
  );
  return {stableLabels, componentSlots};
}
