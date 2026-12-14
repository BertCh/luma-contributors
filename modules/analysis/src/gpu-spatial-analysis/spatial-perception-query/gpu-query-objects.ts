// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPUCompaction, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL
} from '../../analysis-core/contracts/camera-geometry';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_AXES_WGSL,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS
} from '../../pointcloud-analysis/object-boxes-3d/index';
import {
  OBJECT_BOX_YAW_MAXIMUM,
  OBJECT_BOX_YAW_MINIMUM
} from '../../pointcloud-analysis/object-boxes-3d/object-box-record';
import {OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH} from '../../pointcloud-analysis/object-relations/object-relations-parameters';
import {
  GPU_OBJECT_RELATION_FLAGS,
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT
} from '../../pointcloud-analysis/object-relations/index';
import type {GPUQueryScene, GPUQueryStatusViews, GPUQueryUintView} from './gpu-query-scene-ports';
import {asFloatWords, GPUQueryScope, MISSING_ID, readWords, writeWords} from './gpu-query-scope';
import type {
  SpatialQueryMedia,
  SpatialQueryObject,
  SpatialQueryEvidence,
  SpatialQueryStatus
} from './spatial-query-stages';
import {getQueryTimestampMicroseconds} from './spatial-query-stages';

export const MAXIMUM_GPU_QUERY_OBJECTS = GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT;
export const QUERY_OBJECT_CENTER_COMPLETE_WORD = 8;
// GPUTextPointing publishes up to the detector's top 300 rows. Only its live prefix is gathered.
const MAXIMUM_TEXT_POINTING_ROWS = 300;
const BOX_RECORD_OFFSET = 2;
const POINT_OFFSET = BOX_RECORD_OFFSET + BOX.strideWords;
const PROJECTED_CENTER_OFFSET = POINT_OFFSET + 2;
const ROTATION_OFFSET = PROJECTED_CENTER_OFFSET + 2;
const RESULT_STRIDE = ROTATION_OFFSET + 9;
const BOX_STATUS: Readonly<Record<number, SpatialQueryObject['geometryStatus']>> = {
  [GPU_OBJECT_BOX_STATUS.ok]: 'ok',
  [GPU_OBJECT_BOX_STATUS.partial]: 'partial',
  [GPU_OBJECT_BOX_STATUS.tooFewPoints]: 'too-few-points',
  [GPU_OBJECT_BOX_STATUS.degenerate]: 'degenerate'
};
const RELATION_NAMES = [
  [GPU_OBJECT_RELATION_FLAGS.above, 'above'],
  [GPU_OBJECT_RELATION_FLAGS.below, 'below'],
  [GPU_OBJECT_RELATION_FLAGS.on, 'on'],
  [GPU_OBJECT_RELATION_FLAGS.inside, 'inside'],
  [GPU_OBJECT_RELATION_FLAGS.left, 'left'],
  [GPU_OBJECT_RELATION_FLAGS.right, 'right'],
  [GPU_OBJECT_RELATION_FLAGS.inFront, 'in-front'],
  [GPU_OBJECT_RELATION_FLAGS.behind, 'behind'],
  [GPU_OBJECT_RELATION_FLAGS.nearestOfClass, 'nearest-of-class'],
  [GPU_OBJECT_RELATION_FLAGS.visible, 'visible']
] as const;
const SCENE_WIDE_RELATIONS: ReadonlySet<string> = new Set(['nearest-of-class', 'visible']);

export type QueryObjectRows = {
  read: () => Promise<
    SpatialQueryEvidence<readonly {object: SpatialQueryObject; labelValue: number}[]>
  >;
};

const BOX_IDENTITY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GPU_OBJECT_BOX_AXES_WGSL}
const MISSING_ID: u32 = ${GPU_BACKGROUND_LABEL}u;
const NAN_WORD: u32 = 0x7fc00000u;
override OBJECT_COUNT: u32;
fn boxIsUsable(boxWord: u32) -> bool {
  let status = boxWords[boxWord + ${BOX.status}u];
  if (status != ${GPU_OBJECT_BOX_STATUS.ok}u && status != ${GPU_OBJECT_BOX_STATUS.partial}u) {
    return false;
  }
  for (var axis = 0u; axis < 3u; axis++) {
    let centerValue = bitcast<f32>(boxWords[boxWord + ${BOX.center}u + axis]);
    let sizeValue = bitcast<f32>(boxWords[boxWord + ${BOX.size}u + axis]);
    if (!isFiniteValue(centerValue) || !isFiniteValue(sizeValue) || sizeValue <= 0.0) {
      return false;
    }
  }
  let yaw = bitcast<f32>(boxWords[boxWord + ${BOX.yaw}u]);
  let upWord = boxWord + ${BOX.up}u;
  let up = bitcast<vec3f>(vec3u(boxWords[upWord], boxWords[upWord + 1u], boxWords[upWord + 2u]));
  let upSquared = dot(up, up);
  let minimumFrameLengthSquared = ${OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH ** 2};
  if (!isFiniteValue(yaw) || yaw < ${OBJECT_BOX_YAW_MINIMUM} || yaw > ${OBJECT_BOX_YAW_MAXIMUM} ||
      !isFiniteValue(upSquared) || upSquared < minimumFrameLengthSquared) {
    return false;
  }
  let perpendicular = cross(up, getObjectBoxYawSeed(up));
  return dot(perpendicular, perpendicular) >= minimumFrameLengthSquared * upSquared;
}
fn boxIsComplete(boxWord: u32) -> bool {
  return boxWords[boxWord + ${BOX.status}u] == ${GPU_OBJECT_BOX_STATUS.ok}u &&
    (boxWords[boxWord + ${BOX.flags}u] & ~${GPU_OBJECT_BOX_FLAGS.occupied}u) == 0u;
}
fn findObject(objectId: u32) -> u32 {
  // A graphical relation table has at most 128 rows. Refuse ambiguous IDs.
  var result = MISSING_ID;
  for (var slot = 0u; slot < ${MAXIMUM_GPU_QUERY_OBJECTS}u; slot++) {
    if (slot >= OBJECT_COUNT) { break; }
    if (objectIds[objectIdsOffset + slot * 2u] == objectId) {
      if (result != MISSING_ID) { return MISSING_ID; }
      result = slot;
    }
  }
  return result;
}
`;

const WRITE_BOX_WGSL = /* wgsl */ `
${BOX_IDENTITY_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('cameraWords', 'pinhole', 'loadBoxCamera')}
override HAS_CAMERA: u32;
fn writeObject(row: u32, resultWord: u32) {
  answerWords[resultWord] = MISSING_ID;
  if (row >= OBJECT_COUNT) { return; }
  let identityWord = objectIdsOffset + row * 2u;
  let boxWord = boxWordsOffset + row * ${BOX.strideWords}u;
  answerWords[resultWord] = objectIds[identityWord];
  answerWords[resultWord + 1u] = objectIds[identityWord + 1u];
  // Preserve the original record alongside query-only raster coordinates and rotation.
  for (var word = 0u; word < ${BOX.strideWords}u; word++) {
    answerWords[resultWord + ${BOX_RECORD_OFFSET}u + word] = boxWords[boxWord + word];
  }
  for (var word = ${POINT_OFFSET}u; word < ${RESULT_STRIDE}u; word++) {
    answerWords[resultWord + word] = NAN_WORD;
  }
  if (HAS_CAMERA == 0u || !boxIsUsable(boxWord)) { return; }
  let centerWord = boxWord + ${BOX.center}u;
  let center = vec3f(bitcast<f32>(boxWords[centerWord]), bitcast<f32>(boxWords[centerWord + 1u]),
    bitcast<f32>(boxWords[centerWord + 2u]));
  if (center.z <= 0.0) { return; }
  let yawAngle = bitcast<f32>(boxWords[boxWord + ${BOX.yaw}u]);
  let upWord = boxWord + ${BOX.up}u;
  let upAxis = vec3f(bitcast<f32>(boxWords[upWord]), bitcast<f32>(boxWords[upWord + 1u]),
    bitcast<f32>(boxWords[upWord + 2u]));
  let basis = getObjectBoxAxes(upAxis, yawAngle);
  let heading = basis[0];
  let upDirection = basis[1];
  // Reverse the record's final axis for a proper rotation. Symmetric box extents are unchanged.
  let third = -basis[2];
  let pixel = projectPinhole(center, loadBoxCamera(cameraWordsOffset));
  answerWords[resultWord + ${PROJECTED_CENTER_OFFSET}u] = bitcast<u32>(pixel.x);
  answerWords[resultWord + ${PROJECTED_CENTER_OFFSET + 1}u] = bitcast<u32>(pixel.y);
  for (var axis = 0u; axis < 3u; axis++) {
    let rotationWord = resultWord + ${ROTATION_OFFSET}u + axis * 3u;
    answerWords[rotationWord] = bitcast<u32>(heading[axis]);
    answerWords[rotationWord + 1u] = bitcast<u32>(upDirection[axis]);
    answerWords[rotationWord + 2u] = bitcast<u32>(third[axis]);
  }
}
`;

export function queryPixel(
  media: SpatialQueryMedia & {readonly mediaIndex: number},
  x: number,
  y: number
) {
  const {mediaIndex, ...metadata} = media;
  let canonicalMedia: SpatialQueryMedia = metadata;
  if (metadata.kind === 'video') {
    const timestampMicroseconds = getQueryTimestampMicroseconds(metadata);
    validateRequirement(
      'spatial-perception-query',
      timestampMicroseconds !== undefined,
      'media.timestampMicroseconds must be an integer timestamp in microseconds'
    );
    canonicalMedia = {
      kind: 'video',
      width: metadata.width,
      height: metadata.height,
      frameIndex: metadata.frameIndex,
      timestampMicroseconds
    };
  }
  return {mm_ix: mediaIndex, x, y, media: canonicalMedia, pixelOrigin: 'center'} as const;
}

export function captureQueryObjects(
  scope: GPUQueryScope,
  objects: NonNullable<GPUQueryScene['objects']>
) {
  const count = objects.identities.length;
  validateCapacity(scope.id, 'objects.identities.length', count, 0, MAXIMUM_GPU_QUERY_OBJECTS);
  scope.check('objects.identities', objects.identities, 'uint32x2', count);
  scope.check('objects.boxes', objects.boxes, 'uint32', count * BOX.strideWords);
  const classNames: ReadonlyMap<number, string> = new Map(objects.classNames);
  const names = new Set<string>();
  for (const [classId, name] of classNames) {
    validateCapacity(scope.id, 'objects.classNames class ID', classId, 0, MISSING_ID - 1);
    validateRequirement(
      scope.id,
      !names.has(name),
      `objects.classNames must have unique names (duplicate "${name}")`
    );
    names.add(name);
  }
  return {...objects, classNames, count};
}
type QueryObjects = ReturnType<typeof captureQueryObjects>;

function classSelection(scope: GPUQueryScope, objects: QueryObjects, className?: string) {
  const {count} = objects;
  const classId =
    className === undefined
      ? undefined
      : (Array.from(objects.classNames).find(([, name]) => name === className)?.[0] ?? MISSING_ID);
  const flags = createTransientView(scope.graph, scope.name('class-membership'), 'uint32', count);
  const rows = createTransientView(scope.graph, scope.name('box-rows'), 'uint32', count);
  scope.kernel('filter-class', {
    invocationCount: count,
    constants: {CLASS_ID: classId ?? MISSING_ID, FILTER_CLASS: Number(classId !== undefined)},
    declarations: 'override CLASS_ID: u32; override FILTER_CLASS: u32;',
    bindings: [
      readWords('objectIds', objects.identities),
      readWords('boxWords', objects.boxes),
      writeWords('flags', flags),
      writeWords('rows', rows)
    ],
    body: `
let objectId = objectIds[objectIdsOffset + 2u * index];
let classId = boxWords[boxWordsOffset + ${BOX.strideWords}u * index + ${BOX.classId}u];
let matches = FILTER_CLASS == 0u || (CLASS_ID != ${GPU_BACKGROUND_LABEL}u && classId == CLASS_ID);
flags[flagsOffset + index] = u32(objectId != ${GPU_BACKGROUND_LABEL}u && matches);
rows[rowsOffset + index] = index;
`
  });
  return {flags, rows};
}

export function countQueryObjects(scope: GPUQueryScope, objects: QueryObjects, className: string) {
  const status = scope.status(queryStatusWithoutRequiredCount(objects.status));
  if (objects.count === 0) return {read: async () => ({value: 0, status: await status()})};
  const {flags} = classSelection(scope, objects, className);
  const count = scope.output('class-count', 1);
  scope.graph.add(
    new GPUReduction({
      id: scope.name('reduce-class-count'),
      input: flags,
      output: count.view,
      operation: 'sum'
    })
  );
  return {read: async () => ({value: (await count.read())[0], status: await status()})};
}

/** A scene's required row count does not describe a filtered selection, pair or endpoint. */
export function queryStatusWithoutRequiredCount(
  status?: GPUQueryStatusViews
): GPUQueryStatusViews | undefined {
  if (status === undefined) return undefined;
  const {requiredCount: _requiredCount, ...evidence} = status;
  return evidence;
}

export function combineQueryStatus(
  scene: SpatialQueryStatus,
  stage: SpatialQueryStatus,
  unresolved = 0
): SpatialQueryStatus {
  const unresolvedCount = unresolved + (scene.unresolvedCount ?? 0) + (stage.unresolvedCount ?? 0);
  const complete =
    scene.complete === 0 || stage.complete === 0 || unresolvedCount > 0
      ? 0
      : (stage.complete ?? scene.complete);
  // The same invalid input may be reported by multiple stages. Keep the largest reported count.
  const invalidCount =
    scene.invalidCount === undefined && stage.invalidCount === undefined
      ? undefined
      : Math.max(scene.invalidCount ?? 0, stage.invalidCount ?? 0);
  return {
    ...scene,
    ...stage,
    complete,
    overflow: scene.overflow === 1 || stage.overflow === 1 ? 1 : (scene.overflow ?? stage.overflow),
    candidateOverflow:
      scene.candidateOverflow === 1 || stage.candidateOverflow === 1
        ? 1
        : (scene.candidateOverflow ?? stage.candidateOverflow),
    inputIncomplete:
      scene.inputIncomplete === 1 || stage.inputIncomplete === 1
        ? 1
        : (scene.inputIncomplete ?? stage.inputIncomplete),
    approximation:
      scene.approximation === 1 || stage.approximation === 1
        ? 1
        : (scene.approximation ?? stage.approximation),
    invalidCount,
    unresolvedCount
  };
}

/** The scene can invalidate text coverage. Only the detector certifies its observation set. */
function combineTextQueryStatus(
  scene: SpatialQueryStatus,
  detector: SpatialQueryStatus,
  unresolved: number
): SpatialQueryStatus {
  return combineQueryStatus(
    {...scene, complete: scene.complete === 0 ? 0 : undefined},
    detector,
    unresolved
  );
}

export function selectQueryObjects(
  scope: GPUQueryScope,
  objects: QueryObjects,
  className: string | undefined,
  text?: ReturnType<NonNullable<GPUQueryScene['textPointing']>>
): QueryObjectRows {
  const sceneStatus = scope.status(
    className !== undefined || text
      ? queryStatusWithoutRequiredCount(objects.status)
      : objects.status
  );
  const textStatus = text && scope.status(text.status);
  const capacity = text ? text.points.length : objects.count;
  if (text) {
    validateCapacity(
      scope.id,
      'textPointing.points.length',
      capacity,
      0,
      MAXIMUM_TEXT_POINTING_ROWS
    );
    scope.check('textPointing.points', text.points, 'float32x4', capacity);
    scope.check('textPointing.confidence', text.confidence, 'float32', capacity);
    scope.check('textPointing.instance', text.instance, 'uint32', capacity);
    scope.check('textPointing.status.count', text.status.count, 'uint32', 1);
    scope.check(
      'textPointing.detectorObjectRows',
      text.detectorObjectRows,
      'uint32',
      text.detectorObjectRows.length
    );
  }
  if (capacity === 0 || objects.count === 0 || text?.detectorObjectRows.length === 0) {
    const readCount = text && scope.copyWords(text.status.count, 1);
    return {
      read: async () => ({
        value: [],
        status:
          textStatus && readCount
            ? combineTextQueryStatus(
                await sceneStatus(),
                await textStatus(),
                (await readCount())[0]
              )
            : await sceneStatus()
      })
    };
  }
  const packed = scope.output('selected-objects', capacity * RESULT_STRIDE);
  const camera = objects.camera;
  const cameraMedia = camera && {...camera.media};
  const textMedia = text && {...text.media};
  const cameraWords = scope.floatInput(
    'camera-parameters',
    camera?.intrinsics ?? [0, 0, 0, 0],
    'float32x4'
  );
  const bindings = [
    readWords('boxWords', objects.boxes),
    readWords('objectIds', objects.identities),
    {name: 'cameraWords', view: cameraWords, type: 'f32', access: 'read'} as const,
    writeWords('answerWords', packed.view)
  ];
  const constants = {OBJECT_COUNT: objects.count, HAS_CAMERA: Number(camera !== undefined)};
  let readCount: (count?: number) => Promise<Uint32Array>;
  if (text) {
    readCount = scope.copyWords(text.status.count, 1);
    // First resolve detector indices on GPU. A second node gathers the box and point
    // while staying within WebGPU's guaranteed eight storage bindings per stage.
    const rowWords = createTransientView(
      scope.graph,
      scope.name('text-box-rows'),
      'uint32',
      capacity
    );
    scope.kernel('resolve-detector-rows', {
      invocationCount: capacity,
      constants: {DETECTOR_COUNT: text.detectorObjectRows.length},
      declarations: 'override DETECTOR_COUNT: u32;',
      bindings: [
        readWords('instances', text.instance),
        readWords('detectorRows', text.detectorObjectRows),
        readWords('textCount', text.status.count),
        writeWords('rowWords', rowWords)
      ],
      body: `
var row = ${GPU_BACKGROUND_LABEL}u;
if (index < textCount[textCountOffset]) {
  let detectorRow = instances[instancesOffset + index];
  if (detectorRow < DETECTOR_COUNT) { row = detectorRows[detectorRowsOffset + detectorRow]; }
}
rowWords[rowWordsOffset + index] = row;
`
    });
    scope.kernel('publish-text-objects', {
      invocationCount: capacity,
      constants,
      declarations: WRITE_BOX_WGSL,
      bindings: [
        ...bindings,
        readWords('rowWords', rowWords),
        readWords('pointWords', text.points),
        readWords('confidenceWords', text.confidence)
      ],
      body: `
let outputWord = answerWordsOffset + index * ${RESULT_STRIDE}u;
let row = rowWords[rowWordsOffset + index];
writeObject(row, outputWord);
if (row < OBJECT_COUNT) {
  answerWords[outputWord + ${BOX_RECORD_OFFSET + BOX.confidence}u] = confidenceWords[confidenceWordsOffset + index];
  answerWords[outputWord + ${POINT_OFFSET}u] = pointWords[pointWordsOffset + index * 4u];
  answerWords[outputWord + ${POINT_OFFSET + 1}u] = pointWords[pointWordsOffset + index * 4u + 1u];
}
`
    });
  } else {
    const {flags, rows} = classSelection(scope, objects, className);
    const compactRows = createTransientView(
      scope.graph,
      scope.name('compact-box-rows'),
      'uint32',
      capacity
    );
    const count = scope.output('selected-count', 1);
    scope.graph.add(
      new GPUCompaction({
        id: scope.name('compact-selection'),
        flags,
        input: rows,
        output: compactRows,
        count: count.view
      })
    );
    readCount = count.read;
    scope.kernel('publish-boxes', {
      invocationCount: capacity,
      constants,
      declarations: WRITE_BOX_WGSL,
      bindings: [
        ...bindings,
        readWords('compactRows', compactRows),
        readWords('selectedCount', count.view)
      ],
      body: `
if (index < selectedCount[selectedCountOffset]) {
  writeObject(compactRows[compactRowsOffset + index], answerWordsOffset + index * ${RESULT_STRIDE}u);
}
`
    });
  }
  let pending: ReturnType<QueryObjectRows['read']> | undefined;
  return {
    read: () =>
      (pending ??= (async () => {
        const requested = (await readCount())[0];
        const count = Math.min(requested, capacity);
        const words = await packed.read(count * RESULT_STRIDE);
        const floats = asFloatWords(words);
        const value: {object: SpatialQueryObject; labelValue: number}[] = [];
        const publishedIds = text && new Set<number>();
        let duplicateCount = 0;
        for (let index = 0; index < count; index++) {
          const base = index * RESULT_STRIDE;
          const objectId = words[base];
          if (objectId === MISSING_ID) continue;
          // The compact point producer has already established representative order.
          if (publishedIds?.has(objectId)) {
            duplicateCount++;
            continue;
          }
          publishedIds?.add(objectId);
          const className = objects.classNames.get(words[base + BOX_RECORD_OFFSET + BOX.classId]);
          const confidence = floats[base + BOX_RECORD_OFFSET + BOX.confidence];
          const geometryFlags = words[base + BOX_RECORD_OFFSET + BOX.flags];
          const point =
            textMedia &&
            Number.isFinite(floats[base + POINT_OFFSET]) &&
            Number.isFinite(floats[base + POINT_OFFSET + 1])
              ? queryPixel(textMedia, floats[base + POINT_OFFSET], floats[base + POINT_OFFSET + 1])
              : undefined;
          const vector = (offset: number) =>
            [floats[base + offset], floats[base + offset + 1], floats[base + offset + 2]] as const;
          const box =
            cameraMedia &&
            floats
              .subarray(base + PROJECTED_CENTER_OFFSET, base + RESULT_STRIDE)
              .every(Number.isFinite)
              ? {
                  mm_ix: cameraMedia.mediaIndex,
                  object_id: objectId,
                  center_2d: [
                    floats[base + PROJECTED_CENTER_OFFSET],
                    floats[base + PROJECTED_CENTER_OFFSET + 1]
                  ] as const,
                  pixelOrigin: 'center' as const,
                  center: vector(BOX_RECORD_OFFSET + BOX.center),
                  size: vector(BOX_RECORD_OFFSET + BOX.size),
                  depth: floats[base + BOX_RECORD_OFFSET + BOX.center + 2],
                  rotation: [
                    vector(ROTATION_OFFSET),
                    vector(ROTATION_OFFSET + 3),
                    vector(ROTATION_OFFSET + 6)
                  ] as const,
                  ...(cameraMedia.kind === 'video' && {
                    frameIndex: cameraMedia.frameIndex,
                    timestampMicroseconds: cameraMedia.timestampMicroseconds
                  })
                }
              : undefined;
          value.push({
            labelValue: words[base + 1],
            object: {
              objectId,
              className,
              point,
              box,
              geometryFlags,
              geometryStatus: BOX_STATUS[words[base + BOX_RECORD_OFFSET + BOX.status]],
              confidence: confidence >= 0 && confidence <= 1 ? confidence : undefined
            }
          });
        }
        const status = await sceneStatus();
        const unresolved = requested - value.length - duplicateCount;
        const evidence = value.some(
          ({object}) => ((object.geometryFlags ?? 0) & GPU_OBJECT_BOX_FLAGS.approximation) !== 0
        )
          ? {...status, approximation: 1 as const}
          : status;
        if (!textStatus) return {value, status: evidence};
        const stage = await textStatus();
        const selectionStatus =
          stage.requiredCount !== undefined && duplicateCount > 0
            ? {
                ...stage,
                requiredCount: Math.max(value.length, stage.requiredCount - duplicateCount)
              }
            : stage;
        return {value, status: combineTextQueryStatus(evidence, selectionStatus, unresolved)};
      })())
  };
}

export function queryObjectRelation(
  scope: GPUQueryScope,
  objects: QueryObjects,
  relations: NonNullable<GPUQueryScene['relations']>,
  first: number,
  second: number,
  mode: 'relate' | 'measure' = 'relate'
) {
  const isRelation = mode === 'relate';
  const pairOnly = !isRelation && relations.pairStatus !== undefined;
  const pairCount = objects.count ** 2;
  scope.check('relations.flags', relations.flags, 'uint32', pairCount);
  scope.check('relations.distance', relations.distance, 'float32', pairCount);
  const objectStatus = scope.status(queryStatusWithoutRequiredCount(objects.status));
  const pairStatus = scope.status(queryStatusWithoutRequiredCount(relations.pairStatus));
  const relationStatus = scope.status(pairOnly ? undefined : relations.status);
  const readEvidence = async () => {
    const pair = combineQueryStatus(await objectStatus(), await pairStatus());
    const certificate = await relationStatus();
    // Only the relation stage can supply a scene certificate.
    const status = pairOnly
      ? pair
      : combineQueryStatus({...pair, complete: pair.complete === 0 ? 0 : undefined}, certificate);
    return {certificate, status};
  };
  if (pairCount === 0)
    return {
      read: async () => ({
        value: {distanceMeters: null, relations: []},
        status: {...(await readEvidence()).status, complete: 0 as const}
      })
    };
  const result = scope.output('ordered-relation', 3);
  scope.kernel('gather-ordered-relation', {
    invocationCount: 1,
    constants: {OBJECT_COUNT: objects.count, FIRST_ID: first, SECOND_ID: second},
    declarations: `${BOX_IDENTITY_WGSL}\noverride FIRST_ID: u32; override SECOND_ID: u32;`,
    bindings: [
      readWords('objectIds', objects.identities),
      readWords('boxWords', objects.boxes),
      readWords('flagWords', relations.flags),
      readWords('distanceWords', relations.distance),
      writeWords('answerWords', result.view)
    ],
    body: `
let subject = findObject(FIRST_ID);
let reference = findObject(SECOND_ID);
answerWords[answerWordsOffset] = 0u;
answerWords[answerWordsOffset + 1u] = NAN_WORD;
answerWords[answerWordsOffset + 2u] = 0u;
if (subject != MISSING_ID && reference != MISSING_ID) {
  let subjectWord = boxWordsOffset + subject * ${BOX.strideWords}u;
  let referenceWord = boxWordsOffset + reference * ${BOX.strideWords}u;
  if (!boxIsUsable(subjectWord) || !boxIsUsable(referenceWord)) { return; }
  let pair = subject * OBJECT_COUNT + reference;
  answerWords[answerWordsOffset] = flagWords[flagWordsOffset + pair];
  answerWords[answerWordsOffset + 1u] = distanceWords[distanceWordsOffset + pair];
  answerWords[answerWordsOffset + 2u] = u32(boxIsComplete(subjectWord) && boxIsComplete(referenceWord));
}
`
  });
  return {
    read: async () => {
      const words = await result.read();
      const usable = (words[0] & GPU_OBJECT_RELATION_FLAGS.valid) !== 0;
      const distance = asFloatWords(words)[1];
      const distanceMeters = usable && Number.isFinite(distance) ? distance : null;
      const pairResolved = distanceMeters !== null && words[2] === 1;
      const {certificate, status: evidence} = await readEvidence();
      const leveledGravity =
        isRelation && usable && (words[0] & GPU_OBJECT_RELATION_FLAGS.approximation) !== 0;
      const status = leveledGravity ? {...evidence, approximation: 1 as const} : evidence;
      const hasLoss = hasQueryCoverageLoss(status);
      const sceneCertified =
        pairResolved && certificate.complete === 1 && status.complete === 1 && !hasLoss;
      return {
        value: {
          distanceMeters,
          relations:
            usable && isRelation
              ? RELATION_NAMES.flatMap(([flag, name]) =>
                  (words[0] & flag) !== 0 && (sceneCertified || !SCENE_WIDE_RELATIONS.has(name))
                    ? [name]
                    : []
                )
              : []
        },
        status: pairOnly
          ? getBoxDistanceStatus(status, pairResolved)
          : pairResolved && !hasLoss
            ? status
            : {...status, complete: 0 as const}
      };
    }
  };
}

export function getBoxDistanceStatus(
  status: SpatialQueryStatus,
  resolved: boolean
): SpatialQueryStatus {
  const complete = resolved && status.complete !== 0 && !hasQueryCoverageLoss(status);
  return {...status, complete: complete ? 1 : 0};
}

export function hasQueryCoverageLoss(status: SpatialQueryStatus): boolean {
  return Boolean(
    status.overflow ||
      status.candidateOverflow ||
      status.inputIncomplete ||
      status.invalidCount ||
      status.unresolvedCount
  );
}

/** Endpoint words are XYZ, validity, depth, normal XYZ, and optional box completeness. */
export function queryObjectCenter(
  scope: GPUQueryScope,
  objects: QueryObjects,
  objectId: number,
  includeCompleteness = false
): GPUQueryUintView {
  const wordCount = QUERY_OBJECT_CENTER_COMPLETE_WORD + Number(includeCompleteness);
  const output = createTransientView(scope.graph, scope.name('object-center'), 'uint32', wordCount);
  if (objects.count === 0) {
    scope.kernel('empty-center', {
      invocationCount: wordCount,
      bindings: [writeWords('answerWords', output)],
      body: 'answerWords[answerWordsOffset + index] = 0u;'
    });
    return output;
  }
  scope.kernel('resolve-box-center', {
    invocationCount: 1,
    constants: {OBJECT_COUNT: objects.count, OBJECT_ID: objectId},
    declarations: `${BOX_IDENTITY_WGSL}\noverride OBJECT_ID: u32;`,
    bindings: [
      readWords('objectIds', objects.identities),
      readWords('boxWords', objects.boxes),
      writeWords('answerWords', output)
    ],
    body: `
for (var word = 0u; word < ${wordCount}u; word++) { answerWords[answerWordsOffset + word] = 0u; }
let row = findObject(OBJECT_ID);
if (row != MISSING_ID) {
  let boxWord = boxWordsOffset + row * ${BOX.strideWords}u;
  if (!boxIsUsable(boxWord)) { return; }
  for (var axis = 0u; axis < 3u; axis++) {
    answerWords[answerWordsOffset + axis] = boxWords[boxWord + ${BOX.center}u + axis];
  }
  answerWords[answerWordsOffset + 3u] = 1u;
  ${includeCompleteness ? `answerWords[answerWordsOffset + ${QUERY_OBJECT_CENTER_COMPLETE_WORD}u] = u32(boxIsComplete(boxWord));` : ''}
}
`
  });
  return output;
}
