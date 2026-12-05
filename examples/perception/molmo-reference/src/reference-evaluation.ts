// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  pixelEdgeToCentre,
  type GPUPinholeIntrinsics
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateRequirement
} from '../../../../modules/analysis/src/analysis-core/index';
import {
  decodeCocoMaskRuns,
  type MolmoCameraIntrinsics,
  type MolmoGroundingElement,
  type MolmoVideoTrackPoint
} from '../../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  computePerceptionHOTAOnCPU,
  getPerceptionHOTAFramesFromStampedObjectTracks,
  MAXIMUM_HOTA_FRAME_DETECTIONS,
  MAXIMUM_HOTA_FRAMES,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_METRIC_ROWS,
  readPerceptionHOTAFrameTimeline,
  type PerceptionHOTAStampedTracks
} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import type {
  MolmoReferenceAnswer,
  MolmoReferenceEntry,
  MolmoReferenceQuestion
} from './reference-loader';

const ID = 'molmo-reference-evaluation';

function getMediaIndex(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  media: string
): number {
  validateRequirement(
    ID,
    answer.mediaOrder?.length === entry.mediaOrder.length &&
      entry.mediaOrder.every((name, index) => answer.mediaOrder?.[index] === name),
    'answer.mediaOrder must match the manifest entry'
  );
  const mediaIndex = entry.mediaOrder.indexOf(media);
  validateRequirement(ID, mediaIndex >= 0, 'media must appear in the manifest mediaOrder');
  return mediaIndex;
}

function selectGroundingMedia(
  element: MolmoGroundingElement,
  mediaIndex: number,
  mediaCount: number
): MolmoGroundingElement | undefined {
  const coordinatesFromMedia = <Point extends {mm_ix: number}>(coordinates: readonly Point[]) =>
    coordinates.filter(coordinate => coordinate.mm_ix === mediaIndex);
  switch (element.type) {
    case 'segmentation': {
      const {masks, mm_ids: mediaIds} = element;
      if (mediaIds == null)
        return mediaCount === 1 && mediaIndex === 0 && masks.length > 0 ? element : undefined;
      const selectedMasks = masks.filter((_, index) => mediaIds[index] === mediaIndex);
      return selectedMasks.length > 0
        ? {...element, masks: selectedMasks, mm_ids: mediaIds.filter(index => index === mediaIndex)}
        : undefined;
    }
    case 'points_normal': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      const flags =
        element.flags?.filter((_, index) => element.coordinates[index].mm_ix === mediaIndex) ??
        element.flags;
      return coordinates.length > 0 ? {...element, coordinates, flags} : undefined;
    }
    case 'points': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
    case 'points_3d': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
    case 'video_points': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
    case 'video_tracks': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
    case 'bounding_boxes_3d': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
    case 'camera_intrinsics': {
      const coordinates = coordinatesFromMedia(element.coordinates);
      return coordinates.length > 0 ? {...element, coordinates} : undefined;
    }
  }
}

/** Select one validated question by index. Preserve producer abstention, failures and truncation. */
export function selectMolmoReferenceQuestion(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  questionIndex: number,
  media = entry.media
): {
  question: MolmoReferenceQuestion;
  mediaIndex: number;
  elements: readonly MolmoGroundingElement[];
  complete: boolean;
} {
  validateCapacity(ID, 'questionIndex', questionIndex, 0, entry.questions.length - 1);
  const mediaIndex = getMediaIndex(entry, answer, media);
  const question = entry.questions[questionIndex];
  validateRequirement(
    ID,
    question.media.includes(media),
    'media must be an input of the selected question'
  );
  const end = question.elementStart + question.elementCount;
  validateRequirement(
    ID,
    end <= answer.multi_modal.length,
    'selected question range must fit the answer'
  );
  const elements: MolmoGroundingElement[] = [];
  if (question.status === 'grounded') {
    for (const element of answer.multi_modal.slice(question.elementStart, end)) {
      if (element.type !== question.expectedType) continue;
      const selected = selectGroundingMedia(element, mediaIndex, entry.mediaOrder.length);
      if (selected) elements.push(selected);
    }
  }
  return {
    question,
    mediaIndex,
    elements,
    complete: elements.length > 0 && question.tokenLimitReached !== true
  };
}

/** Read only the camera elements selected by the manifest, indexed by the same file-wide media order. */
export function selectMolmoReferenceCamera(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  media = entry.media
): {
  status: MolmoReferenceQuestion['status'] | 'unavailable';
  sourceQuestion: number | null;
  complete: boolean;
  predictions: readonly MolmoCameraIntrinsics[];
} {
  const mediaIndex = getMediaIndex(entry, answer, media);
  const selection = entry.cameraEvaluation;
  if (!selection || selection.status !== 'grounded' || selection.sourceQuestion === null) {
    return {
      status: selection?.status ?? 'unavailable',
      sourceQuestion: null,
      complete: false,
      predictions: []
    };
  }
  const question = entry.questions[selection.sourceQuestion];
  const predictions = selection.elementIndices.flatMap(elementIndex => {
    const element = answer.multi_modal[elementIndex];
    validateRequirement(
      ID,
      element?.type === 'camera_intrinsics',
      'cameraEvaluation.elementIndices must select camera intrinsics elements'
    );
    return element.coordinates.filter(coordinate => coordinate.mm_ix === mediaIndex);
  });
  return {
    status: predictions.length > 0 ? 'grounded' : 'unavailable',
    sourceQuestion: selection.sourceQuestion,
    predictions,
    complete: predictions.length > 0 && question.tokenLimitReached !== true
  };
}

/** Convert a selected FoV prediction into a centred, zero-skew pinhole for the original media grid. */
export function getMolmoReferencePinhole(
  camera: MolmoCameraIntrinsics,
  width: number,
  height: number
): GPUPinholeIntrinsics {
  validateRequirement(
    ID,
    Number.isSafeInteger(width) && width > 0 && Number.isSafeInteger(height) && height > 0,
    'width and height must be positive safe integers'
  );
  validateRequirement(
    ID,
    camera.hfov > 0 && camera.hfov < 180 && camera.vfov > 0 && camera.vfov < 180,
    'camera FoVs must be in (0, 180) degrees'
  );
  const pinhole = {
    fx: width / (2 * Math.tan((camera.hfov * Math.PI) / 360)),
    fy: height / (2 * Math.tan((camera.vfov * Math.PI) / 360)),
    cx: pixelEdgeToCentre(width / 2),
    cy: pixelEdgeToCentre(height / 2)
  };
  packGPUPinholeRecord(pinhole, ID);
  return pinhole;
}

export type MolmoReferenceMaskAnnotation = 'exhaustive' | 'partial';
export type MolmoReferenceMaskPlanes = {
  /** Binary masks in [slot, y, x] order. */
  masks: Uint32Array;
  /** Cell-aligned annotation evidence. Zero excludes unknown cells from mask IoU. */
  mask: Uint32Array;
};

/** Decode reference masks in stable slot order. Omit annotation mode for the original all-slots contract. */
export function prepareMolmoReferenceMasks(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  questionIndex: number,
  maskObjectIds: readonly number[],
  orderedObjectIds: ArrayLike<number>
): Uint32Array;
export function prepareMolmoReferenceMasks(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  questionIndex: number,
  maskObjectIds: readonly number[],
  orderedObjectIds: ArrayLike<number>,
  annotation: MolmoReferenceMaskAnnotation
): MolmoReferenceMaskPlanes;
export function prepareMolmoReferenceMasks(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  questionIndex: number,
  maskObjectIds: readonly number[],
  orderedObjectIds: ArrayLike<number>,
  annotation?: MolmoReferenceMaskAnnotation
): Uint32Array | MolmoReferenceMaskPlanes {
  validateRequirement(
    ID,
    annotation === undefined || annotation === 'exhaustive' || annotation === 'partial',
    'annotation must be exhaustive or partial when supplied'
  );
  const selection = selectMolmoReferenceQuestion(entry, answer, questionIndex);
  validateRequirement(
    ID,
    selection.complete && selection.question.expectedType === 'segmentation',
    'a complete segmentation question is required'
  );
  const masks = selection.elements.flatMap(element =>
    element.type === 'segmentation' ? element.masks : []
  );
  const cellCount = entry.width * entry.height;
  validateCapacity(
    ID,
    'orderedObjectIds.length',
    orderedObjectIds.length,
    1,
    MAXIMUM_PERCEPTION_METRIC_INSTANCES
  );
  validateCapacity(
    ID,
    'width * height * orderedObjectIds.length',
    cellCount * orderedObjectIds.length,
    1,
    MAXIMUM_PERCEPTION_METRIC_ROWS
  );
  validateRequirement(
    ID,
    masks.length === maskObjectIds.length,
    'maskObjectIds must identify every selected mask exactly once'
  );
  validateRequirement(
    ID,
    annotation !== undefined || masks.length === orderedObjectIds.length,
    'orderedObjectIds must identify every selected mask exactly once when annotation mode is omitted'
  );
  const byId = new Map(maskObjectIds.map((objectId, index) => [objectId, masks[index]]));
  validateRequirement(ID, byId.size === masks.length, 'maskObjectIds must be unique');
  const output = new Uint32Array(cellCount * orderedObjectIds.length);
  const annotationMask = annotation === undefined ? undefined : new Uint32Array(output.length);
  if (annotation === 'exhaustive') annotationMask?.fill(1);
  for (let slot = 0; slot < orderedObjectIds.length; slot++) {
    const objectId = orderedObjectIds[slot];
    validateCapacity(ID, 'orderedObjectIds[]', objectId, 0, GPU_BACKGROUND_LABEL - 1);
    validateRequirement(
      ID,
      slot === 0 || objectId > orderedObjectIds[slot - 1],
      'orderedObjectIds must increase strictly'
    );
    const mask = byId.get(objectId);
    if (!mask) continue;
    byId.delete(objectId);
    validateRequirement(
      ID,
      mask.size[0] === entry.height && mask.size[1] === entry.width,
      'each selected mask size must match the manifest image'
    );
    if (annotation === 'partial') annotationMask?.fill(1, slot * cellCount, (slot + 1) * cellCount);
    let columnMajorCell = 0;
    for (const [runIndex, length] of decodeCocoMaskRuns(mask).entries()) {
      const end = columnMajorCell + length;
      if (runIndex % 2 === 1) {
        for (; columnMajorCell < end; columnMajorCell++) {
          const row = columnMajorCell % entry.height;
          const column = Math.floor(columnMajorCell / entry.height);
          output[slot * cellCount + row * entry.width + column] = 1;
        }
      }
      columnMajorCell = end;
    }
  }
  validateRequirement(ID, byId.size === 0, 'maskObjectIds must be a subset of orderedObjectIds');
  return annotationMask ? {masks: output, mask: annotationMask} : output;
}

export type MolmoReferenceTrackPoint = {
  readonly objectId: number;
  readonly pixel: readonly [number, number];
};

/**
 * Score the manifest's sampled frames, retaining missing prediction frames. The offset maps
 * media-relative seconds into the prediction clock. Without an explicit offset, require an
 * exact match on the default zero-offset clock before counting misses.
 * The caller supplies a geometric similarity with the observed prediction at its original frame/slot.
 */
export function scoreMolmoReferenceVideoTracks(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer,
  questionIndex: number,
  prediction: PerceptionHOTAStampedTracks,
  similarityAt: (
    reference: MolmoReferenceTrackPoint,
    predictionFrame: number,
    predictionSlot: number
  ) => number,
  timestampOffsetMicroseconds?: bigint
): ReturnType<typeof computePerceptionHOTAOnCPU> {
  const selection = selectMolmoReferenceQuestion(entry, answer, questionIndex);
  const timestamps = entry.timestamps;
  validateRequirement(
    ID,
    selection.complete &&
      selection.question.expectedType === 'video_tracks' &&
      entry.kind === 'video' &&
      timestamps !== undefined,
    'a complete video_tracks question with sampled timestamps is required'
  );
  const predictionFrames = readPerceptionHOTAFrameTimeline(prediction.timeline);
  validateCapacity(ID, 'timestamps.length', timestamps.length, 1, MAXIMUM_HOTA_FRAMES);
  const usedTimes = new Set<bigint>();
  const predictionTimes = new Set(predictionFrames.map(frame => frame.timestampMicroseconds));
  let sharedClockEvidence = false;
  const frameByTime = new Map<number, number>();
  const timeline = new Uint32Array(timestamps.length * GPU_FRAME_STAMP_LAYOUT.wordCount);
  for (const [ordinal, timestamp] of timestamps.entries()) {
    const rounded = Math.round(timestamp * 1e6);
    validateRequirement(
      ID,
      Number.isSafeInteger(rounded),
      'sampled timestamps must be representable in integer microseconds'
    );
    const time = BigInt(rounded) + (timestampOffsetMicroseconds ?? 0n);
    validateRequirement(
      ID,
      !usedTimes.has(time),
      'sampled timestamps must occupy distinct integer microseconds'
    );
    usedTimes.add(time);
    sharedClockEvidence ||= predictionTimes.has(time);
    timeline.set(
      packGPUFrameStamp({frameIndex: ordinal, timestampMicroseconds: time}, ID),
      ordinal * GPU_FRAME_STAMP_LAYOUT.wordCount
    );
    frameByTime.set(timestamp, ordinal);
  }
  validateRequirement(
    ID,
    timestampOffsetMicroseconds !== undefined || sharedClockEvidence,
    'no exact timestamps overlap; supply timestampOffsetMicroseconds for the known prediction clock'
  );
  const coordinates: MolmoVideoTrackPoint[] = selection.elements.flatMap(element =>
    element.type === 'video_tracks' ? element.coordinates : []
  );
  const ids = [...new Set(coordinates.map(point => point.object_id))].sort(
    (first, second) => first - second
  );
  validateCapacity(ID, 'reference track count', ids.length, 1, MAXIMUM_HOTA_FRAME_DETECTIONS);
  ids.forEach(objectId =>
    validateCapacity(ID, 'reference object_id', objectId, 0, GPU_BACKGROUND_LABEL - 1)
  );
  const slots = new Map(ids.map((objectId, slot) => [objectId, slot]));
  const rows = ids.length * timestamps.length;
  const frameStamps = new Uint32Array(ids.length * timeline.length);
  const objectId = new Uint32Array(rows);
  const validity = new Uint32Array(rows);
  const points: (MolmoReferenceTrackPoint | undefined)[] = new Array(rows);
  for (const [slot, identity] of ids.entries()) {
    frameStamps.set(timeline, slot * timeline.length);
    objectId.fill(identity, slot * timestamps.length, (slot + 1) * timestamps.length);
  }
  for (const point of coordinates) {
    const frame = frameByTime.get(point.time);
    const slot = slots.get(point.object_id);
    validateRequirement(
      ID,
      frame !== undefined && slot !== undefined,
      'video track point must identify a sampled frame and track'
    );
    const row = slot * timestamps.length + frame;
    validateRequirement(
      ID,
      validity[row] === 0,
      'video track object IDs must be unique within each frame'
    );
    points[row] = {
      objectId: point.object_id,
      pixel: [pixelEdgeToCentre(point.x), pixelEdgeToCentre(point.y)]
    };
    validity[row] = 1;
  }
  const frames = getPerceptionHOTAFramesFromStampedObjectTracks(
    {objectId, validity, frameStamps, timeline, complete: 1},
    prediction,
    (referenceFrame, predictionFrame, referenceSlot, predictionSlot) => {
      const point = points[referenceSlot * timestamps.length + referenceFrame];
      validateRequirement(ID, point !== undefined, 'observed reference row must have a point');
      return similarityAt(point, predictionFrame, predictionSlot);
    },
    'reference',
    'timestamp'
  );
  return computePerceptionHOTAOnCPU(frames);
}
