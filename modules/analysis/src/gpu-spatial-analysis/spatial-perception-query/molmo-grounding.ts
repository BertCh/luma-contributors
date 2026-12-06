// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {compressCocoMask, decodeCocoMaskRuns, type CocoMaskRLE} from './coco-mask-rle';
import type {SpatialQueryStatus} from './spatial-query-stages';

export type SpatialPixelPair = readonly [number, number];
export type SpatialVector3 = readonly [number, number, number];
export type SpatialMatrix3 = readonly [SpatialVector3, SpatialVector3, SpatialVector3];

export type MolmoPoint = {
  /** Zero-based image or video index. Pixel coordinates refer to the original media. */
  readonly mm_ix: number;
  readonly x: number;
  readonly y: number;
  readonly x_norm?: number | null;
  readonly y_norm?: number | null;
};

export type MolmoDepthPoint = MolmoPoint & {
  readonly depth: number;
  readonly time?: number;
};
export type MolmoNormalPoint = MolmoPoint & {readonly time?: number} & (
    | {readonly nx: number; readonly ny: number; readonly nz: number}
    | {readonly nx: null; readonly ny: null; readonly nz: null}
  );
export type MolmoVideoPoint = MolmoPoint & {
  readonly time: number;
  readonly object_id?: number;
};
export type MolmoVideoTrackPoint = MolmoVideoPoint & {
  readonly object_id: number;
};

export type MolmoBox3D = {
  readonly mm_ix: number;
  readonly center_2d: SpatialPixelPair;
  readonly depth: number;
  /** Width, height and length in metres. Rotation is a row-major local-to-camera matrix. */
  readonly size: SpatialVector3;
  readonly rotation: SpatialMatrix3;
  /** Ai2's spelling for the metric camera-frame center. Null when intrinsics are unavailable. */
  readonly center?: SpatialVector3 | null;
  /** Optional explicit camera-center alias for fixture consumers. */
  readonly camera_center?: SpatialVector3 | null;
  readonly time?: number | null;
  readonly object_id?: number | null;
  readonly center_2d_norm?: SpatialPixelPair | null;
  readonly reference_point_2d?: SpatialPixelPair | null;
  readonly reference_point_2d_norm?: SpatialPixelPair | null;
  readonly bbox_2d?: readonly [number, number, number, number] | null;
  readonly bbox_2d_norm?: readonly [number, number, number, number] | null;
  readonly mask_2d?: CocoMaskRLE | null;
};

export type MolmoCameraIntrinsics = {
  readonly mm_ix: number;
  readonly hfov: number;
  readonly vfov: number;
};

type MolmoGroundingMetadata = {
  readonly label?: string | null;
  readonly grounding_id?: number;
  readonly confidence?: number | null;
  readonly text?: string;
};

export type MolmoGroundingElement = MolmoGroundingMetadata &
  (
    | {
        readonly type: 'points';
        readonly coordinates: readonly MolmoPoint[];
        readonly ordered?: boolean;
      }
    | {
        readonly type: 'points_3d';
        readonly coordinates: readonly MolmoDepthPoint[];
      }
    | {
        readonly type: 'points_normal';
        readonly coordinates: readonly MolmoNormalPoint[];
        readonly flags?: readonly number[] | null;
      }
    | {
        readonly type: 'video_points';
        readonly coordinates: readonly MolmoVideoPoint[];
      }
    | {
        readonly type: 'video_tracks';
        readonly coordinates: readonly MolmoVideoTrackPoint[];
      }
    | {
        readonly type: 'bounding_boxes_3d';
        readonly coordinates: readonly MolmoBox3D[];
        readonly K?: SpatialMatrix3 | null;
      }
    | {
        readonly type: 'camera_intrinsics';
        readonly coordinates: readonly MolmoCameraIntrinsics[];
      }
    | {
        readonly type: 'segmentation';
        readonly masks: readonly CocoMaskRLE[];
        readonly mm_ids?: readonly number[] | null;
        /** Spatial query extension. Clip seconds in mask order for a video export. */
        readonly times?: readonly number[];
      }
  );

/** Wire document returned by Ai2's Molmo3Processor.decode(..., mode="structured"). */
export type MolmoGroundingDocument = {
  readonly type: 'text';
  readonly text: string;
  readonly multi_modal: readonly MolmoGroundingElement[];
  /** Optional evidence attached by the spatial query dispatcher. */
  readonly spatial_query_status?: {
    readonly answer: SpatialQueryStatus;
    readonly segmentation?: SpatialQueryStatus;
  };
};

const ID = 'spatial-perception-query';
type Fields = Record<string, unknown>;

function isFields(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isIndex(value: unknown): value is number {
  return isFiniteNumber(value) && Number.isSafeInteger(value) && value >= 0;
}

function isTuple(value: unknown, size: number): boolean {
  return Array.isArray(value) && value.length === size && Array.from(value).every(isFiniteNumber);
}

function isMatrix(value: unknown): boolean {
  return (
    Array.isArray(value) && value.length === 3 && Array.from(value).every(row => isTuple(row, 3))
  );
}

function isPoint(coordinate: Fields): boolean {
  return (
    isFiniteNumber(coordinate['x']) &&
    isFiniteNumber(coordinate['y']) &&
    (coordinate['x_norm'] == null || isFiniteNumber(coordinate['x_norm'])) &&
    (coordinate['y_norm'] == null || isFiniteNumber(coordinate['y_norm']))
  );
}

function isNormal(coordinate: Fields): boolean {
  const components = [coordinate['nx'], coordinate['ny'], coordinate['nz']];
  return components.every(isFiniteNumber) || components.every(component => component === null);
}

function isBox(coordinate: Fields): boolean {
  return (
    isTuple(coordinate['center_2d'], 2) &&
    isFiniteNumber(coordinate['depth']) &&
    isTuple(coordinate['size'], 3) &&
    isMatrix(coordinate['rotation']) &&
    (coordinate['center'] == null || isTuple(coordinate['center'], 3)) &&
    (coordinate['camera_center'] == null || isTuple(coordinate['camera_center'], 3)) &&
    (coordinate['time'] == null ||
      (isFiniteNumber(coordinate['time']) && coordinate['time'] >= 0)) &&
    (coordinate['object_id'] == null || isIndex(coordinate['object_id'])) &&
    (coordinate['center_2d_norm'] == null || isTuple(coordinate['center_2d_norm'], 2)) &&
    (coordinate['reference_point_2d'] == null || isTuple(coordinate['reference_point_2d'], 2)) &&
    (coordinate['reference_point_2d_norm'] == null ||
      isTuple(coordinate['reference_point_2d_norm'], 2)) &&
    (coordinate['bbox_2d'] == null || isTuple(coordinate['bbox_2d'], 4)) &&
    (coordinate['bbox_2d_norm'] == null || isTuple(coordinate['bbox_2d_norm'], 4))
  );
}

/** @internal Resolve the two camera-frame spellings after structural validation. */
export function resolveMolmoCameraCenter(
  center: SpatialVector3 | null | undefined,
  cameraCenter: SpatialVector3 | null | undefined
): SpatialVector3 | null | undefined {
  validateRequirement(
    ID,
    center === undefined ||
      cameraCenter === undefined ||
      (center === null && cameraCenter === null) ||
      (center !== null &&
        cameraCenter !== null &&
        center.every((value, axis) => value === cameraCenter[axis])),
    'bounding_boxes_3d center and camera_center must agree when both are supplied'
  );
  return center === undefined ? cameraCenter : center;
}

function isFieldOfView(value: unknown): boolean {
  return isFiniteNumber(value) && value > 0 && value < 180;
}

function isClipTime(value: unknown): value is number {
  return isFiniteNumber(value) && value >= 0;
}

function hasOptionalClipTime(coordinate: Fields): boolean {
  return coordinate['time'] === undefined || isClipTime(coordinate['time']);
}

function isVideoPoint(coordinate: Fields): boolean {
  return (
    isPoint(coordinate) &&
    isFiniteNumber(coordinate['time']) &&
    coordinate['time'] >= 0 &&
    (coordinate['object_id'] === undefined || isIndex(coordinate['object_id']))
  );
}

const COORDINATE_VALIDATORS = {
  points: isPoint,
  points_3d: (coordinate: Fields) =>
    isPoint(coordinate) && isFiniteNumber(coordinate['depth']) && hasOptionalClipTime(coordinate),
  points_normal: (coordinate: Fields) =>
    isPoint(coordinate) && isNormal(coordinate) && hasOptionalClipTime(coordinate),
  video_points: isVideoPoint,
  video_tracks: (coordinate: Fields) =>
    isVideoPoint(coordinate) && isIndex(coordinate['object_id']),
  bounding_boxes_3d: isBox,
  camera_intrinsics: (coordinate: Fields) =>
    isFieldOfView(coordinate['hfov']) && isFieldOfView(coordinate['vfov'])
};

function validateMask(value: unknown, path: string): void {
  validateRequirement(ID, isFields(value), `${path} must be a COCO RLE object`);
  const size = value['size'];
  const counts = value['counts'];
  validateRequirement(
    ID,
    Array.isArray(size) && size.length === 2 && isIndex(size[0]) && isIndex(size[1]),
    `${path}.size must be a [height, width] integer pair`
  );
  validateRequirement(
    ID,
    typeof counts === 'string' || (Array.isArray(counts) && Array.from(counts).every(isIndex)),
    `${path}.counts must be a compressed string or nonnegative integer runs`
  );
  decodeCocoMaskRuns({size: [size[0], size[1]], counts});
}

function validateElement(element: unknown, index: number): void {
  const path = `multi_modal[${index}]`;
  validateRequirement(ID, isFields(element), `${path} must be a grounding object`);
  const {type, label, grounding_id: groundingId, confidence, text} = element;
  validateRequirement(
    ID,
    label == null || typeof label === 'string',
    `${path}.label must be text or null`
  );
  validateRequirement(
    ID,
    groundingId === undefined || isIndex(groundingId),
    `${path}.grounding_id must be a nonnegative safe integer`
  );
  validateRequirement(
    ID,
    confidence == null || (isFiniteNumber(confidence) && confidence >= 0 && confidence <= 1),
    `${path}.confidence must be in [0, 1] or null`
  );
  validateRequirement(
    ID,
    text === undefined || typeof text === 'string',
    `${path}.text must be a string`
  );

  if (type === 'segmentation') {
    const {masks, mm_ids: mediaIds, times} = element;
    validateRequirement(ID, Array.isArray(masks), `${path}.masks must be an array`);
    validateRequirement(
      ID,
      mediaIds == null ||
        (Array.isArray(mediaIds) &&
          mediaIds.length === masks.length &&
          Array.from(mediaIds).every(isIndex)),
      `${path}.mm_ids must contain one nonnegative media index per mask or be null`
    );
    validateRequirement(
      ID,
      times === undefined ||
        (Array.isArray(times) &&
          times.length === masks.length &&
          Array.from(times).every(isClipTime)),
      `${path}.times must contain one nonnegative clip time per mask`
    );
    Array.from(masks).forEach((mask, maskIndex) =>
      validateMask(mask, `${path}.masks[${maskIndex}]`)
    );
    return;
  }

  validateRequirement(
    ID,
    typeof type === 'string' && Object.hasOwn(COORDINATE_VALIDATORS, type),
    `${path}.type must be a supported Molmo grounding type`
  );
  const validator = COORDINATE_VALIDATORS[type as keyof typeof COORDINATE_VALIDATORS];
  const {coordinates, flags, ordered, K: intrinsics} = element;
  validateRequirement(ID, Array.isArray(coordinates), `${path}.coordinates must be an array`);
  Array.from(coordinates).forEach((coordinate, coordinateIndex) => {
    const coordinatePath = `${path}.coordinates[${coordinateIndex}]`;
    validateRequirement(
      ID,
      isFields(coordinate) && isIndex(coordinate['mm_ix']) && validator(coordinate),
      `${coordinatePath} must contain a nonnegative mm_ix and valid ${type} fields`
    );
    if (type === 'bounding_boxes_3d' && coordinate['mask_2d'] != null) {
      validateMask(coordinate['mask_2d'], `${coordinatePath}.mask_2d`);
    }
    if (type === 'bounding_boxes_3d') {
      resolveMolmoCameraCenter(
        coordinate['center'] as SpatialVector3 | null | undefined,
        coordinate['camera_center'] as SpatialVector3 | null | undefined
      );
    }
  });
  if (type === 'points') {
    validateRequirement(
      ID,
      ordered === undefined || typeof ordered === 'boolean',
      `${path}.ordered must be boolean`
    );
  }
  if (type === 'points_normal') {
    validateRequirement(
      ID,
      flags == null ||
        (Array.isArray(flags) &&
          flags.length === coordinates.length &&
          Array.from(flags).every(isIndex)),
      `${path}.flags must contain one nonnegative integer per normal or be null`
    );
  }
  if (type === 'bounding_boxes_3d') {
    validateRequirement(
      ID,
      intrinsics == null || isMatrix(intrinsics),
      `${path}.K must be a finite 3x3 matrix or null`
    );
  }
}

function validateDocument(document: unknown): asserts document is MolmoGroundingDocument {
  validateRequirement(ID, isFields(document), 'grounding document must be an object');
  const {type, text, multi_modal: elements} = document;
  validateRequirement(ID, type === 'text', 'grounding document type must be text');
  validateRequirement(ID, typeof text === 'string', 'grounding document text must be a string');
  validateRequirement(
    ID,
    Array.isArray(elements),
    'grounding document multi_modal must be an array'
  );
  Array.from(elements).forEach(validateElement);
  const evidence = document['spatial_query_status'];
  if (evidence !== undefined) {
    validateRequirement(ID, isFields(evidence), 'spatial_query_status must be an object');
    validateQueryStatus(evidence['answer'], 'spatial_query_status.answer');
    if (evidence['segmentation'] !== undefined) {
      validateQueryStatus(evidence['segmentation'], 'spatial_query_status.segmentation');
    }
  }
}

function validateQueryStatus(status: unknown, path: string): void {
  validateRequirement(ID, isFields(status), `${path} must be an object`);
  for (const field of [
    'complete',
    'overflow',
    'candidateOverflow',
    'inputIncomplete',
    'approximation'
  ]) {
    validateRequirement(
      ID,
      status[field] === undefined || status[field] === 0 || status[field] === 1,
      `${path}.${field} must be zero or one`
    );
  }
  for (const field of ['requiredCount', 'invalidCount', 'unresolvedCount']) {
    validateRequirement(
      ID,
      status[field] === undefined || isIndex(status[field]),
      `${path}.${field} must be a nonnegative safe integer`
    );
  }
}

/** Read a JSON string or a decoded fixture, retaining ordering, nulls and extra fields. */
export function readMolmoGrounding(input: unknown): MolmoGroundingDocument {
  let document: unknown = input;
  if (typeof input === 'string') {
    try {
      document = JSON.parse(input);
    } catch {
      validateRequirement(ID, false, 'grounding document must be valid JSON');
    }
  }
  validateDocument(document);
  return document;
}

/** Serialize the decoded Molmo document using the built-in JSON codec. */
export function writeMolmoGrounding(document: MolmoGroundingDocument): string {
  validateDocument(document);
  const elements = document.multi_modal.map(element => {
    if (element.type === 'segmentation') {
      return {...element, masks: element.masks.map(compressCocoMask)};
    }
    if (element.type === 'bounding_boxes_3d') {
      return {
        ...element,
        coordinates: element.coordinates.map(box => ({
          ...box,
          center: resolveMolmoCameraCenter(box.center, box.camera_center),
          ...(box.mask_2d && {mask_2d: compressCocoMask(box.mask_2d)})
        }))
      };
    }
    return element;
  });
  return JSON.stringify({...document, multi_modal: elements});
}
