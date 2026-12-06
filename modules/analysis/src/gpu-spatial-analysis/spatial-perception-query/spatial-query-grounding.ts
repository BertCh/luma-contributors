// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {encodeCocoLabelMask} from './coco-mask-rle';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {pixelCentreToEdge} from '../../analysis-core/contracts/camera-geometry';
import {resolveMolmoCameraCenter} from './molmo-grounding';
import type {
  MolmoGroundingDocument,
  MolmoGroundingElement,
  MolmoNormalPoint,
  MolmoVideoTrackPoint
} from './molmo-grounding';
import type {
  SpatialPerceptionAnswer,
  SpatialQueryEvidence,
  SpatialQueryLabelMask,
  SpatialQueryPoint,
  SpatialQueryStatus
} from './spatial-query-stages';
import {getQueryTimestampMicroseconds} from './spatial-query-stages';

function escapeLabel(label: string): string {
  return label.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

const GROUNDING_TAGS = {
  points: 'points',
  points_3d: 'points3d',
  points_normal: 'pointsn',
  video_points: 'points',
  video_tracks: 'tracks',
  segmentation: 'seg',
  bounding_boxes_3d: 'box3d'
} as const;

function isIncomplete(status: SpatialQueryStatus, publishedCount: number): boolean {
  return (
    status.complete === 0 ||
    status.overflow === 1 ||
    status.candidateOverflow === 1 ||
    status.inputIncomplete === 1 ||
    (status.requiredCount ?? 0) > publishedCount ||
    (status.unresolvedCount ?? 0) > 0
  );
}

function normalizePoint<Point extends SpatialQueryPoint>(
  point: Point
): Omit<Point, 'media' | 'pixelOrigin'> {
  const {media, pixelOrigin, ...coordinate} = point;
  const centerOrigin = pixelOrigin !== 'edge';
  const x = centerOrigin ? pixelCentreToEdge(point.x) : point.x;
  const y = centerOrigin ? pixelCentreToEdge(point.y) : point.y;
  if (!media) {
    return centerOrigin ? {...coordinate, x, y, x_norm: undefined, y_norm: undefined} : coordinate;
  }
  validateRequirement(
    'spatial-perception-query',
    Number.isSafeInteger(media.width) &&
      Number.isSafeInteger(media.height) &&
      media.width > 0 &&
      media.height > 0,
    'point.media must have positive integer width and height'
  );
  return {
    ...coordinate,
    x,
    y,
    x_norm: x / media.width,
    y_norm: y / media.height
  };
}

function getVideoTime(clock: Parameters<typeof getQueryTimestampMicroseconds>[0]): number {
  const timestamp = getQueryTimestampMicroseconds(clock);
  validateRequirement(
    'spatial-perception-query',
    timestamp !== undefined && timestamp >= 0,
    'video grounding must supply a nonnegative timestamp in integer microseconds'
  );
  const time = Number(timestamp) / 1_000_000;
  const recovered = Math.round(time * 1_000_000);
  validateRequirement(
    'spatial-perception-query',
    Number.isFinite(recovered) && BigInt(recovered) === BigInt(timestamp),
    'video grounding timestamp cannot be represented in float64 clip seconds at microsecond precision'
  );
  return time;
}

function normalizeMeasurementPoint<Point extends SpatialQueryPoint>(point: Point) {
  return {
    ...normalizePoint(point),
    ...(point.media?.kind === 'video' && {time: getVideoTime(point.media)})
  };
}

/**
 * Format the grounded portion of an answer. Measurement and relation answers also have text.
 * Native track answers retain 3D positions and gaps; Molmo video_tracks uses observed 2D pixels.
 */
export function formatSpatialPerceptionGrounding(
  answer: SpatialPerceptionAnswer,
  segmentation?: SpatialQueryEvidence<readonly SpatialQueryLabelMask[]>
): MolmoGroundingDocument {
  const elements: MolmoGroundingElement[] = [];
  const markers: string[] = [];
  function appendPoint(
    point: SpatialQueryPoint,
    label?: string,
    confidence?: number,
    objectId?: number
  ): void {
    const coordinate = normalizePoint(point);
    if (point.media?.kind === 'video') {
      append({
        type: 'video_points',
        label,
        confidence,
        coordinates: [{...coordinate, time: getVideoTime(point.media), object_id: objectId}]
      });
    } else {
      append({type: 'points', label, confidence, coordinates: [coordinate]});
    }
  }
  function append(element: MolmoGroundingElement): void {
    if (element.type === 'camera_intrinsics') {
      elements.push(element);
      return;
    }
    const groundingId = markers.length + 1;
    const tag = GROUNDING_TAGS[element.type];
    markers.push(`<${tag} id="${groundingId}">${escapeLabel(element.label ?? '')}</${tag}>`);
    elements.push({...element, grounding_id: groundingId});
  }

  let description: string;
  let publishedCount: number;
  let publishedMaskCount = 0;
  switch (answer.name) {
    case 'findObjects':
    case 'describeScene': {
      const {objects, cameraIntrinsics} = answer.value;
      const objectsById = new Map(objects.map(object => [object.objectId, object]));
      publishedCount = objects.length;
      description = `Returned ${objects.length} scene object${objects.length === 1 ? '' : 's'}.`;
      for (const object of objects) {
        const label = object.className ?? `Object ${object.objectId}`;
        if (object.point) {
          appendPoint(object.point, label, object.confidence, object.objectId);
        }
        if (object.box) {
          const {pixelOrigin, timestampMicroseconds, frameIndex: _frameIndex, ...box} = object.box;
          // Strip the field even if a structurally untyped binding supplied it.
          delete box.mask_2d;
          append({
            type: 'bounding_boxes_3d',
            label,
            confidence: object.confidence,
            coordinates: [
              {
                ...box,
                object_id: object.objectId,
                center: resolveMolmoCameraCenter(box.center, box.camera_center),
                ...(pixelOrigin !== 'edge' && {
                  center_2d: [
                    pixelCentreToEdge(box.center_2d[0]),
                    pixelCentreToEdge(box.center_2d[1])
                  ] as const,
                  center_2d_norm: undefined,
                  ...(box.reference_point_2d && {
                    reference_point_2d: box.reference_point_2d.map(pixelCentreToEdge) as [
                      number,
                      number
                    ],
                    reference_point_2d_norm: undefined
                  }),
                  ...(box.bbox_2d && {
                    bbox_2d: box.bbox_2d.map(pixelCentreToEdge) as [number, number, number, number],
                    bbox_2d_norm: undefined
                  })
                }),
                ...(timestampMicroseconds !== undefined && {
                  time: getVideoTime({timestampMicroseconds})
                })
              }
            ]
          });
        }
        if (!object.point && !object.box) {
          description += ` ${escapeLabel(object.className ?? 'Object')} #${object.objectId}.`;
        }
      }
      for (const mask of segmentation?.value ?? []) {
        const object = objectsById.get(mask.objectId);
        if (!object) continue;
        publishedMaskCount++;
        append({
          type: 'segmentation',
          label: object.className ?? `Object ${mask.objectId}`,
          confidence: object.confidence,
          masks: [encodeCocoLabelMask(mask.labels, mask.width, mask.height, mask.labelValue)],
          mm_ids: [mask.mediaIndex],
          ...(mask.timestampMicroseconds !== undefined && {
            times: [getVideoTime(mask)]
          })
        });
      }
      if (cameraIntrinsics?.length) {
        append({type: 'camera_intrinsics', coordinates: cameraIntrinsics});
      }
      break;
    }
    case 'measure': {
      const {distanceMeters, depthPoints, normalPoints} = answer.value;
      publishedCount = distanceMeters === null ? 0 : 1;
      description =
        distanceMeters === null ? 'Distance unavailable.' : `Distance: ${distanceMeters} m.`;
      if (depthPoints?.length)
        append({
          type: 'points_3d',
          coordinates: depthPoints.map(normalizeMeasurementPoint)
        });
      if (normalPoints?.length)
        append({
          type: 'points_normal',
          coordinates: normalPoints.map(normalizeMeasurementPoint) as readonly MolmoNormalPoint[]
        });
      break;
    }
    case 'relate': {
      const {relations, distanceMeters} = answer.value;
      publishedCount = distanceMeters !== null || relations.length > 0 ? 1 : 0;
      description = relations.length
        ? `Relations: ${relations.join(', ')}.`
        : 'No relation reported.';
      if (distanceMeters !== null) description += ` Distance: ${distanceMeters} m.`;
      break;
    }
    case 'count':
      publishedCount = answer.value;
      description = `Object count: ${answer.value}.`;
      break;
    case 'locateInView': {
      const {visibility, point} = answer.value;
      publishedCount = visibility === 'invalid' ? 0 : 1;
      description = `Correspondence: ${visibility}.`;
      if (
        point &&
        (visibility === 'visible' || visibility === 'projected' || visibility === 'no-depth')
      ) {
        appendPoint(point);
      }
      break;
    }
    case 'track': {
      const {objectId, samples} = answer.value;
      publishedCount = samples.length;
      const coordinates: MolmoVideoTrackPoint[] = [];
      for (const entry of samples) {
        const timestamp = getQueryTimestampMicroseconds(entry);
        if (entry.visibility === 'observed' && entry.point && timestamp !== undefined) {
          coordinates.push({
            ...normalizePoint(entry.point),
            object_id: objectId,
            time: getVideoTime(entry)
          });
        }
      }
      description = `Object ${objectId}: ${samples.length} trajectory samples, ${coordinates.length} with observed video pixels.`;
      if (coordinates.length) append({type: 'video_tracks', coordinates});
      break;
    }
  }
  if (
    isIncomplete(answer.status, publishedCount) ||
    (segmentation &&
      (publishedMaskCount < segmentation.value.length ||
        isIncomplete(segmentation.status, publishedMaskCount)))
  ) {
    description += ' Result incomplete.';
  }
  if (answer.status.approximation === 1 || segmentation?.status.approximation === 1) {
    description += ' Result uses an approximation.';
  }
  return {
    type: 'text',
    text: [description, ...markers].join(' '),
    multi_modal: elements,
    spatial_query_status: {
      answer: answer.status,
      ...(segmentation && {segmentation: segmentation.status})
    }
  };
}
