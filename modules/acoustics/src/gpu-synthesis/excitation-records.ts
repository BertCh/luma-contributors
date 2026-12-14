// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS
} from './gpu-synthesis-types';

/** String pluck duration marker for a one-frame static displacement injection. @internal */
export const RELEASED_PLUCK_DURATION = -1;

/** Explicit fields of one packed excitation record, in SI units. */
export interface ExcitationRecordFields {
  /** Zero-based element index within the bank. */
  elementIndex: number;
  /** Integer start frame relative to the block start; negative for a pulse continuing from earlier blocks. */
  frameOffset: number;
  /** Excitation mechanism. */
  kind: keyof typeof EXCITATION_KIND_CODE;
  /** Normalized position 0..1, or a mesh vertex index for modal elements. */
  positionX: number;
  /** Normalized membrane position 0..1. Defaults to zero. */
  positionY?: number;
  /** Impact velocity in m/s (dynamic contact) or peak force in N (prescribed pulse). */
  amplitude: number;
  /** Prescribed pulse duration in seconds, or zero for dynamic Hertz contact. Defaults to zero. */
  duration?: number;
  /** Normalized spatial half-width of a distributed force. Defaults to zero. */
  width?: number;
  /** String-only ramp length in frames, ending at peak force on the last loaded frame. */
  pluckRampFrames?: number;
  /** String-only static release. The matching bank input must supply its displacement shape. */
  releasedPluck?: boolean;
}

/** Allocates a packed record array of `capacity` records, all marked unused. */
export function createExcitationRecords(capacity: number): Float32Array {
  if (!(Number.isSafeInteger(capacity) && capacity > 0)) {
    throw new RangeError('Excitation record capacity must be a positive integer');
  }
  return clearExcitationRecords(new Float32Array(capacity * EXCITATION_RECORD_FLOATS));
}

/** Marks every record unused (negative element) and zeroes its fields, in place. */
export function clearExcitationRecords(records: Float32Array): Float32Array {
  records.fill(0);
  for (let offset = 0; offset < records.length; offset += EXCITATION_RECORD_FLOATS) {
    records[offset + EXCITATION_RECORD.ELEMENT] = -1;
  }
  return records;
}

/** Writes one record at `recordIndex` without allocating. */
export function writeExcitationRecord(
  records: Float32Array,
  recordIndex: number,
  fields: ExcitationRecordFields
): void {
  const offset = recordIndex * EXCITATION_RECORD_FLOATS;
  if (
    !(Number.isSafeInteger(recordIndex) && recordIndex >= 0) ||
    offset + EXCITATION_RECORD_FLOATS > records.length
  ) {
    throw new RangeError('Excitation record index is outside the record array');
  }
  if (!(Number.isSafeInteger(fields.elementIndex) && fields.elementIndex >= 0)) {
    throw new RangeError('Excitation elementIndex must be a non-negative integer');
  }
  if (!Number.isSafeInteger(fields.frameOffset)) {
    throw new RangeError('Excitation frameOffset must be an integer');
  }
  records[offset + EXCITATION_RECORD.ELEMENT] = fields.elementIndex;
  records[offset + EXCITATION_RECORD.FRAME_OFFSET] = fields.frameOffset;
  records[offset + EXCITATION_RECORD.KIND] = EXCITATION_KIND_CODE[fields.kind];
  records[offset + EXCITATION_RECORD.POSITION_X] = fields.positionX;
  // String plucks use the otherwise unused negative POSITION_Y range for integer ramp lengths.
  records[offset + EXCITATION_RECORD.POSITION_Y] =
    fields.pluckRampFrames === undefined ? (fields.positionY ?? 0) : -fields.pluckRampFrames;
  records[offset + EXCITATION_RECORD.AMPLITUDE] = fields.amplitude;
  records[offset + EXCITATION_RECORD.DURATION] = fields.releasedPluck
    ? RELEASED_PLUCK_DURATION
    : (fields.duration ?? 0);
  records[offset + EXCITATION_RECORD.WIDTH] = fields.width ?? 0;
}
