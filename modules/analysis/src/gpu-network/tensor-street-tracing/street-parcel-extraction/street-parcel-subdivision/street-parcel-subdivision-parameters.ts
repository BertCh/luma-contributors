// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import {
  STREET_PARCEL_MAXIMUM_COORDINATE,
  STREET_PARCEL_MAXIMUM_POSITION_COUNT,
  STREET_PARCEL_MINIMUM_NONZERO_COORDINATE
} from '../street-parcel-parameters';

export const STREET_PARCEL_SUBDIVISION_ID = 'street-parcel-subdivision';
export const STREET_PARCEL_SUBDIVISION_OPERATION = 'GPUStreetParcelSubdivision';
/** The extractor stores at most two directed boundary vertices per input polyline vertex. */
export const STREET_PARCEL_SUBDIVISION_MAXIMUM_INPUT_ROWS =
  2 * STREET_PARCEL_MAXIMUM_POSITION_COUNT;
/** Fixed stages and two packed hierarchical scans over at most 8,192 parent rows. */
export const STREET_PARCEL_SUBDIVISION_COMMAND_NODE_ALLOWANCE = 32;

/** Each rounded edge hit gets half of the parent-area tolerance. */
export const STREET_PARCEL_SUBDIVISION_EDGE_AREA_FRACTION = 2 ** -21;
/** Half of the documented oblique residual bound, leaving room for f32 span arithmetic. */
export const STREET_PARCEL_SUBDIVISION_LINE_RESIDUAL_FACTOR = 2 ** -21;

export const STREET_PARCEL_SUBDIVISION_CODES = Object.freeze({
  notProcessed: 0,
  split: 1,
  disjoint: 2,
  tangent: 3,
  unsupportedHole: 4,
  unsupportedShell: 5,
  overflow: 6,
  invalid: 7,
  unresolved: 8
} as const);

export const STREET_PARCEL_SUBDIVISION_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'inputIncomplete',
  'invalidCount',
  'unresolvedCount',
  'complete'
] as const;

/** Packs one float32x4 line row [firstX, firstY, secondX, secondY] in the block's planar frame. */
export function getGPUStreetParcelSubdivisionParameterValues(
  first: readonly [number, number],
  second: readonly [number, number]
): Float32Array {
  validateRequirement(
    STREET_PARCEL_SUBDIVISION_ID,
    first?.length === 2,
    'parameters first line endpoint must have exactly two coordinates'
  );
  validateRequirement(
    STREET_PARCEL_SUBDIVISION_ID,
    second?.length === 2,
    'parameters second line endpoint must have exactly two coordinates'
  );
  const coordinates = [first[0], first[1], second[0], second[1]];
  const values = new Float32Array(4);
  for (const [index, supplied] of coordinates.entries()) {
    const coordinate = Number.isFinite(supplied) ? Math.fround(supplied) : NaN;
    const magnitude = Math.abs(coordinate);
    validateRequirement(
      STREET_PARCEL_SUBDIVISION_ID,
      Number.isFinite(coordinate) &&
        (magnitude === 0 || magnitude >= STREET_PARCEL_MINIMUM_NONZERO_COORDINATE) &&
        magnitude <= STREET_PARCEL_MAXIMUM_COORDINATE &&
        (coordinate !== 0 || supplied === 0),
      `parameters line coordinate ${index} must be zero or have float32 magnitude in [2^-40, float32(10^12)]`
    );
    values[index] = coordinate;
  }
  validateRequirement(
    STREET_PARCEL_SUBDIVISION_ID,
    values[0] !== values[2] || values[1] !== values[3],
    'parameters line endpoints must be distinct in float32'
  );
  return values;
}
