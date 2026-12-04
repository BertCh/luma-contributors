// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeCRSIdentifier} from '@math.gl/geospatial/crs';
import {
  getGPUDatumKey,
  getGPUSpatialContextCompatibility,
  validateGPUSpatialContext,
  type GPUSpatialFrame
} from '../contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../contracts/spatial-frame';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {resolveRepresentationCRS} from './representation-crs';
import type {GPURepresentationFrame} from './representation-descriptor';

const HORIZONTAL_AXIS_PAIRS: readonly (readonly [string, string])[] = [
  ['x', 'y'],
  ['east', 'north'],
  ['easting', 'northing'],
  ['longitude', 'latitude'],
  ['lon', 'lat'],
  ['column', 'row']
];

/** Validates one frame declaration for a representation descriptor or handoff. @internal */
export function validateGPURepresentationFrame(
  id: string,
  frame: GPURepresentationFrame,
  path = 'frame'
) {
  validateRequirement(
    id,
    frame != null && isNonEmptyString(frame.id),
    `${path}.id must be nonempty`
  );
  validateRequirement(
    id,
    Array.isArray(frame.axes) &&
      (frame.axes.length === 2 || frame.axes.length === 3) &&
      Array.from(frame.axes).every(isNonEmptyString) &&
      new Set(Array.from(frame.axes, axis => axis.trim())).size === frame.axes.length,
    `${path}.axes must contain two or three distinct nonempty labels in storage order`
  );
  validateRequirement(
    id,
    Array.isArray(frame.units) &&
      frame.units.length === frame.axes.length &&
      Array.from(frame.units).every(isNonEmptyString),
    `${path}.units must contain one nonempty unit per axis`
  );
  validateRequirement(
    id,
    frame.origin === undefined || isFiniteOrigin(frame.origin, frame.axes.length),
    `${path}.origin must contain ${frame.axes.length} finite coordinates in storage order`
  );
  validateRequirement(
    id,
    frame.verticalDatum === undefined || isNonEmptyString(frame.verticalDatum),
    `${path}.verticalDatum must be nonempty when supplied`
  );
  validateRequirement(
    id,
    frame.epoch === undefined || Number.isFinite(frame.epoch),
    `${path}.epoch must be a finite decimal year when supplied`
  );
  if (frame.spatialContext !== undefined) {
    validateRequirement(id, frame.spatialContext != null, `${path}.spatialContext must be given`);
    validatePlanarFrame(id, `${path}.spatialContext.frame`, frame.spatialContext.frame);
    validateGPUSpatialContext(`${id} ${path}.spatialContext`, frame.spatialContext);
  }
  return {
    crs: resolveRepresentationCRS(id, frame, path),
    origin: getStorageOrigin(id, frame, path)
  };
}

/**
 * Checks a coordinate handoff before graph work is declared. Two omitted frames preserve the
 * legacy path. Declared frames must agree, including the presence of CRS, origin, datum and epoch.
 * `horizontal` requires a recognized horizontal pair in the first two lanes and omits height
 * metadata. Callers must present coordinates in the declared order and units.
 */
export function validateGPURepresentationFrameCompatibility(
  id: string,
  frame: GPURepresentationFrame | undefined,
  expectedFrame: GPURepresentationFrame | undefined,
  scope: 'all' | 'horizontal' = 'all'
): void {
  validateRequirement(
    id,
    scope === 'all' || scope === 'horizontal',
    'scope must be all or horizontal'
  );
  if (frame === undefined && expectedFrame === undefined) return;
  validateRequirement(id, frame !== undefined, 'frame must be given when expectedFrame is given');
  validateRequirement(
    id,
    expectedFrame !== undefined,
    'expectedFrame must be given when frame is given'
  );
  const {crs: sourceCRS, origin: sourceOrigin} = validateGPURepresentationFrame(id, frame);
  const {crs: expectedCRS, origin: expectedOrigin} = validateGPURepresentationFrame(
    id,
    expectedFrame,
    'expectedFrame'
  );

  const axisCount = scope === 'horizontal' ? 2 : frame.axes.length;
  validateRequirement(
    id,
    scope === 'all' || (hasHorizontalAxes(frame) && hasHorizontalAxes(expectedFrame)),
    'frame.axes and expectedFrame.axes must start with a recognized horizontal pair for horizontal scope'
  );
  validateRequirement(
    id,
    (scope === 'horizontal' || frame.axes.length === expectedFrame.axes.length) &&
      frame.axes
        .slice(0, axisCount)
        .every((axis, index) => axis.trim() === expectedFrame.axes[index]?.trim()),
    'frame.axes must match expectedFrame.axes in storage order'
  );
  validateRequirement(
    id,
    frame.units
      .slice(0, axisCount)
      .every((unit, index) => unit.trim() === expectedFrame.units[index]?.trim()),
    'frame.units must match expectedFrame.units per compared axis'
  );
  validateRequirement(
    id,
    sourceCRS.authority === expectedCRS.authority &&
      sourceCRS.wellKnownText === expectedCRS.wellKnownText &&
      sourceCRS.projectionJson === expectedCRS.projectionJson,
    'frame.coordinateReferenceSystem must match expectedFrame.coordinateReferenceSystem; both may be omitted'
  );
  validateRequirement(
    id,
    getFrameIdentity(frame.id, sourceCRS.authority) ===
      getFrameIdentity(expectedFrame.id, expectedCRS.authority),
    'frame.id must identify the same frame as expectedFrame.id'
  );

  const sourceContext = frame.spatialContext;
  const expectedContext = expectedFrame.spatialContext;
  if (sourceContext && expectedContext) {
    // Planar frames have their own metadata check below. The context check compares coordinate
    // space and metric interpretation without comparing raw spelling of a planar frame ID.
    const compatibility = getGPUSpatialContextCompatibility(
      {...sourceContext, frame: undefined},
      {...expectedContext, frame: undefined}
    );
    validateRequirement(
      id,
      compatibility.compatible,
      `frame.spatialContext must be compatible with expectedFrame.spatialContext${
        'reason' in compatibility ? ` (${compatibility.reason})` : ''
      }`
    );
  }
  validateRequirement(
    id,
    (sourceContext?.datum === undefined ? undefined : getGPUDatumKey(sourceContext.datum)) ===
      (expectedContext?.datum === undefined ? undefined : getGPUDatumKey(expectedContext.datum)),
    'frame.spatialContext.datum must match expectedFrame.spatialContext.datum; both may be omitted'
  );
  validatePlanarFrameCompatibility(
    id,
    sourceContext?.frame,
    expectedContext?.frame,
    sourceCRS.authority,
    expectedCRS.authority,
    scope
  );

  validateRequirement(
    id,
    equalValues(sourceOrigin?.slice(0, axisCount), expectedOrigin?.slice(0, axisCount)),
    'frame.origin must match expectedFrame.origin on every compared axis; both may be omitted'
  );
  validateRequirement(
    id,
    scope === 'horizontal' ||
      getVerticalDatumKey(frame.verticalDatum) === getVerticalDatumKey(expectedFrame.verticalDatum),
    'frame.verticalDatum must match expectedFrame.verticalDatum; both may be omitted'
  );
  validateRequirement(
    id,
    frame.epoch === expectedFrame.epoch,
    'frame.epoch must match expectedFrame.epoch; both may be omitted'
  );
}

function validatePlanarFrame(id: string, path: string, frame: GPUSpatialFrame | undefined): void {
  if (frame === undefined) return;
  validateRequirement(
    id,
    frame != null && isNonEmptyString(frame.id),
    `${path}.id must be nonempty`
  );
  validateRequirement(
    id,
    frame.origin === undefined
      ? frame.anchor !== 'projection-center'
      : isFiniteOrigin(frame.origin, 2),
    `${path}.origin must contain two finite coordinates when an origin or projection center is declared`
  );
  validateRequirement(
    id,
    frame.crs === undefined || isNonEmptyString(frame.crs),
    `${path}.crs must be nonempty when supplied`
  );
  validateRequirement(
    id,
    frame.axisOrder === undefined || isNonEmptyString(frame.axisOrder),
    `${path}.axisOrder must be nonempty when supplied`
  );
}

function validatePlanarFrameCompatibility(
  id: string,
  source: GPUSpatialFrame | undefined,
  expected: GPUSpatialFrame | undefined,
  sourceAuthority: string | undefined,
  expectedAuthority: string | undefined,
  scope: 'all' | 'horizontal'
): void {
  const sourceKind = source?.kind ?? (sourceAuthority === undefined ? undefined : 'crs');
  const expectedKind = expected?.kind ?? (expectedAuthority === undefined ? undefined : 'crs');
  validateRequirement(
    id,
    sourceKind === expectedKind &&
      (source ? getFrameIdentity(source.id, sourceAuthority) : sourceAuthority) ===
        (expected ? getFrameIdentity(expected.id, expectedAuthority) : expectedAuthority),
    'frame.spatialContext.frame.id must identify the same planar frame as expectedFrame.spatialContext.frame.id'
  );
  const sourceCenter = source?.anchor === 'projection-center' ? source.origin : undefined;
  const expectedCenter = expected?.anchor === 'projection-center' ? expected.origin : undefined;
  validateRequirement(
    id,
    (source?.anchor === 'projection-center') === (expected?.anchor === 'projection-center') &&
      equalValues(sourceCenter, expectedCenter),
    'frame.spatialContext.frame.origin must match expectedFrame.spatialContext.frame.origin for a projection center'
  );
  validateRequirement(
    id,
    source?.signature === expected?.signature,
    'frame.spatialContext.frame.signature must match expectedFrame.spatialContext.frame.signature; both may be omitted'
  );
  validateRequirement(
    id,
    scope === 'horizontal'
      ? source?.axisOrder?.slice(0, 2) === expected?.axisOrder?.slice(0, 2)
      : source?.axisOrder === expected?.axisOrder,
    'frame.spatialContext.frame.axisOrder must match expectedFrame.spatialContext.frame.axisOrder; both may be omitted'
  );
  const sourceUnit =
    source?.unit ??
    (sourceAuthority === undefined ? undefined : getKnownGPUSpatialFrameUnit(sourceAuthority));
  const expectedUnit =
    expected?.unit ??
    (expectedAuthority === undefined ? undefined : getKnownGPUSpatialFrameUnit(expectedAuthority));
  validateRequirement(
    id,
    sourceUnit === undefined || expectedUnit === undefined
      ? sourceUnit === expectedUnit
      : sourceUnit.metersPerUnit === expectedUnit.metersPerUnit &&
          sourceUnit.degreesPerUnit === expectedUnit.degreesPerUnit &&
          (sourceUnit.metersPerUnit !== undefined ||
            sourceUnit.degreesPerUnit !== undefined ||
            sourceUnit.name === expectedUnit.name),
    'frame.spatialContext.frame.unit must match the scale of expectedFrame.spatialContext.frame.unit'
  );
}

function getStorageOrigin(id: string, frame: GPURepresentationFrame, path: string) {
  const planarFrame = frame.spatialContext?.frame;
  // Match the relative-storage predicate in GPUSpatialContext and raster-to-points.
  const relative =
    planarFrame?.anchor === 'relative-origin' ||
    (planarFrame?.precision === 'float32-origin-relative' &&
      planarFrame.anchor !== 'projection-center');
  if (!relative) return frame.origin;

  const planarOrigin = planarFrame?.origin ?? [0, 0];
  const horizontalLanes = getHorizontalStorageLanes(frame);
  if (horizontalLanes === undefined && frame.origin === undefined) return planarOrigin;
  validateRequirement(
    id,
    horizontalLanes !== undefined || frame.axes.length === 2,
    `${path}.axes must identify the horizontal lanes of a relative planar frame`
  );
  const [eastLane, northLane] = horizontalLanes ?? [0, 1];
  const [first, second] = planarOrigin;
  const northFirst =
    horizontalLanes !== undefined &&
    /^(?:[ud]ne|n[ud]e|ne[ud]?)$/i.test(planarFrame?.axisOrder?.trim() ?? '');
  const east = northFirst ? second : first;
  const north = northFirst ? first : second;
  const origin = frame.origin;
  validateRequirement(
    id,
    origin === undefined || (origin[eastLane] === east && origin[northLane] === north),
    `${path}.origin must agree with ${path}.spatialContext.frame.origin on the horizontal axes`
  );
  return (
    origin ??
    frame.axes.map((_, lane) => (lane === eastLane ? east : lane === northLane ? north : undefined))
  );
}

function hasHorizontalAxes(frame: GPURepresentationFrame): boolean {
  const lanes = getHorizontalStorageLanes(frame);
  return lanes !== undefined && lanes[0] < 2 && lanes[1] < 2;
}

/** Returns the storage lanes for planar X (east) and Y (north), in that order. */
function getHorizontalStorageLanes(frame: GPURepresentationFrame): [number, number] | undefined {
  const labels = frame.axes.map(axis => axis.trim().toLowerCase());
  for (const [firstAxis, secondAxis] of HORIZONTAL_AXIS_PAIRS) {
    const firstLane = labels.indexOf(firstAxis);
    const secondLane = labels.indexOf(secondAxis);
    if (firstLane !== -1 && secondLane !== -1) return [firstLane, secondLane];
  }
  return undefined;
}

function getVerticalDatumKey(datum: string | undefined): string | undefined {
  if (datum === undefined) return undefined;
  const label = datum.trim();
  const identifier = normalizeCRSIdentifier(label);
  return /^(EPSG|OGC|ESRI|IAU):/.test(identifier) ? identifier : label.toUpperCase();
}

function getFrameIdentity(id: string, authority: string | undefined): string {
  return authority !== undefined && normalizeCRSIdentifier(id) === authority ? authority : id;
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isFiniteOrigin(origin: unknown, axisCount: number): boolean {
  return (
    Array.isArray(origin) &&
    origin.length === axisCount &&
    Array.from(origin).every(Number.isFinite)
  );
}

function equalValues(
  source: readonly (number | undefined)[] | undefined,
  expected: readonly (number | undefined)[] | undefined
): boolean {
  return source === undefined || expected === undefined
    ? source === expected
    : source.length === expected.length &&
        source.every((value, index) => value === expected[index]);
}
