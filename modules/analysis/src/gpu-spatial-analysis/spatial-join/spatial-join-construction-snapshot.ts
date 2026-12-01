// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCompactPairPort} from '../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';

const JOIN_GEOMETRY_FIELDS = [
  'kind',
  'positions',
  'sourceIds',
  'lineOffsets',
  'featureOffsets',
  'polygonOffsets',
  'ringOffsets'
] as const;
const NEAREST_JOIN_GEOMETRY_FIELDS = [...JOIN_GEOMETRY_FIELDS, 'starts', 'ends'] as const;

type JoinGeometryFields = {kind: string} & Partial<
  Record<(typeof NEAREST_JOIN_GEOMETRY_FIELDS)[number], unknown>
>;
type JoinGeometrySnapshot<Geometry, Key> = Geometry extends {kind: string}
  ? {readonly [Field in keyof Geometry as Field extends Key ? Field : never]: Geometry[Field]}
  : never;

/** @internal Geometry fields retained by the nearest-join constructor. */
export type NearestJoinGeometrySnapshot<Geometry> = JoinGeometrySnapshot<
  Geometry,
  (typeof NEAREST_JOIN_GEOMETRY_FIELDS)[number]
>;

/** @internal Capture geometry descriptors, including multipart fields that validation rejects. */
export function snapshotJoinGeometry<Geometry extends JoinGeometryFields>(
  geometry: Geometry
): JoinGeometrySnapshot<Geometry, (typeof JOIN_GEOMETRY_FIELDS)[number]>;
/** @internal The nearest join can also bind explicit segment endpoints. */
export function snapshotJoinGeometry<Geometry extends JoinGeometryFields>(
  geometry: Geometry,
  includeSegmentEndpoints: true
): NearestJoinGeometrySnapshot<Geometry>;
export function snapshotJoinGeometry(geometry: JoinGeometryFields, includeSegmentEndpoints?: true) {
  return includeSegmentEndpoints
    ? captureConstructionFields(geometry, NEAREST_JOIN_GEOMETRY_FIELDS)
    : captureConstructionFields(geometry, JOIN_GEOMETRY_FIELDS);
}

const JOIN_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'uncertainCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'candidateCount',
  'candidateTruncatedCount',
  'antimeridianUncertainCount',
  'poleUncertainCount'
] as const;
const JOIN_WEIGHTS_STATUS_FIELDS = [...JOIN_STATUS_FIELDS, 'complete', 'unresolvedCount'] as const;
type JoinStatusFields = Partial<Record<(typeof JOIN_STATUS_FIELDS)[number], unknown>>;
type JoinStatusSnapshot<Status, Key = (typeof JOIN_STATUS_FIELDS)[number]> = Status extends object
  ? Readonly<Pick<Status, Extract<keyof Status, Key>>>
  : Status;

/** @internal Preserve declared bounded-result and join-specific scalar destinations. */
export function snapshotJoinStatus<Status extends JoinStatusFields>(
  status: Status
): JoinStatusSnapshot<Status>;
export function snapshotJoinStatus(status: JoinStatusFields) {
  return captureConstructionFields(status, JOIN_STATUS_FIELDS);
}

/** @internal Keep row views and status bindings paired after construction. */
export function snapshotJoinPairs(pairs: GPUCompactPairPort) {
  const snapshot = captureConstructionFields(pairs, ['leftRows', 'rightRows', 'status']);
  return Object.freeze({...snapshot, status: snapshotJoinStatus(snapshot.status)});
}

const JOIN_WEIGHTS_FIELDS = [
  'offsets',
  'neighbors',
  'weights',
  'distances',
  'status',
  'spatialContext',
  'information'
] as const satisfies readonly (keyof GPUSpatialWeights)[];

type JoinWeightsSnapshot<Weights extends GPUSpatialWeights> = {
  readonly [Key in keyof Weights as Key extends (typeof JOIN_WEIGHTS_FIELDS)[number]
    ? Key
    : never]: Key extends 'status'
    ? JoinStatusSnapshot<Weights[Key], (typeof JOIN_WEIGHTS_STATUS_FIELDS)[number]>
    : GPUSpatialWeights[Extract<Key, keyof GPUSpatialWeights>];
};

/** @internal Capture CSR fields and validated metadata without cloning any graph view. */
export function snapshotJoinWeights<Weights extends GPUSpatialWeights>(
  weights: Weights
): JoinWeightsSnapshot<Weights>;
export function snapshotJoinWeights(weights: GPUSpatialWeights & {status?: JoinStatusFields}) {
  const snapshot = captureConstructionFields(weights, JOIN_WEIGHTS_FIELDS);
  const information =
    snapshot.information &&
    captureConstructionFields(snapshot.information, [
      'rowCount',
      'transform',
      'symmetric',
      'hasSelfWeights',
      'provenance'
    ]);
  return Object.freeze({
    ...snapshot,
    ...(snapshot.status
      ? {status: captureConstructionFields(snapshot.status, JOIN_WEIGHTS_STATUS_FIELDS)}
      : {}),
    ...(snapshot.spatialContext
      ? {spatialContext: snapshotConstructionSpatialContext(snapshot.spatialContext)}
      : {}),
    ...(information
      ? {
          information: Object.freeze({
            ...information,
            ...(information.provenance
              ? {
                  provenance: captureConstructionFields(information.provenance, [
                    'source',
                    'criterion',
                    'neighborCount',
                    'radius',
                    'order'
                  ])
                }
              : {})
          })
        }
      : {})
  });
}
