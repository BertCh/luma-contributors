// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

import type {CPUMaximumInscribedCircleOperationProps} from './cpu-maximum-inscribed-circle-operation';
import type {ConvexStraightSkeletonOperationProps} from './gpu-convex-straight-skeleton-operation';
import type {MaximumInscribedCircleOperationProps} from './gpu-maximum-inscribed-circle-operation';
import type {RatioConcaveHullOperationProps} from './gpu-ratio-concave-hull-operation';
import type {VectorStraightSkeletonOperationProps} from './gpu-vector-straight-skeleton-operation';

/** Capture frame accessors before delegating nested copies to the shared metadata helper. */
export function snapshotRefinementSpatialContext(context: GPUSpatialContext): GPUSpatialContext {
  const snapshot = captureConstructionFields(context, [
    'coordinateSpace',
    'metric',
    'units',
    'sphereRadius',
    'ellipsoid',
    'edgeModel',
    'datum',
    'gridFamily',
    'gridResolution',
    'frame'
  ]);
  return snapshotConstructionSpatialContext({
    ...snapshot,
    ...(snapshot.frame
      ? {
          frame: captureConstructionFields(snapshot.frame, [
            'id',
            'kind',
            'origin',
            'crs',
            'signature',
            'unit',
            'axisOrder',
            'areaOfUse',
            'anchor',
            'precision'
          ])
        }
      : {})
  });
}

const CIRCLE_OPERATION_FIELDS = [
  'id',
  'positions',
  'output',
  'spatialContext',
  'ringOffsets',
  'polygonOffsets',
  'featureOffsets',
  'featureCount',
  'tolerance',
  'cellCapacity',
  'maximumIterations'
] as const satisfies readonly (keyof MaximumInscribedCircleOperationProps)[];

const CIRCLE_OUTPUT_FIELDS = [
  'circles',
  'witnesses',
  'status',
  'publishedCenterClearance',
  'precisionLimited',
  'witnessOffsets'
] as const satisfies readonly (keyof MaximumInscribedCircleOperationProps['output'])[];

function freezeRefinementOperation<
  Snapshot extends {output: object; spatialContext?: GPUSpatialContext},
  Output extends {status: unknown}
>(
  snapshot: Snapshot,
  output: Output,
  captureStatus?: (status: Output['status']) => Output['status']
): Readonly<Omit<Snapshot, 'output'> & {output: Readonly<Output>}> {
  const status: Output['status'] = output.status;
  return Object.freeze({
    ...snapshot,
    ...(snapshot.spatialContext
      ? {spatialContext: snapshotRefinementSpatialContext(snapshot.spatialContext)}
      : {}),
    output: Object.freeze({
      ...output,
      ...(captureStatus && status && typeof status === 'object'
        ? {status: captureStatus(status)}
        : {})
    })
  });
}

const OPERATION_SNAPSHOTTERS = {
  circle(props: MaximumInscribedCircleOperationProps) {
    const snapshot = captureConstructionFields(props, CIRCLE_OPERATION_FIELDS);
    return freezeRefinementOperation(
      snapshot,
      captureConstructionFields(snapshot.output, CIRCLE_OUTPUT_FIELDS)
    );
  },
  'cpu-circle'(props: CPUMaximumInscribedCircleOperationProps) {
    const snapshot = captureConstructionFields(props, [...CIRCLE_OPERATION_FIELDS, 'storage']);
    return freezeRefinementOperation(
      snapshot,
      captureConstructionFields(snapshot.output, CIRCLE_OUTPUT_FIELDS)
    );
  },
  convex(props: ConvexStraightSkeletonOperationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'positions',
      'output',
      'spatialContext',
      'ringOffsets',
      'polygonCount',
      'maximumVertices',
      'maximumIterations',
      'offsetDistance',
      'eventTolerance',
      'segmentCapacity'
    ]);
    const output = captureConstructionFields(snapshot.output, [
      'segments',
      'sourceEdges',
      'offsetPositions',
      'status'
    ]);
    return freezeRefinementOperation(snapshot, output);
  },
  vector(props: VectorStraightSkeletonOperationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'positions',
      'output',
      'ringOffsets',
      'polygonOffsets',
      'featureOffsets',
      'polygonCount',
      'maximumVertices',
      'maximumEvents',
      'offsetDistance',
      'eventTolerance',
      'segmentCapacity'
    ]);
    const output = captureConstructionFields(snapshot.output, [
      'segments',
      'sourceEdges',
      'offsetPositions',
      'offsetLinks',
      'status'
    ]);
    return freezeRefinementOperation(snapshot, output);
  },
  hull(props: RatioConcaveHullOperationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'positions',
      'output',
      'spatialContext',
      'pointCount',
      'ratio',
      'allowHoles',
      'maximumIterations'
    ]);
    const output = captureConstructionFields(snapshot.output, [
      'triangles',
      'triangleValidity',
      'boundaryEdges',
      'edgeValidity',
      'status'
    ]);
    return freezeRefinementOperation(snapshot, output, status =>
      captureConstructionFields(status, ['converged'])
    );
  }
};

type RefinementOperationSnapshotters = typeof OPERATION_SNAPSHOTTERS;
type RefinementOperation = keyof RefinementOperationSnapshotters;

type RefinementOperationArguments = {
  [Operation in RefinementOperation]: [
    props: Parameters<RefinementOperationSnapshotters[Operation]>[0],
    operation: Operation
  ];
}[RefinementOperation];

// Preserve each selector's return type when looking up the paired snapshotter.
const SNAPSHOTTERS: {
  [Operation in RefinementOperation]: (
    props: Parameters<RefinementOperationSnapshotters[Operation]>[0]
  ) => ReturnType<RefinementOperationSnapshotters[Operation]>;
} = OPERATION_SNAPSHOTTERS;

/** Capture only the selected operation's documented options and ports, exactly once. */
export function snapshotRefinementOperationProps<Operation extends RefinementOperation>(
  ...[props, operation]: RefinementOperationArguments &
    [props: Parameters<RefinementOperationSnapshotters[Operation]>[0], operation: Operation]
) {
  return SNAPSHOTTERS[operation](props);
}
