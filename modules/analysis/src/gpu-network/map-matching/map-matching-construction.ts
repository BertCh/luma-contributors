// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUMapMatchingProps} from './gpu-map-matching';
import type {MapMatchingOperationProps} from './gpu-map-matching-operation';

const MAP_MATCHING_FIELDS = [
  'id',
  'spatialContext',
  'positions',
  'trackOffsets',
  'parameters',
  'topology',
  'candidateCount',
  'cellSize',
  'bounds',
  'entryCapacity',
  'routeNodeBudget',
  'minimumFixSpacingSigmas',
  'traversedEdgeCapacity',
  'routeTable',
  'output',
  'pointCount',
  'trackCount',
  'nodeCount',
  'edgeCount'
] as const;
const BOUNDS_FIELDS = ['minimum', 'maximum'] as const;
const TOPOLOGY_FIELDS = ['offsets', 'neighbors', 'weights', 'nodePositions'] as const;
const TABLE_VALUES = ['offsets', 'targets', 'costs'] as const;
const TABLE_METADATA = ['status', 'entryCount'] as const;
const TABLE_STATUS_FIELDS = ['complete'] as const;
const OUTPUT_FIELDS = [
  'matchedEdges',
  'matchedFractions',
  'matchedOffsets',
  'snapDistances',
  'snappedPositions',
  'breaks',
  'trackLogLikelihoods',
  'matchedCount',
  'breakCount',
  'status',
  'traversedEdges'
] as const;
const OUTPUT_STATUS_FIELDS = ['overflow', 'candidateOverflow', 'routeOverflow'] as const;
const TRAVERSED_EDGE_FIELDS = ['edges', 'counts', 'status'] as const;
const TRAVERSED_STATUS_FIELDS = ['overflow', 'candidateOverflow'] as const;

type RouteTableHorizon = 'costLimit' | 'builtCostLimit';
type MapMatchingConstructionProps = (Partial<GPUMapMatchingProps> | MapMatchingOperationProps) &
  Partial<
    Pick<MapMatchingOperationProps, 'pointCount' | 'trackCount' | 'nodeCount' | 'edgeCount'>
  > & {
    routeTable?: Partial<
      Pick<NonNullable<MapMatchingOperationProps['routeTable']>, 'costLimit' | 'entryCount'>
    > &
      Partial<Pick<NonNullable<GPUMapMatchingProps['routeTable']>, 'builtCostLimit'>>;
  };

type CapturedFields<Value, Keys> = Value extends object
  ? Readonly<Pick<Value, Extract<keyof Value, Keys>>>
  : Value;

type RouteTableSnapshot<Value, Horizon extends RouteTableHorizon> = Value extends object
  ? Horizon extends RouteTableHorizon
    ? Readonly<{
        [Field in keyof Value as Field &
          (
            | (typeof TABLE_VALUES)[number]
            | (typeof TABLE_METADATA)[number]
            | Horizon
          )]: Field extends 'status'
          ? CapturedFields<Value[Field], (typeof TABLE_STATUS_FIELDS)[number]>
          : Value[Field];
      }>
    : never
  : Value;

type TraversedEdgesSnapshot<Value> = Value extends object
  ? Readonly<{
      [Field in keyof Value as Field &
        (typeof TRAVERSED_EDGE_FIELDS)[number]]: Field extends 'status'
        ? CapturedFields<Value[Field], (typeof TRAVERSED_STATUS_FIELDS)[number]>
        : Value[Field];
    }>
  : Value;

type OutputSnapshot<Value> = Value extends object
  ? Readonly<{
      [Field in keyof Value as Field & (typeof OUTPUT_FIELDS)[number]]: Field extends 'status'
        ? CapturedFields<Value[Field], (typeof OUTPUT_STATUS_FIELDS)[number]>
        : Field extends 'traversedEdges'
          ? TraversedEdgesSnapshot<Value[Field]>
          : Value[Field];
    }>
  : Value;

type BoundsSnapshot = Readonly<{
  minimum: readonly [number, number];
  maximum: readonly [number, number];
}>;

type MapMatchingConstructionSnapshot<Props, Horizon extends RouteTableHorizon> = Readonly<{
  [Field in keyof Props as Field & (typeof MAP_MATCHING_FIELDS)[number]]: Field extends 'topology'
    ? CapturedFields<Props[Field], (typeof TOPOLOGY_FIELDS)[number]>
    : Field extends 'bounds'
      ? BoundsSnapshot | Extract<Props[Field], undefined>
      : Field extends 'spatialContext'
        ? ReturnType<typeof snapshotConstructionSpatialContext> | Extract<Props[Field], undefined>
        : Field extends 'routeTable'
          ? RouteTableSnapshot<Props[Field], Horizon>
          : Field extends 'output'
            ? OutputSnapshot<Props[Field]>
            : Props[Field];
}>;

/** Capture the shared model, ports and nested metadata before either backend validates it. @internal */
export function snapshotMapMatchingConstructionProps<
  Props extends MapMatchingConstructionProps,
  const Horizon extends RouteTableHorizon
>(props: Props, routeTableHorizon: Horizon): MapMatchingConstructionSnapshot<Props, Horizon>;
export function snapshotMapMatchingConstructionProps(
  props: MapMatchingConstructionProps,
  routeTableHorizon: RouteTableHorizon
) {
  const snapshot = captureConstructionFields(props, MAP_MATCHING_FIELDS);
  const bounds = snapshot.bounds && captureConstructionFields(snapshot.bounds, BOUNDS_FIELDS);
  // The horizon occupies one tuple position. The returned type selects that key for each mode.
  const routeTable =
    snapshot.routeTable &&
    captureConstructionFields(snapshot.routeTable, [
      ...TABLE_VALUES,
      routeTableHorizon,
      ...TABLE_METADATA
    ]);
  const output = snapshot.output && captureConstructionFields(snapshot.output, OUTPUT_FIELDS);
  const traversedEdges =
    output?.traversedEdges &&
    captureConstructionFields(output.traversedEdges, TRAVERSED_EDGE_FIELDS);
  return Object.freeze({
    ...snapshot,
    ...(snapshot.spatialContext
      ? {spatialContext: snapshotConstructionSpatialContext(snapshot.spatialContext)}
      : {}),
    ...(snapshot.topology
      ? {
          topology: captureConstructionFields(snapshot.topology, TOPOLOGY_FIELDS)
        }
      : {}),
    ...(bounds
      ? {
          bounds: Object.freeze({
            ...bounds,
            minimum: Object.freeze([...bounds.minimum] as const),
            maximum: Object.freeze([...bounds.maximum] as const)
          })
        }
      : {}),
    ...(routeTable
      ? {
          routeTable: Object.freeze({
            ...routeTable,
            ...(routeTable.status
              ? {status: captureConstructionFields(routeTable.status, TABLE_STATUS_FIELDS)}
              : {})
          })
        }
      : {}),
    ...(output
      ? {
          output: Object.freeze({
            ...output,
            ...(output.status
              ? {
                  status: captureConstructionFields(output.status, OUTPUT_STATUS_FIELDS)
                }
              : {}),
            ...(traversedEdges
              ? {
                  traversedEdges: Object.freeze({
                    ...traversedEdges,
                    ...(traversedEdges.status
                      ? {
                          status: captureConstructionFields(
                            traversedEdges.status,
                            TRAVERSED_STATUS_FIELDS
                          )
                        }
                      : {})
                  })
                }
              : {})
          })
        }
      : {})
  });
}
