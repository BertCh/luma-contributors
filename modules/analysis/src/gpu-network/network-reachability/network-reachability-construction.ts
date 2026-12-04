// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUNetworkReachabilityProps} from './gpu-network-reachability';
import type {NetworkReachabilityOperationProps} from './gpu-network-reachability-operation';

const REACHABILITY_FIELDS = [
  'id',
  'topology',
  'startNodes',
  'startCosts',
  'startCount',
  'maximumIterations',
  'localIterations',
  'maximumTieIterations',
  'activeIterations',
  'costLimit',
  'costPrecision',
  'laneCount',
  'costBreaks',
  'output',
  'nodeCount',
  'costBreakCount'
] as const;
const OUTPUT_FIELDS = [
  'costs',
  'predecessors',
  'predecessorEdges',
  'bands',
  'bandCounts',
  'unresolvedCount',
  'status'
] as const;
const TOPOLOGY_FIELDS = ['offsets', 'neighbors', 'weights', 'nodePositions'] as const;
const STATUS_FIELDS = [
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'relaxationCount',
  'reachedEdgeCount'
] as const;

type ReachabilityConstructionProps = (
  | GPUNetworkReachabilityProps
  | NetworkReachabilityOperationProps
) &
  Partial<
    Pick<NetworkReachabilityOperationProps, 'nodeCount' | 'costBreakCount' | 'costPrecision'>
  >;

type ReachabilityStatusSnapshot<Status> = Status extends object
  ? Readonly<
      Pick<Status, Extract<keyof Status, (typeof STATUS_FIELDS)[number] | 'inputIncomplete'>>
    >
  : Status;

type ReachabilityOutputSnapshot<Output> = Readonly<{
  [Field in keyof Output as Field & (typeof OUTPUT_FIELDS)[number]]: Field extends 'status'
    ? ReachabilityStatusSnapshot<Output[Field]>
    : Output[Field];
}>;

type ReachabilityConstructionSnapshot<Props extends ReachabilityConstructionProps> = Readonly<{
  [Field in keyof Props as Field & (typeof REACHABILITY_FIELDS)[number]]: Field extends 'topology'
    ? Readonly<
        Pick<
          Props['topology'],
          ((typeof TOPOLOGY_FIELDS)[number] | 'status') & keyof Props['topology']
        >
      >
    : Field extends 'output'
      ? ReachabilityOutputSnapshot<Props['output']>
      : Props[Field];
}>;

/** Capture named compile-time metadata and port names; view contents remain live. @internal */
export function snapshotNetworkReachabilityConstructionProps<
  Props extends ReachabilityConstructionProps
>(props: Props): ReachabilityConstructionSnapshot<Props>;
export function snapshotNetworkReachabilityConstructionProps(props: ReachabilityConstructionProps) {
  const snapshot = captureConstructionFields(props, REACHABILITY_FIELDS);
  const output = captureConstructionFields(snapshot.output, OUTPUT_FIELDS);
  const topologyStatus = snapshot.topology
    ? (Reflect.get(
        snapshot.topology,
        'status'
      ) as GPUNetworkReachabilityProps['topology']['status'])
    : undefined;
  return Object.freeze({
    ...snapshot,
    topology:
      snapshot.topology &&
      Object.freeze({
        ...captureConstructionFields(snapshot.topology, TOPOLOGY_FIELDS),
        ...(topologyStatus !== undefined
          ? {
              status:
                topologyStatus && typeof topologyStatus === 'object'
                  ? captureConstructionFields(topologyStatus, ['complete'])
                  : Object.freeze({})
            }
          : {})
      }),
    output: Object.freeze({
      ...output,
      ...(output.status
        ? {
            status: Object.freeze({
              ...captureConstructionFields(output.status, STATUS_FIELDS),
              ...captureConstructionFields(output.status as {inputIncomplete?: unknown}, [
                'inputIncomplete'
              ])
            })
          }
        : {})
    })
  });
}
