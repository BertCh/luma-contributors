// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUFlowAggregationProps, GPUFlowAggregationZones} from './gpu-flow-aggregation';

/** Capture nested zone literals and port selections; graph view contents remain live. @internal */
export function snapshotFlowAggregationConstructionProps(props: GPUFlowAggregationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'zones',
    'origins',
    'destinations',
    'originZoneIds',
    'destinationZoneIds',
    'sumOrder',
    'weights',
    'mask',
    'timeWindow',
    'excludeSelfFlows',
    'pairCapacity',
    'maximumProbeCount',
    'output'
  ]);
  // Read the discriminant once, then only the active variant's fields. Inactive fields may
  // be getters that cannot be evaluated for this mode. Unknown kinds reach normal validation.
  const {kind} = captureConstructionFields(snapshot.zones, ['kind']);
  // The recorded kind identifies the variant without reading the caller's getter again.
  const zones =
    kind === 'ids'
      ? Object.freeze({
          ...captureConstructionFields(
            snapshot.zones as Extract<GPUFlowAggregationZones, {kind: 'ids'}>,
            ['zoneCount']
          ),
          kind
        })
      : kind === 'grid'
        ? Object.freeze({
            ...captureConstructionFields(
              snapshot.zones as Extract<GPUFlowAggregationZones, {kind: 'grid'}>,
              ['bounds', 'gridSize', 'activeGridSize']
            ),
            kind
          })
        : kind === 'hexagon'
          ? Object.freeze({
              ...captureConstructionFields(
                snapshot.zones as Extract<GPUFlowAggregationZones, {kind: 'hexagon'}>,
                ['bounds', 'gridSize', 'activeGridSize', 'radius']
              ),
              kind
            })
          : Object.freeze({...captureConstructionFields(snapshot.zones, []), kind});
  const output = captureConstructionFields(snapshot.output, [
    'ids',
    'status',
    'flowOriginZoneIds',
    'flowDestinationZoneIds',
    'flowCounts',
    'flowWeights',
    'zoneOutCounts',
    'zoneInCounts',
    'zoneOutWeights',
    'zoneInWeights',
    'drawInstanceCount',
    'zoneOutCountExtent',
    'zoneInCountExtent'
  ]);
  return Object.freeze({
    ...snapshot,
    zones:
      zones.kind !== 'grid' && zones.kind !== 'hexagon'
        ? zones
        : Object.freeze({
            ...zones,
            gridSize: Object.freeze([...zones.gridSize]) as readonly [number, number],
            bounds: Array.isArray(zones.bounds)
              ? (Object.freeze([...zones.bounds]) as readonly [number, number, number, number])
              : zones.bounds
          }),
    ...(snapshot.timeWindow
      ? {
          timeWindow: captureConstructionFields(snapshot.timeWindow, [
            'timestamps',
            'timestampsLow',
            'window'
          ])
        }
      : {}),
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, [
        'count',
        'requiredCount',
        'overflow',
        'candidateOverflow',
        'pairOverflow'
      ])
    })
  });
}
