// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSplatNeighborsPort, type GPUSplatNeighborsPort} from './splat-neighbors-port';

type CapturedQueryOrder = Readonly<{
  kind: NonNullable<GPUSplatNeighborsPort['queryOrder']>['kind'];
  queryRows?: unknown;
}>;

function usesSceneQueryOrder(
  queryOrder: CapturedQueryOrder | undefined
): queryOrder is (CapturedQueryOrder & {kind: 'identity'}) | undefined {
  return queryOrder === undefined || queryOrder?.kind === 'identity';
}

/** Validates the scene-order port, retaining producer diagnostics and view identities. @internal */
export function snapshotSplatNeighborsPort(
  id: string,
  neighbors: GPUSplatNeighborsPort,
  rowCount: number,
  requirements?: Parameters<typeof validateSplatNeighborsPort>[3]
): Readonly<GPUSplatNeighborsPort> {
  validateRequirement(id, neighbors != null, 'neighbors must be given');
  const source: GPUSplatNeighborsPort & {queryRows?: unknown} = neighbors;
  const {positions, radius, queryOrder, ...views} = captureConstructionFields(source, [
    'indices',
    'counts',
    'capacity',
    'squaredDistances',
    'status',
    'queryRows',
    'positions',
    'radius',
    'queryOrder'
  ]);
  const sourceQueryOrder: CapturedQueryOrder | undefined = queryOrder;
  const capturedQueryOrder =
    sourceQueryOrder && captureConstructionFields(sourceQueryOrder, ['kind', 'queryRows']);
  validateRequirement(
    id,
    views.queryRows === undefined && usesSceneQueryOrder(capturedQueryOrder),
    'neighbors.queryRows is unsupported; supply one query per scene row in scene order'
  );
  const snapshot = Object.freeze(
    positions != null &&
      radius != null &&
      capturedQueryOrder != null &&
      views.indices != null &&
      views.counts != null &&
      views.squaredDistances != null
      ? {
          ...views,
          positions,
          radius,
          queryOrder: capturedQueryOrder
        }
      : views
  );
  validateSplatNeighborsPort(id, {...snapshot, positions}, rowCount, requirements);
  return snapshot;
}
