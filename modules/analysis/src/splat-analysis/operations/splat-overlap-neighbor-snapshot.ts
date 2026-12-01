// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSplatNeighborsPort, type GPUSplatNeighborsPort} from './splat-neighbors-port';

/** Validates the scene-order port, retaining producer diagnostics and view identities. @internal */
export function snapshotSplatNeighborsPort(
  id: string,
  neighbors: GPUSplatNeighborsPort,
  rowCount: number,
  requirements?: Parameters<typeof validateSplatNeighborsPort>[3]
): Readonly<GPUSplatNeighborsPort> {
  validateRequirement(id, neighbors != null, 'neighbors must be given');
  const {positions, radius, queryOrder, ...views} = snapshotConstructionFields(
    neighbors as GPUSplatNeighborsPort & {queryRows?: unknown},
    [
      'indices',
      'counts',
      'capacity',
      'squaredDistances',
      'status',
      'queryRows',
      'positions',
      'radius',
      'queryOrder'
    ]
  );
  const capturedQueryOrder =
    queryOrder &&
    snapshotConstructionFields(queryOrder as typeof queryOrder & {queryRows?: unknown}, [
      'kind',
      'queryRows'
    ]);
  validateRequirement(
    id,
    views.queryRows === undefined &&
      (capturedQueryOrder === undefined || capturedQueryOrder?.kind === 'identity'),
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
  validateSplatNeighborsPort(id, snapshot, rowCount, requirements);
  return snapshot;
}
