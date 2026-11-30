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
  const snapshot = snapshotConstructionFields(
    neighbors as GPUSplatNeighborsPort & {queryRows?: unknown},
    ['indices', 'counts', 'capacity', 'squaredDistances', 'status', 'queryRows']
  );
  validateSplatNeighborsPort(id, snapshot, rowCount, requirements);
  return snapshot;
}
