// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the STM-08 and STM-09 cases. */
export const STM08_STM09_HAWKES_AND_SINKHORN_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSpaceTimeHawkes',
    name: 'one event above the row limit',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: space-time-hawkes positions length must be at most 8388608$/
  },
  {
    exportName: 'GPUSinkhornDivergence',
    name: 'one cell above the grid side limit',
    kind: 'dispatch',
    limit: 2048,
    rejects: /^Error: sinkhorn-divergence grid\.width and grid\.height must be at most 2048$/
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one source point above the cloud limit',
    kind: 'dispatch',
    limit: 16384,
    rejects:
      /^Error: point-cloud-sinkhorn sourcePositions\.length must be an integer in \[1, 16384\]$/
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one target point above the cloud limit',
    kind: 'dispatch',
    limit: 16384,
    rejects:
      /^Error: point-cloud-sinkhorn targetPositions\.length must be an integer in \[1, 16384\]$/
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one sweep above the iteration limit',
    kind: 'dispatch',
    limit: 1000,
    rejects: /^Error: point-cloud-sinkhorn maximumIterations must be an integer in \[1, 1000\]$/
  }
];
